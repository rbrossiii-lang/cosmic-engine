#!/usr/bin/env python3
"""
Stage real public Big Bang Nucleosynthesis (BBN) datasets into data/bbn/:
  1. PRyMordial nuclear compilation (12 PRIMAT + 12 NACRE-II + 51 other nuclear rates),
     NUDEC_BSM neutrino-electron decoupling & finite-T QED pressure tables,
     Brown & Sawyer finite-T weak n <-> p thermal radiative tables, and
     PRyM_Yp_DH_cosmoMC_2023.dat reference benchmark grid (arXiv:2307.07061).
  2. Empirical primordial abundance & baryon-density benchmarks (PDG 2026, 12 QSO D/H
     systems, LBT 2026, EMPRESS XV 2026, UCNtau vs cold-beam neutron lifetime,
     Planck/ACT/SPT/SPA+DESI DR2 chains in data/inflation/chain_summaries.json).
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BBN_DATA_DIR = ROOT_DIR / "data" / "bbn"
TMP_PRYM = Path("/tmp/bbn_sources/PRyMordial")


def _extract_prym_metadata(prym_dir: Path) -> dict:
    """Parse nuclear constants and exact 63-reaction detailed balance tuples from PRyM_init.py."""
    init_path = prym_dir / "PRyM" / "PRyM_init.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))

    # Evaluate pure numeric/constant assignments at module top level safely
    env: dict[str, object] = {}
    math_ns = {
        "pi": math.pi,
        "sqrt": math.sqrt,
        "log": math.log,
        "exp": math.exp,
    }

    def _safe_eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_safe_eval(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return +_safe_eval(node.operand)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in math_ns:
                return math_ns[node.id]
            if node.id in ("np",):
                return math_ns
            raise KeyError(node.id)
        if isinstance(node, ast.Attribute):
            val = _safe_eval(node.value)
            if isinstance(val, dict) and node.attr in val:
                return val[node.attr]
            raise AttributeError(node.attr)
        if isinstance(node, ast.BinOp):
            l = _safe_eval(node.left)
            r = _safe_eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Pow):
                return l ** r
        if isinstance(node, ast.List):
            return [_safe_eval(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_safe_eval(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return {_safe_eval(k): _safe_eval(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Call):
            fn = _safe_eval(node.func)
            args = [_safe_eval(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"Unsupported AST node {ast.dump(node)}")

    math_ns["zeta"] = lambda s: 1.2020569031595942 if s == 3 else 1.0823232337111381
    env["cm"] = 1.0
    env["second"] = 1.0
    env["gram"] = 1.0
    env["Kelvin"] = 1.0

    def _walk_stmts(stmts):
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                try:
                    val = _safe_eval(stmt.value)
                except Exception:
                    continue
                if isinstance(tgt, ast.Name):
                    env[tgt.id] = val
                elif isinstance(tgt, ast.Tuple) and isinstance(val, (tuple, list)):
                    for elt, item in zip(tgt.elts, val):
                        if isinstance(elt, ast.Name):
                            env[elt.id] = item
            elif isinstance(stmt, ast.If):
                _walk_stmts(stmt.body)
                _walk_stmts(stmt.orelse)

    _walk_stmts(tree.body)

    # Extract all alpha_*, beta_*, gamma_* reactions
    rxn_names = []
    for k in env:
        if k.startswith("alpha_"):
            rxn = k[len("alpha_") :]
            if f"beta_{rxn}" in env and f"gamma_{rxn}" in env:
                rxn_names.append(rxn)

    key_12 = [
        "npdg", "dpHe3g", "ddHe3n", "ddtp", "tpag", "tdan",
        "taLi7g", "He3ntp", "He3dap", "He3aBe7g", "Be7nLi7p", "Li7paa",
    ]
    other_51 = [r for r in rxn_names if r not in key_12]
    assert len(key_12) == 12
    assert len(other_51) == 51, f"Expected 51 other reactions, found {len(other_51)}: {other_51}"

    stoich = {
        "npdg": ((0, 1), (2,)),
        "dpHe3g": ((2, 1), (4,)),
        "ddHe3n": ((2, 2), (4, 0)),
        "ddtp": ((2, 2), (3, 1)),
        "tpag": ((3, 1), (5,)),
        "tdan": ((3, 2), (5, 0)),
        "taLi7g": ((3, 5), (6,)),
        "He3ntp": ((4, 0), (3, 1)),
        "He3dap": ((4, 2), (5, 1)),
        "He3aBe7g": ((4, 5), (7,)),
        "Be7nLi7p": ((7, 0), (6, 1)),
        "Li7paa": ((6, 1), (5, 5)),
        "Li7paag": ((6, 1), (5, 5)),
        "Be7naa": ((7, 0), (5, 5)),
        "Be7daap": ((7, 2), (5, 5, 1)),
        "daLi6g": ((2, 5), (10,)),
        "Li6pBe7g": ((10, 1), (7,)),
        "Li6pHe3a": ((10, 1), (4, 5)),
        "B8naap": ((11, 0), (5, 5, 1)),
        "Li6He3aap": ((10, 4), (5, 5, 1)),
        "Li6taan": ((10, 3), (5, 5, 0)),
        "Li6tLi8p": ((10, 3), (9, 1)),
        "Li7He3Li6a": ((6, 4), (10, 5)),
        "Li8He3Li7a": ((9, 4), (6, 5)),
        "Be7tLi6a": ((7, 3), (10, 5)),
        "B8tBe7a": ((11, 3), (7, 5)),
        "B8nLi6He3": ((11, 0), (10, 4)),
        "B8nBe7d": ((11, 0), (7, 2)),
        "Li6tLi7d": ((10, 3), (6, 2)),
        "Li6He3Be7d": ((10, 4), (7, 2)),
        "Li7He3aad": ((6, 4), (5, 5, 2)),
        "Li8He3aat": ((9, 4), (5, 5, 3)),
        "Be7taad": ((7, 3), (5, 5, 2)),
        "Be7tLi7He3": ((7, 3), (6, 4)),
        "B8dBe7He3": ((11, 2), (7, 4)),
        "B8taaHe3": ((11, 3), (5, 5, 4)),
        "Be7He3ppaa": ((7, 4), (1, 1, 5, 5)),
        "Be7He3aapp": ((7, 4), (5, 5, 1, 1)),
        "Li7He3aanp": ((6, 4), (5, 5, 0, 1)),
        "Li7taann": ((6, 3), (5, 5, 0, 0)),
        "Li7taan": ((6, 3), (5, 5, 0, 0)),
        "Be7taanp": ((7, 3), (5, 5, 0, 1)),
        "ddag": ((2, 2), (5,)),
        "He3He3app": ((4, 4), (5, 1, 1)),
        "Be7pB8g": ((7, 1), (11,)),
        "Li7daan": ((6, 2), (5, 5, 0)),
        "dntg": ((2, 0), (3,)),
        "ttann": ((3, 3), (5, 0, 0)),
        "He3nag": ((4, 0), (5,)),
        "He3tad": ((4, 3), (5, 2)),
        "He3tanp": ((4, 3), (5, 0, 1)),
        "Li6nta": ((10, 0), (3, 5)),
        "He3tLi6g": ((4, 3), (10,)),
        "anpLi6g": ((5, 0, 1), (10,)),
        "Li6nLi7g": ((10, 0), (6,)),
        "Li6dLi7p": ((10, 2), (6, 1)),
        "Li6dBe7n": ((10, 2), (7, 0)),
        "Li7nLi8g": ((6, 0), (9,)),
        "Li7dLi8p": ((6, 2), (9, 1)),
        "Li8paan": ((9, 1), (5, 5, 0)),
        "annHe6g": ((5, 0, 0), (8,)),
        "ppndp": ((1, 1, 0), (2, 1)),
        "Li8dLi7t": ((9, 2), (6, 3)),
    }
    other_dir_files = sorted(
        f[:-4] for f in os.listdir(prym_dir / "PRyMrates" / "nuclear" / "other_nucl_rates") if f.endswith(".txt")
    )
    assert set(other_51) == set(other_dir_files), f"Diff: {set(other_51) ^ set(other_dir_files)}"

    mt_other = {"Li7paag", "Be7naa", "Be7daap", "daLi6g", "Li6pBe7g"}
    unused_in_ode = {"Li7taan"}

    nucl_nz = env["Nuclides"]
    nucl_dm_keV = env["NuclExcessMass"]
    nucl_spin = env["NuclSpin"]
    sp_order = ["n", "p", "d", "t", "He3", "a", "Li7", "Be7", "He6", "Li8", "Li6", "B8"]

    const_keys = [
        "clight", "hbar", "kB", "MeV", "keV", "MeV_to_Kelvin", "MeV_to_secm1", "MeV_to_g", "MeV_to_cmm1",
        "MeV4_to_gcmm3", "GN", "Mpl", "alphaem", "GF", "mZ", "sW2", "Vud", "tau_n", "gA", "kappa_p",
        "kappa_n", "deltakappa", "radproton", "me", "mn", "mp", "ma", "He4Overma", "HOverma", "mB",
        "maOvermB", "T0CMB", "s0bar", "s0CMB", "n0CMB", "HubbleOverh", "rhocOverh2", "Omegabh2_to_eta0b",
        "geL", "geR", "gmuL", "gmuR", "T_start", "T_weak", "T_nucl", "T_end",
    ]
    constants = {k: float(env[k]) for k in const_keys if k in env and isinstance(env[k], (int, float))}

    me_MeV = constants["me"]
    ma_MeV = constants["ma"]
    kB_MK_MeV = 1.0e9 / constants["MeV_to_Kelvin"]

    species_list = []
    for idx, nm in enumerate(sp_order):
        N_n, Z_p = nucl_nz[nm]
        A_num = N_n + Z_p
        dm_MeV = float(nucl_dm_keV[nm]) * 1e-3
        m_nuc_MeV = A_num * ma_MeV + dm_MeV - Z_p * me_MeV
        species_list.append({
            "index": idx,
            "name": nm,
            "N": int(N_n),
            "Z": int(Z_p),
            "A": int(A_num),
            "spin": float(nucl_spin[nm]),
            "dm_keV": float(nucl_dm_keV[nm]),
            "mass_MeV": round(m_nuc_MeV, 6),
        })

    reactions = []
    for rxn_name in key_12 + sorted(other_51):
        in_st, out_st = stoich[rxn_name]
        assert sum(species_list[i]["A"] for i in in_st) == sum(species_list[i]["A"] for i in out_st), f"A mismatch {rxn_name}"
        assert sum(species_list[i]["Z"] for i in in_st) == sum(species_list[i]["Z"] for i in out_st), f"Z mismatch {rxn_name}"
        alpha = float(env[f"alpha_{rxn_name}"])
        beta = float(env[f"beta_{rxn_name}"])
        gamma = float(env[f"gamma_{rxn_name}"])

        q_mev = (sum(species_list[i]["dm_keV"] for i in in_st) - sum(species_list[i]["dm_keV"] for i in out_st)) * 1e-3
        gamma_ab = -q_mev / kB_MK_MeV

        reactions.append({
            "name": rxn_name,
            "is_key12": rxn_name in key_12,
            "in_mt_ode": (rxn_name in key_12) or (rxn_name in mt_other),
            "in_lt_ode": rxn_name not in unused_in_ode,
            "in_states": list(in_st),
            "out_states": list(out_st),
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "Q_MeV_check": round(q_mev, 5),
            "gamma_check": round(gamma_ab, 5),
        })

    return {
        "constants": constants,
        "species": species_list,
        "reactions": reactions,
    }


def _build_observations() -> dict:
    """Construct verified empirical observations JSON from PDG 2026 & primary chains."""
    # PDG 2026 Table 24.1: 12 QSO D/H absorption systems (units: D/H * 1e5)
    qso_dh = [
        {"system": "SDSS J1419+0829", "ref": "Cooke et al. 2014", "z_em": 3.03, "z_abs": 3.049,
         "logNHI": 20.392, "logNHI_err": 0.003, "metallicity": -1.92, "metal_elem": "O",
         "DH_1e5": 2.506, "sigma_hi_1e5": 0.052, "sigma_lo_1e5": 0.052, "in_cooke18_7dla": True},
        {"system": "HS 0105+1619", "ref": "Cooke et al. 2014", "z_em": 2.65, "z_abs": 2.536,
         "logNHI": 19.426, "logNHI_err": 0.006, "metallicity": -1.77, "metal_elem": "O",
         "DH_1e5": 2.576, "sigma_hi_1e5": 0.154, "sigma_lo_1e5": 0.154, "in_cooke18_7dla": True},
        {"system": "QSO B0913+0715", "ref": "Cooke et al. 2014", "z_em": 2.78, "z_abs": 2.618,
         "logNHI": 20.312, "logNHI_err": 0.008, "metallicity": -2.40, "metal_elem": "O",
         "DH_1e5": 2.529, "sigma_hi_1e5": 0.105, "sigma_lo_1e5": 0.105, "in_cooke18_7dla": True},
        {"system": "SDSS J1358+0349", "ref": "Cooke et al. 2016", "z_em": 2.89, "z_abs": 2.853,
         "logNHI": 20.524, "logNHI_err": 0.006, "metallicity": -2.80, "metal_elem": "O",
         "DH_1e5": 2.618, "sigma_hi_1e5": 0.072, "sigma_lo_1e5": 0.072, "in_cooke18_7dla": True},
        {"system": "SDSS J1358+6522", "ref": "Cooke et al. 2014", "z_em": 3.17, "z_abs": 3.067,
         "logNHI": 20.495, "logNHI_err": 0.008, "metallicity": -2.33, "metal_elem": "O",
         "DH_1e5": 2.582, "sigma_hi_1e5": 0.071, "sigma_lo_1e5": 0.071, "in_cooke18_7dla": True},
        {"system": "SDSS J1558-0031", "ref": "Cooke et al. 2014", "z_em": 2.82, "z_abs": 2.702,
         "logNHI": 20.750, "logNHI_err": 0.030, "metallicity": -1.55, "metal_elem": "O",
         "DH_1e5": 2.404, "sigma_hi_1e5": 0.144, "sigma_lo_1e5": 0.144, "in_cooke18_7dla": True},
        {"system": "PKS 1937-1009 (a)", "ref": "Riemer-Sorensen et al. 2015", "z_em": 3.78, "z_abs": 3.256,
         "logNHI": 18.090, "logNHI_err": 0.030, "metallicity": -1.87, "metal_elem": "O",
         "DH_1e5": 2.449, "sigma_hi_1e5": 0.280, "sigma_lo_1e5": 0.280, "in_cooke18_7dla": False},
        {"system": "QSO J1444+2919", "ref": "Balashev et al. 2016", "z_em": 2.66, "z_abs": 2.437,
         "logNHI": 19.983, "logNHI_err": 0.010, "metallicity": -2.04, "metal_elem": "O",
         "DH_1e5": 1.968, "sigma_hi_1e5": 0.330, "sigma_lo_1e5": 0.280, "in_cooke18_7dla": False},
        {"system": "PKS 1937-1009 (b)", "ref": "Guarneri et al. 2024 (ESPRESSO+UVES)", "z_em": 3.78, "z_abs": 3.572,
         "logNHI": 17.925, "logNHI_err": 0.006, "metallicity": -2.52, "metal_elem": "O",
         "DH_1e5": 2.608, "sigma_hi_1e5": 0.102, "sigma_lo_1e5": 0.102, "in_cooke18_7dla": False},
        {"system": "QSO 1009+2956", "ref": "Zavarygin et al. 2018", "z_em": 2.63, "z_abs": 2.504,
         "logNHI": 17.362, "logNHI_err": 0.005, "metallicity": -2.50, "metal_elem": "Si",
         "DH_1e5": 2.477, "sigma_hi_1e5": 0.410, "sigma_lo_1e5": 0.350, "in_cooke18_7dla": False},
        {"system": "QSO 1243+307", "ref": "Cooke et al. 2018", "z_em": 2.55, "z_abs": 2.525,
         "logNHI": 19.761, "logNHI_err": 0.026, "metallicity": -2.77, "metal_elem": "O",
         "DH_1e5": 2.388, "sigma_hi_1e5": 0.082, "sigma_lo_1e5": 0.082, "in_cooke18_7dla": True},
        {"system": "QSO J1332+0052", "ref": "Kislitsyn et al. 2024", "z_em": 3.51, "z_abs": 3.420,
         "logNHI": 19.304, "logNHI_err": 0.004, "metallicity": -1.71, "metal_elem": "O",
         "DH_1e5": 2.388, "sigma_hi_1e5": 0.077, "sigma_lo_1e5": 0.077, "in_cooke18_7dla": False},
    ]

    # Compute exact weighted statistics on the 12 systems
    inv_v = []
    for s in qso_dh:
        sig = 0.5 * (s["sigma_hi_1e5"] + s["sigma_lo_1e5"])
        s["sigma_sym_1e5"] = round(sig, 4)
        inv_v.append(1.0 / (sig * sig))
    w_sum = sum(inv_v)
    w_mean = sum(w * s["DH_1e5"] for w, s in zip(inv_v, qso_dh)) / w_sum
    err_unscaled = math.sqrt(1.0 / w_sum)
    chi2_12 = sum(w * (s["DH_1e5"] - w_mean) ** 2 for w, s in zip(inv_v, qso_dh))
    scale_s = math.sqrt(chi2_12 / (len(qso_dh) - 1))

    # Load exact CMB omega_b h^2 posteriors from local data/inflation/chain_summaries.json
    chains_path = ROOT_DIR / "data" / "inflation" / "chain_summaries.json"
    cmb_local = {}
    if chains_path.exists():
        chains = json.loads(chains_path.read_text(encoding="utf-8"))
        for k, v in chains.items():
            ob = v.get("omega_b_h2")
            if isinstance(ob, dict):
                cmb_local[k] = {"omega_b_h2_mean": ob["mean"], "omega_b_h2_std": ob["std"]}

    return {
        "qso_dh_12": qso_dh,
        "dh_summaries": {
            "PDG_2026_reported": {"DH_1e5": 2.508, "sigma_1e5": 0.029, "chi2_dof": 1.160, "pdg_scale_S": 1.08,
                                  "ref": "PDG 2026 BBN Review Table 24.1"},
            "computed_12qso": {"DH_1e5": round(w_mean, 5), "sigma_raw_1e5": round(err_unscaled, 5),
                               "sigma_pdg_scaled_1e5": round(err_unscaled * scale_s, 5),
                               "chi2": round(chi2_12, 4), "chi2_dof": round(chi2_12 / 11.0, 4),
                               "scale_S": round(scale_s, 4)},
            "Cooke_2018_7DLA": {"DH_1e5": 2.527, "sigma_1e5": 0.030, "ref": "Cooke et al. 2018 (ApJ 855, 102)"},
        },
        "helium4_Yp_CMB": {
            "LBT_2026": {"Yp": 0.2458, "sigma": 0.0013, "ref": "Aver et al. 2026 (LBT 15 low-Z HII targets)"},
            "PDG_2026": {"Yp": 0.245, "sigma": 0.003, "ref": "PDG 2026 HII compilation (7 surveys)"},
            "EMPRESS_XV_2026": {"Yp": 0.2402, "sigma": 0.0040, "ref": "Yanagisawa et al. 2025/2026 (EMPRESS XV)"},
            "EMPRESS_VIII_2022": {"Yp": 0.2370, "sigma": 0.0034, "ref": "Matsumoto et al. 2022 (EMPRESS VIII)"},
            "ACT_DR6_CMB_direct": {"Yp": 0.227, "sigma": 0.014, "ref": "ACT DR6 (Louis+2025)"},
            "Planck18_CMB_direct": {"Yp": 0.239, "sigma_95": 0.0245, "ref": "Planck 2018 TTTEEE+lowE"},
            "hii_compilations_7": [
                {"ref": "Aver et al. 2021", "Yp": 0.2453, "sigma": 0.0034},
                {"ref": "Valerdi et al. 2019", "Yp": 0.2451, "sigma": 0.0026},
                {"ref": "Fernandez et al. 2019", "Yp": 0.2430, "sigma": 0.0050},
                {"ref": "Kurichin et al. 2021", "Yp": 0.2462, "sigma": 0.0022},
                {"ref": "Hsyu et al. 2020", "Yp": 0.2436, "sigma": 0.0040},
                {"ref": "Valerdi et al. 2021", "Yp": 0.2448, "sigma": 0.0033},
                {"ref": "Aver et al. 2022", "Yp": 0.2448, "sigma": 0.0033},
            ],
        },
        "lithium7": {
            "PDG_2026": {"Li7_H_1e10": 1.45, "sigma_1e10": 0.25, "ref": "PDG 2026 Spite plateau"},
        },
        "neutron_lifetime_s": {
            "PDG_2026_bottle": {"tau_n": 878.4, "sigma": 0.5, "ref": "PDG 2026 recommended (UCN bottle)"},
            "UCNtau_2021": {"tau_n": 877.75, "sigma": 0.36, "ref": "Gonzalez et al. 2021 (PRL 127, 162501)"},
            "Beam_Yue2013": {"tau_n": 887.7, "sigma": 2.2, "ref": "Yue et al. 2013 (PRL 111, 222501)"},
        },
        "cmb_priors": {
            "Planck18_base": {"omega_b_h2": 0.02237, "sigma": 0.00015, "ref": "Planck 2018 TTTEEE+lowE+lensing"},
            "Planck18_noBBN": {"omega_b_h2": 0.02230, "sigma": 0.00021, "Neff": 2.99, "Neff_sigma": 0.17,
                               "ref": "Planck 2018 without BBN Yp consistency"},
            "ACT_DR6_Neff": {"Neff": 2.86, "Neff_sigma": 0.13, "ref": "ACT DR6 (Louis+2025)"},
            "SPT3G_Neff": {"Neff": 2.83, "Neff_sigma": 0.13, "ref": "SPT-3G D1 (Camphuis+2025)"},
            "CMB_BBN_BAO_2026": {"Neff": 2.990, "Neff_sigma": 0.070, "ref": "Goldstein & Hill 2026"},
            "local_chains": cmb_local,
        },
    }


def main() -> None:
    BBN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    prym_src = TMP_PRYM if TMP_PRYM.exists() else None
    tmp_cleanup = None
    if prym_src is None:
        tmp_cleanup = tempfile.mkdtemp(prefix="prym_clone_")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/vallima/PRyMordial.git", tmp_cleanup],
            check=True,
        )
        prym_src = Path(tmp_cleanup)

    try:
        rates_dst = BBN_DATA_DIR / "PRyMrates"
        if rates_dst.exists():
            shutil.rmtree(rates_dst)
        shutil.copytree(prym_src / "PRyMrates", rates_dst)
        shutil.copy2(
            prym_src / "PRyM_Yp_DH_cosmoMC_2023.dat",
            BBN_DATA_DIR / "PRyM_Yp_DH_cosmoMC_2023.dat",
        )

        meta = _extract_prym_metadata(prym_src)
        (BBN_DATA_DIR / "reactions_63.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        obs = _build_observations()
        (BBN_DATA_DIR / "observations.json").write_text(
            json.dumps(obs, indent=2), encoding="utf-8"
        )
        print(f"Staged PRyMrates + benchmark grid + 63 reactions + observations into {BBN_DATA_DIR}")
        print(f"Computed 12-QSO D/H weighted mean = {obs['dh_summaries']['computed_12qso']}")
    finally:
        if tmp_cleanup:
            shutil.rmtree(tmp_cleanup, ignore_errors=True)


if __name__ == "__main__":
    main()
