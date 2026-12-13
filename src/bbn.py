"""
Cosmic Engine Frontier Lab — Ab-Initio Big Bang Nucleosynthesis Engine (`src/bbn.py`)
======================================================================================
Python interface wrapping our compiled C99 BBN microphysics kernel (`src/_bbn_kernel.c`)
with automatic compilation and one-shot table loading from `data/bbn/`.

Features:
  - Full PRyMordial (PRIMAT + NACRE-II) 12-species / 62-active-reaction compilation +
    12-reaction core network.
  - Non-instantaneous neutrino decoupling + NUDEC_BSM QED finite-T corrections
    (producing Neff = 3.0440 in Standard Model).
  - Exact radiative + Fermi-Coulomb + Seckel finite-nucleon-mass + Brown & Sawyer
    thermal weak n <-> p rates with tau_n OR fundamental (G_F, V_ud, g_A, Q, m_e) norm.
  - Lepton asymmetry xi_nu, non-unitarity alpha_22, Newton constant ratio G/G_0,
    fine-structure ratio alpha/alpha_0, neutron-proton mass splitting dQ,
    deuteron binding shift dB_D, physical neutrino-cooling fraction, and 63 MC rate nuisance draws.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_BBN_DIR = ROOT_DIR / "data" / "bbn"
C_SRC_PATH = Path(__file__).resolve().parent / "_bbn_kernel.c"
SO_PATH = Path(__file__).resolve().parent / "_bbn_kernel.so"

SPECIES_NAMES = ["n", "p", "d", "t", "He3", "He4", "Li7", "Be7", "He6", "Li8", "Li6", "B8"]

_LIB = None
_META = None


def _ensure_compiled() -> ctypes.CDLL:
    global _LIB, _META
    if _LIB is not None:
        return _LIB

    if (not SO_PATH.exists()) or (C_SRC_PATH.stat().st_mtime > SO_PATH.stat().st_mtime):
        cmd = [
            "gcc", "-O3", "-fPIC", "-shared", "-std=c99",
            "-Wall", "-Wextra", "-Wno-unused-function",
            str(C_SRC_PATH), "-o", str(SO_PATH), "-lm",
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(SO_PATH))

    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)

    lib.bbn_load_qed.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
    lib.bbn_load_qed.restype = ctypes.c_int

    lib.bbn_load_coll.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
    lib.bbn_load_coll.restype = ctypes.c_int

    lib.bbn_load_weak_th.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp]
    lib.bbn_load_weak_th.restype = ctypes.c_int

    lib.bbn_load_constants.argtypes = [c_dp, c_ip, c_ip, c_dp, c_dp]
    lib.bbn_load_constants.restype = ctypes.c_int

    lib.bbn_reset_reactions.argtypes = [ctypes.c_int]
    lib.bbn_reset_reactions.restype = ctypes.c_int

    lib.bbn_load_reaction.argtypes = [
        ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, c_ip, ctypes.c_int, c_ip,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.bbn_load_reaction.restype = ctypes.c_int

    lib.bbn_solve_single.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, c_dp, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        c_dp, ctypes.c_int, c_dp, c_dp, c_dp,
    ]
    lib.bbn_solve_single.restype = ctypes.c_int

    lib.bbn_get_thermo_curve.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.bbn_get_thermo_curve.restype = ctypes.c_int

    _load_tables_into_c(lib)
    _LIB = lib
    return _LIB


def _c_dbl_arr(vals):
    n = len(vals)
    return (ctypes.c_double * n)(*vals)


def _c_int_arr(vals):
    n = len(vals)
    return (ctypes.c_int * n)(*vals)


def _read_cols(path: Path):
    cols = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if not cols:
                cols = [[] for _ in parts]
            for i, p in enumerate(parts):
                cols[i].append(float(p))
    return cols


def _load_tables_into_c(lib: ctypes.CDLL) -> None:
    global _META
    meta = json.loads((DATA_BBN_DIR / "reactions_63.json").read_text(encoding="utf-8"))
    _META = meta
    consts = meta["constants"]
    rates_root = DATA_BBN_DIR / "PRyMrates"

    # 1. QED tables (PRyM files run T descending 40 -> 0.005 MeV; reverse to ascending!)
    t_q, p2, p3 = _read_cols(rates_root / "thermo" / "QED_P_int.txt")
    _, dp2, dp3 = _read_cols(rates_root / "thermo" / "QED_dP_intdT.txt")
    _, d2p2, d2p3 = _read_cols(rates_root / "thermo" / "QED_d2P_intdT2.txt")
    if t_q[0] > t_q[-1]:
        t_q, p2, p3 = t_q[::-1], p2[::-1], p3[::-1]
        dp2, dp3 = dp2[::-1], dp3[::-1]
        d2p2, d2p3 = d2p2[::-1], d2p3[::-1]
    lib.bbn_load_qed(len(t_q), _c_dbl_arr(t_q), _c_dbl_arr(p2), _c_dbl_arr(p3),
                     _c_dbl_arr(dp2), _c_dbl_arr(dp3), _c_dbl_arr(d2p2), _c_dbl_arr(d2p3))

    # 2. Collision suppression tables (already ascending)
    tc, ea = _read_cols(rates_root / "thermo" / "nue_ann.txt")
    _, es = _read_cols(rates_root / "thermo" / "nue_scatt.txt")
    _, ma = _read_cols(rates_root / "thermo" / "numu_ann.txt")
    _, ms = _read_cols(rates_root / "thermo" / "numu_scatt.txt")
    lib.bbn_load_coll(len(tc), _c_dbl_arr(tc), _c_dbl_arr(ea), _c_dbl_arr(es),
                      _c_dbl_arr(ma), _c_dbl_arr(ms))

    # 3. Weak thermal radiative tables (ascending in T_K)
    tk, th_np = _read_cols(rates_root / "nTOp" / "nTOp_thermal_corrections.txt")
    _, th_pn = _read_cols(rates_root / "nTOp" / "pTOn_thermal_corrections.txt")
    lib.bbn_load_weak_th(len(tk), _c_dbl_arr(tk), _c_dbl_arr(th_np), _c_dbl_arr(th_pn))

    # 4. Baseline physical constants & nuclides
    hbar_MeVs = 1.0 / consts["MeV_to_secm1"]
    kB_MeV_K = 1.0 / consts["MeV_to_Kelvin"]
    c_vec = [
        consts["clight"], hbar_MeVs, kB_MeV_K, consts["MeV_to_Kelvin"],
        consts["MeV4_to_gcmm3"], consts["alphaem"], consts["GF"], consts["Vud"],
        consts["tau_n"], consts["gA"], consts["deltakappa"], consts["radproton"],
        consts["me"], consts["mn"], consts["mp"], consts["ma"], consts["mB"],
        consts["HOverma"], consts["He4Overma"], consts["GN"], consts["T0CMB"],
        consts["n0CMB"], consts["rhocOverh2"], consts["sW2"],
    ]
    sp = meta["species"]
    lib.bbn_load_constants(
        _c_dbl_arr(c_vec),
        _c_int_arr([s["A"] for s in sp]),
        _c_int_arr([s["Z"] for s in sp]),
        _c_dbl_arr([s["spin"] for s in sp]),
        _c_dbl_arr([s["dm_keV"] for s in sp]),
    )

    # 5. All 63 nuclear reaction tables (PRIMAT + NACRE-II)
    rxns = meta["reactions"]
    lib.bbn_reset_reactions(len(rxns))
    for r_idx, rxn in enumerate(rxns):
        nm = rxn["name"]
        if rxn["is_key12"]:
            p0 = rates_root / "nuclear" / "key_primat_rates" / f"{nm}.txt"
            p1 = rates_root / "nuclear" / "key_nacreii_rates" / f"{nm}.txt"
        else:
            p0 = rates_root / "nuclear" / "other_nucl_rates" / f"{nm}.txt"
            p1 = p0
        t9, mu0, sig0 = _read_cols(p0)
        _, mu1, sig1 = _read_cols(p1)
        in_st = rxn["in_states"]
        out_st = rxn["out_states"]
        rc = lib.bbn_load_reaction(
            r_idx, len(t9), _c_dbl_arr(t9),
            _c_dbl_arr(mu0), _c_dbl_arr(sig0),
            _c_dbl_arr(mu1), _c_dbl_arr(sig1),
            float(rxn["alpha"]), float(rxn["beta"]), float(rxn["gamma"]),
            len(in_st), _c_int_arr(in_st), len(out_st), _c_int_arr(out_st),
            int(rxn["is_key12"]), int(rxn["in_mt_ode"]), int(rxn["in_lt_ode"]),
        )
        if rc != 0:
            raise RuntimeError(f"Failed loading reaction {nm}")


def get_metadata() -> dict:
    _ensure_compiled()
    return _META


@dataclass
class BBNResult:
    Yp_CMB: float
    Yp_BBN: float
    X_H: float
    DH: float
    He3H: float
    Li7H: float
    Li7_only_H: float
    Be7_only_H: float
    Li6H: float
    eta10: float
    Neff: float
    Yn_final: float
    Yp_final: float
    baryon_sum_err: float
    t_end_s: float
    n_steps: int
    traj: Optional[dict] = None


def solve_bbn(
    omegabh2: float = 0.0224,
    DeltaNeff: float = 0.0,
    tau_n: float = 878.4,
    tau_n_norm: bool = True,
    compilation: str = "NACRE-II",
    full_net: bool = True,
    xi_nu: float = 0.0,
    alpha_22: float = 0.0,
    G_ratio: float = 1.0,
    alpha_ratio: float = 1.0,
    delta_Q_MeV: float = 0.0,
    delta_BD_MeV: float = 0.0,
    q_nuis: Optional[list[float]] = None,
    nu_cool_frac: float = 1.0,
    born_only: bool = False,
    thermal_on: bool = True,
    record_trajectory: bool = False,
) -> BBNResult:
    lib = _ensure_compiled()
    comp_idx = 1 if compilation.upper().startswith("NACRE") else 0

    q_ptr = None
    if q_nuis is not None:
        if len(q_nuis) != 63:
            raise ValueError(f"q_nuis must have length 63, got {len(q_nuis)}")
        q_arr = (ctypes.c_double * 63)(*q_nuis)
        q_ptr = q_arr

    out = (ctypes.c_double * 16)()
    max_traj = 600 if record_trajectory else 0
    if record_trajectory:
        tr_t = (ctypes.c_double * max_traj)()
        tr_Tg = (ctypes.c_double * max_traj)()
        tr_Y = (ctypes.c_double * (max_traj * 12))()
    else:
        tr_t = tr_Tg = tr_Y = None

    rc = lib.bbn_solve_single(
        float(omegabh2), float(DeltaNeff), float(tau_n),
        1 if tau_n_norm else 0, comp_idx, 1 if full_net else 0,
        float(xi_nu), float(alpha_22), float(G_ratio), float(alpha_ratio),
        float(delta_Q_MeV), float(delta_BD_MeV), q_ptr, float(nu_cool_frac),
        1 if born_only else 0, 1 if thermal_on else 0,
        out, max_traj, tr_t, tr_Tg, tr_Y,
    )
    if rc != 0:
        raise RuntimeError(f"C99 BBN solver returned error code {rc}")

    traj = None
    if record_trajectory:
        nt = int(out[15])
        t_list = [tr_t[i] for i in range(nt)]
        Tg_list = [tr_Tg[i] for i in range(nt)]
        Y_dict = {sp: [tr_Y[i * 12 + s] for i in range(nt)] for s, sp in enumerate(SPECIES_NAMES)}
        traj = {"t_s": t_list, "T_MeV": Tg_list, "Y": Y_dict}

    consts = _META["constants"]
    mn_cur = consts["mn"] + float(delta_Q_MeV)
    mp_cur = consts["mp"]
    x_h_val = float(out[11]) if ((mn_cur - mp_cur) <= consts["me"]) else max(0.0, 1.0 - float(out[0]))

    return BBNResult(
        Yp_CMB=out[0],
        Yp_BBN=out[1],
        X_H=x_h_val,
        DH=out[2],
        He3H=out[3],
        Li7H=out[4],
        Li7_only_H=out[5],
        Be7_only_H=out[6],
        Li6H=out[7],
        eta10=out[8],
        Neff=out[9],
        Yn_final=out[10],
        Yp_final=out[11],
        baryon_sum_err=out[12],
        t_end_s=out[13],
        n_steps=int(out[14]),
        traj=traj,
    )


def get_thermo_evolution(
    DeltaNeff: float = 0.0,
    xi_nu: float = 0.0,
    G_ratio: float = 1.0,
    alpha_ratio: float = 1.0,
    nu_cool_frac: float = 1.0,
    decoupled: bool = False,
) -> dict:
    lib = _ensure_compiled()
    n = 256
    Tg = (ctypes.c_double * n)()
    Te = (ctypes.c_double * n)()
    Tm = (ctypes.c_double * n)()
    t = (ctypes.c_double * n)()
    a = (ctypes.c_double * n)()
    Neff = ctypes.c_double(0.0)
    nt = lib.bbn_get_thermo_curve(
        float(DeltaNeff), float(xi_nu), float(G_ratio), float(alpha_ratio),
        float(nu_cool_frac), 1 if decoupled else 0,
        Tg, Te, Tm, t, a, ctypes.byref(Neff),
    )
    if nt <= 0:
        raise RuntimeError(f"bbn_get_thermo_curve failed with {nt}")
    return {
        "n": nt,
        "Tg_MeV": [Tg[i] for i in range(nt)],
        "Tnue_MeV": [Te[i] for i in range(nt)],
        "Tnumu_MeV": [Tm[i] for i in range(nt)],
        "t_s": [t[i] for i in range(nt)],
        "a": [a[i] for i in range(nt)],
        "Neff": Neff.value,
    }


def load_observations() -> dict:
    return json.loads((DATA_BBN_DIR / "observations.json").read_text(encoding="utf-8"))


def self_test() -> dict:
    """Verify accuracy against PRyM_Yp_DH_cosmoMC_2023.dat, conservation, and runtime speed."""
    import time

    th = get_thermo_evolution(DeltaNeff=0.0)
    th_dec = get_thermo_evolution(DeltaNeff=0.0, decoupled=True)

    # Benchmark grid verification against PRyM_Yp_DH_cosmoMC_2023.dat (NACRE-II, PDG tau_n=878.4 s)
    lines = [l for l in (DATA_BBN_DIR / "PRyM_Yp_DH_cosmoMC_2023.dat").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    ref_rows = [[float(x) for x in l.split()] for l in lines]
    test_pts = [
        (0.0224, 0.0), (0.0200, 0.0), (0.0240, 0.0),
        (0.0224, -1.0), (0.0224, -0.5), (0.0224, 0.5), (0.0224, 1.0),
        (0.0150, 0.0), (0.0300, 0.0),
    ]
    errs = []
    for omb, dN in test_pts:
        cand = min(ref_rows, key=lambda r: abs(r[0] - omb) + abs(r[2] - dN))
        res = solve_bbn(omegabh2=cand[0], DeltaNeff=cand[2], compilation="NACRE-II", full_net=True)
        e_yp = 100.0 * abs(res.Yp_CMB - cand[3]) / cand[3]
        e_yp_bbn = 100.0 * abs(res.Yp_BBN - cand[4]) / cand[4]
        e_dh = 100.0 * abs(res.DH - cand[6]) / cand[6]
        errs.append({
            "ombh2": cand[0], "dN": cand[2],
            "Yp": res.Yp_CMB, "Yp_ref": cand[3], "pct_Yp": e_yp,
            "Yp_BBN": res.Yp_BBN, "Yp_BBN_ref": cand[4], "pct_Yp_BBN": e_yp_bbn,
            "DH": res.DH, "DH_ref": cand[6], "pct_DH": e_dh,
            "Neff": res.Neff, "baryon_err": res.baryon_sum_err,
        })

    # Speed benchmark (20 solves)
    t0 = time.perf_counter()
    for i in range(20):
        solve_bbn(omegabh2=0.0218 + 0.0001 * i, compilation="NACRE-II", full_net=True)
    dt_ms = 1000.0 * (time.perf_counter() - t0) / 20.0

    # PRIMAT 62-rxn vs 12-rxn comparison at Planck omega_b h^2 = 0.0224
    r_primat = solve_bbn(omegabh2=0.0224, compilation="PRIMAT", full_net=True, record_trajectory=True)
    r_primat_12 = solve_bbn(omegabh2=0.0224, compilation="PRIMAT", full_net=False)
    r_nacre_12 = solve_bbn(omegabh2=0.0224, compilation="NACRE-II", full_net=False)
    r_fund = solve_bbn(omegabh2=0.0224, compilation="NACRE-II", tau_n_norm=False)

    return {
        "Neff_standard": th["Neff"],
        "Neff_decoupled": th_dec["Neff"],
        "ms_per_full_solve": dt_ms,
        "max_pct_err_Yp": max(e["pct_Yp"] for e in errs),
        "max_pct_err_DH": max(e["pct_DH"] for e in errs),
        "max_baryon_err": max(abs(e["baryon_err"]) for e in errs),
        "grid_checks": errs,
        "primat_62": {
            "Yp_CMB": r_primat.Yp_CMB, "DH_1e5": r_primat.DH * 1e5,
            "He3H_1e5": r_primat.He3H * 1e5, "Li7H_1e10": r_primat.Li7H * 1e10,
            "n_traj": len(r_primat.traj["t_s"]),
        },
        "primat_12": {"Yp_CMB": r_primat_12.Yp_CMB, "DH_1e5": r_primat_12.DH * 1e5, "Li7H_1e10": r_primat_12.Li7H * 1e10},
        "nacre_12": {"Yp_CMB": r_nacre_12.Yp_CMB, "DH_1e5": r_nacre_12.DH * 1e5, "Li7H_1e10": r_nacre_12.Li7H * 1e10},
        "fundamental_weak_norm": {"Yp_CMB": r_fund.Yp_CMB, "DH_1e5": r_fund.DH * 1e5, "Li7H_1e10": r_fund.Li7H * 1e10},
    }


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
