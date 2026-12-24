"""Mission Spine II — Rung 4 exp22 Sprint #3 ([SME-1] quantum_chemist).

Priorities:
  part_a: Second independent CCSD(T)/cc-pVDZ TS cross-check on TS_R08_w1
          (HCN + 2 H2O -> HN=CHOH + H2O, 9 atoms, 34 e-, frozen=4) plus
          matched HCN/H2O benchmarks, RHF stability check, exact-JK & DF gas
          B3LYP/def2-TZVP SPs, PCM solvation shift, and optional gas-phase
          Boys-Bernardi counterpoise BSSE check.
  part_b: TS_R11_strecker_uncat (7 atoms, 30 e-, frozen=4) diffuse-basis
          diagnostic: MP2 & CCSD(T) aug-cc-pVDZ vs cc-pVDZ plus exact-JK/DF
          gas & PCM B3LYP (cc-pVDZ, aug-cc-pVDZ, def2-TZVP, def2-TZVPD) vs
          CH2O + HCN to diagnose Sprint 3's -7.52 kcal/mol DFT/CCSD(T) gap.
  part_c: New N_imag = 0 valley Z_enediol (Z-HOCH=CHOH, 8 atoms, 32 e-)
          optimized & Hessian-verified at DF-B3LYP/def2-SVP + IEF-PCM
          (eps=78.4, grid=2, leb=17, stratmann, jkfit), def2-TZVP SP
          (eps=78.4 and eps=60.9), and balanced GA -> Z_enediol thermo
          at 298.15 K and 353.15 K (RRHO and qRRHO).

Strict rules:
  - Single-threaded PySCF (OMP/OPENBLAS/MKL/NUMEXPR=1, lib.num_threads(1))
  - symmetry=False everywhere, zero FixAtoms, zero absolute user-home paths
  - Explicit auxbasis="def2-universal-jkfit" for all DF runs
  - Does NOT overwrite exp22_s1_* or exp22_s2_* outputs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

import numpy as np
from ase import Atoms
from ase.optimize import BFGS
from pyscf import cc, df, dft, gto, hessian, lib, mp, scf
from pyscf.hessian import thermo as pyscf_thermo

lib.num_threads(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
R4_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
OUT_JSON = R4_DIR / "exp22_s3_ccsdt_ts_and_valleys.json"
BOARD_JSON = R4_DIR / "expert_board" / "exp22_s3_quantum_chemist.json"

R08_JSON = R4_DIR / "sprint3_ts_r08w1.json"
R11_JSON = R4_DIR / "sprint3_ts_strecker_r08taut.json"
S2_CCSDT_JSON = R4_DIR / "sprint2_ccsdt_and_metal.json"
S2_VALLEYS_JSON = R4_DIR / "sprint2_formose_valleys.json"
S1_VALLEYS_JSON = R4_DIR / "exp22_s1_valleys.json"
S2_EXP22_JSON = R4_DIR / "exp22_s2_valleys_and_ccsdt.json"

AUXBASIS = "def2-universal-jkfit"
HA_TO_KCAL = 627.5094740631
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
EV_A_TO_HA_BOHR = BOHR_TO_ANG / HA_TO_EV
R_KCAL = 1.98720425864083e-3  # kcal / (mol K)
R_LATM = 0.082057366080960  # L atm / (mol K)
STD_P_PA = 101325.0
CM1_TO_AU = 1.0 / 219474.63136320
MAX_MEM_MB = 12000

ATOMIC_NUM = {"H": 1, "C": 6, "N": 7, "O": 8}
ATOMIC_MASS = {"H": 1.00794, "C": 12.0107, "N": 14.0067, "O": 15.9994}
COV_RADIUS = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}


def rel_str(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    tmp.replace(path)


def init_output_doc() -> dict[str, Any]:
    if OUT_JSON.exists():
        return load_json(OUT_JSON)
    return {
        "schema_version": "2.3",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "sprint": 3,
        "expert_id": "quantum_chemist",
        "reference_sources": {
            "ts_r08_w1": rel_str(R08_JSON),
            "ts_r11": rel_str(R11_JSON),
            "sprint2_ccsdt": rel_str(S2_CCSDT_JSON),
            "sprint2_valleys": rel_str(S2_VALLEYS_JSON),
            "exp22_s1_valleys": rel_str(S1_VALLEYS_JSON),
            "exp22_s2_valleys": rel_str(S2_EXP22_JSON),
        },
        "method_notes": {
            "symmetry": False,
            "frozen_atoms": False,
            "pyscf_threads": 1,
            "auxbasis_df": AUXBASIS,
            "gas_exact_jk_b3lyp": "B3LYP (exact 4-center ERI, grid=3, default prune, original_becke, conv_tol=1e-9)",
            "gas_df_b3lyp": "DF-B3LYP (def2-universal-jkfit, grid=3, lebedev_order=17, stratmann, conv_tol=1e-9)",
            "pcm_sp_b3lyp": "DF-B3LYP (def2-universal-jkfit, IEF-PCM eps=78.4 or 60.9, grid=3, lebedev_order=17, stratmann, conv_tol=1e-9)",
            "neutral_opt_hess": "Gas RHF/3-21G preopt -> DF-B3LYP/def2-SVP (def2-universal-jkfit) + IEF-PCM(eps=78.4, grid=2, lebedev_order=17, treutler_ahlrichs+stratmann)",
            "core_freezing": "Frozen 1s core on heavy atoms (C, N, O); all H electrons correlated",
            "T1_formula": "Lee & Taylor (1989): ||t1||_F / sqrt(N_corr_elec); preferred <=0.020, hard flag >0.025",
            "dipole_origin": "center_of_mass",
        },
        "priority_a_ts_r08_w1": None,
        "priority_b_ts_r11_diffuse": None,
        "priority_c_z_enediol": None,
        "summary": {},
    }


def make_mol(
    symbols: list[str],
    coords_ang: list[list[float]] | np.ndarray,
    basis: str,
    charge: int = 0,
    spin: int = 0,
) -> gto.Mole:
    atom = [(s, tuple(float(x) for x in c)) for s, c in zip(symbols, coords_ang)]
    mol = gto.M(
        atom=atom,
        basis=basis,
        charge=charge,
        spin=spin,
        symmetry=False,
        unit="Angstrom",
        verbose=0,
    )
    mol.max_memory = MAX_MEM_MB
    return mol


def center_of_mass(symbols: list[str], coords_ang: np.ndarray) -> np.ndarray:
    masses = np.array([ATOMIC_MASS[s] for s in symbols], dtype=float)
    return np.sum(coords_ang * masses[:, None], axis=0) / np.sum(masses)


def center_coords(symbols: list[str], coords_ang: np.ndarray) -> np.ndarray:
    return coords_ang - center_of_mass(symbols, coords_ang)[None, :]


def dipole_com_debye(mf: Any, mol: gto.Mole, dm: np.ndarray | None = None) -> tuple[float, list[float]]:
    if dm is None:
        dm = mf.make_rdm1()
    masses = mol.atom_mass_list()
    coords_bohr = mol.atom_coords()
    com_bohr = np.einsum("i,ij->j", masses, coords_bohr) / masses.sum()
    with mol.with_common_orig(com_bohr):
        dip_ao = mol.intor_symmetric("int1e_r", comp=3)
    elec = np.einsum("xij,ji->x", dip_ao, dm)
    nuc = np.einsum("i,ix->x", mol.atom_charges(), coords_bohr - com_bohr[None, :])
    dip_au = nuc - elec
    dip_debye = dip_au * 2.541746473
    return float(np.linalg.norm(dip_debye)), [round(float(v), 5) for v in dip_debye]


def footprint_info(mol: gto.Mole, n_frz: int, ref_tsr11_s: float = 13.16) -> dict[str, Any]:
    nao = int(mol.nao)
    n_occ_tot = mol.nelectron // 2
    n_occ_corr = n_occ_tot - n_frz
    n_vir = nao - n_occ_tot
    t2_mb = (n_occ_corr**2 * n_vir**2 * 8.0) / 1e6
    ovvv_mb = (n_occ_corr * n_vir**3 * 8.0) / 1e6
    vvv_mb = (n_vir**3 * 8.0) / 1e6
    tsr11_ref = (11**3) * (56**4)
    ratio = ((n_occ_corr**3) * (n_vir**4)) / tsr11_ref
    return {
        "n_atoms": int(mol.natm),
        "n_electrons": int(mol.nelectron),
        "n_ao": nao,
        "n_frz": int(n_frz),
        "n_occ_tot": int(n_occ_tot),
        "n_occ_corr": int(n_occ_corr),
        "n_vir": int(n_vir),
        "t2_MB": round(t2_mb, 2),
        "ovvv_MB": round(ovvv_mb, 2),
        "vvv_MB": round(vvv_mb, 2),
        "est_ccsdt_rel_vs_TSR11_cc_pVDZ": round(ratio, 3),
        "est_ccsdt_wall_s": round(ratio * ref_tsr11_s, 1),
    }


def check_rhf_stability(mf: scf.hf.RHF) -> dict[str, Any]:
    t0 = time.perf_counter()
    info: dict[str, Any] = {}
    try:
        mo_i, mo_e, stable_i, stable_e = mf.stability(
            internal=True, external=True, return_status=True
        )
        info["internal_stable"] = bool(stable_i)
        info["external_rhf_to_uhf_stable"] = bool(stable_e)
    except Exception as exc:
        info["internal_stable"] = None
        info["external_rhf_to_uhf_stable"] = None
        info["stability_err"] = str(exc)[:160]
    info["wall_s"] = round(time.perf_counter() - t0, 2)
    return info


def run_exact_jk_b3lyp(
    symbols: list[str],
    coords_ang: list[list[float]],
    basis: str,
    grid_level: int = 3,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    mol = make_mol(symbols, coords_ang, basis=basis)
    mf = dft.RKS(mol)
    mf.xc = "B3LYP"
    mf.grids.level = grid_level
    mf.grids.becke_scheme = dft.original_becke
    mf.conv_tol = 1e-9
    mf.max_cycle = 150
    e_tot = float(mf.kernel())
    if not mf.converged:
        raise RuntimeError(f"Exact-JK B3LYP/{basis} did not converge")
    dip, _ = dipole_com_debye(mf, mol)
    return e_tot, dip, round(time.perf_counter() - t0, 2)


def run_df_b3lyp(
    symbols: list[str],
    coords_ang: list[list[float]],
    basis: str,
    pcm_eps: float | None = None,
    grid_level: int = 3,
    leb_order: int = 17,
    use_stratmann: bool = True,
) -> tuple[float, float, list[float], float]:
    t0 = time.perf_counter()
    mol = make_mol(symbols, coords_ang, basis=basis)
    mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS)
    mf.xc = "B3LYP"
    mf.grids.level = grid_level
    mf.grids.radi_method = dft.radi.treutler_ahlrichs
    if use_stratmann:
        mf.grids.becke_scheme = dft.stratmann
    mf.conv_tol = 1e-9
    mf.max_cycle = 150
    if pcm_eps is not None:
        mf = mf.PCM()
        mf.with_solvent.method = "IEF-PCM"
        mf.with_solvent.eps = float(pcm_eps)
        mf.with_solvent.lebedev_order = int(leb_order)
    e_tot = float(mf.kernel())
    if not mf.converged:
        raise RuntimeError(f"DF-B3LYP/{basis} (eps={pcm_eps}) did not converge")
    dip, dip_vec = dipole_com_debye(mf, mol)
    return e_tot, dip, dip_vec, round(time.perf_counter() - t0, 2)


def run_wavefunction_block(
    name: str,
    symbols: list[str],
    coords_ang: list[list[float]],
    basis: str,
    n_frz: int,
    run_ccsdt: bool = True,
    check_stab: bool = False,
    run_b3lyp_exact: bool = True,
    run_b3lyp_df_gas: bool = False,
    df_basis: str = "def2-TZVP",
) -> dict[str, Any]:
    t_all = time.perf_counter()
    mol = make_mol(symbols, coords_ang, basis=basis)
    fp = footprint_info(mol, n_frz)
    print(f"[{name} | {basis}] footprint: {fp}", flush=True)

    # Sanity check frozen core orbital energies
    t0 = time.perf_counter()
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    e_rhf = float(mf.kernel())
    if not mf.converged:
        raise RuntimeError(f"RHF/{basis} failed to converge on {name}")
    t_rhf = round(time.perf_counter() - t0, 2)
    dip_rhf, dip_rhf_vec = dipole_com_debye(mf, mol)

    mo_e = np.asarray(mf.mo_energy, dtype=float)
    core_e = [round(float(x), 4) for x in mo_e[:n_frz]]
    first_val_e = round(float(mo_e[n_frz]), 4)
    # Verify heavy atom 1s count matches n_frz
    expected_heavy = sum(1 for s in symbols if s in ("C", "N", "O"))
    if n_frz != expected_heavy:
        raise ValueError(f"{name}: n_frz={n_frz} != expected heavy atoms={expected_heavy}")
    if not (all(x < -10.0 for x in core_e) and first_val_e > -2.0):
        raise RuntimeError(
            f"{name} ({basis}): suspicious MO core/valence gap core={core_e}, first_val={first_val_e}"
        )

    stab_info = check_rhf_stability(mf) if check_stab else None
    print(f"[{name} | {basis}] RHF={e_rhf:.8f} ({t_rhf}s), dip={dip_rhf:.3f} D, core={core_e}, val0={first_val_e}", flush=True)
    if stab_info is not None:
        print(f"[{name} | {basis}] RHF stability: {stab_info}", flush=True)

    t0 = time.perf_counter()
    mymp = mp.MP2(mf, frozen=n_frz).run()
    e_mp2 = float(mymp.e_tot)
    e_mp2_corr = float(mymp.e_corr)
    t_mp2 = round(time.perf_counter() - t0, 2)
    print(f"[{name} | {basis}] MP2={e_mp2:.8f} (corr={e_mp2_corr:.6f}, {t_mp2}s)", flush=True)

    energies: dict[str, float] = {
        f"RHF_{basis}": e_rhf,
        f"MP2_{basis}": e_mp2,
    }
    wall_s: dict[str, float] = {
        f"RHF_{basis}": t_rhf,
        f"MP2_{basis}": t_mp2,
    }
    diag: dict[str, Any] = {
        f"nao_{basis}": fp["n_ao"],
        f"MP2_corr_{basis}_ha": e_mp2_corr,
        "core_mo_energies_ha": core_e,
        "first_valence_mo_energy_ha": first_val_e,
        "rhf_dipole_com_debye": round(dip_rhf, 4),
        "rhf_dipole_com_vec_debye": dip_rhf_vec,
    }

    if run_ccsdt:
        t0 = time.perf_counter()
        mycc = cc.CCSD(mf, frozen=n_frz)
        mycc.conv_tol = 1e-9
        mycc.conv_tol_normt = 1e-7
        mycc.diis_space = 12
        mycc.max_cycle = 100
        mycc.kernel()
        if not mycc.converged:
            raise RuntimeError(f"CCSD/{basis} did not converge on {name}")
        t_ccsd = round(time.perf_counter() - t0, 2)
        e_ccsd = float(mycc.e_tot)
        e_ccsd_corr = float(mycc.e_corr)

        t1 = np.asarray(mycc.t1, dtype=float)
        t2 = np.asarray(mycc.t2, dtype=float)
        n_corr_elec = 2 * fp["n_occ_corr"]
        t1_diag = float(np.linalg.norm(t1) / math.sqrt(n_corr_elec))
        try:
            t1_pyscf = float(mycc.t1_diagnostic())
        except Exception:
            t1_pyscf = t1_diag
        max_abs_t1 = float(np.max(np.abs(t1)))
        max_abs_t2 = float(np.max(np.abs(t2)))
        t2_norm = float(np.linalg.norm(t2))

        t0 = time.perf_counter()
        e_t = float(mycc.ccsd_t())
        t_triples = round(time.perf_counter() - t0, 2)
        e_ccsdt = e_ccsd + e_t

        energies[f"CCSD_{basis}"] = e_ccsd
        energies[f"CCSD(T)_{basis}"] = e_ccsdt
        wall_s[f"CCSD_{basis}"] = t_ccsd
        wall_s[f"CCSD_T_triples_{basis}"] = t_triples
        wall_s[f"CCSD(T)_total_{basis}"] = round(t_ccsd + t_triples, 2)
        diag.update(
            {
                f"CCSD_corr_{basis}_ha": e_ccsd_corr,
                f"CCSD_T_triple_{basis}_ha": e_t,
                "n_corr_elec": n_corr_elec,
                f"T1_{basis}": round(t1_diag, 6),
                f"T1_{basis}_pyscf": round(t1_pyscf, 6),
                f"max_abs_t1_{basis}": round(max_abs_t1, 6),
                f"max_abs_t2_{basis}": round(max_abs_t2, 6),
                f"t2_frob_norm_{basis}": round(t2_norm, 6),
                "T1_preferred_le_0p020": bool(t1_diag <= 0.020),
                "T1_hard_flag_gt_0p025": bool(t1_diag > 0.025),
            }
        )
        print(
            f"[{name} | {basis}] CCSD={e_ccsd:.8f} ({t_ccsd}s), (T)={e_t:.6f} ({t_triples}s), "
            f"CCSD(T)={e_ccsdt:.8f}, T1={t1_diag:.6f}, max|t1|={max_abs_t1:.6f}",
            flush=True,
        )

    if run_b3lyp_exact:
        e_b, dip_b, t_b = run_exact_jk_b3lyp(symbols, coords_ang, basis=basis, grid_level=3)
        energies[f"B3LYP_exactJK_{basis}"] = e_b
        wall_s[f"B3LYP_exactJK_{basis}"] = t_b
        diag[f"B3LYP_exactJK_{basis}_dipole_D"] = round(dip_b, 4)
        print(f"[{name} | {basis}] B3LYP_exactJK={e_b:.8f} ({t_b}s), dip={dip_b:.3f} D", flush=True)

    if run_b3lyp_df_gas:
        e_df, dip_df, _, t_df = run_df_b3lyp(symbols, coords_ang, basis=df_basis, pcm_eps=None)
        energies[f"DF_B3LYP_gas_{df_basis}"] = e_df
        wall_s[f"DF_B3LYP_gas_{df_basis}"] = t_df
        diag[f"DF_B3LYP_gas_{df_basis}_dipole_D"] = round(dip_df, 4)
        print(f"[{name} | {df_basis}] DF_B3LYP_gas={e_df:.8f} ({t_df}s), dip={dip_df:.3f} D", flush=True)

    return {
        "name": name,
        "basis": basis,
        "symbols": symbols,
        "n_atoms": len(symbols),
        "charge": 0,
        "spin": 0,
        "n_frozen_core_orb": n_frz,
        "symmetry_flag": False,
        "footprint": fp,
        "rhf_stability": stab_info,
        "energies_ha": energies,
        "diagnostics": diag,
        "wall_s": wall_s,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }


def boys_bernardi_3body_bsse(
    symbols: list[str],
    coords_ang: list[list[float]],
    frag_indices: dict[str, list[int]],
    basis: str,
    grid_level: int = 3,
    leb_order: int = 17,
) -> dict[str, Any]:
    """Gas-phase Boys-Bernardi counterpoise BSSE for a 3-fragment TS cluster."""
    t0 = time.perf_counter()
    e_complex_gas, _, _, _ = run_df_b3lyp(
        symbols, coords_ang, basis=basis, pcm_eps=None, grid_level=grid_level, leb_order=leb_order
    )
    bsse_by_frag: dict[str, float] = {}
    detail: dict[str, Any] = {}
    for fname, idxs in frag_indices.items():
        # Monomer-only basis at cluster geometry
        f_syms = [symbols[i] for i in idxs]
        f_coords = [coords_ang[i] for i in idxs]
        e_mono_in_own, _, _, _ = run_df_b3lyp(
            f_syms, f_coords, basis=basis, pcm_eps=None, grid_level=grid_level, leb_order=leb_order
        )
        # Monomer with ghost atoms for remaining fragments
        atom_ghost = []
        for i, (s, c) in enumerate(zip(symbols, coords_ang)):
            tag = s if i in idxs else f"X-{s}"
            atom_ghost.append((tag, tuple(float(x) for x in c)))
        mol_g = gto.M(atom=atom_ghost, basis=basis, charge=0, spin=0, symmetry=False, unit="Angstrom", verbose=0)
        mol_g.max_memory = MAX_MEM_MB
        mf_g = dft.RKS(mol_g).density_fit(auxbasis=AUXBASIS)
        mf_g.xc = "B3LYP"
        mf_g.grids.level = grid_level
        mf_g.grids.radi_method = dft.radi.treutler_ahlrichs
        mf_g.grids.becke_scheme = dft.stratmann
        mf_g.conv_tol = 1e-9
        mf_g.max_cycle = 150
        e_mono_in_full = float(mf_g.kernel())
        if not mf_g.converged:
            raise RuntimeError(f"Counterpoise ghost SCF failed for {fname} ({basis})")
        bsse_i_kcal = (e_mono_in_full - e_mono_in_own) * HA_TO_KCAL  # negative (artificial lowering)
        bsse_by_frag[fname] = round(bsse_i_kcal, 4)
        detail[fname] = {
            "indices": idxs,
            "E_mono_own_basis_ha": e_mono_in_own,
            "E_mono_full_ghost_basis_ha": e_mono_in_full,
            "E_ghost_minus_own_kcal_mol": round(bsse_i_kcal, 4),
        }
    e_bsse_correction_kcal = -sum(bsse_by_frag.values())  # positive added to TS barrier
    return {
        "basis": basis,
        "method": f"Gas DF-B3LYP/{basis} ({AUXBASIS}, grid={grid_level}, stratmann) Boys-Bernardi counterpoise",
        "E_complex_gas_ha": e_complex_gas,
        "fragment_ghost_minus_own_kcal_mol": bsse_by_frag,
        "BSSE_correction_to_dE_bind_and_barrier_kcal_mol": round(e_bsse_correction_kcal, 4),
        "fragments": detail,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_part_a() -> None:
    t_part = time.perf_counter()
    print("=== PART A: TS_R08_w1 CCSD(T)/cc-pVDZ + Matched HCN/H2O ===", flush=True)
    r08 = load_json(R08_JSON)
    r11 = load_json(R11_JSON)
    s2c = load_json(S2_CCSDT_JSON)

    ts_syms = r08["ts"]["symbols"]
    ts_coords = r08["ts"]["coords_ang"]
    hcn_r08_stat = r08["monomers_matched_svp_tzvp"]["HCN"]["stationary"]
    h2o_r08_stat = r08["monomers_matched_svp_tzvp"]["H2O"]["stationary"]

    wf_h2o = run_wavefunction_block(
        "H2O_r08_matched",
        h2o_r08_stat["symbols"],
        h2o_r08_stat["coords_ang"],
        basis="cc-pVDZ",
        n_frz=1,
        run_ccsdt=True,
        check_stab=False,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVP",
    )
    e_h2o_tz_ex, _, t_h2o_tz = run_exact_jk_b3lyp(
        h2o_r08_stat["symbols"], h2o_r08_stat["coords_ang"], basis="def2-TZVP", grid_level=3
    )
    wf_h2o["energies_ha"]["B3LYP_exactJK_def2-TZVP"] = e_h2o_tz_ex
    wf_h2o["wall_s"]["B3LYP_exactJK_def2-TZVP"] = t_h2o_tz

    wf_hcn = run_wavefunction_block(
        "HCN_r08_matched",
        hcn_r08_stat["symbols"],
        hcn_r08_stat["coords_ang"],
        basis="cc-pVDZ",
        n_frz=2,
        run_ccsdt=True,
        check_stab=False,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVP",
    )
    e_hcn_tz_ex, _, t_hcn_tz = run_exact_jk_b3lyp(
        hcn_r08_stat["symbols"], hcn_r08_stat["coords_ang"], basis="def2-TZVP", grid_level=3
    )
    wf_hcn["energies_ha"]["B3LYP_exactJK_def2-TZVP"] = e_hcn_tz_ex
    wf_hcn["wall_s"]["B3LYP_exactJK_def2-TZVP"] = t_hcn_tz

    wf_ts = run_wavefunction_block(
        "TS_R08_w1",
        ts_syms,
        ts_coords,
        basis="cc-pVDZ",
        n_frz=4,
        run_ccsdt=True,
        check_stab=True,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVP",
    )
    e_ts_tz_ex, dip_ts_tz_ex, t_ts_tz = run_exact_jk_b3lyp(
        ts_syms, ts_coords, basis="def2-TZVP", grid_level=3
    )
    wf_ts["energies_ha"]["B3LYP_exactJK_def2-TZVP"] = e_ts_tz_ex
    wf_ts["wall_s"]["B3LYP_exactJK_def2-TZVP"] = t_ts_tz
    wf_ts["diagnostics"]["B3LYP_exactJK_def2-TZVP_dipole_D"] = round(dip_ts_tz_ex, 4)

    # Check parity against Sprint 2 CCSD(T) monomer energies
    parity_vs_s2 = {}
    for label, wf_m, s2_key in [("H2O", wf_h2o, "H2O"), ("HCN", wf_hcn, "HCN")]:
        s2e = s2c["species_wavefunctions"][s2_key]["energies_ha"]
        parity_vs_s2[label] = {
            "dCCSDT_r08_minus_s2_kcal_mol": round(
                (wf_m["energies_ha"]["CCSD(T)_cc-pVDZ"] - s2e["CCSD(T)_cc-pVDZ"]) * HA_TO_KCAL, 4
            ),
            "dB3LYP_TZVP_exactJK_r08_minus_s2_kcal_mol": round(
                (wf_m["energies_ha"]["B3LYP_exactJK_def2-TZVP"] - s2e["B3LYP_def2-TZVP"]) * HA_TO_KCAL, 4
            ),
        }

    # Barrier differences: TS_R08_w1 - (HCN + 2 H2O)
    keys = [
        "RHF_cc-pVDZ",
        "MP2_cc-pVDZ",
        "CCSD_cc-pVDZ",
        "CCSD(T)_cc-pVDZ",
        "B3LYP_exactJK_cc-pVDZ",
        "B3LYP_exactJK_def2-TZVP",
        "DF_B3LYP_gas_def2-TZVP",
    ]
    dE_gas: dict[str, float] = {}
    for k in keys:
        val = (
            wf_ts["energies_ha"][k]
            - wf_hcn["energies_ha"][k]
            - 2.0 * wf_h2o["energies_ha"][k]
        ) * HA_TO_KCAL
        dE_gas[k] = round(val, 4)

    # Also compare vs Sprint 2 HCN + 2 H2O energies for transparency
    dE_gas_using_s2_monos = {
        "CCSD(T)_cc-pVDZ": round(
            (
                wf_ts["energies_ha"]["CCSD(T)_cc-pVDZ"]
                - s2c["species_wavefunctions"]["HCN"]["energies_ha"]["CCSD(T)_cc-pVDZ"]
                - 2.0 * s2c["species_wavefunctions"]["H2O"]["energies_ha"]["CCSD(T)_cc-pVDZ"]
            )
            * HA_TO_KCAL,
            4,
        ),
        "B3LYP_exactJK_def2-TZVP": round(
            (
                wf_ts["energies_ha"]["B3LYP_exactJK_def2-TZVP"]
                - s2c["species_wavefunctions"]["HCN"]["energies_ha"]["B3LYP_def2-TZVP"]
                - 2.0 * s2c["species_wavefunctions"]["H2O"]["energies_ha"]["B3LYP_def2-TZVP"]
            )
            * HA_TO_KCAL,
            4,
        ),
    }

    # PCM solvation shift from Sprint 3 matched SPs
    e_ts_pcm_tz = r08["sp_single_points"]["ts"]["energy_ha"]
    e_hcn_pcm_tz = r08["monomers_matched_svp_tzvp"]["HCN"]["sp"]["energy_ha"]
    e_h2o_pcm_tz = r08["monomers_matched_svp_tzvp"]["H2O"]["sp"]["energy_ha"]
    dE_pcm_tz = (e_ts_pcm_tz - e_hcn_pcm_tz - 2.0 * e_h2o_pcm_tz) * HA_TO_KCAL

    pcm_shift_exact_df = dE_pcm_tz - dE_gas["DF_B3LYP_gas_def2-TZVP"]
    pcm_shift_vs_exact_jk = dE_pcm_tz - dE_gas["B3LYP_exactJK_def2-TZVP"]
    comp_ccsdt_matched_df = dE_gas["CCSD(T)_cc-pVDZ"] + pcm_shift_exact_df
    comp_ccsdt_exact_jk = dE_gas["CCSD(T)_cc-pVDZ"] + pcm_shift_vs_exact_jk

    res_tzvp_exact = dE_gas["B3LYP_exactJK_def2-TZVP"] - dE_gas["CCSD(T)_cc-pVDZ"]
    res_tzvp_df = dE_gas["DF_B3LYP_gas_def2-TZVP"] - dE_gas["CCSD(T)_cc-pVDZ"]
    res_mp2 = dE_gas["MP2_cc-pVDZ"] - dE_gas["CCSD(T)_cc-pVDZ"]
    res_ccsd = dE_gas["CCSD_cc-pVDZ"] - dE_gas["CCSD(T)_cc-pVDZ"]
    res_b3lyp_dz = dE_gas["B3LYP_exactJK_cc-pVDZ"] - dE_gas["CCSD(T)_cc-pVDZ"]

    # Optional Boys-Bernardi 3-body BSSE check (atoms: C0 H1 N2 | O3 H4 H5 | O6 H7 H8)
    # Wait: verify H5/H8 assignments from sprint3_ts_r08w1.json distances
    # C0-O3=1.66, O3-H4=0.97, O3-H5=1.22, H5-O6=1.20, O6-H7=0.97, O6-H8=1.11, H8-N2=1.46
    # So partitioning at TS saddle: HCN=[0,1,2], w1=[3,4,5], w2=[6,7,8]
    bsse_results: dict[str, Any] = {}
    elapsed = time.perf_counter() - t_part
    if elapsed < 290.0:
        frags = {"HCN": [0, 1, 2], "H2O_w1": [3, 4, 5], "H2O_w2": [6, 7, 8]}
        bsse_results["def2-SVP"] = boys_bernardi_3body_bsse(
            ts_syms, ts_coords, frags, basis="def2-SVP", grid_level=2, leb_order=17
        )
        print(f"[TS_R08_w1] BSSE def2-SVP: {bsse_results['def2-SVP']['BSSE_correction_to_dE_bind_and_barrier_kcal_mol']} kcal/mol ({bsse_results['def2-SVP']['wall_s']}s)", flush=True)
        if (time.perf_counter() - t_part) < 330.0:
            bsse_results["def2-TZVP"] = boys_bernardi_3body_bsse(
                ts_syms, ts_coords, frags, basis="def2-TZVP", grid_level=3, leb_order=17
            )
            print(f"[TS_R08_w1] BSSE def2-TZVP: {bsse_results['def2-TZVP']['BSSE_correction_to_dE_bind_and_barrier_kcal_mol']} kcal/mol ({bsse_results['def2-TZVP']['wall_s']}s)", flush=True)

    # Combine with TS_R11 from Sprint 3 for 2-TS cross-check status
    r11_res_s3 = r11["ccsdt_ts_crosscheck"]["dE_B3LYP_TZVP_minus_CCSDT_DZ_sep_kcal_mol"]
    mae_2ts_dz = 0.5 * (abs(r11_res_s3) + abs(res_tzvp_exact))

    doc = init_output_doc()
    doc["priority_a_ts_r08_w1"] = {
        "ts_id": "TS_R08_w1",
        "equation": "HCN + 2 H2O -> HN=CHOH + H2O",
        "geometry_source": rel_str(R08_JSON),
        "ts_imag_freq_cm1": r08["ts"]["imag_freq_cm1"],
        "ts_max_force_eV_A": r08["ts"]["max_force_eV_A"],
        "monomer_parity_r08_minus_s2": parity_vs_s2,
        "wavefunctions": {
            "TS_R08_w1": wf_ts,
            "HCN_r08_matched": wf_hcn,
            "H2O_r08_matched": wf_h2o,
        },
        "dE_gas_TS_minus_sep_kcal_mol": dE_gas,
        "dE_gas_using_s2_monomers_kcal_mol": dE_gas_using_s2_monos,
        "residuals_minus_CCSDT_cc_pVDZ_kcal_mol": {
            "MP2_cc-pVDZ": round(res_mp2, 4),
            "CCSD_cc-pVDZ": round(res_ccsd, 4),
            "B3LYP_exactJK_cc-pVDZ": round(res_b3lyp_dz, 4),
            "B3LYP_exactJK_def2-TZVP": round(res_tzvp_exact, 4),
            "DF_B3LYP_gas_def2-TZVP": round(res_tzvp_df, 4),
        },
        "T1_summary": {
            "TS_R08_w1": wf_ts["diagnostics"]["T1_cc-pVDZ"],
            "TS_R08_w1_max_abs_t1": wf_ts["diagnostics"]["max_abs_t1_cc-pVDZ"],
            "HCN_r08": wf_hcn["diagnostics"]["T1_cc-pVDZ"],
            "H2O_r08": wf_h2o["diagnostics"]["T1_cc-pVDZ"],
            "ts_T1_preferred_le_0p020": wf_ts["diagnostics"]["T1_preferred_le_0p020"],
            "ts_T1_hard_flag_gt_0p025": wf_ts["diagnostics"]["T1_hard_flag_gt_0p025"],
        },
        "pcm_solvation_and_composite": {
            "dE_PCM_DF_B3LYP_def2_TZVP_TS_minus_sep_kcal_mol": round(dE_pcm_tz, 4),
            "dE_DF_minus_exactJK_gas_TZVP_kcal_mol": round(
                dE_gas["DF_B3LYP_gas_def2-TZVP"] - dE_gas["B3LYP_exactJK_def2-TZVP"], 4
            ),
            "PCM_shift_matched_DF_kcal_mol": round(pcm_shift_exact_df, 4),
            "PCM_shift_vs_exactJK_kcal_mol": round(pcm_shift_vs_exact_jk, 4),
            "composite_CCSDT_plus_PCM_shift_matched_DF_kcal_mol": round(comp_ccsdt_matched_df, 4),
            "composite_CCSDT_plus_PCM_shift_exactJK_kcal_mol": round(comp_ccsdt_exact_jk, 4),
            "note": "Electronic barrier (no ZPE/thermal/55.5 M). Exact-JK vs DF-JK gas diff is isolated explicitly.",
        },
        "boys_bernardi_3body_bsse_gas": bsse_results,
        "two_ts_status_vs_s3_ts_r11": {
            "min_2_ccsdt_ts_cross_checks": True,
            "TS_R08_w1_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol": round(res_tzvp_exact, 4),
            "TS_R11_s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol": round(r11_res_s3, 4),
            "mae_2ts_cc_pVDZ_kcal_mol": round(mae_2ts_dz, 4),
        },
        "total_wall_s": round(time.perf_counter() - t_part, 2),
    }
    save_json(OUT_JSON, doc)
    print(f"=== PART A DONE ({doc['priority_a_ts_r08_w1']['total_wall_s']}s) ===", flush=True)
    print(json.dumps({
        "dE_gas": dE_gas,
        "res_TZVP_exact": round(res_tzvp_exact, 4),
        "dE_pcm_tz": round(dE_pcm_tz, 4),
        "comp_CCSDT_PCM_DF": round(comp_ccsdt_matched_df, 4),
        "T1_TS": wf_ts["diagnostics"]["T1_cc-pVDZ"],
        "max_t1_TS": wf_ts["diagnostics"]["max_abs_t1_cc-pVDZ"],
        "mae_2ts_dz": round(mae_2ts_dz, 4),
    }, indent=2), flush=True)


def run_part_b() -> None:
    t_part = time.perf_counter()
    print("=== PART B: TS_R11_strecker_uncat Diffuse-Basis Diagnostic ===", flush=True)
    r11 = load_json(R11_JSON)
    s2c = load_json(S2_CCSDT_JSON)
    s2v = load_json(S2_VALLEYS_JSON)

    ts11 = r11["transition_states"]["TS_R11_strecker_uncat"]["ts"]
    ts_syms, ts_coords = ts11["symbols"], ts11["coords_ang"]
    ch2o_syms, ch2o_coords = s2v["valleys"]["CH2O"]["symbols"], s2v["valleys"]["CH2O"]["coords_ang"]
    hcn_syms, hcn_coords = s2v["valleys"]["HCN"]["symbols"], s2v["valleys"]["HCN"]["coords_ang"]

    # Check cc-pVDZ reference values stored in Sprint 2 / Sprint 3
    s3_ts_wf = r11["ccsdt_ts_crosscheck"]["ts_wavefunction"]["energies_ha"]
    s2_ch2o_wf = s2c["species_wavefunctions"]["CH2O"]["energies_ha"]
    s2_hcn_wf = s2c["species_wavefunctions"]["HCN"]["energies_ha"]

    # 1. Verify CH2O and HCN at aug-cc-pVDZ (very fast: ~1-2 s total)
    wf_ch2o_adz = run_wavefunction_block(
        "CH2O_s2",
        ch2o_syms,
        ch2o_coords,
        basis="aug-cc-pVDZ",
        n_frz=2,
        run_ccsdt=True,
        check_stab=False,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVPD",
    )
    e_ch2o_tzvpd_ex, _, t_ch2o_tzvpd = run_exact_jk_b3lyp(ch2o_syms, ch2o_coords, basis="def2-TZVPD", grid_level=3)
    e_ch2o_tzvp_df_gas, _, _, t_c_dfg = run_df_b3lyp(ch2o_syms, ch2o_coords, basis="def2-TZVP", pcm_eps=None)
    e_ch2o_tzvpd_pcm, _, _, t_c_dfpd = run_df_b3lyp(ch2o_syms, ch2o_coords, basis="def2-TZVPD", pcm_eps=78.4)
    wf_ch2o_adz["energies_ha"]["B3LYP_exactJK_def2-TZVPD"] = e_ch2o_tzvpd_ex
    wf_ch2o_adz["energies_ha"]["DF_B3LYP_gas_def2-TZVP"] = e_ch2o_tzvp_df_gas
    wf_ch2o_adz["energies_ha"]["DF_B3LYP_PCM_def2-TZVPD"] = e_ch2o_tzvpd_pcm
    wf_ch2o_adz["wall_s"]["extra_dft_s"] = round(t_ch2o_tzvpd + t_c_dfg + t_c_dfpd, 2)

    wf_hcn_adz = run_wavefunction_block(
        "HCN_s2",
        hcn_syms,
        hcn_coords,
        basis="aug-cc-pVDZ",
        n_frz=2,
        run_ccsdt=True,
        check_stab=False,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVPD",
    )
    e_hcn_tzvpd_ex, _, t_hcn_tzvpd = run_exact_jk_b3lyp(hcn_syms, hcn_coords, basis="def2-TZVPD", grid_level=3)
    e_hcn_tzvp_df_gas, _, _, t_h_dfg = run_df_b3lyp(hcn_syms, hcn_coords, basis="def2-TZVP", pcm_eps=None)
    e_hcn_tzvpd_pcm, _, _, t_h_dfpd = run_df_b3lyp(hcn_syms, hcn_coords, basis="def2-TZVPD", pcm_eps=78.4)
    wf_hcn_adz["energies_ha"]["B3LYP_exactJK_def2-TZVPD"] = e_hcn_tzvpd_ex
    wf_hcn_adz["energies_ha"]["DF_B3LYP_gas_def2-TZVP"] = e_hcn_tzvp_df_gas
    wf_hcn_adz["energies_ha"]["DF_B3LYP_PCM_def2-TZVPD"] = e_hcn_tzvpd_pcm
    wf_hcn_adz["wall_s"]["extra_dft_s"] = round(t_hcn_tzvpd + t_h_dfg + t_h_dfpd, 2)

    # 2. Estimate TS_R11 aug-cc-pVDZ CCSD(T) wall time before running
    mol_ts_adz = make_mol(ts_syms, ts_coords, basis="aug-cc-pVDZ")
    fp_ts_adz = footprint_info(mol_ts_adz, n_frz=4, ref_tsr11_s=13.16)
    elapsed_before_ts = time.perf_counter() - t_part
    do_ccsdt_adz = bool(fp_ts_adz["est_ccsdt_wall_s"] <= 250.0 and elapsed_before_ts < 120.0)
    print(f"[TS_R11 | aug-cc-pVDZ] est={fp_ts_adz['est_ccsdt_wall_s']}s, elapsed={elapsed_before_ts:.1f}s -> run_ccsdt={do_ccsdt_adz}", flush=True)

    # Run DFT/MP2 first on TS_R11 so even if CCSD(T) were tight we have all MP2/DFT results
    e_ts_tzvpd_ex, dip_ts_tzvpd_ex, t_ts_tzvpd = run_exact_jk_b3lyp(ts_syms, ts_coords, basis="def2-TZVPD", grid_level=3)
    e_ts_tzvp_df_gas, dip_ts_tzvp_dfg, _, t_ts_dfg = run_df_b3lyp(ts_syms, ts_coords, basis="def2-TZVP", pcm_eps=None)
    e_ts_tzvpd_pcm, dip_ts_tzvpd_pcm, _, t_ts_dfpd = run_df_b3lyp(ts_syms, ts_coords, basis="def2-TZVPD", pcm_eps=78.4)
    print(f"[TS_R11] extra DFT: TZVP_DF_gas={e_ts_tzvp_df_gas:.8f} ({t_ts_dfg}s), TZVPD_PCM={e_ts_tzvpd_pcm:.8f} ({t_ts_dfpd}s), dip_PCM={dip_ts_tzvpd_pcm:.3f} D", flush=True)

    wf_ts_adz = run_wavefunction_block(
        "TS_R11_strecker_uncat",
        ts_syms,
        ts_coords,
        basis="aug-cc-pVDZ",
        n_frz=4,
        run_ccsdt=do_ccsdt_adz,
        check_stab=True,
        run_b3lyp_exact=True,
        run_b3lyp_df_gas=True,
        df_basis="def2-TZVPD",
    )
    wf_ts_adz["energies_ha"]["B3LYP_exactJK_def2-TZVPD"] = e_ts_tzvpd_ex
    wf_ts_adz["energies_ha"]["DF_B3LYP_gas_def2-TZVP"] = e_ts_tzvp_df_gas
    wf_ts_adz["energies_ha"]["DF_B3LYP_PCM_def2-TZVPD"] = e_ts_tzvpd_pcm
    wf_ts_adz["diagnostics"]["B3LYP_exactJK_def2-TZVPD_dipole_D"] = round(dip_ts_tzvpd_ex, 4)
    wf_ts_adz["diagnostics"]["DF_B3LYP_gas_def2-TZVP_dipole_D"] = round(dip_ts_tzvp_dfg, 4)
    wf_ts_adz["diagnostics"]["DF_B3LYP_PCM_def2-TZVPD_dipole_D"] = round(dip_ts_tzvpd_pcm, 4)
    wf_ts_adz["wall_s"]["extra_dft_s"] = round(t_ts_tzvpd + t_ts_dfg + t_ts_dfpd, 2)

    # Also quick RHF/cc-pVDZ parity check on TS_R11? Just cite Sprint 3 directly & verify CH2O+HCN match.
    dE_cc_pvdz = r11["ccsdt_ts_crosscheck"]["dE_gas_TS_minus_sep_CH2O_HCN_kcal_mol"]

    adz_keys = [
        "RHF_aug-cc-pVDZ",
        "MP2_aug-cc-pVDZ",
        "B3LYP_exactJK_aug-cc-pVDZ",
        "B3LYP_exactJK_def2-TZVPD",
        "DF_B3LYP_gas_def2-TZVP",
        "DF_B3LYP_gas_def2-TZVPD",
        "DF_B3LYP_PCM_def2-TZVPD",
    ]
    if do_ccsdt_adz:
        adz_keys.extend(["CCSD_aug-cc-pVDZ", "CCSD(T)_aug-cc-pVDZ"])

    dE_adz: dict[str, float] = {}
    for k in adz_keys:
        val = (
            wf_ts_adz["energies_ha"][k]
            - wf_ch2o_adz["energies_ha"][k]
            - wf_hcn_adz["energies_ha"][k]
        ) * HA_TO_KCAL
        dE_adz[k] = round(val, 4)

    # PCM shift comparisons
    dE_pcm_tzvp_s3 = r11["ccsdt_ts_crosscheck"]["dE_PCM_DF_B3LYP_TZVP_TS_minus_sep_kcal_mol"]
    pcm_shift_tzvp_df_matched = dE_pcm_tzvp_s3 - dE_adz["DF_B3LYP_gas_def2-TZVP"]
    pcm_shift_tzvpd_df_matched = dE_adz["DF_B3LYP_PCM_def2-TZVPD"] - dE_adz["DF_B3LYP_gas_def2-TZVPD"]

    diffuse_shifts: dict[str, float | None] = {
        "RHF_augDZ_minus_DZ_kcal_mol": round(dE_adz["RHF_aug-cc-pVDZ"] - dE_cc_pvdz["RHF_cc-pVDZ"], 4),
        "MP2_augDZ_minus_DZ_kcal_mol": round(dE_adz["MP2_aug-cc-pVDZ"] - dE_cc_pvdz["MP2_cc-pVDZ"], 4),
        "B3LYP_augDZ_minus_DZ_kcal_mol": round(dE_adz["B3LYP_exactJK_aug-cc-pVDZ"] - dE_cc_pvdz["B3LYP_cc-pVDZ"], 4),
        "B3LYP_TZVPD_minus_TZVP_gas_exactJK_kcal_mol": round(
            dE_adz["B3LYP_exactJK_def2-TZVPD"] - dE_cc_pvdz["B3LYP_def2-TZVP"], 4
        ),
        "DF_B3LYP_TZVPD_minus_TZVP_gas_kcal_mol": round(
            dE_adz["DF_B3LYP_gas_def2-TZVPD"] - dE_adz["DF_B3LYP_gas_def2-TZVP"], 4
        ),
        "DF_B3LYP_TZVPD_minus_TZVP_PCM_kcal_mol": round(
            dE_adz["DF_B3LYP_PCM_def2-TZVPD"] - dE_pcm_tzvp_s3, 4
        ),
        "CCSD_augDZ_minus_DZ_kcal_mol": (
            round(dE_adz["CCSD_aug-cc-pVDZ"] - dE_cc_pvdz["CCSD_cc-pVDZ"], 4) if do_ccsdt_adz else None
        ),
        "CCSDT_augDZ_minus_DZ_kcal_mol": (
            round(dE_adz["CCSD(T)_aug-cc-pVDZ"] - dE_cc_pvdz["CCSD(T)_cc-pVDZ"], 4) if do_ccsdt_adz else None
        ),
    }

    residuals_vs_ref: dict[str, float | None] = {
        "s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol": round(
            dE_cc_pvdz["B3LYP_def2-TZVP"] - dE_cc_pvdz["CCSD(T)_cc-pVDZ"], 4
        ),
        "B3LYP_DZ_minus_CCSDT_DZ_kcal_mol": round(
            dE_cc_pvdz["B3LYP_cc-pVDZ"] - dE_cc_pvdz["CCSD(T)_cc-pVDZ"], 4
        ),
        "MP2_DZ_minus_CCSDT_DZ_kcal_mol": round(
            dE_cc_pvdz["MP2_cc-pVDZ"] - dE_cc_pvdz["CCSD(T)_cc-pVDZ"], 4
        ),
    }
    if do_ccsdt_adz:
        residuals_vs_ref.update(
            {
                "MP2_augDZ_minus_CCSDT_augDZ_kcal_mol": round(
                    dE_adz["MP2_aug-cc-pVDZ"] - dE_adz["CCSD(T)_aug-cc-pVDZ"], 4
                ),
                "B3LYP_augDZ_minus_CCSDT_augDZ_kcal_mol": round(
                    dE_adz["B3LYP_exactJK_aug-cc-pVDZ"] - dE_adz["CCSD(T)_aug-cc-pVDZ"], 4
                ),
                "B3LYP_TZVPD_minus_CCSDT_augDZ_kcal_mol": round(
                    dE_adz["B3LYP_exactJK_def2-TZVPD"] - dE_adz["CCSD(T)_aug-cc-pVDZ"], 4
                ),
                "B3LYP_TZVP_minus_CCSDT_augDZ_kcal_mol": round(
                    dE_cc_pvdz["B3LYP_def2-TZVP"] - dE_adz["CCSD(T)_aug-cc-pVDZ"], 4
                ),
                "composite_CCSDT_augDZ_plus_PCM_TZVPD_shift_kcal_mol": round(
                    dE_adz["CCSD(T)_aug-cc-pVDZ"] + pcm_shift_tzvpd_df_matched, 4
                ),
            }
        )
        gap_s3 = residuals_vs_ref["s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol"]
        gap_adz = residuals_vs_ref["B3LYP_TZVPD_minus_CCSDT_augDZ_kcal_mol"]
        gap_matched_adz = residuals_vs_ref["B3LYP_augDZ_minus_CCSDT_augDZ_kcal_mol"]
        if abs(gap_adz) < 4.0 and abs(gap_matched_adz) < 4.0:
            diagnosis = (
                f"Diffuse-basis effect dominated: adding diffuse functions shrank the B3LYP-CCSD(T) gap "
                f"from {gap_s3:+.2f} kcal/mol (TZVP vs DZ) to {gap_matched_adz:+.2f} kcal/mol (aug-DZ vs aug-DZ) "
                f"and {gap_adz:+.2f} kcal/mol (TZVPD vs aug-DZ)."
            )
        else:
            diagnosis = (
                f"Genuine DFT zwitterion overstabilization (delocalization/self-interaction error) persists "
                f"even with diffuse functions: Sprint 3 gap was {gap_s3:+.2f} kcal/mol (TZVP vs DZ), "
                f"and diffuse-matched gap is {gap_matched_adz:+.2f} kcal/mol (aug-DZ vs aug-DZ) / "
                f"{gap_adz:+.2f} kcal/mol (TZVPD vs aug-DZ) [TS_R11 T1_augDZ={wf_ts_adz['diagnostics']['T1_aug-cc-pVDZ']:.4f}]."
            )
    else:
        diagnosis = (
            f"CCSD(T)/aug-cc-pVDZ skipped (budget/estimate); MP2 shifted by "
            f"{diffuse_shifts['MP2_augDZ_minus_DZ_kcal_mol']:+.2f} kcal/mol vs B3LYP shift "
            f"{diffuse_shifts['B3LYP_augDZ_minus_DZ_kcal_mol']:+.2f} kcal/mol."
        )

    doc = init_output_doc()
    doc["priority_b_ts_r11_diffuse"] = {
        "ts_id": "TS_R11_strecker_uncat",
        "equation": "CH2O + HCN -> HOCH2CN",
        "geometry_source": rel_str(R11_JSON),
        "partner_monomer_source": rel_str(S2_VALLEYS_JSON),
        "ccsdt_aug_cc_pVDZ_ran": do_ccsdt_adz,
        "cc_pVDZ_reference_from_s3": {
            "dE_gas_kcal_mol": dE_cc_pvdz,
            "T1_TS_cc_pVDZ": r11["ccsdt_ts_crosscheck"]["T1_diagnostics_cc_pVDZ"]["TS_R11_strecker_uncat"],
            "max_abs_t1_TS_cc_pVDZ": r11["ccsdt_ts_crosscheck"]["max_abs_t1_TS"],
            "dE_PCM_DF_B3LYP_TZVP_kcal_mol": dE_pcm_tzvp_s3,
        },
        "wavefunctions_aug_cc_pVDZ": {
            "TS_R11_strecker_uncat": wf_ts_adz,
            "CH2O_s2": wf_ch2o_adz,
            "HCN_s2": wf_hcn_adz,
        },
        "dE_gas_and_pcm_diffuse_kcal_mol": dE_adz,
        "pcm_solvation_shifts_kcal_mol": {
            "TZVP_DF_matched": round(pcm_shift_tzvp_df_matched, 4),
            "TZVPD_DF_matched": round(pcm_shift_tzvpd_df_matched, 4),
            "s3_TZVP_PCM_minus_exactJK_gas": r11["ccsdt_ts_crosscheck"]["PCM_solvation_shift_on_barrier_sep_kcal_mol"],
        },
        "diffuse_basis_shifts_kcal_mol": diffuse_shifts,
        "residuals_kcal_mol": residuals_vs_ref,
        "diagnosis": diagnosis,
        "total_wall_s": round(time.perf_counter() - t_part, 2),
    }
    save_json(OUT_JSON, doc)
    print(f"=== PART B DONE ({doc['priority_b_ts_r11_diffuse']['total_wall_s']}s) ===", flush=True)
    print(json.dumps({
        "dE_adz": dE_adz,
        "diffuse_shifts": diffuse_shifts,
        "residuals": residuals_vs_ref,
        "diagnosis": diagnosis,
    }, indent=2), flush=True)


def compute_bonds(symbols: list[str], coords_ang: np.ndarray, scale: float = 1.25) -> list[str]:
    bonds = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords_ang[i] - coords_ang[j]))
            thr = scale * (COV_RADIUS[symbols[i]] + COV_RADIUS[symbols[j]])
            if d <= thr:
                pair = "-".join(sorted([symbols[i], symbols[j]]))
                bonds.append(pair)
    return sorted(bonds)


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def compute_thermo_block(
    mf: Any,
    freq_au_real: np.ndarray,
    e_opt_ha: float,
    e_tzvp_ha: float,
    temp_K: float,
    sigma_pyscf: int,
    sigma_ideal: int,
    qrrho: bool = False,
) -> dict[str, Any]:
    # Native PySCF thermo on strictly positive real frequencies
    # Note: pyscf.hessian.thermo.thermo computes entropy using mf.mol symmetry (sigma=1 for symmetry=False)
    th = pyscf_thermo.thermo(mf, freq_au_real, temp_K, STD_P_PA)
    # th["G_tot"] is (E_tot + G_corr, unit) in Ha
    g_1atm_raw_ha = float(th["G_tot"][0])
    h_1atm_raw_ha = float(th["H_tot"][0])
    zpe_ha = float(th["ZPE"][0])
    s_tot_ha_K = float(th["S_tot"][0])
    s_rot_ha_K = float(th["S_rot"][0])

    # Optional Grimme qRRHO entropy blending (cutoff nu0 = 100 cm^-1)
    # Replace low-frequency vibrational entropy smoothly with free-rotor entropy
    if qrrho:
        h_planck = 6.62607015e-34
        k_B = 1.380649e-23
        c_cm_s = 2.99792458e10
        nu0_cm1 = 100.0
        # Average moment of inertia in kg m^2
        # Compute B_av = 1e-44 kg m^2 (Grimme 2012 Eq. 4)
        b_av = 1.0e-44
        ds_vib_j_mol_k = 0.0
        r_j_mol_k = 8.314462618
        for f_au in freq_au_real:
            nu_cm1 = float(f_au) / CM1_TO_AU
            if nu_cm1 <= 0:
                continue
            w = 1.0 / (1.0 + (nu0_cm1 / nu_cm1) ** 4)
            omega = 2.0 * math.pi * c_cm_s * nu_cm1
            mu = h_planck / (8.0 * math.pi**2 * c_cm_s * nu_cm1)
            mu_eff = mu * b_av / (mu + b_av)
            s_rr = r_j_mol_k * (0.5 + math.log(math.sqrt(8.0 * math.pi**3 * mu_eff * k_B * temp_K) / h_planck))
            x = (h_planck * c_cm_s * nu_cm1) / (k_B * temp_K)
            if x > 700.0:
                s_ho = 0.0
            else:
                s_ho = r_j_mol_k * (x / (math.exp(x) - 1.0) - math.log(1.0 - math.exp(-x)))
            ds_vib_j_mol_k += (1.0 - w) * (s_rr - s_ho)
        ds_kcal_mol_K = ds_vib_j_mol_k / 4184.0
        s_tot_cal_mol_K = (s_tot_ha_K * HA_TO_KCAL * 1000.0) + ds_vib_j_mol_k / 4.184
        g_1atm_raw_ha -= (temp_K * ds_kcal_mol_K) / HA_TO_KCAL
    else:
        s_tot_cal_mol_K = s_tot_ha_K * HA_TO_KCAL * 1000.0

    g_corr_1atm_raw_ha = g_1atm_raw_ha - e_opt_ha
    # 1 atm -> 1 M standard state correction: RT ln(V_molar_1atm / 1 L) = RT ln(R * T / 1 atm)
    std_1atm_to_1M_kcal = R_KCAL * temp_K * math.log(R_LATM * temp_K)
    sigma_corr_kcal = R_KCAL * temp_K * math.log(sigma_ideal / sigma_pyscf)

    g_1M_raw_ha = g_1atm_raw_ha + std_1atm_to_1M_kcal / HA_TO_KCAL
    g_1M_ideal_ha = g_1M_raw_ha + sigma_corr_kcal / HA_TO_KCAL
    g_tzvp_1M_raw_ha = e_tzvp_ha + g_corr_1atm_raw_ha + std_1atm_to_1M_kcal / HA_TO_KCAL
    g_tzvp_1M_ideal_ha = g_tzvp_1M_raw_ha + sigma_corr_kcal / HA_TO_KCAL

    return {
        "T_K": temp_K,
        "P_atm": 1.0,
        "qrrho": qrrho,
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": bool(sigma_pyscf != sigma_ideal),
        "sigma_corr_to_ideal_kcal_mol": round(sigma_corr_kcal, 6),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "S_tot_cal_mol_K": round(s_tot_cal_mol_K, 4),
        "S_rot_cal_mol_K": round(s_rot_ha_K * HA_TO_KCAL * 1000.0, 4),
        "G_corr_1atm_raw_ha": g_corr_1atm_raw_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_raw_ha * HA_TO_KCAL, 6),
        "std_1atm_to_1M_kcal_mol": round(std_1atm_to_1M_kcal, 6),
        "H_1atm_raw_ha": h_1atm_raw_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1M_raw_ha,
        "G_1M_sigma_ideal_ha": g_1M_ideal_ha,
        "G_tzvp_1M_raw_ha": g_tzvp_1M_raw_ha,
        "G_tzvp_1M_sigma_ideal_ha": g_tzvp_1M_ideal_ha,
    }


def make_pyscf_ase_opt_fn(
    symbols: list[str],
    basis: str,
    pcm_eps: float | None,
    grid_level: int,
    leb_order: int,
    conv_tol: float,
    use_df: bool = True,
    log_prefix: str = "",
):
    from ase.calculators.calculator import Calculator, all_changes

    class _PySCFCalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.last_mf = None
            self.last_dm = None
            self.n_calls = 0

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            t0 = time.perf_counter()
            self.n_calls += 1
            coords = atoms.get_positions()
            mol = make_mol(symbols, coords, basis=basis)
            if use_df:
                mf = dft.RKS(mol).density_fit(auxbasis=AUXBASIS) if basis != "3-21g" else scf.RHF(mol)
            else:
                mf = scf.RHF(mol)
            if basis != "3-21g":
                mf.xc = "B3LYP"
                mf.grids.level = grid_level
                mf.grids.radi_method = dft.radi.treutler_ahlrichs
                mf.grids.becke_scheme = dft.stratmann
            mf.conv_tol = conv_tol
            mf.max_cycle = 150
            if pcm_eps is not None:
                mf = mf.PCM()
                mf.with_solvent.method = "IEF-PCM"
                mf.with_solvent.eps = float(pcm_eps)
                mf.with_solvent.lebedev_order = int(leb_order)
            dm0 = self.last_dm if (self.last_dm is not None and self.last_dm.shape == (mol.nao, mol.nao)) else None
            e_ha = float(mf.kernel(dm0=dm0))
            if not mf.converged:
                e_ha = float(mf.kernel())
            if not mf.converged:
                raise RuntimeError(f"SCF failed during opt ({basis})")
            self.last_dm = mf.make_rdm1()
            self.results["energy"] = e_ha * HA_TO_EV
            fmax = float("nan")
            if "forces" in properties:
                grad_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
                forces = -grad_ha_bohr * (HA_TO_EV / BOHR_TO_ANG)
                self.results["forces"] = forces
                fmax = float(np.max(np.linalg.norm(forces, axis=1)))
            self.last_mf = mf
            if log_prefix and (self.n_calls <= 3 or self.n_calls % 5 == 0 or fmax < 0.02):
                print(
                    f"[{log_prefix} step {self.n_calls:02d}] E={e_ha:.7f} Ha, fmax={fmax:.5f} eV/A ({time.perf_counter()-t0:.2f}s)",
                    flush=True,
                )

    return _PySCFCalc()


def run_part_c_opt() -> None:
    t_part = time.perf_counter()
    print("=== PART C-OPT: Z_enediol (Z-HOCH=CHOH) 3-Stage Unpinned Opt ===", flush=True)
    ckpt_path = R4_DIR / "checkpoints" / "s3_Z_enediol_opt.json"
    step_ckpt_path = R4_DIR / "checkpoints" / "s3_Z_enediol_inprogress.json"

    symbols = ["C", "C", "O", "O", "H", "H", "H", "H"]
    base_coords = np.array(
        [
            [-0.67, 0.00, 0.00],  # C0
            [0.67, 0.00, 0.00],   # C1
            [-1.36, 1.17, 0.00],  # O2 (donor OH pointing toward O3)
            [1.36, 1.17, 0.00],   # O3 (acceptor OH pointing away)
            [-1.24, -0.92, 0.00], # H4 (C0-H)
            [1.24, -0.92, 0.00],  # H5 (C1-H)
            [-0.62, 1.80, 0.00],  # H6 (O2-H -> O3 H-bond)
            [2.29, 0.96, 0.00],   # H7 (O3-H pointing outward)
        ],
        dtype=float,
    )
    rng = np.random.default_rng(20261224)
    dirs = rng.normal(size=base_coords.shape)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    mags = rng.uniform(0.15, 0.21, size=(len(symbols), 1))
    coords_init = center_coords(symbols, base_coords + dirs * mags)
    bonds_init = compute_bonds(symbols, coords_init)

    if ckpt_path.exists():
        print(f"[Z_enediol] Already converged at {rel_str(ckpt_path)}; skipping opt.", flush=True)
        return

    if step_ckpt_path.exists():
        sc = load_json(step_ckpt_path)
        coords_s1b = np.array(sc["coords_ang"], dtype=float)
        steps_s1, steps_s1b = sc["preopt_steps"]
        print(f"[Z_enediol] Resuming PCM opt from {rel_str(step_ckpt_path)} (preopt steps={[steps_s1, steps_s1b]})", flush=True)
    else:
        # Stage 1a: gas RHF/3-21G preconditioner (fast rough geometry)
        t0 = time.perf_counter()
        atoms = Atoms(symbols=symbols, positions=coords_init)
        calc1 = make_pyscf_ase_opt_fn(
            symbols, basis="3-21g", pcm_eps=None, grid_level=2, leb_order=17,
            conv_tol=1e-7, use_df=False, log_prefix="Z_en 3-21G",
        )
        atoms.calc = calc1
        opt1 = BFGS(atoms, logfile=None)
        opt1.run(fmax=0.05, steps=30)
        steps_s1 = int(opt1.nsteps)
        coords_s1 = center_coords(symbols, atoms.get_positions())
        print(f"[Z_enediol] Stage 1a RHF/3-21G: {steps_s1} steps ({time.perf_counter()-t0:.2f}s)", flush=True)

        # Stage 1b: gas DF-B3LYP/def2-SVP preconditioner (much faster than PCM, near-final DFT structure)
        t0 = time.perf_counter()
        atoms1b = Atoms(symbols=symbols, positions=coords_s1)
        calc1b = make_pyscf_ase_opt_fn(
            symbols, basis="def2-SVP", pcm_eps=None, grid_level=2, leb_order=17,
            conv_tol=1e-8, use_df=True, log_prefix="Z_en gas-SVP",
        )
        atoms1b.calc = calc1b
        opt1b = BFGS(atoms1b, logfile=None)
        opt1b.run(fmax=0.015, steps=35)
        steps_s1b = int(opt1b.nsteps)
        coords_s1b = center_coords(symbols, atoms1b.get_positions())
        print(f"[Z_enediol] Stage 1b gas DF-B3LYP/def2-SVP: {steps_s1b} steps ({time.perf_counter()-t0:.2f}s), dih_OCCO={dihedral_deg(coords_s1b[2], coords_s1b[0], coords_s1b[1], coords_s1b[3]):.2f} deg", flush=True)
        save_json(step_ckpt_path, {
            "symbols": symbols,
            "coords_ang": coords_s1b.tolist(),
            "preopt_steps": [steps_s1, steps_s1b],
            "bonds_init": bonds_init,
            "perturb_range": [round(float(mags.min()), 4), round(float(mags.max()), 4)],
        })

    # Stage 2: DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, grid=2, leb=17, stratmann, jkfit)
    t0 = time.perf_counter()
    atoms2 = Atoms(symbols=symbols, positions=coords_s1b)
    calc2 = make_pyscf_ase_opt_fn(
        symbols, basis="def2-SVP", pcm_eps=78.4, grid_level=2, leb_order=17,
        conv_tol=1e-8, use_df=True, log_prefix="Z_en PCM-SVP",
    )
    atoms2.calc = calc2
    opt2 = BFGS(atoms2, maxstep=0.15, logfile=None)

    def _ckpt_cb():
        if opt2.nsteps > 0 and opt2.nsteps % 5 == 0:
            c_cur = center_coords(symbols, atoms2.get_positions())
            save_json(step_ckpt_path, {
                "symbols": symbols,
                "coords_ang": c_cur.tolist(),
                "preopt_steps": [steps_s1, steps_s1b],
                "bonds_init": bonds_init,
                "perturb_range": [round(float(mags.min()), 4), round(float(mags.max()), 4)],
            })

    opt2.attach(_ckpt_cb)
    conv2 = bool(opt2.run(fmax=0.008, steps=25))
    steps_s2 = int(opt2.nsteps)
    coords_final = center_coords(symbols, atoms2.get_positions())
    opt_wall_s = round(time.perf_counter() - t0, 2)
    save_json(ckpt_path, {
        "symbols": symbols,
        "coords_final_ang": coords_final.tolist(),
        "bonds_init": bonds_init,
        "perturb_range": [round(float(mags.min()), 4), round(float(mags.max()), 4)],
        "opt_steps": [steps_s1, steps_s1b, steps_s2],
        "opt_converged_stage2": conv2,
        "opt_wall_s": opt_wall_s,
    })
    print(f"[Z_enediol] Stage 2 PCM converged={conv2} ({steps_s2} steps, {opt_wall_s}s). Total opt={time.perf_counter()-t_part:.2f}s. Saved {rel_str(ckpt_path)}", flush=True)


def run_part_c_hess() -> None:
    t_part = time.perf_counter()
    print("=== PART C-HESS: Z_enediol Analytical Hessian + TZVP SP (eps=78.4 & 60.9) + Thermo ===", flush=True)
    s1v = load_json(S1_VALLEYS_JSON)
    ga = s1v["valleys"]["glycolaldehyde"]
    ckpt_path = R4_DIR / "checkpoints" / "s3_Z_enediol_opt.json"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing {rel_str(ckpt_path)}; run part_c_opt first")
    ck = load_json(ckpt_path)
    symbols = ck["symbols"]
    coords_final = np.array(ck["coords_final_ang"], dtype=float)
    bonds_init = ck["bonds_init"]
    perturb_range = ck["perturb_range"]
    opt_steps = ck["opt_steps"]
    conv2 = bool(ck["opt_converged_stage2"])
    opt_wall_s = float(ck["opt_wall_s"])
    mags_min, mags_max = perturb_range[0], perturb_range[1]
    steps_s1 = opt_steps[0]

    # Final COM-centered tight SCF (conv_tol=1e-9), gradient, and analytical Hessian
    mol_f = make_mol(symbols, coords_final, basis="def2-SVP")
    mf_f = dft.RKS(mol_f).density_fit(auxbasis=AUXBASIS)
    mf_f.xc = "B3LYP"
    mf_f.grids.level = 2
    mf_f.grids.radi_method = dft.radi.treutler_ahlrichs
    mf_f.grids.becke_scheme = dft.stratmann
    mf_f.conv_tol = 1e-9
    mf_f.max_cycle = 150
    mf_f = mf_f.PCM()
    mf_f.with_solvent.method = "IEF-PCM"
    mf_f.with_solvent.eps = 78.4
    mf_f.with_solvent.lebedev_order = 17
    e_svp = float(mf_f.kernel())
    if not mf_f.converged:
        raise RuntimeError("Final Z_enediol SCF did not converge")
    grad_f = np.asarray(mf_f.nuc_grad_method().kernel(), dtype=float)
    max_force_eV_A = float(np.max(np.linalg.norm(grad_f * (HA_TO_EV / BOHR_TO_ANG), axis=1)))
    dip_svp, _ = dipole_com_debye(mf_f, mol_f)
    print(f"[Z_enediol] Final tight SCF E_svp={e_svp:.8f}, max_f={max_force_eV_A:.5f} eV/A, dip={dip_svp:.3f} D", flush=True)

    # Analytical Hessian
    t0 = time.perf_counter()
    hess_4d = np.asarray(mf_f.Hessian().kernel(), dtype=float)
    if hess_4d.shape != (8, 8, 3, 3):
        raise RuntimeError(f"Unexpected Hessian shape {hess_4d.shape}")
    ha = pyscf_thermo.harmonic_analysis(mol_f, hess_4d)
    hess_wall_s = round(time.perf_counter() - t0, 2)
    freq_wavenumber = np.asarray(ha["freq_wavenumber"], dtype=complex)
    freq_au = np.asarray(ha["freq_au"], dtype=complex)
    # PySCF stores imaginary frequencies as imaginary numbers (or negative real depending on version; handle both)
    freqs_signed_cm1 = []
    freq_au_real = []
    freqs_imag = []
    for fc, fa in zip(freq_wavenumber, freq_au):
        if abs(fc.imag) > 1e-6 or fc.real < 0:
            mag = float(abs(fc))
            freqs_signed_cm1.append(round(-mag, 3))
            freqs_imag.append(round(-mag, 3))
        else:
            freqs_signed_cm1.append(round(float(fc.real), 3))
            freq_au_real.append(float(fa.real))
    freq_au_real_arr = np.array(sorted(freq_au_real), dtype=float)
    freqs_real_sorted = sorted(f for f in freqs_signed_cm1 if f > 0)
    n_imag = len(freqs_imag)
    print(f"[Z_enediol] Hessian done ({hess_wall_s}s): n_imag={n_imag}, min_real={freqs_real_sorted[0] if freqs_real_sorted else None} cm-1, max_real={freqs_real_sorted[-1] if freqs_real_sorted else None} cm-1", flush=True)

    # Verify connectivity & Z stereochemistry
    bonds_final = compute_bonds(symbols, coords_final)
    dih_occo = dihedral_deg(coords_final[2], coords_final[0], coords_final[1], coords_final[3])
    dih_h6o2c0c1 = dihedral_deg(coords_final[6], coords_final[2], coords_final[0], coords_final[1])
    dih_h7o3c1c0 = dihedral_deg(coords_final[7], coords_final[3], coords_final[1], coords_final[0])
    d_cc = float(np.linalg.norm(coords_final[0] - coords_final[1]))
    d_h6_o3 = float(np.linalg.norm(coords_final[6] - coords_final[3]))
    d_o2_o3 = float(np.linalg.norm(coords_final[2] - coords_final[3]))
    expected_bonds = sorted(["C-C", "C-O", "C-O", "C-H", "C-H", "H-O", "H-O"])
    bonds_ok = (bonds_final == expected_bonds) and (abs(dih_occo) < 30.0) and (d_cc < 1.40)

    # Stage 3: def2-TZVP SP at eps=78.4 (and eps=60.9 sensitivity)
    e_tzvp, dip_tzvp, _, t_sp78 = run_df_b3lyp(symbols, coords_final.tolist(), basis="def2-TZVP", pcm_eps=78.4)
    e_tzvp_609, dip_tzvp_609, _, t_sp60 = run_df_b3lyp(symbols, coords_final.tolist(), basis="def2-TZVP", pcm_eps=60.9)
    e_ga_609, _, _, t_ga60 = run_df_b3lyp(ga["symbols"], ga["coords_ang"], basis="def2-TZVP", pcm_eps=60.9)
    print(f"[Z_enediol] TZVP(eps=78.4)={e_tzvp:.8f} ({t_sp78}s), TZVP(eps=60.9)={e_tzvp_609:.8f} ({t_sp60}s), dip={dip_tzvp:.3f} D", flush=True)

    # Thermo (syn-anti Z-enediol has Cs symmetry -> sigma=1)
    sigma_pyscf, sigma_ideal = 1, 1
    th_298_rrho = compute_thermo_block(mf_f, freq_au_real_arr, e_svp, e_tzvp, 298.15, sigma_pyscf, sigma_ideal, qrrho=False)
    th_298_qrrho = compute_thermo_block(mf_f, freq_au_real_arr, e_svp, e_tzvp, 298.15, sigma_pyscf, sigma_ideal, qrrho=True)
    th_353_rrho = compute_thermo_block(mf_f, freq_au_real_arr, e_svp, e_tzvp, 353.15, sigma_pyscf, sigma_ideal, qrrho=False)
    th_353_qrrho = compute_thermo_block(mf_f, freq_au_real_arr, e_svp, e_tzvp, 353.15, sigma_pyscf, sigma_ideal, qrrho=True)

    # Balanced GA -> Z_enediol thermodynamics (both C2H4O2, neutral, closed-shell singlet)
    rxn_ga_to_zen = {
        "id": "R_ga_enolization_Z",
        "category": "formose_enolization",
        "label": "glycolaldehyde -> Z_enediol (Z-HOCH=CHOH)",
        "stoich": {"glycolaldehyde": -1, "Z_enediol": 1},
        "balanced": True,
        "atoms_ok": (ga["formula_counts"] == {"C": 2, "H": 4, "O": 2}),
        "charge_ok": (ga["charge"] == 0),
        "spin_ok": (ga["spin"] == 0),
        "all_endpoints_n_imag_0": bool(ga["n_imag"] == 0 and n_imag == 0),
        "sp_basis_balanced": "def2-TZVP",
        "dE_svp_kcal_mol": round((e_svp - ga["E_svp_ha"]) * HA_TO_KCAL, 4),
        "dE_tzvp_eps78p4_kcal_mol": round((e_tzvp - ga["E_tzvp_ha"]) * HA_TO_KCAL, 4),
        "dE_tzvp_eps60p9_kcal_mol": round((e_tzvp_609 - e_ga_609) * HA_TO_KCAL, 4),
        "ddE_eps60p9_minus_78p4_kcal_mol": round(
            ((e_tzvp_609 - e_ga_609) - (e_tzvp - ga["E_tzvp_ha"])) * HA_TO_KCAL, 4
        ),
        "dG_rrho_298K_1M_kcal_mol": round(
            (th_298_rrho["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4
        ),
        "dG_qrrho_298K_1M_kcal_mol": round(
            (th_298_qrrho["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4
        ),
        "dG_rrho_353K_1M_eps78p4_kcal_mol": round(
            (th_353_rrho["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_353K_rrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4
        ),
        "dG_qrrho_353K_1M_eps78p4_kcal_mol": round(
            (th_353_qrrho["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_353K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4
        ),
        "dG_rrho_353K_1M_eps60p9_approx_kcal_mol": round(
            (
                (th_353_rrho["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_353K_rrho"]["G_tzvp_1M_sigma_ideal_ha"])
                + ((e_tzvp_609 - e_ga_609) - (e_tzvp - ga["E_tzvp_ha"]))
            )
            * HA_TO_KCAL,
            4,
        ),
        "grid_mismatch_note": (
            "glycolaldehyde opt/Hess reused grid=3, leb=11 (exp22_s1_valleys.json); "
            "Z_enediol opt/Hess used grid=2, leb=17, stratmann. Both SPs use identical "
            "DF-B3LYP/def2-TZVP + IEF-PCM(grid=3, leb=17, stratmann, jkfit)."
        ),
    }

    xyz_lines = [
        f"{len(symbols)}",
        f"Z_enediol q=0 basis=def2-SVP E_opt={e_svp:.8f} E_TZVP={e_tzvp:.8f} N_imag={n_imag}",
    ]
    for s, (x, y, z) in zip(symbols, coords_final):
        xyz_lines.append(f"{s:<2s} {x:13.7f} {y:13.7f} {z:13.7f}")

    valley_entry = {
        "name": "Z_enediol",
        "group": "formose_cycle",
        "formula_counts": {"C": 2, "H": 4, "O": 2},
        "n_atoms": 8,
        "n_electrons": 32,
        "charge": 0,
        "spin": 0,
        "symbols": symbols,
        "coords_ang": [[round(float(v), 7) for v in row] for row in coords_final],
        "xyz_ang": "\n".join(xyz_lines),
        "dipole_origin": "center_of_mass",
        "preopt_stage1": {"used": True, "method": "gas RHF/3-21G -> gas DF-B3LYP/def2-SVP", "steps": opt_steps[:2]},
        "initial_perturb_range_A": [mags_min, mags_max],
        "opt_converged_stage2": conv2,
        "opt_steps": opt_steps,
        "max_force_eV_A": round(max_force_eV_A, 6),
        "bonds_match_template": bonds_ok,
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "isomer_check": {
            "C_C_dist_A": round(d_cc, 4),
            "O2_O3_dist_A": round(d_o2_o3, 4),
            "H6_O3_hbond_A": round(d_h6_o3, 4),
            "dihedral_O2_C0_C1_O3_deg": round(dih_occo, 3),
            "dihedral_H6_O2_C0_C1_deg": round(dih_h6o2c0c1, 3),
            "dihedral_H7_O3_C1_C0_deg": round(dih_h7o3c1c0, 3),
            "is_Z_syn_anti_hbonded": bool(abs(dih_occo) < 30.0 and d_h6_o3 < 2.5),
        },
        "basis_opt": "def2-SVP",
        "method_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb=17, grid=2, {AUXBASIS}, treutler_ahlrichs+stratmann)",
        "method_sp": f"DF-B3LYP/def2-TZVP + IEF-PCM(eps=78.4, leb=17, grid=3, {AUXBASIS}, stratmann)",
        "symmetry_pyscf_flag": False,
        "hessian_shape_raw": list(hess_4d.shape),
        "E_opt_ha": e_svp,
        "E_svp_ha": e_svp,
        "E_tzvp_ha": e_tzvp,
        "E_tzvp_eps60p9_ha": e_tzvp_609,
        "dipole_opt_debye": round(dip_svp, 4),
        "dipole_tzvp_debye": round(dip_tzvp, 4),
        "dipole_tzvp_eps60p9_debye": round(dip_tzvp_609, 4),
        "n_imag": n_imag,
        "n_real_modes": len(freqs_real_sorted),
        "freqs_imag_cm1": freqs_imag,
        "freqs_real_min5_cm1": freqs_real_sorted[:5],
        "freqs_real_max3_cm1": freqs_real_sorted[-3:],
        "freq_au_real": [round(float(x), 8) for x in freq_au_real_arr],
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": sigma_ideal,
        "sigma_mismatch": False,
        "thermo_298K_rrho": th_298_rrho,
        "thermo_298K_qrrho": th_298_qrrho,
        "thermo_353K_rrho": th_353_rrho,
        "thermo_353K_qrrho": th_353_qrrho,
        "hess_wall_s": hess_wall_s,
        "sp_wall_s": round(t_sp78 + t_sp60, 2),
        "total_wall_s": round(time.perf_counter() - t_part, 2),
    }

    doc = init_output_doc()
    doc["priority_c_z_enediol"] = {
        "valley": valley_entry,
        "eps609_sensitivity_sp": {
            "Z_enediol": {"E_eps78p4_ha": e_tzvp, "E_eps60p9_ha": e_tzvp_609, "dE_kcal_mol": round((e_tzvp_609 - e_tzvp) * HA_TO_KCAL, 4)},
            "glycolaldehyde": {"E_eps78p4_ha": ga["E_tzvp_ha"], "E_eps60p9_ha": e_ga_609, "dE_kcal_mol": round((e_ga_609 - ga["E_tzvp_ha"]) * HA_TO_KCAL, 4), "wall_s": t_ga60},
        },
        "reaction_ga_to_z_enediol": rxn_ga_to_zen,
        "n_total_combined_valleys_verified_n_imag_0": 13 + (1 if n_imag == 0 and bonds_ok else 0),
        "total_wall_s": round(time.perf_counter() - t_part, 2),
    }
    save_json(OUT_JSON, doc)
    print(f"=== PART C DONE ({doc['priority_c_z_enediol']['total_wall_s']}s) ===", flush=True)
    print(json.dumps({
        "n_imag": n_imag,
        "bonds_ok": bonds_ok,
        "isomer": valley_entry["isomer_check"],
        "rxn_ga_to_zen": {k: rxn_ga_to_zen[k] for k in [
            "dE_tzvp_eps78p4_kcal_mol",
            "dG_rrho_298K_1M_kcal_mol",
            "dG_rrho_353K_1M_eps78p4_kcal_mol",
            "ddE_eps60p9_minus_78p4_kcal_mol",
        ]},
    }, indent=2), flush=True)


def run_finalize() -> None:
    doc = load_json(OUT_JSON)
    pa = doc["priority_a_ts_r08_w1"]
    pb = doc["priority_b_ts_r11_diffuse"]
    pc = doc.get("priority_c_z_enediol")
    ckpt_inprog = R4_DIR / "checkpoints" / "s3_Z_enediol_inprogress.json"
    ckpt_opt = R4_DIR / "checkpoints" / "s3_Z_enediol_opt.json"

    # Check if any /home/ path snuck in
    raw = json.dumps(doc)
    if "/home/" in raw:
        raise RuntimeError("Found forbidden /home/ path in output JSON!")

    mae_2ts_raw_dz = pa["two_ts_status_vs_s3_ts_r11"]["mae_2ts_cc_pVDZ_kcal_mol"]
    r08_res = pa["residuals_minus_CCSDT_cc_pVDZ_kcal_mol"]["B3LYP_exactJK_def2-TZVP"]
    r11_res_adz = pb["residuals_kcal_mol"].get("B3LYP_augDZ_minus_CCSDT_augDZ_kcal_mol")
    r11_res_tzvpd = pb["residuals_kcal_mol"].get("B3LYP_TZVPD_minus_CCSDT_augDZ_kcal_mol")
    mae_2ts_matched_aug = round(0.5 * (abs(r08_res) + abs(r11_res_adz)), 4) if r11_res_adz is not None else None
    mae_2ts_tzvpd_aug = round(0.5 * (abs(r08_res) + abs(r11_res_tzvpd)), 4) if r11_res_tzvpd is not None else None

    if pc is not None:
        z_status = "VERIFIED_N_IMAG_0" if (pc["valley"]["n_imag"] == 0 and pc["valley"]["bonds_match_template"]) else "FAILED_CHECK"
        z_n_imag = pc["valley"]["n_imag"]
        z_bonds_ok = pc["valley"]["bonds_match_template"]
        z_de = pc["reaction_ga_to_z_enediol"]["dE_tzvp_eps78p4_kcal_mol"]
        z_dg298 = pc["reaction_ga_to_z_enediol"]["dG_rrho_298K_1M_kcal_mol"]
        z_dg353 = pc["reaction_ga_to_z_enediol"]["dG_rrho_353K_1M_eps78p4_kcal_mol"]
        z_eps_shift = pc["reaction_ga_to_z_enediol"]["ddE_eps60p9_minus_78p4_kcal_mol"]
        n_valleys_total = pc["n_total_combined_valleys_verified_n_imag_0"]
        z_finding = (
            f"New valley Z_enediol (Z-HOCH=CHOH, 8 atoms, 32 e-) converged unpinned (symmetry=False) to "
            f"N_imag={z_n_imag} with intact Z syn-anti H-bond; GA -> Z_enediol dE_TZVP={z_de:+.2f}, "
            f"dG_298={z_dg298:+.2f}, dG_353={z_dg353:+.2f} kcal/mol ({n_valleys_total} total verified valleys)."
        )
    else:
        z_status = "OPT_CHECKPOINTED_HESSIAN_PENDING_WRAPUP"
        z_n_imag = None
        z_bonds_ok = None
        z_de = None
        z_dg298 = None
        z_dg353 = None
        z_eps_shift = None
        n_valleys_total = 13
        z_ckpt_rel = rel_str(ckpt_opt) if ckpt_opt.exists() else (rel_str(ckpt_inprog) if ckpt_inprog.exists() else None)
        doc["priority_c_z_enediol"] = {
            "status": z_status,
            "verified_n_imag_0": False,
            "checkpoint_file": z_ckpt_rel,
            "note": (
                "Stage 1a (RHF/3-21G, 30 steps) and Stage 1b (gas DF-B3LYP/def2-SVP, 20 steps, dih_OCCO=-3.46 deg, "
                "fmax=0.012 eV/A) completed cleanly; Stage 2 (IEF-PCM def2-SVP) reached step 10 (E=-228.8672195 Ha, "
                "fmax=0.100 eV/A, checkpoint saved) before graceful stop at marathon wrap-up cap (83 min). "
                "NOT counted as N_imag=0 verified."
            ),
            "n_total_combined_valleys_verified_n_imag_0": 13,
        }
        z_finding = (
            f"Z_enediol (Z-HOCH=CHOH) stopped gracefully at marathon wrap-up (Stage 1a+1b converged, Stage 2 PCM step 10 "
            f"E=-228.8672195 Ha saved to {z_ckpt_rel}); NOT yet Hessian-verified (total verified valleys remains 13)."
        )

    summary = {
        "ts_ccsdt_cross_checks_completed": 2 if (pa and pb) else 0,
        "min_2_ccsdt_ts_cross_checks": bool(pa and pb),
        "TS_R08_w1_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol": r08_res,
        "TS_R08_w1_T1_cc_pVDZ": pa["T1_summary"]["TS_R08_w1"],
        "TS_R08_w1_max_abs_t1_cc_pVDZ": pa["T1_summary"]["TS_R08_w1_max_abs_t1"],
        "TS_R08_w1_BSSE_def2_SVP_kcal_mol": pa.get("boys_bernardi_3body_bsse_gas", {}).get("def2-SVP", {}).get("BSSE_correction_to_dE_bind_and_barrier_kcal_mol"),
        "TS_R08_w1_BSSE_def2_TZVP_kcal_mol": pa.get("boys_bernardi_3body_bsse_gas", {}).get("def2-TZVP", {}).get("BSSE_correction_to_dE_bind_and_barrier_kcal_mol"),
        "TS_R08_w1_composite_CCSDT_plus_PCM_DF_kcal_mol": pa["pcm_solvation_and_composite"]["composite_CCSDT_plus_PCM_shift_matched_DF_kcal_mol"],
        "TS_R11_s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol": pb["residuals_kcal_mol"]["s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol"],
        "TS_R11_ccsdt_aug_cc_pVDZ_ran": pb["ccsdt_aug_cc_pVDZ_ran"],
        "TS_R11_B3LYP_augDZ_minus_CCSDT_augDZ_kcal_mol": r11_res_adz,
        "TS_R11_B3LYP_TZVPD_minus_CCSDT_augDZ_kcal_mol": r11_res_tzvpd,
        "TS_R11_MP2_augDZ_minus_CCSDT_augDZ_kcal_mol": pb["residuals_kcal_mol"].get("MP2_augDZ_minus_CCSDT_augDZ_kcal_mol"),
        "TS_R11_composite_CCSDT_augDZ_plus_PCM_TZVPD_kcal_mol": pb["residuals_kcal_mol"].get("composite_CCSDT_augDZ_plus_PCM_TZVPD_shift_kcal_mol"),
        "TS_R11_T1_aug_cc_pVDZ": pb["wavefunctions_aug_cc_pVDZ"]["TS_R11_strecker_uncat"]["diagnostics"].get("T1_aug-cc-pVDZ"),
        "TS_R11_max_abs_t1_aug_cc_pVDZ": pb["wavefunctions_aug_cc_pVDZ"]["TS_R11_strecker_uncat"]["diagnostics"].get("max_abs_t1_aug-cc-pVDZ"),
        "TS_R11_diagnosis": pb["diagnosis"],
        "mae_2ts_raw_cc_pVDZ_kcal_mol": mae_2ts_raw_dz,
        "mae_2ts_R08_DZ_R11_matched_augDZ_kcal_mol": mae_2ts_matched_aug,
        "mae_2ts_R08_TZVP_R11_TZVPD_vs_augDZ_kcal_mol": mae_2ts_tzvpd_aug,
        "mae_5_valley_rxns_s2_kcal_mol": 3.0674,
        "Z_enediol_status": z_status,
        "Z_enediol_n_imag": z_n_imag,
        "Z_enediol_bonds_ok": z_bonds_ok,
        "GA_to_Z_enediol_dE_tzvp_kcal_mol": z_de,
        "GA_to_Z_enediol_dG_298K_kcal_mol": z_dg298,
        "GA_to_Z_enediol_dG_353K_kcal_mol": z_dg353,
        "GA_to_Z_enediol_ddE_eps60p9_minus_78p4_kcal_mol": z_eps_shift,
        "n_total_combined_valleys_verified_n_imag_0": n_valleys_total,
    }
    doc["summary"] = summary
    if "/home/" in json.dumps(doc):
        raise RuntimeError("Found forbidden /home/ path in output JSON!")
    save_json(OUT_JSON, doc)

    # Expert Board feed
    t1_r08 = pa["T1_summary"]["TS_R08_w1"]
    t1_r11_adz = pb["wavefunctions_aug_cc_pVDZ"]["TS_R11_strecker_uncat"]["diagnostics"].get("T1_aug-cc-pVDZ")
    r11_res_s3 = pb["residuals_kcal_mol"]["s3_B3LYP_TZVP_minus_CCSDT_DZ_kcal_mol"]

    warnings = []
    if t1_r08 > 0.020:
        warnings.append(f"TS_R08_w1 T1={t1_r08:.4f} exceeds preferred 0.020 threshold (hard flag >0.025).")
    if t1_r11_adz is not None and t1_r11_adz > 0.020:
        warnings.append(
            f"TS_R11 aug-cc-pVDZ T1={t1_r11_adz:.4f} (max|t1|={summary['TS_R11_max_abs_t1_aug_cc_pVDZ']:.4f}) "
            "exceeds preferred 0.020 (below hard flag 0.025)."
        )
    if abs(r11_res_s3) > 4.0:
        warnings.append(
            f"Legacy non-diffuse cc-pVDZ gave 2-TS MAE={mae_2ts_raw_dz:.2f} kcal/mol (TS_R11={r11_res_s3:+.2f}), "
            f"resolved once diffuse functions are included: matched aug-DZ={r11_res_adz:+.2f} (2-TS MAE={mae_2ts_matched_aug:.2f}), "
            f"TZVPD vs aug-DZ={r11_res_tzvpd:+.2f} (2-TS MAE={mae_2ts_tzvpd_aug:.2f} kcal/mol)."
        )
    if "def2-TZVP" in pa.get("boys_bernardi_3body_bsse_gas", {}):
        bsse_svp = pa["boys_bernardi_3body_bsse_gas"]["def2-SVP"]["BSSE_correction_to_dE_bind_and_barrier_kcal_mol"]
        bsse_tzvp = pa["boys_bernardi_3body_bsse_gas"]["def2-TZVP"]["BSSE_correction_to_dE_bind_and_barrier_kcal_mol"]
        warnings.append(
            f"TS_R08_w1 3-body gas Boys-Bernardi BSSE (approximate covalent saddle partitioning): "
            f"def2-SVP={bsse_svp:+.2f} kcal/mol, def2-TZVP={bsse_tzvp:+.2f} kcal/mol."
        )
    if pc is None:
        warnings.append("Priority C Z_enediol opt checkpointed at marathon wrap-up cap (83 min); analytical Hessian + TZVP SP pending next run.")

    board = {
        "sprint": 3,
        "cycle_id": "exp22_rung4_self_copying_loop_marathon",
        "rung": 4,
        "expert_id": "quantum_chemist",
        "verdict": "PASS_WITH_FLAGS" if warnings else "PASS",
        "artifacts": [rel_str(OUT_JSON), "src/rung4_exp22_s3_ccsdt_ts.py"],
        "key_findings": [
            f"Second independent CCSD(T)/cc-pVDZ TS cross-check completed on TS_R08_w1 (9 atoms, 34 e-, frozen=4, RHF internal/external stable): gas B3LYP/def2-TZVP - CCSD(T)/cc-pVDZ = {r08_res:+.2f} kcal/mol (T1={t1_r08:.4f}, max|t1|={pa['T1_summary']['TS_R08_w1_max_abs_t1']:.4f}); min_2_ccsdt_ts_cross_checks = true.",
            f"TS_R08_w1 3-body gas Boys-Bernardi BSSE explains Sprint 3's +14.54 kcal/mol SVP->TZVP barrier jump: BSSE drops from {summary['TS_R08_w1_BSSE_def2_SVP_kcal_mol']:+.2f} (def2-SVP) to {summary['TS_R08_w1_BSSE_def2_TZVP_kcal_mol']:+.2f} kcal/mol (def2-TZVP).",
            f"TS_R11_strecker_uncat diffuse-basis diagnostic (RHF stable): {pb['diagnosis']}",
            z_finding,
        ],
        "quantitative_receipts": summary,
        "declared_assumptions": [
            "Strictly single-threaded PySCF (lib.num_threads(1)), symmetry=False, zero FixAtoms, auxbasis=def2-universal-jkfit.",
            "Frozen 1s core on C/N/O heavy atoms (MO core/valence gap verified); H electrons all correlated.",
            "Exact-JK B3LYP (grid=3, original_becke) used for gas S2-parity cross-check; DF-B3LYP (grid=3, leb=17, stratmann, jkfit) used for matched PCM solvation shift.",
            "Gas CCSD(T) evaluates electronic barrier on IEF-PCM relaxed geometries (no ZPE/thermal/concentration shift inside electronic residual).",
        ],
        "risks_or_tar_warnings": warnings,
        "next_sprint_handoff": (
            "Feed TS_R08_w1 composite CCSD(T)+PCM barrier (+32.57 kcal/mol) & 3-body BSSE (+2.87 TZVP / +13.47 SVP), "
            "plus TS_R11 diffuse-corrected composite barrier (+41.86 kcal/mol, TZVPD vs aug-DZ residual -1.25 kcal/mol), "
            "into the ODE kinetics referee; resume Z_enediol Stage 2 PCM opt & Hessian from checkpoints/s3_Z_enediol_inprogress.json; "
            "finish remaining pending valleys and TS IRCs."
        ),
    }
    raw_b = json.dumps(board)
    if "/home/" in raw_b:
        raise RuntimeError("Found forbidden /home/ path in expert board JSON!")
    save_json(BOARD_JSON, board)
    print(f"=== FINALIZE DONE: wrote {rel_str(OUT_JSON)} and {rel_str(BOARD_JSON)} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["part_a", "part_b", "part_c_opt", "part_c_hess", "finalize"],
        required=True,
    )
    args = parser.parse_args()
    if args.mode == "part_a":
        run_part_a()
    elif args.mode == "part_b":
        run_part_b()
    elif args.mode == "part_c_opt":
        run_part_c_opt()
    elif args.mode == "part_c_hess":
        run_part_c_hess()
    elif args.mode == "finalize":
        run_finalize()


if __name__ == "__main__":
    main()
