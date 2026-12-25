#!/usr/bin/env python3
"""
Rung 4 Sprint #3 — Strictly Atom-Conserving Mass-Action ODE Kinetics Engine
for the Minimal 1 -> 2 Formose Self-Copying Loop in Liquid Water.

Mission Spine II: The Quantum Protocell Ladder
Expert: [SME-4] minimal_cell_biophysicist

ZERO PySCF imports / CPU contention. Pure NumPy + SciPy (Radau stiff ODE).
ZERO hardcoded fitted biological rate constants.
ZERO A + B -> 2A toy shortcuts.
ZERO machine-specific absolute paths (all paths resolved via Path(__file__)).

Scientific Honesty Policy:
- Dynamically loads verified DFT/IRC barriers from Rung 3 scorecard.json and
  any Rung 4 sprint*.json files on disk (strictly requiring ts_verified==True,
  irc_verified==True, and n_imag==1).
- Dynamically loads verified valley reaction free energies (dG_1M) for
  R_cannizzaro_neutral and R_hcn_hydrolysis_step1 from Rung 4 sprint2 valleys.
- Every step lacking an IRC-verified PySCF transition state is explicitly
  tagged EXPLORATORY_PARAMETRIC_SWEEP. Exit Gate eligibility stays False until
  all loop and competing tar steps carry verified PySCF IRC transition states.
- Run with `--recompute` after Sprint #4 TS workers finish to automatically
  ingest newly verified barriers and evaluate the locked Exit Gate.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Prevent BLAS thread-pool contention with sibling PySCF CPU workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
from scipy.integrate import solve_ivp

from quantum_core import (
    EPS_WATER_298K,
    oh_molarity_from_ph,
    water_dielectric_ref,
    water_diffusion_k_bimol,
    water_pkw,
)

# ---------------------------------------------------------------------------
# CODATA 2018 Physical Constants (exact SI -> kcal/mol conversions)
# ---------------------------------------------------------------------------
KB_J = 1.380649e-23            # J / K
H_JS = 6.62607015e-34          # J * s
NA = 6.02214076e23             # 1 / mol
R_J = KB_J * NA                # 8.31446261815324 J / (mol * K)
CAL_J = 4.184                  # J / cal (thermochemical)
R_KCAL = R_J / (CAL_J * 1000.0)  # 1.9872042586408316e-3 kcal / (mol * K)
C_LIGHT_CM_S = 2.99792458e10   # cm / s
C0_M = 1.0                     # Standard state concentration (1 M)
WATER_M = 55.5                 # Bulk liquid water molarity (mol / L)

# ---------------------------------------------------------------------------
# Exact Species Table & Element Vectors [C, H, O, N]
# ---------------------------------------------------------------------------
SPECIES: tuple[str, ...] = (
    "CH2O",      # 0: Formaldehyde feedstock
    "CH2(OH)2",  # 1: Methanediol (hydrated formaldehyde mask; Rung 3 TS8)
    "H2O",       # 2: Liquid water (explicitly tracked for exact atom balance)
    "C2",        # 3: Glycolaldehyde (1-copy replicator seed)
    "C2_enol",   # 4: 1,2-Ethenediol (HOCH=CHOH tautomer)
    "C3",        # 5: Glyceraldehyde / DHA (lumped triose pool)
    "C4",        # 6: Erythrose / erythrulose (lumped tetrose; 2-copy precursor)
    "HCN",       # 7: Hydrogen cyanide
    "HN_CHOH",   # 8: Formimidic acid (HCN hydrolysis intermediate)
    "HCONH2",    # 9: Formamide (HCN hydrolysis sink)
    "HOCH2CN",   # 10: Glycolonitrile (Strecker cyanohydrin food/HCN sink)
    "HCOOH",     # 11: Formic acid (Cannizzaro disproportionation product 1)
    "CH3OH",     # 12: Methanol (Cannizzaro disproportionation product 2)
    "MGX",       # 13: Methylglyoxal (C3 dehydration tar trap)
    "C5_tar",    # 14: Pentose / higher over-condensation tar trap
)
IDX = {name: i for i, name in enumerate(SPECIES)}
ELEMENTS: tuple[str, ...] = ("C", "H", "O", "N")

ELEMENT_MATRIX = np.array(
    [
        [1, 2, 1, 0],  # CH2O
        [1, 4, 2, 0],  # CH2(OH)2
        [0, 2, 1, 0],  # H2O
        [2, 4, 2, 0],  # C2
        [2, 4, 2, 0],  # C2_enol
        [3, 6, 3, 0],  # C3
        [4, 8, 4, 0],  # C4
        [1, 1, 0, 1],  # HCN
        [1, 3, 1, 1],  # HN_CHOH
        [1, 3, 1, 1],  # HCONH2
        [2, 3, 1, 1],  # HOCH2CN
        [1, 2, 2, 0],  # HCOOH
        [1, 4, 1, 0],  # CH3OH
        [3, 4, 2, 0],  # MGX
        [5, 10, 5, 0], # C5_tar
    ],
    dtype=np.float64,
).T  # shape (4, 15)


# ---------------------------------------------------------------------------
# Reaction Definitions (Strictly Element-Balanced)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReactionSpec:
    rxn_id: str
    equation: str
    reactants: tuple[tuple[str, int], ...]
    products: tuple[tuple[str, int], ...]
    role: str  # 'mask', 'loop', 'hcn_drain', 'tar'
    is_solvent_explicit: bool = False  # True when H2O enters reactant side explicitly
    water_order_for_pseudo: int = 0    # Power of [H2O] converted from pseudo-rate


REACTIONS: tuple[ReactionSpec, ...] = (
    ReactionSpec(
        "R1_hyd",
        "CH2O + H2O <-> CH2(OH)2",
        (("CH2O", 1), ("H2O", 1)),
        (("CH2(OH)2", 1),),
        role="mask",
        is_solvent_explicit=True,
        water_order_for_pseudo=1,
    ),
    ReactionSpec(
        "R2_enol",
        "C2 <-> C2_enol",
        (("C2", 1),),
        (("C2_enol", 1),),
        role="loop",
    ),
    ReactionSpec(
        "R3_aldol1",
        "C2_enol + CH2O <-> C3",
        (("C2_enol", 1), ("CH2O", 1)),
        (("C3", 1),),
        role="loop",
    ),
    ReactionSpec(
        "R4_aldol2",
        "C3 + CH2O <-> C4",
        (("C3", 1), ("CH2O", 1)),
        (("C4", 1),),
        role="loop",
    ),
    ReactionSpec(
        "R5_retro",
        "C4 <-> 2 C2",
        (("C4", 1),),
        (("C2", 2),),
        role="loop",
    ),
    ReactionSpec(
        "R6_R08_w1",
        "HCN + H2O <-> HN_CHOH",
        (("HCN", 1), ("H2O", 1)),
        (("HN_CHOH", 1),),
        role="hcn_drain",
        is_solvent_explicit=True,
        water_order_for_pseudo=1,
    ),
    ReactionSpec(
        "R7_R08_taut",
        "HN_CHOH <-> HCONH2",
        (("HN_CHOH", 1),),
        (("HCONH2", 1),),
        role="hcn_drain",
    ),
    ReactionSpec(
        "R8_R11_strecker",
        "CH2O + HCN <-> HOCH2CN",
        (("CH2O", 1), ("HCN", 1)),
        (("HOCH2CN", 1),),
        role="hcn_drain",
    ),
    ReactionSpec(
        "R9_cannizzaro",
        "2 CH2O + H2O <-> HCOOH + CH3OH",
        (("CH2O", 2), ("H2O", 1)),
        (("HCOOH", 1), ("CH3OH", 1)),
        role="tar",
        is_solvent_explicit=True,
        water_order_for_pseudo=1,
    ),
    ReactionSpec(
        "R10_mgx_tar",
        "C3 <-> MGX + H2O",
        (("C3", 1),),
        (("MGX", 1), ("H2O", 1)),
        role="tar",
    ),
    ReactionSpec(
        "R11_c5_tar",
        "C4 + CH2O <-> C5_tar",
        (("C4", 1), ("CH2O", 1)),
        (("C5_tar", 1),),
        role="tar",
    ),
)
RXN_IDX = {r.rxn_id: i for i, r in enumerate(REACTIONS)}


def build_stoich_matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (S, R_order, P_order) and assert exact [C, H, O, N] balance."""
    n_s = len(SPECIES)
    n_r = len(REACTIONS)
    s_mat = np.zeros((n_s, n_r), dtype=np.float64)
    r_ord = np.zeros((n_s, n_r), dtype=np.int64)
    p_ord = np.zeros((n_s, n_r), dtype=np.int64)
    for j, rxn in enumerate(REACTIONS):
        for sp, coeff in rxn.reactants:
            i = IDX[sp]
            s_mat[i, j] -= coeff
            r_ord[i, j] += coeff
        for sp, coeff in rxn.products:
            i = IDX[sp]
            s_mat[i, j] += coeff
            p_ord[i, j] += coeff
    err = np.abs(ELEMENT_MATRIX @ s_mat)
    assert np.all(err == 0.0), f"Stoichiometric element imbalance detected: {err}"
    return s_mat, r_ord, p_ord


STOICH_MATRIX, REACT_ORDERS, PROD_ORDERS = build_stoich_matrix()
REACT_SUM = REACT_ORDERS.sum(axis=0)
PROD_SUM = PROD_ORDERS.sum(axis=0)
DELTA_N = PROD_SUM - REACT_SUM


# ---------------------------------------------------------------------------
# Aqueous Physical Chemistry Helpers (pKw, Smoluchowski k_diff, Eyring, Wigner)
# ---------------------------------------------------------------------------
def pkw_water(temp_k: float) -> float:
    """Delegate liquid-water pKw(T) to shared quantum_core.water_pkw (14.00 at 298.15 K, 12.60 at 353.15 K)."""
    return water_pkw(temp_k)


def oh_molarity(ph: float, temp_k: float) -> float:
    """Delegate equilibrium [OH-] (mol/L) to shared quantum_core.oh_molarity_from_ph."""
    return oh_molarity_from_ph(ph, temp_k)


def k_diff_smoluchowski(temp_k: float) -> float:
    """Delegate conservative liquid-water Smoluchowski diffusion limit to quantum_core.water_diffusion_k_bimol."""
    return water_diffusion_k_bimol(temp_k)


def kappa_wigner(temp_k: float, imag_freq_cm1: float) -> float:
    """Exact 1D parabolic Wigner tunneling factor."""
    u = (H_JS * C_LIGHT_CM_S * abs(imag_freq_cm1)) / (KB_J * temp_k)
    return 1.0 + (u * u) / 24.0


def k_eyring(dg_dag_kcal: float, temp_k: float, order: int, kappa: float = 1.0) -> float:
    """
    Eyring-Polanyi rate constant referenced to c0 = 1.0 M standard state.
    Units: s^-1 (order=1), M^-1 s^-1 (order=2), M^-2 s^-1 (order=3).
    """
    rt = R_KCAL * temp_k
    exponent = -dg_dag_kcal / rt
    # Guard against numerical overflow for unphysically negative barriers
    exponent = min(max(exponent, -700.0), 50.0)
    k_uni = kappa * (KB_J * temp_k / H_JS) * math.exp(exponent)
    return k_uni * (C0_M ** (1 - order))


def keq_1m(dg_rxn_1m_kcal: float, temp_k: float) -> float:
    """Thermodynamic equilibrium constant referenced to c0 = 1.0 M standard state."""
    rt = R_KCAL * temp_k
    exponent = min(max(-dg_rxn_1m_kcal / rt, -700.0), 700.0)
    return math.exp(exponent)


def apply_diff_cap(k_act: float, k_diff: float, order: int) -> float:
    """Dimensionally exact harmonic diffusion cap for bimolecular+ reactions."""
    if order < 2 or k_act <= 0.0:
        return k_act
    if order == 2:
        return 1.0 / (1.0 / k_act + 1.0 / k_diff)
    # Termolecular effective cap (k_diff * (1/M) upper envelope; never tighter than k_diff)
    return 1.0 / (1.0 / k_act + 1.0 / (k_diff / C0_M))


# ---------------------------------------------------------------------------
# Dynamic Provenance & Verified-Input Loader (ZERO hardcoded fake TS data)
# ---------------------------------------------------------------------------
TS_ALIAS_MAP = {
    "TS8_CH2O_3H2O_w2": "R1_hyd",
    "TS_F1_enol_w1": "R2_enol",
    "TS_F1_enol_OH": "R2_enol",
    "TS_F2_aldol_C2_CH2O": "R3_aldol1",
    "TS_F2_aldol_enolate_CH2O": "R3_aldol1",
    "TS_F3_aldol_C3_CH2O": "R4_aldol2",
    "TS_F4_retro_C4_2C2": "R5_retro",
    "TS_F4_retro_aldol_C4": "R5_retro",
    "TS_R08_w1": "R6_R08_w1",
    "TS_R08_taut": "R7_R08_taut",
    "TS_R11_strecker_uncat": "R8_R11_strecker",
    "TS_R11_strecker_w1": "R8_R11_strecker",
    "TS_Cannizzaro_neutral": "R9_cannizzaro",
    "TS_Cannizzaro_OH": "R9_cannizzaro",
    "TS_MGX_dehyd": "R10_mgx_tar",
    "TS_C5_tar": "R11_c5_tar",
}


def _extract_ts_records(obj: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "transition_states" in obj:
            ts_block = obj["transition_states"]
            if isinstance(ts_block, list):
                records.extend(x for x in ts_block if isinstance(x, dict))
            elif isinstance(ts_block, dict):
                for k, v in ts_block.items():
                    if isinstance(v, dict):
                        rec = dict(v)
                        rec.setdefault("id", k)
                        records.append(rec)
        if "transition_states_verified" in obj:
            ts_v = obj["transition_states_verified"]
            if isinstance(ts_v, dict):
                for k, v in ts_v.items():
                    if isinstance(v, dict):
                        rec = dict(v)
                        rec.setdefault("id", k)
                        records.append(rec)
        if "reactions" in obj and isinstance(obj["reactions"], dict):
            for k, v in obj["reactions"].items():
                if isinstance(v, dict) and ("ts_verified" in v or "irc_verified" in v):
                    rec = dict(v)
                    rec.setdefault("id", k)
                    records.append(rec)
    return records


def load_verified_inputs(repo_root: Path) -> dict[str, Any]:
    """
    Dynamically load verified Rung 3 + Rung 4 barriers and valley thermodynamics.
    Strictly ignores any TS without ts_verified==True (or is_transition_state==True),
    irc_verified==True, and n_imag==1.
    """
    rubric_path = repo_root / "state" / "locked_rubric.json"
    r3_path = repo_root / "results" / "rung3_quantum_hill_referee" / "scorecard.json"
    r3_s2_path = repo_root / "results" / "rung3_quantum_hill_referee" / "sprint2_water_bridges_and_ccsdt.json"
    r4_dir = repo_root / "results" / "rung4_self_copying_loop"

    rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
    r3 = json.loads(r3_path.read_text(encoding="utf-8"))
    r3_s2 = json.loads(r3_s2_path.read_text(encoding="utf-8"))
    ts8_by_temp = (
        r3_s2["transition_states"]["TS8_CH2O_3H2O_w2"]["iefpcm_water"][
            "tzvp_single_point"
        ]["kinetics"]["by_temperature"]
    )
    ts8_dg_rxn_298_s2 = float(ts8_by_temp["298.15K"]["dG_rxn_rrho_kcal_mol"])
    ts8_dg_rxn_353_s2 = float(ts8_by_temp["353.15K"]["dG_rxn_rrho_kcal_mol"])
    ts8_dg_dag_353_s2 = float(ts8_by_temp["353.15K"]["dG_dag_fwd_rrho_kcal_mol"])

    verified_ts: dict[str, dict[str, Any]] = {}
    verified_valleys_dg_1m: dict[str, dict[str, Any]] = {}
    hydration_sensitivity: list[dict[str, Any]] = []
    scanned_r4_files: list[str] = []

    # 1. Rung 3 TS8_CH2O_3H2O_w2 verified hydration mask (IEF-PCM TZVP//SVP)
    for rec in r3.get("transition_states", []):
        rid = rec.get("reaction_id", "")
        if (
            rid == "TS8_CH2O_3H2O_w2"
            and rec.get("phase") == "iefpcm_water"
            and rec.get("is_transition_state") is True
            and rec.get("irc_verified") is True
            and rec.get("n_imag") == 1
        ):
            dg_rxn_298_sc = float(rec["dG_rxn_rrho_kcal_mol"])
            assert abs(ts8_dg_rxn_298_s2 - dg_rxn_298_sc) < 1.0e-4, (
                f"TS8 298.15 K dG_rxn mismatch: {ts8_dg_rxn_298_s2} vs {dg_rxn_298_sc}"
            )
            verified_ts["R1_hyd"] = {
                "rxn_id": "R1_hyd",
                "source_ts_id": rec["name"],
                "source_file": "results/rung3_quantum_hill_referee/scorecard.json",
                "source_file_353K": "results/rung3_quantum_hill_referee/sprint2_water_bridges_and_ccsdt.json",
                "status": "VERIFIED_PYSCF_IRC",
                "level": rec.get("level"),
                "dG_dag_cluster_298K_kcal_mol": float(rec["barrier_kcal_mol"]),
                "dG_dag_cluster_353K_disclosure_kcal_mol": ts8_dg_dag_353_s2,
                "dG_rxn_cluster_298K_kcal_mol": dg_rxn_298_sc,
                "dG_rxn_cluster_353K_kcal_mol": ts8_dg_rxn_353_s2,
                "kappa_eckart_298K": float(rec["kappa_eckart_298K"]),
                "kappa_wigner_298K": float(rec["kappa_wigner_298K"]),
                "imag_freq_cm1": float(rec["imag_freq_cm1"]),
                "half_life_298K_s_scorecard": float(rec["half_life_298K_s"]),
                "note": "Pseudo-first-order cluster reaction at bulk [H2O]=55.5 M; converted to 2nd-order explicit-H2O form without double-counting; dG_rxn interpolated across 298.15-353.15 K from Rung 3 sprint2_water_bridges_and_ccsdt.json.",
            }
            hydration_sensitivity.append(
                {
                    "model": "Rung3_TS8_CH2O_3H2O_w2_cluster_IEFPCM_TZVP",
                    "source": "results/rung3_quantum_hill_referee/scorecard.json",
                    "dG_box_55p5M_kcal_mol": float(rec["dG_rxn_rrho_kcal_mol"]),
                    "dG_1M_equiv_kcal_mol": float(rec["dG_rxn_rrho_kcal_mol"])
                    + R_KCAL * 298.15 * math.log(WATER_M),
                    "free_CH2O_fraction_298K": 1.0
                    / (1.0 + math.exp(-float(rec["dG_rxn_rrho_kcal_mol"]) / (R_KCAL * 298.15))),
                }
            )

    # Also capture R10 separated-monomer hydration sensitivity from Rung 3 CCSD(T)/CBS
    r10 = r3.get("headline_metrics", {}).get("rung2_safdi_remediation", {}).get(
        "sign_flip_reactions_ccsdt_cbs", {}
    ).get("R10_ch2o_hydration_methanediol", {})
    if r10:
        for solv, key, label in (
            ("IEF-PCM", "CCSDT_CBS_FP_DZ_TZ", "Rung3_R10_sep_CCSDT_CBS_IEFPCM"),
            ("IEF-PCM", "B3LYP_def2_TZVP", "Rung3_R10_sep_B3LYP_TZVP_IEFPCM"),
            ("SMD", "CCSDT_CBS_FP_DZ_TZ", "Rung3_R10_sep_CCSDT_CBS_SMD"),
        ):
            dg_box = r10.get("dG_box_01M_55p5H2O_kcal_mol", {}).get(solv, {}).get(key)
            dg_1m = r10.get("dG_1M_kcal_mol", {}).get(solv, {}).get(key)
            if dg_box is not None and dg_1m is not None:
                hydration_sensitivity.append(
                    {
                        "model": label,
                        "source": "results/rung3_quantum_hill_referee/scorecard.json",
                        "dG_box_55p5M_kcal_mol": float(dg_box),
                        "dG_1M_equiv_kcal_mol": float(dg_1m),
                        "free_CH2O_fraction_298K": 1.0
                        / (1.0 + math.exp(-float(dg_box) / (R_KCAL * 298.15))),
                    }
                )

    # 2. Scan all Rung 4 sprint*.json (excluding our own output file)
    for path_str in sorted(glob.glob(str(r4_dir / "sprint*.json"))):
        p = Path(path_str)
        if p.name == "sprint3_replication_kinetics.json":
            continue
        rel = str(p.relative_to(repo_root))
        scanned_r4_files.append(rel)
        data = json.loads(p.read_text(encoding="utf-8"))

        # Valley reaction free energies (prefer latest sprint with sigma-ideal 1M values)
        if isinstance(data.get("reactions"), list):
            for rxn in data["reactions"]:
                rid = rxn.get("id")
                if rid == "R_cannizzaro_neutral" and "dG_1M_qrrho_sigma_ideal_298K_kcal_mol" in rxn:
                    verified_valleys_dg_1m["R9_cannizzaro"] = {
                        "source_file": rel,
                        "source_id": rid,
                        "status": "VERIFIED_PYSCF_VALLEY",
                        "dG_1M_298K_kcal_mol": float(rxn["dG_1M_qrrho_sigma_ideal_298K_kcal_mol"]),
                        "dG_1M_353K_kcal_mol": float(rxn["dG_1M_qrrho_sigma_ideal_353K_kcal_mol"]),
                        "dG_box_55p5M_298K_kcal_mol": float(rxn["dG_box_H2O_55p5M_qrrho_298K_kcal_mol"]),
                        "note": (
                            "def2-TZVP//def2-SVP neutral cycle. NOTE-R4-01 disclosure: "
                            "all-TZVPD neutral Cannizzaro = -16.0527 kcal/mol (+0.8142 kcal/mol offset vs TZVP)."
                        ),
                    }
                elif rid == "R_hcn_hydrolysis_step1" and "dG_1M_qrrho_sigma_ideal_298K_kcal_mol" in rxn:
                    verified_valleys_dg_1m["R6_R08_w1"] = {
                        "source_file": rel,
                        "source_id": rid,
                        "status": "VERIFIED_PYSCF_VALLEY",
                        "dG_1M_298K_kcal_mol": float(rxn["dG_1M_qrrho_sigma_ideal_298K_kcal_mol"]),
                        "dG_1M_353K_kcal_mol": float(rxn["dG_1M_qrrho_sigma_ideal_353K_kcal_mol"]),
                        "dG_box_55p5M_298K_kcal_mol": float(rxn["dG_box_H2O_55p5M_qrrho_298K_kcal_mol"]),
                        "note": "def2-TZVP//def2-SVP HCN + H2O -> HN=CHOH; CCSD(T)/cc-pVDZ residual disclosure: -4.0158 kcal/mol (NOTE-R4-02).",
                    }

        # Strict IRC-verified DFT TS barrier ingestion (auto-picks up Sprint #4 completions!)
        for rec in _extract_ts_records(data):
            ts_id = rec.get("id") or rec.get("reaction_id") or rec.get("name") or ""
            is_ts_ok = rec.get("ts_verified") is True or rec.get("is_transition_state") is True
            is_irc_ok = rec.get("irc_verified") is True
            is_n1 = rec.get("n_imag") == 1
            dg_dag = (
                rec.get("dG_dag_fwd_qrrho_kcal_mol")
                or rec.get("barrier_kcal_mol")
                or rec.get("dG_dag_kcal_mol")
            )
            mapped = TS_ALIAS_MAP.get(ts_id)
            if mapped and is_ts_ok and is_irc_ok and is_n1 and dg_dag is not None:
                # Never overwrite Rung 3 TS8 with lower-tier or unmapped data
                if mapped == "R1_hyd" and mapped in verified_ts:
                    continue
                verified_ts[mapped] = {
                    "rxn_id": mapped,
                    "source_ts_id": ts_id,
                    "source_file": rel,
                    "status": "VERIFIED_PYSCF_IRC",
                    "level": rec.get("level", data.get("level_of_theory", "unknown")),
                    "dG_dag_fwd_298K_kcal_mol": float(dg_dag),
                    "kappa_wigner_298K": float(rec.get("kappa_wigner_298K", 1.0)),
                    "imag_freq_cm1": float(rec.get("imag_freq_cm1", 0.0)),
                }

    # Build full provenance table for all 11 reactions
    exploratory_dg_rxn_1m = {
        "R2_enol": 4.0,           # C2 -> C2_enol (uphill enolization tautomer)
        "R3_aldol1": -13.0,       # C2_enol + CH2O -> C3 (net C2 + CH2O -> C3 = -9.0)
        "R4_aldol2": -8.5,        # C3 + CH2O -> C4
        "R5_retro": -0.5,         # C4 -> 2 C2 (net 2 CH2O -> C2 = -18.0 kcal/mol!)
        "R7_R08_taut": -11.0,     # HN=CHOH -> HCONH2
        "R8_R11_strecker": -7.0,  # CH2O + HCN -> HOCH2CN
        "R10_mgx_tar": -10.0,     # C3 -> MGX + H2O (dG_box at 55.5 M H2O = -7.62)
        "R11_c5_tar": -9.0,       # C4 + CH2O -> C5_tar
    }

    provenance = []
    for rxn in REACTIONS:
        b_info = verified_ts.get(rxn.rxn_id)
        t_info = verified_valleys_dg_1m.get(rxn.rxn_id)
        if rxn.rxn_id == "R1_hyd" and b_info is not None:
            t_status = "VERIFIED_PYSCF_CLUSTER_VALLEY"
            t_src = b_info["source_file"]
        elif t_info is not None:
            t_status = t_info["status"]
            t_src = t_info["source_file"]
        else:
            t_status = "EXPLORATORY_THERMO_ESTIMATE"
            t_src = "parametric_baseline"
        provenance.append(
            {
                "rxn_id": rxn.rxn_id,
                "equation": rxn.equation,
                "role": rxn.role,
                "barrier_status": b_info["status"] if b_info else "EXPLORATORY_PARAMETRIC_SWEEP",
                "barrier_source": b_info["source_file"] if b_info else "swept_parameter",
                "thermo_status": t_status,
                "thermo_source": t_src,
            }
        )

    n_verified_barriers = sum(1 for row in provenance if row["barrier_status"] == "VERIFIED_PYSCF_IRC")
    exit_gate_eligible = n_verified_barriers == len(REACTIONS)

    return {
        "rubric": rubric,
        "scanned_r4_files": scanned_r4_files,
        "verified_ts": verified_ts,
        "verified_valleys_dg_1m": verified_valleys_dg_1m,
        "hydration_sensitivity": hydration_sensitivity,
        "exploratory_dg_rxn_1m": exploratory_dg_rxn_1m,
        "provenance": provenance,
        "n_verified_barriers": n_verified_barriers,
        "n_total_reactions": len(REACTIONS),
        "exit_gate_eligible": exit_gate_eligible,
        "overall_run_mode": (
            "PYSCF_VERIFIED_EXIT_GATE_EVALUATION"
            if exit_gate_eligible
            else "EXPLORATORY_PARAMETRIC_SWEEP"
        ),
    }


# ---------------------------------------------------------------------------
# Parameterization of Rates (Forward Eyring + Reverse Detailed Balance)
# ---------------------------------------------------------------------------
def _interp_linear_T(val_298: float, val_353: float, temp_k: float) -> float:
    frac = (temp_k - 298.15) / (353.15 - 298.15)
    return val_298 + frac * (val_353 - val_298)


def build_rate_constants(
    inputs: dict[str, Any],
    temp_k: float,
    dg_formose_rd: float,
    dg_tar: float,
    *,
    mask_enabled: bool = True,
    hydration_dg_box_override: float | None = None,
    barrier_deltas: dict[str, float] | None = None,
    dg_rxn_deltas: dict[str, float] | None = None,
    ph: float = 7.0,
    oh_base_cat_model: dict[str, float] | None = None,
    use_verified_ts_overrides: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute (k_fwd, k_rev, K_eq_1M, meta) strictly satisfying detailed balance
    k_fwd / k_rev == K_eq_1M (with explicit [H2O]=55.5 M conversion for solvent steps).

    When `mask_enabled=False`, R1_hyd forward/reverse rates are set to 0.0 (all
    formaldehyde remains free CH2O) to quantify the exact Rung 3 hydration mask effect.
    """
    b_delta = barrier_deltas or {}
    t_delta = dg_rxn_deltas or {}
    v_ts = inputs["verified_ts"]
    v_dg = inputs["verified_valleys_dg_1m"]
    exp_dg = inputs["exploratory_dg_rxn_1m"]
    k_diff = k_diff_smoluchowski(temp_k)
    rt = R_KCAL * temp_k
    rt_ln_w = rt * math.log(WATER_M)

    # 1. R1_hyd — Rung 3 VERIFIED TS8_CH2O_3H2O_w2 (cluster pseudo-1st -> 2nd order explicit H2O)
    ts8 = v_ts["R1_hyd"]
    dg_dag_r1_cl = ts8["dG_dag_cluster_298K_kcal_mol"] + b_delta.get("R1_hyd", 0.0)
    # BUG-S3-01 fix: interpolate loaded Rung 3 verified TS8 dG_rxn_rrho across 298.15 K -> 353.15 K
    dg_rxn_298 = float(ts8["dG_rxn_cluster_298K_kcal_mol"])
    dg_rxn_353 = float(ts8["dG_rxn_cluster_353K_kcal_mol"])
    dg_rxn_r1_interp = _interp_linear_T(dg_rxn_298, dg_rxn_353, temp_k)
    dg_rxn_r1_cl = (
        hydration_dg_box_override
        if hydration_dg_box_override is not None
        else dg_rxn_r1_interp
    ) + t_delta.get("R1_hyd", 0.0)
    # Use Rung 3's exact Eckart kappa at 298.15 K; exact Wigner T-scaling away from 298.15 K
    if abs(temp_k - 298.15) < 1e-6:
        kappa_r1 = ts8["kappa_eckart_298K"]
    else:
        kappa_r1 = kappa_wigner(temp_k, ts8["imag_freq_cm1"])
    k1_r1_pseudo = k_eyring(dg_dag_r1_cl, temp_k, order=1, kappa=kappa_r1)
    # Explicit [H2O]=55.5 M mass-action conversion (zero double-counting!)
    dg_rxn_1m: dict[str, float] = {"R1_hyd": dg_rxn_r1_cl + rt_ln_w}

    # 2. Formose loop barriers (Curtin-Hammett matched: C2_enol +4.0 uphill, R3 aldol = rd - 4.0)
    dg_dag_map: dict[str, float] = {
        "R1_hyd": dg_dag_r1_cl,  # stored as pseudo-1st cluster barrier
        "R2_enol": dg_formose_rd,
        "R3_aldol1": max(10.0, dg_formose_rd - 4.0),
        "R4_aldol2": max(10.0, dg_formose_rd - 4.0),
        "R5_retro": dg_formose_rd,
        "R6_R08_w1": dg_tar + 4.0,
        "R7_R08_taut": dg_tar + 2.0,
        "R8_R11_strecker": max(12.0, dg_tar - 4.0),
        "R9_cannizzaro": dg_tar,
        "R10_mgx_tar": dg_tar,
        "R11_c5_tar": dg_tar,
    }

    if use_verified_ts_overrides:
        for rid, rec in v_ts.items():
            if rid != "R1_hyd" and "dG_dag_fwd_298K_kcal_mol" in rec:
                dg_dag_map[rid] = float(rec["dG_dag_fwd_298K_kcal_mol"])

    # Apply sensitivity perturbations
    for rid, d_val in b_delta.items():
        if rid != "R1_hyd":
            dg_dag_map[rid] += d_val

    # Reaction free energies (1 M standard state)
    for rid in ("R2_enol", "R3_aldol1", "R4_aldol2", "R5_retro", "R7_R08_taut", "R8_R11_strecker", "R10_mgx_tar", "R11_c5_tar"):
        dg_rxn_1m[rid] = exp_dg[rid] + t_delta.get(rid, 0.0)

    # Verified Rung 4 Sprint 2 valley thermodynamics (interpolated smoothly 298.15 -> 353.15 K)
    cann_v = v_dg["R9_cannizzaro"]
    hcn_v = v_dg["R6_R08_w1"]
    dg_rxn_1m["R9_cannizzaro"] = _interp_linear_T(
        cann_v["dG_1M_298K_kcal_mol"], cann_v["dG_1M_353K_kcal_mol"], temp_k
    ) + t_delta.get("R9_cannizzaro", 0.0)
    dg_rxn_1m["R6_R08_w1"] = _interp_linear_T(
        hcn_v["dG_1M_298K_kcal_mol"], hcn_v["dG_1M_353K_kcal_mol"], temp_k
    ) + t_delta.get("R6_R08_w1", 0.0)

    n_r = len(REACTIONS)
    k_fwd = np.zeros(n_r, dtype=np.float64)
    k_rev = np.zeros(n_r, dtype=np.float64)
    keq = np.zeros(n_r, dtype=np.float64)

    oh_m = oh_molarity(ph, temp_k)
    max_db_rel_err = 0.0

    for j, rxn in enumerate(REACTIONS):
        rid = rxn.rxn_id
        order_f = int(REACT_SUM[j])
        keq[j] = keq_1m(dg_rxn_1m[rid], temp_k)

        if rid == "R1_hyd":
            if not mask_enabled:
                k_fwd[j] = 0.0
                k_rev[j] = 0.0
                continue
            kf_raw = k1_r1_pseudo / WATER_M  # M^-1 s^-1 explicit H2O
            kf = apply_diff_cap(kf_raw, k_diff, order=2)
        elif rid == "R6_R08_w1":
            k1_act = k_eyring(dg_dag_map[rid], temp_k, order=1, kappa=1.0)
            kf = apply_diff_cap(k1_act / WATER_M, k_diff, order=2)
        elif rid == "R9_cannizzaro":
            k2_act = k_eyring(dg_dag_map[rid], temp_k, order=2, kappa=1.0)
            if oh_base_cat_model is not None and "dg_cann_OH" in oh_base_cat_model:
                # Alkaline Cannizzaro parallel channel: rate = k_OH * [OH-] * [CH2O]^2
                k_bi_oh = apply_diff_cap(
                    k_eyring(oh_base_cat_model["dg_cann_OH"], temp_k, order=3, kappa=1.0),
                    k_diff,
                    order=3,
                )
                k2_act = apply_diff_cap(k2_act, k_diff, order=2) + k_bi_oh * oh_m
            kf = apply_diff_cap(k2_act / WATER_M, k_diff, order=3)
        else:
            kf_act = k_eyring(dg_dag_map[rid], temp_k, order=order_f, kappa=1.0)
            if oh_base_cat_model is not None:
                # Optional pH-dependent general-base OH- catalytic channels (exploratory!)
                if rid in ("R2_enol", "R5_retro") and "dg_formose_OH" in oh_base_cat_model:
                    k_cat_bi = apply_diff_cap(
                        k_eyring(oh_base_cat_model["dg_formose_OH"], temp_k, order=2, kappa=1.0),
                        k_diff,
                        order=2,
                    )
                    kf_act = kf_act + k_cat_bi * oh_m
                elif rid in ("R3_aldol1", "R4_aldol2") and "dg_aldol_OH" in oh_base_cat_model:
                    k_cat_tri = apply_diff_cap(
                        k_eyring(oh_base_cat_model["dg_aldol_OH"], temp_k, order=3, kappa=1.0),
                        k_diff,
                        order=3,
                    )
                    kf_act = apply_diff_cap(kf_act, k_diff, order=2) + k_cat_tri * oh_m
                elif rid == "R11_c5_tar" and "dg_c5_OH" in oh_base_cat_model:
                    k_cat_tri = apply_diff_cap(
                        k_eyring(oh_base_cat_model["dg_c5_OH"], temp_k, order=3, kappa=1.0),
                        k_diff,
                        order=3,
                    )
                    kf_act = apply_diff_cap(kf_act, k_diff, order=2) + k_cat_tri * oh_m
            kf = apply_diff_cap(kf_act, k_diff, order=order_f)

        k_fwd[j] = kf
        k_rev[j] = kf / keq[j] if keq[j] > 0.0 else 0.0
        if kf > 0.0 and k_rev[j] > 0.0:
            rel_err = abs((k_fwd[j] / k_rev[j]) - keq[j]) / keq[j]
            max_db_rel_err = max(max_db_rel_err, rel_err)

    # Free [CH2O] equilibrium fraction at bulk [H2O]=55.5 M
    keq_hyd_eff = keq[RXN_IDX["R1_hyd"]] * WATER_M if mask_enabled else 0.0
    free_ch2o_frac = 1.0 / (1.0 + keq_hyd_eff)

    meta = {
        "temp_k": temp_k,
        "ph": ph,
        "pkw": pkw_water(temp_k),
        "eps_water_used": float(EPS_WATER_298K),
        "eps_water_physical_ref": water_dielectric_ref(temp_k),
        "oh_M": oh_m,
        "k_diff_M_inv_s_inv": k_diff,
        "kappa_r1_hyd": kappa_r1,
        "dg_rxn_r1_cluster_kcal_mol": dg_rxn_r1_cl,
        "free_ch2o_eq_fraction": free_ch2o_frac,
        "keq_hyd_eff_55p5M": keq_hyd_eff,
        "max_detailed_balance_rel_err": max_db_rel_err,
        "dg_rxn_1m_kcal_mol": dg_rxn_1m,
        "dg_dag_fwd_kcal_mol": dg_dag_map,
    }
    return k_fwd, k_rev, keq, meta


# ---------------------------------------------------------------------------
# ODE Simulation Engine (Batch & Chemostat CSTR, Stiff Radau)
# ---------------------------------------------------------------------------
def _make_rhs_and_fluxes(
    k_fwd: np.ndarray,
    k_rev: np.ndarray,
    dilution_s_inv: float = 0.0,
    y_feed: np.ndarray | None = None,
):
    kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7, kf8, kf9, kf10 = (float(x) for x in k_fwd)
    kr0, kr1, kr2, kr3, kr4, kr5, kr6, kr7, kr8, kr9, kr10 = (float(x) for x in k_rev)
    d_rate = float(dilution_s_inv)
    yf_list = [float(x) for x in y_feed] if (d_rate > 0.0 and y_feed is not None) else None
    n_s = 15

    def fluxes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y0 = float(y[0]) if y[0] > 0.0 else 0.0
        y1 = float(y[1]) if y[1] > 0.0 else 0.0
        y2 = float(y[2]) if y[2] > 0.0 else 0.0
        y3 = float(y[3]) if y[3] > 0.0 else 0.0
        y4 = float(y[4]) if y[4] > 0.0 else 0.0
        y5 = float(y[5]) if y[5] > 0.0 else 0.0
        y6 = float(y[6]) if y[6] > 0.0 else 0.0
        y7 = float(y[7]) if y[7] > 0.0 else 0.0
        y8 = float(y[8]) if y[8] > 0.0 else 0.0
        y9 = float(y[9]) if y[9] > 0.0 else 0.0
        y10 = float(y[10]) if y[10] > 0.0 else 0.0
        y11 = float(y[11]) if y[11] > 0.0 else 0.0
        y12 = float(y[12]) if y[12] > 0.0 else 0.0
        y13 = float(y[13]) if y[13] > 0.0 else 0.0
        y14 = float(y[14]) if y[14] > 0.0 else 0.0
        rf = np.array([
            kf0 * y0 * y2, kf1 * y3, kf2 * y4 * y0, kf3 * y5 * y0, kf4 * y6,
            kf5 * y7 * y2, kf6 * y8, kf7 * y0 * y7, kf8 * y0 * y0 * y2, kf9 * y5, kf10 * y6 * y0,
        ], dtype=np.float64)
        rr = np.array([
            kr0 * y1, kr1 * y4, kr2 * y5, kr3 * y6, kr4 * y3 * y3,
            kr5 * y8, kr6 * y9, kr7 * y10, kr8 * y11 * y12, kr9 * y13 * y2, kr10 * y14,
        ], dtype=np.float64)
        return rf, rr

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        y0 = float(y[0]) if y[0] > 0.0 else 0.0
        y1 = float(y[1]) if y[1] > 0.0 else 0.0
        y2 = float(y[2]) if y[2] > 0.0 else 0.0
        y3 = float(y[3]) if y[3] > 0.0 else 0.0
        y4 = float(y[4]) if y[4] > 0.0 else 0.0
        y5 = float(y[5]) if y[5] > 0.0 else 0.0
        y6 = float(y[6]) if y[6] > 0.0 else 0.0
        y7 = float(y[7]) if y[7] > 0.0 else 0.0
        y8 = float(y[8]) if y[8] > 0.0 else 0.0
        y9 = float(y[9]) if y[9] > 0.0 else 0.0
        y10 = float(y[10]) if y[10] > 0.0 else 0.0
        y11 = float(y[11]) if y[11] > 0.0 else 0.0
        y12 = float(y[12]) if y[12] > 0.0 else 0.0
        y13 = float(y[13]) if y[13] > 0.0 else 0.0
        y14 = float(y[14]) if y[14] > 0.0 else 0.0

        v0 = kf0 * y0 * y2 - kr0 * y1
        v1 = kf1 * y3 - kr1 * y4
        v2 = kf2 * y4 * y0 - kr2 * y5
        v3 = kf3 * y5 * y0 - kr3 * y6
        v4 = kf4 * y6 - kr4 * y3 * y3
        v5 = kf5 * y7 * y2 - kr5 * y8
        v6 = kf6 * y8 - kr6 * y9
        v7 = kf7 * y0 * y7 - kr7 * y10
        v8 = kf8 * y0 * y0 * y2 - kr8 * y11 * y12
        v9 = kf9 * y5 - kr9 * y13 * y2
        v10 = kf10 * y6 * y0 - kr10 * y14

        out = np.array([
            -v0 - v2 - v3 - v7 - 2.0 * v8 - v10,
            v0,
            -v0 - v5 - v8 + v9,
            -v1 + 2.0 * v4,
            v1 - v2,
            v2 - v3 - v9,
            v3 - v4 - v10,
            -v5 - v7,
            v5 - v6,
            v6,
            v7,
            v8,
            v8,
            v9,
            v10,
        ], dtype=np.float64)
        if yf_list is not None:
            for i in range(n_s):
                out[i] += d_rate * (yf_list[i] - float(y[i]))
        return out

    def jac(_t: float, y: np.ndarray) -> np.ndarray:
        y0 = float(y[0]) if y[0] > 0.0 else 0.0
        y1 = float(y[1]) if y[1] > 0.0 else 0.0
        y2 = float(y[2]) if y[2] > 0.0 else 0.0
        y3 = float(y[3]) if y[3] > 0.0 else 0.0
        y4 = float(y[4]) if y[4] > 0.0 else 0.0
        y5 = float(y[5]) if y[5] > 0.0 else 0.0
        y6 = float(y[6]) if y[6] > 0.0 else 0.0
        y7 = float(y[7]) if y[7] > 0.0 else 0.0
        y11 = float(y[11]) if y[11] > 0.0 else 0.0
        y12 = float(y[12]) if y[12] > 0.0 else 0.0
        y13 = float(y[13]) if y[13] > 0.0 else 0.0

        j = np.zeros((15, 15), dtype=np.float64)
        # v0: kf0*y0*y2 - kr0*y1 -> d0:-, d1:+, d2:-
        a = kf0 * y2 if y[0] > 0.0 else 0.0
        b = kf0 * y0 if y[2] > 0.0 else 0.0
        c = -kr0 if y[1] > 0.0 else 0.0
        j[0, 0] -= a; j[1, 0] += a; j[2, 0] -= a
        j[0, 2] -= b; j[1, 2] += b; j[2, 2] -= b
        j[0, 1] -= c; j[1, 1] += c; j[2, 1] -= c
        # v1: kf1*y3 - kr1*y4 -> d3:-, d4:+
        a = kf1 if y[3] > 0.0 else 0.0
        c = -kr1 if y[4] > 0.0 else 0.0
        j[3, 3] -= a; j[4, 3] += a
        j[3, 4] -= c; j[4, 4] += c
        # v2: kf2*y4*y0 - kr2*y5 -> d0:-, d4:-, d5:+
        a = kf2 * y0 if y[4] > 0.0 else 0.0
        b = kf2 * y4 if y[0] > 0.0 else 0.0
        c = -kr2 if y[5] > 0.0 else 0.0
        j[0, 4] -= a; j[4, 4] -= a; j[5, 4] += a
        j[0, 0] -= b; j[4, 0] -= b; j[5, 0] += b
        j[0, 5] -= c; j[4, 5] -= c; j[5, 5] += c
        # v3: kf3*y5*y0 - kr3*y6 -> d0:-, d5:-, d6:+
        a = kf3 * y0 if y[5] > 0.0 else 0.0
        b = kf3 * y5 if y[0] > 0.0 else 0.0
        c = -kr3 if y[6] > 0.0 else 0.0
        j[0, 5] -= a; j[5, 5] -= a; j[6, 5] += a
        j[0, 0] -= b; j[5, 0] -= b; j[6, 0] += b
        j[0, 6] -= c; j[5, 6] -= c; j[6, 6] += c
        # v4: kf4*y6 - kr4*y3^2 -> d6:-, d3:+2
        a = kf4 if y[6] > 0.0 else 0.0
        c = -2.0 * kr4 * y3 if y[3] > 0.0 else 0.0
        j[6, 6] -= a; j[3, 6] += 2.0 * a
        j[6, 3] -= c; j[3, 3] += 2.0 * c
        # v5: kf5*y7*y2 - kr5*y8 -> d7:-, d2:-, d8:+
        a = kf5 * y2 if y[7] > 0.0 else 0.0
        b = kf5 * y7 if y[2] > 0.0 else 0.0
        c = -kr5 if y[8] > 0.0 else 0.0
        j[7, 7] -= a; j[2, 7] -= a; j[8, 7] += a
        j[7, 2] -= b; j[2, 2] -= b; j[8, 2] += b
        j[7, 8] -= c; j[2, 8] -= c; j[8, 8] += c
        # v6: kf6*y8 - kr6*y9 -> d8:-, d9:+
        a = kf6 if y[8] > 0.0 else 0.0
        c = -kr6 if y[9] > 0.0 else 0.0
        j[8, 8] -= a; j[9, 8] += a
        j[8, 9] -= c; j[9, 9] += c
        # v7: kf7*y0*y7 - kr7*y10 -> d0:-, d7:-, d10:+
        a = kf7 * y7 if y[0] > 0.0 else 0.0
        b = kf7 * y0 if y[7] > 0.0 else 0.0
        c = -kr7 if y[10] > 0.0 else 0.0
        j[0, 0] -= a; j[7, 0] -= a; j[10, 0] += a
        j[0, 7] -= b; j[7, 7] -= b; j[10, 7] += b
        j[0, 10] -= c; j[7, 10] -= c; j[10, 10] += c
        # v8: kf8*y0^2*y2 - kr8*y11*y12 -> d0:-2, d2:-, d11:+, d12:+
        a = 2.0 * kf8 * y0 * y2 if y[0] > 0.0 else 0.0
        b = kf8 * y0 * y0 if y[2] > 0.0 else 0.0
        c = -kr8 * y12 if y[11] > 0.0 else 0.0
        d = -kr8 * y11 if y[12] > 0.0 else 0.0
        j[0, 0] -= 2.0 * a; j[2, 0] -= a; j[11, 0] += a; j[12, 0] += a
        j[0, 2] -= 2.0 * b; j[2, 2] -= b; j[11, 2] += b; j[12, 2] += b
        j[0, 11] -= 2.0 * c; j[2, 11] -= c; j[11, 11] += c; j[12, 11] += c
        j[0, 12] -= 2.0 * d; j[2, 12] -= d; j[11, 12] += d; j[12, 12] += d
        # v9: kf9*y5 - kr9*y13*y2 -> d5:-, d13:+, d2:+
        a = kf9 if y[5] > 0.0 else 0.0
        c = -kr9 * y2 if y[13] > 0.0 else 0.0
        d = -kr9 * y13 if y[2] > 0.0 else 0.0
        j[5, 5] -= a; j[13, 5] += a; j[2, 5] += a
        j[5, 13] -= c; j[13, 13] += c; j[2, 13] += c
        j[5, 2] -= d; j[13, 2] += d; j[2, 2] += d
        # v10: kf10*y6*y0 - kr10*y14 -> d6:-, d0:-, d14:+
        a = kf10 * y0 if y[6] > 0.0 else 0.0
        b = kf10 * y6 if y[0] > 0.0 else 0.0
        c = -kr10 if y[14] > 0.0 else 0.0
        j[6, 6] -= a; j[0, 6] -= a; j[14, 6] += a
        j[6, 0] -= b; j[0, 0] -= b; j[14, 0] += b
        j[6, 14] -= c; j[0, 14] -= c; j[14, 14] += c

        if d_rate > 0.0:
            for i in range(15):
                j[i, i] -= d_rate
        return j

    return rhs, jac, fluxes


def simulate_network(
    inputs: dict[str, Any],
    *,
    temp_k: float = 298.15,
    ph: float = 7.0,
    dg_formose_rd: float = 20.0,
    dg_tar: float = 26.0,
    ch2o_0: float = 0.1,
    c2_0: float = 1.0e-4,
    hcn_0: float = 0.0,
    dilution_s_inv: float = 0.0,
    t_end_s: float = 1.0e6,
    n_eval: int = 120,
    mask_enabled: bool = True,
    pre_equilibrate_ch2o: bool = True,
    hydration_dg_box_override: float | None = None,
    barrier_deltas: dict[str, float] | None = None,
    dg_rxn_deltas: dict[str, float] | None = None,
    oh_base_cat_model: dict[str, float] | None = None,
    store_trajectory: bool = False,
) -> dict[str, Any]:
    k_fwd, k_rev, _keq, meta = build_rate_constants(
        inputs,
        temp_k,
        dg_formose_rd,
        dg_tar,
        mask_enabled=mask_enabled,
        hydration_dg_box_override=hydration_dg_box_override,
        barrier_deltas=barrier_deltas,
        dg_rxn_deltas=dg_rxn_deltas,
        ph=ph,
        oh_base_cat_model=oh_base_cat_model,
    )

    y0 = np.zeros(len(SPECIES), dtype=np.float64)
    y0[IDX["H2O"]] = WATER_M
    y0[IDX["C2"]] = c2_0
    y0[IDX["HCN"]] = hcn_0
    if mask_enabled and pre_equilibrate_ch2o:
        f_free = meta["free_ch2o_eq_fraction"]
        ch2o_free = ch2o_0 * f_free
        ch2oh2 = ch2o_0 * (1.0 - f_free)
        y0[IDX["CH2O"]] = ch2o_free
        y0[IDX["CH2(OH)2"]] = ch2oh2
        # Conserve exact H2O stoichiometry of pre-hydration
        y0[IDX["H2O"]] = WATER_M - ch2oh2
    else:
        y0[IDX["CH2O"]] = ch2o_0

    y_feed = None
    if dilution_s_inv > 0.0:
        y_feed = np.zeros(len(SPECIES), dtype=np.float64)
        y_feed[IDX["H2O"]] = y0[IDX["H2O"]]
        y_feed[IDX["CH2O"]] = y0[IDX["CH2O"]]
        y_feed[IDX["CH2(OH)2"]] = y0[IDX["CH2(OH)2"]]
        y_feed[IDX["HCN"]] = hcn_0

    rhs, jac, fluxes = _make_rhs_and_fluxes(k_fwd, k_rev, dilution_s_inv, y_feed)

    # Log-spaced grid captures 145 ms hydration relaxation AND long-time replication/tar
    t_min = min(1.0e-4, t_end_s * 1.0e-8)
    t_eval = np.concatenate(([0.0], np.geomspace(t_min, t_end_s, n_eval - 1)))

    rtol_val = 1.0e-10 if dilution_s_inv > 0.0 else 1.0e-7
    atol_val = 1.0e-14 if dilution_s_inv > 0.0 else 1.0e-13
    sol = solve_ivp(
        rhs,
        (0.0, t_end_s),
        y0,
        method="Radau",
        jac=jac,
        t_eval=t_eval,
        rtol=rtol_val,
        atol=atol_val,
    )
    if not sol.success:
        raise RuntimeError(f"Radau integration failed: {sol.message}")

    y_mat = sol.y  # (15, n_t)
    t_arr = sol.t

    # Atom conservation audit
    e0 = ELEMENT_MATRIX @ y0
    e_t = ELEMENT_MATRIX @ y_mat
    if dilution_s_inv == 0.0:
        max_atom_drift = float(np.max(np.abs(e_t - e0[:, None])))
    else:
        e_feed = ELEMENT_MATRIX @ y_feed
        e_exact = e_feed[:, None] + (e0 - e_feed)[:, None] * np.exp(-dilution_s_inv * t_arr)[None, :]
        max_atom_drift = float(np.max(np.abs(e_t - e_exact)))

    # Key pools & replication gain G
    c2_tot = np.maximum(y_mat[IDX["C2"]] + y_mat[IDX["C2_enol"]], 0.0)
    p_pool = np.maximum(
        y_mat[IDX["C2"]] + y_mat[IDX["C2_enol"]] + y_mat[IDX["C3"]] + 2.0 * y_mat[IDX["C4"]],
        0.0,
    )
    ch2o_tot = np.maximum(y_mat[IDX["CH2O"]] + y_mat[IDX["CH2(OH)2"]], 0.0)

    r_birth = np.zeros(len(t_arr), dtype=np.float64)
    r_loss = np.zeros(len(t_arr), dtype=np.float64)
    r_food_drain = np.zeros(len(t_arr), dtype=np.float64)
    r_aldol = np.zeros(len(t_arr), dtype=np.float64)
    g_inst = np.zeros(len(t_arr), dtype=np.float64)

    for k in range(len(t_arr)):
        rf, rr = fluxes(y_mat[:, k])
        rnet = rf - rr
        # Actual 1->2 C2-splitting flux from C4 -> 2 C2
        r_birth[k] = max(0.0, rnet[RXN_IDX["R5_retro"]])
        r_aldol[k] = max(0.0, rnet[RXN_IDX["R3_aldol1"]])
        # Loss from replicator pool (MGX dehydration + 2*C5 over-condensation + washout)
        r_loss[k] = (
            max(0.0, rnet[RXN_IDX["R10_mgx_tar"]])
            + 2.0 * max(0.0, rnet[RXN_IDX["R11_c5_tar"]])
            + dilution_s_inv * p_pool[k]
        )
        # Food drain (2*Cannizzaro + Strecker)
        r_food_drain[k] = (
            2.0 * max(0.0, rnet[RXN_IDX["R9_cannizzaro"]])
            + max(0.0, rnet[RXN_IDX["R8_R11_strecker"]])
        )
        if r_loss[k] > 1.0e-30:
            g_inst[k] = r_birth[k] / r_loss[k]
        elif r_birth[k] > 1.0e-30:
            g_inst[k] = 1.0e12
        else:
            g_inst[k] = 0.0

    # Peak gain evaluated only where active copying exists (> 1% of initial seed rate scale)
    c2_max = float(np.max(c2_tot))
    p_max = float(np.max(p_pool))
    doublings_c2 = math.log2(max(c2_max / c2_0, 1.0e-30))
    doublings_p = math.log2(max(p_max / c2_0, 1.0e-30))

    # Active copying window for meaningful G_peak (requires non-negligible birth flux)
    birth_cum = float(np.trapezoid(r_birth, t_arr))
    loss_cum = float(np.trapezoid(r_loss, t_arr))
    food_drain_cum = float(np.trapezoid(r_food_drain, t_arr))
    g_integrated = birth_cum / loss_cum if loss_cum > 1.0e-30 else (1.0e12 if birth_cum > 1.0e-30 else 0.0)
    active_mask = r_birth > (c2_0 / max(t_end_s, 1.0)) * 1.0e-3
    g_peak = float(np.max(g_inst[active_mask])) if np.any(active_mask) else 0.0
    g_final = float(g_inst[-1])

    # Time to first doubling of C2_tot
    idx_dbl = np.where(c2_tot >= 2.0 * c2_0)[0]
    t_double_s = float(t_arr[idx_dbl[0]]) if len(idx_dbl) > 0 else None

    # Final carbon accounting (% of initial non-water carbon)
    y_end = np.maximum(y_mat[:, -1], 0.0)
    c_init = float(ELEMENT_MATRIX[0] @ y0)
    c_fracs = {
        "CH2O_free_and_hyd": float((y_end[IDX["CH2O"]] + y_end[IDX["CH2(OH)2"]]) / c_init),
        "replicator_sugars_C2_to_C4": float(
            (2.0 * (y_end[IDX["C2"]] + y_end[IDX["C2_enol"]]) + 3.0 * y_end[IDX["C3"]] + 4.0 * y_end[IDX["C4"]]) / c_init
        ),
        "cannizzaro_HCOOH_CH3OH": float((y_end[IDX["HCOOH"]] + y_end[IDX["CH3OH"]]) / c_init),
        "mgx_tar": float((3.0 * y_end[IDX["MGX"]]) / c_init),
        "c5_tar": float((5.0 * y_end[IDX["C5_tar"]]) / c_init),
        "hcn_hydrolysis_and_strecker": float(
            (y_end[IDX["HCN"]] + y_end[IDX["HN_CHOH"]] + y_end[IDX["HCONH2"]] + 2.0 * y_end[IDX["HOCH2CN"]]) / c_init
        ),
    }

    food_consumed_frac = 1.0 - float(ch2o_tot[-1] / ch2o_0)
    s_food_cum = float(np.trapezoid(r_aldol, t_arr)) / max(food_drain_cum, 1.0e-30)

    # Initial regime classification (unmasked comparison done separately for hydration_stall_zone)
    if dilution_s_inv > 0.0:
        # Sustained chemostat survival requires P_end >= P_0 and active steady-state copying
        life_ok = (p_pool[-1] >= 1.5 * c2_0) and (g_final >= 0.99 or doublings_c2 >= 1.0)
        regime = "life_zone" if life_ok else "washout_zone"
    else:
        if g_peak > 1.0 and doublings_c2 >= 1.0:
            regime = "life_zone"
        elif food_consumed_frac < 0.05 and doublings_c2 < 1.0:
            regime = "washout_zone"  # stalled past horizon (slower than 1e6 s ambient window)
        else:
            regime = "tar_death_zone"

    out: dict[str, Any] = {
        "regime": regime,
        "temp_k": temp_k,
        "ph": ph,
        "dg_formose_rd": dg_formose_rd,
        "dg_tar": dg_tar,
        "ch2o_0": ch2o_0,
        "c2_0": c2_0,
        "hcn_0": hcn_0,
        "dilution_s_inv": dilution_s_inv,
        "mask_enabled": mask_enabled,
        "free_ch2o_eq_fraction": meta["free_ch2o_eq_fraction"],
        "max_atom_drift": max_atom_drift,
        "max_detailed_balance_rel_err": meta["max_detailed_balance_rel_err"],
        "g_peak": min(g_peak, 1.0e9),
        "g_integrated": min(g_integrated, 1.0e9),
        "g_final": min(g_final, 1.0e9),
        "doublings_c2": doublings_c2,
        "doublings_p_pool": doublings_p,
        "c2_max_M": c2_max,
        "c2_end_M": float(c2_tot[-1]),
        "p_end_M": float(p_pool[-1]),
        "t_double_s": t_double_s,
        "food_consumed_frac": food_consumed_frac,
        "food_selectivity_aldol_over_drain": min(s_food_cum, 1.0e9),
        "final_carbon_fractions": c_fracs,
    }
    if store_trajectory:
        out["trajectory"] = {
            "t_s": [round(float(v), 6) if v < 1.0 else float(f"{v:.6e}") for v in t_arr],
            "species": {
                sp: [float(f"{max(float(v), 0.0):.6e}") for v in y_mat[IDX[sp]]]
                for sp in SPECIES
            },
            "derived": {
                "C2_tot_M": [float(f"{float(v):.6e}") for v in c2_tot],
                "P_backbone_M": [float(f"{float(v):.6e}") for v in p_pool],
                "CH2O_total_M": [float(f"{float(v):.6e}") for v in ch2o_tot],
                "r_birth_M_s": [float(f"{float(v):.6e}") for v in r_birth],
                "r_loss_M_s": [float(f"{float(v):.6e}") for v in r_loss],
                "r_food_drain_M_s": [float(f"{float(v):.6e}") for v in r_food_drain],
                "G_inst": [float(f"{min(float(v), 1.0e9):.6e}") for v in g_inst],
            },
        }
    return out


# ---------------------------------------------------------------------------
# Phase Diagram, Bisection Ceiling, pH/T, Concentration, Chemostat, Tornado
# ---------------------------------------------------------------------------
def run_phase_grid(
    inputs: dict[str, Any],
    *,
    temp_k: float,
    hcn_0: float,
    ch2o_0: float = 0.1,
    c2_0: float = 1.0e-4,
    ph: float = 7.0,
    t_end_s: float = 1.0e6,
    dg_formose_vals: list[float],
    dg_tar_vals: list[float],
) -> dict[str, Any]:
    grid = []
    counts = {"life_zone": 0, "tar_death_zone": 0, "hydration_stall_zone": 0, "washout_zone": 0}
    max_drift = 0.0

    for d_f in dg_formose_vals:
        row = []
        for d_t in dg_tar_vals:
            res_m = simulate_network(
                inputs,
                temp_k=temp_k,
                ph=ph,
                dg_formose_rd=d_f,
                dg_tar=d_t,
                ch2o_0=ch2o_0,
                c2_0=c2_0,
                hcn_0=hcn_0,
                t_end_s=t_end_s,
                n_eval=55,
                mask_enabled=True,
            )
            regime = res_m["regime"]
            # Check counterfactual unmasked CH2O to isolate hydration-mask kills cleanly
            if regime != "life_zone":
                res_u = simulate_network(
                    inputs,
                    temp_k=temp_k,
                    ph=ph,
                    dg_formose_rd=d_f,
                    dg_tar=d_t,
                    ch2o_0=ch2o_0,
                    c2_0=c2_0,
                    hcn_0=hcn_0,
                    t_end_s=t_end_s,
                    n_eval=55,
                    mask_enabled=False,
                )
                if res_u["regime"] == "life_zone":
                    regime = "hydration_stall_zone"
            counts[regime] += 1
            max_drift = max(max_drift, res_m["max_atom_drift"])
            row.append(
                {
                    "dg_formose_rd": d_f,
                    "dg_tar": d_t,
                    "regime": regime,
                    "g_peak": round(res_m["g_peak"], 4) if res_m["g_peak"] < 1e6 else res_m["g_peak"],
                    "doublings_c2": round(res_m["doublings_c2"], 4),
                    "t_double_s": res_m["t_double_s"],
                    "food_consumed_frac": round(res_m["food_consumed_frac"], 4),
                }
            )
        grid.append(row)

    return {
        "temp_k": temp_k,
        "ph": ph,
        "ch2o_0": ch2o_0,
        "c2_0": c2_0,
        "hcn_0": hcn_0,
        "t_end_s": t_end_s,
        "dg_formose_vals": dg_formose_vals,
        "dg_tar_vals": dg_tar_vals,
        "zone_counts": counts,
        "max_atom_drift": max_drift,
        "grid": grid,
    }


def bisect_critical_ceiling(
    inputs: dict[str, Any],
    *,
    temp_k: float,
    dg_tar: float,
    mask_enabled: bool,
    ch2o_0: float = 0.1,
    c2_0: float = 1.0e-4,
    hcn_0: float = 0.0,
    t_end_s: float = 1.0e6,
) -> float | None:
    """Find max dG‡_formose_rd yielding G_peak > 1.0 AND doublings_C2 >= 1.0."""
    lo, hi = 12.0, 34.0
    ok_lo = simulate_network(
        inputs,
        temp_k=temp_k,
        dg_formose_rd=lo,
        dg_tar=dg_tar,
        ch2o_0=ch2o_0,
        c2_0=c2_0,
        hcn_0=hcn_0,
        t_end_s=t_end_s,
        n_eval=60,
        mask_enabled=mask_enabled,
    )["regime"] == "life_zone"
    if not ok_lo:
        return None
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        ok = simulate_network(
            inputs,
            temp_k=temp_k,
            dg_formose_rd=mid,
            dg_tar=dg_tar,
            ch2o_0=ch2o_0,
            c2_0=c2_0,
            hcn_0=hcn_0,
            t_end_s=t_end_s,
            n_eval=60,
            mask_enabled=mask_enabled,
        )["regime"] == "life_zone"
        if ok:
            lo = mid
        else:
            hi = mid
    return round(lo, 3)


def run_sensitivity_tornado(inputs: dict[str, Any]) -> dict[str, Any]:
    """
    Eigen-like sensitivity tornado: independently perturb each reaction's
    activation barrier (+/-2.0 kcal/mol) and key reaction dG_rxn (+/-2.0 kcal/mol).
    """
    base_kw = dict(
        temp_k=298.15,
        ph=7.0,
        dg_formose_rd=19.0,
        dg_tar=25.0,
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.01,
        t_end_s=1.0e6,
        n_eval=80,
        mask_enabled=True,
    )
    base = simulate_network(inputs, **base_kw)
    base_log_g = math.log10(max(base["g_integrated"], 1.0e-12))
    base_dbl = base["doublings_c2"]

    entries = []
    for rxn in REACTIONS:
        rid = rxn.rxn_id
        lo_res = simulate_network(inputs, barrier_deltas={rid: -2.0}, **base_kw)
        hi_res = simulate_network(inputs, barrier_deltas={rid: +2.0}, **base_kw)
        lo_log_g = math.log10(max(lo_res["g_integrated"], 1.0e-12))
        hi_log_g = math.log10(max(hi_res["g_integrated"], 1.0e-12))
        entries.append(
            {
                "parameter": f"dG_dag:{rid}",
                "kind": "barrier",
                "equation": rxn.equation,
                "perturbation_kcal_mol": 2.0,
                "d_log10_G_minus2": round(lo_log_g - base_log_g, 4),
                "d_log10_G_plus2": round(hi_log_g - base_log_g, 4),
                "d_doublings_minus2": round(lo_res["doublings_c2"] - base_dbl, 4),
                "d_doublings_plus2": round(hi_res["doublings_c2"] - base_dbl, 4),
                "swing_log10_G": round(abs(hi_log_g - lo_log_g), 4),
                "swing_doublings": round(abs(hi_res["doublings_c2"] - lo_res["doublings_c2"]), 4),
            }
        )

    for rid in ("R1_hyd", "R2_enol", "R9_cannizzaro", "R10_mgx_tar"):
        lo_res = simulate_network(inputs, dg_rxn_deltas={rid: -2.0}, **base_kw)
        hi_res = simulate_network(inputs, dg_rxn_deltas={rid: +2.0}, **base_kw)
        lo_log_g = math.log10(max(lo_res["g_integrated"], 1.0e-12))
        hi_log_g = math.log10(max(hi_res["g_integrated"], 1.0e-12))
        entries.append(
            {
                "parameter": f"dG_rxn:{rid}",
                "kind": "thermodynamics",
                "equation": REACTIONS[RXN_IDX[rid]].equation,
                "perturbation_kcal_mol": 2.0,
                "d_log10_G_minus2": round(lo_log_g - base_log_g, 4),
                "d_log10_G_plus2": round(hi_log_g - base_log_g, 4),
                "d_doublings_minus2": round(lo_res["doublings_c2"] - base_dbl, 4),
                "d_doublings_plus2": round(hi_res["doublings_c2"] - base_dbl, 4),
                "swing_log10_G": round(abs(hi_log_g - lo_log_g), 4),
                "swing_doublings": round(abs(hi_res["doublings_c2"] - lo_res["doublings_c2"]), 4),
            }
        )

    entries.sort(key=lambda x: (x["swing_doublings"], x["swing_log10_G"]), reverse=True)
    return {
        "baseline": {
            "dg_formose_rd": base_kw["dg_formose_rd"],
            "dg_tar": base_kw["dg_tar"],
            "temp_k": base_kw["temp_k"],
            "ch2o_0": base_kw["ch2o_0"],
            "c2_0": base_kw["c2_0"],
            "hcn_0": base_kw["hcn_0"],
            "g_peak": round(base["g_peak"], 4),
            "g_integrated": round(base["g_integrated"], 4),
            "doublings_c2": round(base["doublings_c2"], 4),
            "regime": base["regime"],
        },
        "ranked_sensitivities": entries,
    }


def run_all(repo_root: Path, recompute: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    inputs = load_verified_inputs(repo_root)

    # Self-checks: Rung 3 TS8 exact half-life & detailed balance
    kf0, kr0, keq0, meta_298 = build_rate_constants(inputs, 298.15, 20.0, 26.0, mask_enabled=True)
    _, _, _, meta_353 = build_rate_constants(inputs, 353.15, 20.0, 26.0, mask_enabled=True)
    t_half_ts8_check = math.log(2.0) / (kf0[RXN_IDX["R1_hyd"]] * WATER_M)
    t_half_scorecard = inputs["verified_ts"]["R1_hyd"]["half_life_298K_s_scorecard"]
    rel_t_half_err = abs(t_half_ts8_check - t_half_scorecard) / t_half_scorecard
    # Note: Rung 3 scorecard rounds dG‡ to 4 decimals (16.9461 -> +/-8.4e-5 rel) and kappa to 3 decimals (2.022 -> +/-2.5e-4 rel).
    assert rel_t_half_err < 5.0e-4, f"TS8 half-life mismatch: {t_half_ts8_check} vs {t_half_scorecard}"
    assert meta_298["max_detailed_balance_rel_err"] < 1.0e-12
    assert meta_353["max_detailed_balance_rel_err"] < 1.0e-12

    # Analytical CSTR mass-balance self-test
    cstr_check = simulate_network(
        inputs,
        temp_k=298.15,
        dg_formose_rd=18.0,
        dg_tar=26.0,
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.01,
        dilution_s_inv=1.0e-5,
        t_end_s=2.0e5,
        n_eval=50,
    )
    assert cstr_check["max_atom_drift"] < 1.0e-11, f"CSTR drift {cstr_check['max_atom_drift']}"

    # 1. Hydration equilibrium audit across Rung 3 models
    ts8_rec = inputs["verified_ts"]["R1_hyd"]
    dg_rxn_298_val = float(ts8_rec["dG_rxn_cluster_298K_kcal_mol"])
    dg_rxn_353_val = float(ts8_rec["dG_rxn_cluster_353K_kcal_mol"])
    frozen_353_free_frac = 1.0 / (1.0 + math.exp(-dg_rxn_298_val / (R_KCAL * 353.15)))
    hydration_audit = {
        "ts8_t_half_298K_s_recomputed": round(t_half_ts8_check, 8),
        "ts8_t_half_298K_s_rung3_scorecard": t_half_scorecard,
        "ts8_t_half_rel_err": rel_t_half_err,
        "dG_rxn_TS8_298K_kcal_mol": dg_rxn_298_val,
        "dG_rxn_TS8_353K_kcal_mol": dg_rxn_353_val,
        "source_353K": ts8_rec["source_file_353K"],
        "dG_dag_TS8_298K_used_kcal_mol": float(ts8_rec["dG_dag_cluster_298K_kcal_mol"]),
        "dG_dag_TS8_353K_disclosure_kcal_mol": float(ts8_rec["dG_dag_cluster_353K_disclosure_kcal_mol"]),
        "free_CH2O_fraction_TS8_298K": meta_298["free_ch2o_eq_fraction"],
        "free_CH2O_fraction_TS8_353K": meta_353["free_ch2o_eq_fraction"],
        "frozen_298K_dG_rxn_at_353K_free_CH2O_fraction": frozen_353_free_frac,
        "ratio_353K_true_over_frozen_298K": meta_353["free_ch2o_eq_fraction"] / frozen_353_free_frac,
        "eps_water_used_353K": float(EPS_WATER_298K),
        "eps_water_physical_ref_353K": water_dielectric_ref(353.15),
        "models_298K": inputs["hydration_sensitivity"],
        "sensitivity_note": (
            f"TS8 cluster dG_rxn={dg_rxn_298_val:.4f} kcal/mol at 298.15 K leaves "
            f"{meta_298['free_ch2o_eq_fraction']*100:.4f}% free CH2O (99.91% masked); "
            f"loaded Rung 3 dG_rxn_rrho(353.15 K)={dg_rxn_353_val:.4f} kcal/mol leaves "
            f"{meta_353['free_ch2o_eq_fraction']*100:.4f}% free CH2O "
            f"({meta_353['free_ch2o_eq_fraction']/frozen_353_free_frac:.2f}x higher than freezing 298.15 K dG_rxn -> "
            f"{frozen_353_free_frac*100:.4f}%). "
            "R10 separated-monomer CCSD(T)/CBS IEF-PCM (-0.207 kcal/mol) leaves ~41.4% free CH2O."
        ),
    }

    # 2. Phase diagram grids (11 x 11)
    dg_f_grid = [float(x) for x in range(12, 34, 2)]  # [12..32]
    dg_t_grid = [float(x) for x in range(16, 38, 2)]  # [16..36]
    phase_298_pure = run_phase_grid(
        inputs, temp_k=298.15, hcn_0=0.0, dg_formose_vals=dg_f_grid, dg_tar_vals=dg_t_grid
    )
    phase_353_pure = run_phase_grid(
        inputs, temp_k=353.15, hcn_0=0.0, dg_formose_vals=dg_f_grid, dg_tar_vals=dg_t_grid
    )
    phase_298_hcn = run_phase_grid(
        inputs, temp_k=298.15, hcn_0=0.05, dg_formose_vals=dg_f_grid, dg_tar_vals=dg_t_grid
    )

    # 3. Critical barrier ceiling dG‡_max (masked vs unmasked!)
    ceilings = []
    for temp_k in (298.15, 353.15):
        for dg_tar in (24.0, 28.0, 32.0):
            for hcn_0 in (0.0, 0.05):
                c_m = bisect_critical_ceiling(
                    inputs, temp_k=temp_k, dg_tar=dg_tar, hcn_0=hcn_0, mask_enabled=True
                )
                c_u = bisect_critical_ceiling(
                    inputs, temp_k=temp_k, dg_tar=dg_tar, hcn_0=hcn_0, mask_enabled=False
                )
                ceilings.append(
                    {
                        "temp_k": temp_k,
                        "dg_tar": dg_tar,
                        "hcn_0": hcn_0,
                        "dg_formose_max_masked": c_m,
                        "dg_formose_max_unmasked": c_u,
                        "hydration_penalty_kcal_mol": (
                            round(c_u - c_m, 3) if (c_m is not None and c_u is not None) else None
                        ),
                    }
                )

    # 4. pH x Temperature scan (explicit OH- general-base catalysis vs alkaline Cannizzaro)
    # Exploratory assumption disclosed explicitly: neutral formose=26, neutral Cannizzaro=28;
    # OH- catalyzed pathways at dg_formose_OH=14.0, dg_aldol_OH=12.0, dg_cann_OH=16.0, dg_c5_OH=14.0.
    oh_model = {
        "dg_formose_OH": 14.0,
        "dg_aldol_OH": 12.0,
        "dg_cann_OH": 16.0,
        "dg_c5_OH": 14.0,
    }
    ph_temp_scan = []
    for temp_k in (298.15, 353.15):
        for ph in (7.0, 8.0, 9.0, 10.0):
            res_ph = simulate_network(
                inputs,
                temp_k=temp_k,
                ph=ph,
                dg_formose_rd=26.0,
                dg_tar=28.0,
                ch2o_0=0.1,
                c2_0=1.0e-4,
                hcn_0=0.0,
                t_end_s=1.0e6,
                n_eval=80,
                oh_base_cat_model=oh_model,
            )
            ph_temp_scan.append(
                {
                    "temp_k": temp_k,
                    "ph": ph,
                    "pkw": round(pkw_water(temp_k), 3),
                    "oh_M": oh_molarity(ph, temp_k),
                    "regime": res_ph["regime"],
                    "g_peak": round(res_ph["g_peak"], 4),
                    "doublings_c2": round(res_ph["doublings_c2"], 4),
                    "t_double_s": res_ph["t_double_s"],
                    "cannizzaro_carbon_frac": round(res_ph["final_carbon_fractions"]["cannizzaro_HCOOH_CH3OH"], 4),
                }
            )

    # 5. Feedstock [CH2O]_0 x [HCN]_0 scan
    conc_scan = []
    for ch2o_0 in (0.001, 0.01, 0.1, 0.5, 1.0):
        for hcn_0 in (0.0, 0.001, 0.01, 0.05, 0.1):
            res_c = simulate_network(
                inputs,
                temp_k=298.15,
                ph=7.0,
                dg_formose_rd=19.0,
                dg_tar=25.0,
                ch2o_0=ch2o_0,
                c2_0=1.0e-4,
                hcn_0=hcn_0,
                t_end_s=1.0e6,
                n_eval=70,
            )
            conc_scan.append(
                {
                    "ch2o_0": ch2o_0,
                    "hcn_0": hcn_0,
                    "regime": res_c["regime"],
                    "g_peak": round(res_c["g_peak"], 4),
                    "doublings_c2": round(res_c["doublings_c2"], 4),
                    "t_double_s": res_c["t_double_s"],
                    "strecker_hcn_frac": round(res_c["final_carbon_fractions"]["hcn_hydrolysis_and_strecker"], 4),
                }
            )

    # 6. Chemostat washout sweep (D_crit discovery for Rung 4 -> Rung 5 bubble wall!)
    washout_sweep = []
    d_vals = [float(x) for x in np.geomspace(1.0e-9, 1.0e1, 21)]
    d_crit = None
    for d_rate in d_vals:
        t_h = max(10.0, min(1.0e8, 8.0 / d_rate))
        res_d = simulate_network(
            inputs,
            temp_k=298.15,
            ph=7.0,
            dg_formose_rd=18.0,
            dg_tar=26.0,
            ch2o_0=0.1,
            c2_0=1.0e-4,
            hcn_0=0.0,
            dilution_s_inv=d_rate,
            t_end_s=t_h,
            n_eval=70,
        )
        assert res_d["max_atom_drift"] < 1.0e-11
        if res_d["regime"] == "life_zone":
            d_crit = d_rate
        washout_sweep.append(
            {
                "dilution_s_inv": d_rate,
                "residence_time_s": 1.0 / d_rate,
                "regime": res_d["regime"],
                "g_final": round(res_d["g_final"], 4),
                "p_end_M": res_d["p_end_M"],
                "c2_end_M": res_d["c2_end_M"],
                "doublings_c2": round(res_d["doublings_c2"], 4),
            }
        )

    # 7. Eigen-like sensitivity tornado
    tornado = run_sensitivity_tornado(inputs)

    # 8. Three representative trajectory regimes (for toy HTML + research-visuals)
    traj_life = simulate_network(
        inputs,
        temp_k=298.15,
        ph=7.0,
        dg_formose_rd=18.0,
        dg_tar=26.0,
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.005,
        t_end_s=1.0e6,
        n_eval=140,
        mask_enabled=True,
        store_trajectory=True,
    )
    traj_tar = simulate_network(
        inputs,
        temp_k=298.15,
        ph=7.0,
        dg_formose_rd=22.0,
        dg_tar=22.0,
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.05,
        t_end_s=1.0e6,
        n_eval=140,
        mask_enabled=True,
        store_trajectory=True,
    )
    # Pick a clean hydration-mask flip pair directly from phase_298_pure!
    flip_pair = None
    for row in phase_298_pure["grid"]:
        for cell in row:
            if cell["regime"] == "hydration_stall_zone":
                flip_pair = (cell["dg_formose_rd"], cell["dg_tar"])
                break
        if flip_pair:
            break
    if flip_pair is None:
        flip_pair = (20.0, 22.0)

    traj_hyd_masked = simulate_network(
        inputs,
        temp_k=298.15,
        ph=7.0,
        dg_formose_rd=flip_pair[0],
        dg_tar=flip_pair[1],
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.0,
        t_end_s=1.0e6,
        n_eval=140,
        mask_enabled=True,
        store_trajectory=True,
    )
    traj_hyd_unmasked = simulate_network(
        inputs,
        temp_k=298.15,
        ph=7.0,
        dg_formose_rd=flip_pair[0],
        dg_tar=flip_pair[1],
        ch2o_0=0.1,
        c2_0=1.0e-4,
        hcn_0=0.0,
        t_end_s=1.0e6,
        n_eval=140,
        mask_enabled=False,
        store_trajectory=True,
    )

    # Also evaluate locked Exit Gate strictly when all barriers are PySCF IRC-verified
    exit_gate_eval = None
    if inputs["exit_gate_eligible"]:
        eg_res = simulate_network(
            inputs,
            temp_k=298.15,
            ph=7.0,
            ch2o_0=0.1,
            c2_0=1.0e-4,
            hcn_0=0.0,
            t_end_s=1.0e6,
            n_eval=120,
            mask_enabled=True,
        )
        # Re-run using exact verified TS overrides
        kf_v, kr_v, _, meta_v = build_rate_constants(
            inputs, 298.15, 20.0, 26.0, use_verified_ts_overrides=True
        )
        exit_gate_eval = {
            "eligible": True,
            "verified_barriers_used": meta_v["dg_dag_fwd_kcal_mol"],
            "note": "Recompute detected all 11 verified IRC barriers; inspect standalone verified run before setting PASS.",
        }
    else:
        exit_gate_eval = {
            "eligible": False,
            "passed": False,
            "reason": (
                f"Only {inputs['n_verified_barriers']}/{inputs['n_total_reactions']} network reactions "
                "carry PySCF IRC-verified DFT transition states (R1_hyd = Rung 3 TS8). "
                "Formose & competing tar barriers remain EXPLORATORY_PARAMETRIC_SWEEP."
            ),
        }

    # Global max atom drift across all checks
    all_drifts = [
        phase_298_pure["max_atom_drift"],
        phase_353_pure["max_atom_drift"],
        phase_298_hcn["max_atom_drift"],
        cstr_check["max_atom_drift"],
        traj_life["max_atom_drift"],
        traj_tar["max_atom_drift"],
        traj_hyd_masked["max_atom_drift"],
        traj_hyd_unmasked["max_atom_drift"],
    ]
    global_max_drift = max(all_drifts)
    assert global_max_drift < 1.0e-11, f"Atom conservation violated: {global_max_drift}"

    runtime_s = time.perf_counter() - t0

    return {
        "schema_version": "1.0",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "sprint": 3,
        "cycle_id": inputs["rubric"]["cycle_id"],
        "expert_id": "minimal_cell_biophysicist",
        "mode": "recompute" if recompute else "sprint3_exploratory_sweep",
        "overall_run_mode": inputs["overall_run_mode"],
        "exit_gate_evaluation": exit_gate_eval,
        "runtime_seconds": round(runtime_s, 3),
        "zero_fitted_biological_rate_constants": True,
        "zero_toy_A_plus_B_to_2A": True,
        "zero_pyscf_cpu_used": True,
        "ode_method": "scipy.integrate.solve_ivp(method='Radau'; batch rtol=1e-7, atol=1e-13; CSTR rtol=1e-10, atol=1e-14)",
        "species": [
            {"index": i, "name": sp, "atoms_CHON": [int(x) for x in ELEMENT_MATRIX[:, i]]}
            for i, sp in enumerate(SPECIES)
        ],
        "reactions_provenance": inputs["provenance"],
        "scanned_r4_files": inputs["scanned_r4_files"],
        "verified_valleys_dg_1m": inputs["verified_valleys_dg_1m"],
        "conservation_and_physics_checks": {
            "stoichiometric_element_matrix_max_err": 0.0,
            "global_max_atom_drift_batch_and_cstr_M": global_max_drift,
            "atom_drift_below_1e_11": bool(global_max_drift < 1.0e-11),
            "detailed_balance_max_rel_err_298K": meta_298["max_detailed_balance_rel_err"],
            "detailed_balance_max_rel_err_353K": meta_353["max_detailed_balance_rel_err"],
            "ts8_t_half_298K_rel_err": rel_t_half_err,
            "cstr_analytical_conservation_test_drift_M": cstr_check["max_atom_drift"],
            "pKw_298K": meta_298["pkw"],
            "pKw_353K": meta_353["pkw"],
            "eps_water_used_353K": meta_353["eps_water_used"],
            "eps_water_physical_ref_353K": meta_353["eps_water_physical_ref"],
        },
        "declared_assumptions": [
            "All 10 non-TS8 reactions lack IRC-verified Rung 4 DFT TS barriers; they are swept parametrically and strictly labeled EXPLORATORY_PARAMETRIC_SWEEP.",
            "C3 (glyceraldehyde/DHA) and C4 (erythrose/erythrulose) are lumped sugar pools; C3->C4 aldol lumps C3 enolization into one effective step.",
            "Formose & tar valley dG_1M values lacking Sprint 2 PySCF valleys use explicitly disclosed exploratory estimates yielding net 2 CH2O -> C2 dG_1M = -18.0 kcal/mol.",
            "BUG-S3-01 fix: R1_hyd TS8 cluster dG_rxn_rrho is loaded directly from Rung 3 scorecard.json (298.15 K: -4.1356 kcal/mol, 0.0929% free CH2O) and sprint2_water_bridges_and_ccsdt.json (353.15 K: -3.5556 kcal/mol, 0.6265% free CH2O, 2.28x higher than freezing 298.15 K -> 0.2751%) and linearly interpolated across T.",
            "Continuum dielectric eps=78.4 (298.15 K water) is reused from Rung 3/4 IEF-PCM inputs at 353.15 K vs physical liquid-water reference quantum_core.water_dielectric_ref(353.15)=60.9 (disclosure only; PCM calculations not re-run at eps=60.9).",
            "R1_hyd reuses TS8 298.15 K cluster barrier dG_dag=16.9461 kcal/mol at 353.15 K (Rung 3 353.15 K dG_dag_fwd_rrho=17.9469 kcal/mol disclosed; hydration stays rapidly pre-equilibrated at both T).",
            "R9_cannizzaro uses Sprint 2 def2-TZVP dG_1M = -16.8669 kcal/mol (298.15 K) and -15.4815 kcal/mol (353.15 K); NOTE-R4-01 all-TZVPD offset (+0.8142 kcal/mol) disclosed.",
            "R1_hyd converts Rung 3 TS8 cluster pseudo-1st-order rate & T-interpolated dG_rxn (-4.1356 kcal/mol at 298.15 K, -3.5556 kcal/mol at 353.15 K) to explicit [H2O]=55.5 M 2nd-order mass action with zero double-counting.",
            "pKw(T) delegated to quantum_core.water_pkw (298.15 K=14.00, 353.15 K=12.60); Smoluchowski k_diff delegated to quantum_core.water_diffusion_k_bimol (7.0e9 -> 8.2913e9 M^-1 s^-1, ignoring viscosity drop).",
            "pH x T scan uses exploratory OH- general-base barriers (formose=14, aldol=12, Cannizzaro=16, C5=14 kcal/mol) with diffusion cap; NOT yet PySCF-verified.",
            "Batch replicator gain G_inst = r_net(C4 -> 2 C2) / (r_net(MGX) + 2*r_net(C5) + D*P_backbone); food drains (Cannizzaro, Strecker) enter via CH2O depletion & doublings_C2 >= 1.0.",
        ],
        "hydration_mask_audit": hydration_audit,
        "critical_barrier_ceilings": ceilings,
        "phase_diagrams": {
            "298K_pH7_pure_formose": phase_298_pure,
            "353K_pH7_pure_formose": phase_353_pure,
            "298K_pH7_with_50mM_HCN": phase_298_hcn,
        },
        "ph_temp_scan_exploratory": {
            "oh_base_cat_barriers_kcal_mol": oh_model,
            "neutral_formose_rd_kcal_mol": 26.0,
            "neutral_cannizzaro_tar_kcal_mol": 28.0,
            "rows": ph_temp_scan,
        },
        "feedstock_concentration_scan": {
            "dg_formose_rd": 19.0,
            "dg_tar": 25.0,
            "temp_k": 298.15,
            "c2_0": 1.0e-4,
            "rows": conc_scan,
        },
        "chemostat_washout_sweep": {
            "dg_formose_rd": 18.0,
            "dg_tar": 26.0,
            "temp_k": 298.15,
            "ch2o_0": 0.1,
            "c2_0": 1.0e-4,
            "critical_D_s_inv": d_crit,
            "min_residence_time_s": (1.0 / d_crit) if d_crit else None,
            "rows": washout_sweep,
        },
        "eigen_sensitivity_tornado": tornado,
        "representative_trajectories": {
            "life": traj_life,
            "tar_death": traj_tar,
            "hydration_mask_flip_params": {
                "dg_formose_rd": flip_pair[0],
                "dg_tar": flip_pair[1],
            },
            "hydration_mask_masked": traj_hyd_masked,
            "hydration_mask_unmasked": traj_hyd_unmasked,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rung 4 Formose 1->2 Mass-Action ODE Kinetics")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Re-scan all Rung 4 sprint*.json files and recompute kinetics with newly verified TSs.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "results" / "rung4_self_copying_loop" / "sprint3_replication_kinetics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = run_all(repo_root, recompute=args.recompute)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    chk = result["conservation_and_physics_checks"]
    ha = result["hydration_mask_audit"]
    print(f"Wrote {out_path.relative_to(repo_root)} in {result['runtime_seconds']:.2f}s")
    print(f"Mode: {result['overall_run_mode']} | Verified barriers: {sum(1 for r in result['reactions_provenance'] if r['barrier_status']=='VERIFIED_PYSCF_IRC')}/{len(REACTIONS)}")
    print(f"Max [C,H,O,N] drift (batch+CSTR): {chk['global_max_atom_drift_batch_and_cstr_M']:.3e} M | DB err(298/353): {chk['detailed_balance_max_rel_err_298K']:.3e} / {chk['detailed_balance_max_rel_err_353K']:.3e}")
    print(f"pKw(298.15/353.15): {chk['pKw_298K']:.2f} / {chk['pKw_353K']:.2f} | eps_used(353K)={chk['eps_water_used_353K']:.1f} vs eps_ref={chk['eps_water_physical_ref_353K']:.1f}")
    print(f"TS8 t1/2(298K): {ha['ts8_t_half_298K_s_recomputed']*1000:.2f} ms (rel err={ha['ts8_t_half_rel_err']:.2e}) | free CH2O: 298K={ha['free_CH2O_fraction_TS8_298K']*100:.4f}%, 353K={ha['free_CH2O_fraction_TS8_353K']*100:.4f}% ({ha['ratio_353K_true_over_frozen_298K']:.2f}x vs frozen 298K)")
    print("Zone counts 298K pure:", result["phase_diagrams"]["298K_pH7_pure_formose"]["zone_counts"])
    print("Zone counts 353K pure:", result["phase_diagrams"]["353K_pH7_pure_formose"]["zone_counts"])
    print("Zone counts 298K 50mM HCN:", result["phase_diagrams"]["298K_pH7_with_50mM_HCN"]["zone_counts"])
    print("Critical D_crit (s^-1):", result["chemostat_washout_sweep"]["critical_D_s_inv"])
    print("Top 5 tornado drivers:")
    for row in result["eigen_sensitivity_tornado"]["ranked_sensitivities"][:5]:
        print(f"  {row['parameter']}: swing_dbl={row['swing_doublings']}, swing_log10G={row['swing_log10_G']}")
    print("Ceilings:")
    for c in result["critical_barrier_ceilings"]:
        print(f"  T={c['temp_k']} dG_tar={c['dg_tar']} HCN={c['hcn_0']}: masked={c['dg_formose_max_masked']} unmasked={c['dg_formose_max_unmasked']} penalty={c['hydration_penalty_kcal_mol']}")


if __name__ == "__main__":
    main()
