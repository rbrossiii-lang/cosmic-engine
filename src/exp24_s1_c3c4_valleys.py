#!/usr/bin/env python3
"""Mission Spine II — Rung 4 Sprint 1 (`exp24_rung4_self_copying_loop_marathon`).

[SME-1] Quantum Wavefunction & Relativistic Chemist (`quantum_chemist`):
Resumable, strictly unconstrained (`symmetry=False`, zero `FixAtoms`) pure-JSON
workflow for all five C3/C4 formose valleys at `N_imag == 0`:
  1. `glyceraldehyde` (`C3H6O3`, `q=0`, `HOCH2-CH(OH)-CHO`, `def2-SVP -> TZVP/TZVPD`)
     Resumes from `exp23_s1_valley_glyceraldehyde_s2_partial.json` (with `bfgs_H`).
  2. `dihydroxyacetone` (`C3H6O3`, `q=0`, `HOCH2-CO-CH2OH`, `def2-SVP -> TZVP/TZVPD`)
     Resumes from `exp23_s1_valley_dihydroxyacetone_s2_partial.json` (with `bfgs_H`).
  3. `C3_enolate_SVPD` (`C3H5O3-`, `q=-1`, `HOCH2-C(O-)=CHOH`, `def2-SVPD -> TZVPD`)
     Canonical C3 Z-1,2-enediolate (common enolate linking glyceraldehyde & DHA).
  4. `C3_alkoxide_SVPD` (`C3H5O3-`, `q=-1`, `HOCH2-CH(O-)-CHO`, `def2-SVPD -> TZVPD`)
     Glyceraldehyde C2-alkoxide, strictly atom-conserving with
     `glycolaldehyde_enolate- (C2H3O2-) + CH2O (CH2O) = C3H5O3-` (isomer/H-shift
     tautomer of the direct aldol adduct `O=CH-CH(OH)-CH2O-`).
  5. `erythrulose` (`C4H8O4`, `q=0`, `HOCH2-CO-CH(OH)-CH2OH`, `def2-SVP -> TZVP/TZVPD`)
     C4 sugar whose retro-aldol cleavage yields `2 glycolaldehyde` (`1 -> 2`).

Hard hygiene:
  - Default 1 CPU core (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
    `mol.max_memory=3000`).
  - Pure-JSON resumable checkpoints (zero `.pkl`).
  - Zero hardcoded machine-specific home paths (`REPO_ROOT = Path(__file__).resolve().parents[1]`).
  - Strictly diffuse `def2-SVPD -> def2-TZVPD` for all `charge < 0` anions.
  - All shared primitives imported from `src/quantum_core.py`.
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

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import BFGS

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pyscf import gto, lib, scf  # noqa: E402
from pyscf.hessian import thermo as pyscf_thermo  # noqa: E402

import quantum_core as qc  # noqa: E402

# CODATA / NIST constants matching src/exp23_s1_cannizzaro_irc_and_c3c4_valleys.py
HA_TO_KCAL = 627.5094740631
HA_TO_EV = 27.211386245988
HA_BOHR_TO_EV_A = 51.42206747632595
R_KCAL_MOL_K = 1.98720425864083e-3
R_L_ATM_MOL_K = 0.08205736608096
H_SI = 6.62607015e-34
C_CMS = 2.99792458e10
KB_SI = 1.380649e-23
NA_SI = 6.02214076e23
J_PER_HA = 4.3597447222071e-18
CAL_TO_J = 4.184
QRRHO_OMEGA0_CM1 = 100.0
QRRHO_BAV = 1.0e-44

RUNG_DIR = REPO_ROOT / "results" / "rung4_self_copying_loop"
CKPT_DIR = RUNG_DIR / "checkpoints"
BOARD_DIR = RUNG_DIR / "expert_board"
OUT_JSON = RUNG_DIR / "exp24_s1_c3c4_valleys.json"
BOARD_JSON = BOARD_DIR / "sprint1_quantum_chemist.json"
LOG_FILE = CKPT_DIR / "exp24_s1_c3c4_valleys.log"

REF_VALLEYS_A = RUNG_DIR / "sprint4_formose_valleys.json"
REF_VALLEYS_C = RUNG_DIR / "sprint4_formose_valleys_c.json"
EXP22_GA_CKPT = CKPT_DIR / "exp22_s2_mon_glycolaldehyde.json"

CYCLE_ID = "exp24_rung4_self_copying_loop_marathon"
EPS_298 = 78.4
EPS_353 = 60.9
OPT_GRID = 2
SP_GRID = 3
LEB_ORDER = 17
TARGET_FMAX_VALLEY = 0.008
RUBRIC_FMAX_VALLEY = 0.015
COARSE_SCF_TOL = 1e-7
TIGHT_SCF_TOL = 1e-9
TIGHTEN_FMAX = 0.030

VALLEY_ORDER = [
    "glyceraldehyde",
    "dihydroxyacetone",
    "C3_enolate_SVPD",
    "C3_alkoxide_SVPD",
    "erythrulose",
]

COVALENT_RADII_A = {"C": 0.76, "H": 0.31, "O": 0.66, "N": 0.71}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def set_worker_limits(n_threads: int = 1, max_memory_mb: int = 3000) -> None:
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["PYSCF_MAX_MEMORY"] = str(max_memory_mb)
    lib.param.MAX_MEMORY = int(max_memory_mb)
    gto.mole.Mole.max_memory = int(max_memory_mb)
    lib.num_threads(int(n_threads))


def formula_counts(symbols: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


def formula_str(symbols: Sequence[str], charge: int = 0) -> str:
    fc = formula_counts(symbols)
    out = []
    for k in ["C", "H", "N", "O"]:
        if k in fc:
            out.append(k if fc[k] == 1 else f"{k}{fc[k]}")
    for k, v in fc.items():
        if k not in {"C", "H", "N", "O"}:
            out.append(k if v == 1 else f"{k}{v}")
    suffix = "" if charge == 0 else (f"{abs(charge)}-" if charge < -1 else ("-" if charge == -1 else (f"{charge}+" if charge > 1 else "+")))
    return "".join(out) + suffix


def format_xyz(symbols: Sequence[str], coords_ang: np.ndarray, comment: str) -> str:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, coords_ang):
        lines.append(f"{s:<2s} {x:13.7f} {y:13.7f} {z:13.7f}")
    return "\n".join(lines)


def dist_a(coords: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(coords[i] - coords[j]))


def bonded_adjacency(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Tuple[int, int, float]]:
    bonds: List[Tuple[int, int, float]] = []
    n = len(symbols)
    for i in range(n):
        for j in range(i + 1, n):
            d = dist_a(coords_ang, i, j)
            rsum = COVALENT_RADII_A[symbols[i]] + COVALENT_RADII_A[symbols[j]]
            if d <= rsum * scale:
                bonds.append((i, j, d))
    return bonds


def connected_fragments(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[Dict[str, Any]]:
    n = len(symbols)
    adj: List[List[int]] = [[] for _ in range(n)]
    for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale):
        adj[i].append(j)
        adj[j].append(i)
    seen = set()
    frags: List[Dict[str, Any]] = []
    for start in range(n):
        if start in seen:
            continue
        stack = [start]
        comp = []
        seen.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comp.sort()
        fsyms = [symbols[i] for i in comp]
        frags.append({
            "atom_indices": comp,
            "formula": formula_str(fsyms),
            "counts": formula_counts(fsyms),
        })
    frags.sort(key=lambda f: (f["formula"], f["atom_indices"][0]))
    return frags


def bond_type_list(symbols: Sequence[str], coords_ang: np.ndarray, scale: float = 1.25) -> List[str]:
    return sorted("-".join(sorted((symbols[i], symbols[j]))) for i, j, _ in bonded_adjacency(symbols, coords_ang, scale=scale))


def _place_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg_val: float, dihedral_deg_val: float) -> np.ndarray:
    """NeRF internal-coordinate placement of atom D bonded to C with angle B-C-D and dihedral A-B-C-D."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_u)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(bc_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(ref, bc_u)
        n_norm = float(np.linalg.norm(n))
    n_u = n / n_norm
    m_u = np.cross(n_u, bc_u)
    ang = math.radians(180.0 - angle_deg_val)
    dih = math.radians(dihedral_deg_val)
    d_vec = bond_len * (math.cos(ang) * bc_u + math.sin(ang) * (math.cos(dih) * m_u + math.sin(dih) * n_u))
    return c + d_vec


def _perturb_coords(
    coords: np.ndarray,
    symbols: Sequence[str],
    seed: int,
    min_a: float = 0.15,
    max_a: float = 0.21,
) -> Tuple[np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    for _attempt in range(200):
        dirs = rng.normal(size=coords.shape)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        mags = rng.uniform(min_a, max_a, size=(len(coords), 1))
        cand = coords + dirs * mags
        n = len(cand)
        dmin = min(dist_a(cand, i, j) for i in range(n) for j in range(i + 1, n))
        if dmin < 0.85:
            continue
        if len(connected_fragments(symbols, cand, scale=1.30)) != 1:
            continue
        actual = np.linalg.norm(cand - coords, axis=1)
        return cand, {
            "min_A": round(float(np.min(actual)), 4),
            "max_A": round(float(np.max(actual)), 4),
            "rmsd_A": round(float(np.sqrt(np.mean(actual**2))), 4),
        }
    dirs = rng.normal(size=coords.shape)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    cand = coords + dirs * 0.15
    actual = np.linalg.norm(cand - coords, axis=1)
    return cand, {
        "min_A": round(float(np.min(actual)), 4),
        "max_A": round(float(np.max(actual)), 4),
        "rmsd_A": round(float(np.sqrt(np.mean(actual**2))), 4),
    }


def build_valley_seed(name: str) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """Build pure-geometry internal coordinates + >=0.15 A 3D random perturbation (zero MM force fields)."""
    if name == "glyceraldehyde":
        # 0:C1, 1:C2, 2:C3, 3:O1(=C1), 4:O2(-C2), 5:O3(-C3), 6:H(C1), 7:H(O2), 8:H(C2), 9:H(O3), 10:H(C3a), 11:H(C3b)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.52 * math.cos(math.radians(70.5)), 1.52 * math.sin(math.radians(70.5)), 0.0])
        o1 = _place_atom(c3, c2, c1, 1.21, 121.0, 0.0)
        h_c1 = _place_atom(c3, c2, c1, 1.10, 117.0, 180.0)
        o2 = _place_atom(o1, c1, c2, 1.41, 109.5, 180.0)
        h_c2 = _place_atom(o1, c1, c2, 1.10, 109.5, 60.0)
        h_o2 = _place_atom(c1, c2, o2, 0.97, 108.0, 60.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 109.5, 60.0)
        h_c3a = _place_atom(c1, c2, c3, 1.09, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.09, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 108.0, -60.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_c1, h_o2, h_c2, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2301)
        return syms, coords_p, {
            "charge": 0, "spin": 0, "sigma_ideal": 1,
            "formula_name": "glyceraldehyde (HOCH2-CH(OH)-CHO)",
            "connectivity": "HOCH2-CH(OH)-CHO",
            "perturb": pinfo,
        }

    if name == "dihydroxyacetone":
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(=C2), 5:O3(-C3), 6:H(O1), 7:H(C1a), 8:H(C1b), 9:H(O3), 10:H(C3a), 11:H(C3b)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H", "H"]
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.51 * math.cos(math.radians(63.0)), 1.51 * math.sin(math.radians(63.0)), 0.0])
        v_bis = -((c1 - c2) / np.linalg.norm(c1 - c2) + (c3 - c2) / np.linalg.norm(c3 - c2))
        o2 = c2 + 1.22 * (v_bis / np.linalg.norm(v_bis))
        o1 = _place_atom(c3, c2, c1, 1.42, 111.0, 180.0)
        h_c1a = _place_atom(c3, c2, c1, 1.10, 109.5, 60.0)
        h_c1b = _place_atom(c3, c2, c1, 1.10, 109.5, -60.0)
        h_o1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 111.0, 180.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 60.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 107.0, 15.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_o1, h_c1a, h_c1b, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2302)
        return syms, coords_p, {
            "charge": 0, "spin": 0, "sigma_ideal": 1,
            "formula_name": "dihydroxyacetone (HOCH2-CO-CH2OH)",
            "connectivity": "HOCH2-C(=O)-CH2OH",
            "perturb": pinfo,
        }

    if name == "C3_enolate_SVPD":
        # Common C3 Z-1,2-enediolate: HO-CH2(3)-C(2)(O2-)=CH(1)-O1H -> C3H5O3- (11 atoms, q=-1)
        # 0:C1, 1:C2, 2:C3, 3:O1(-C1), 4:O2(-C2), 5:O3(-C3), 6:H(O1->O2), 7:H(C1), 8:H(O3), 9:H(C3a), 10:H(C3b)
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        assert formula_counts(syms) == {"C": 3, "H": 5, "O": 3}, "C3_enolate_SVPD must be C3H5O3-"
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.37, 0.0, 0.0])
        o2 = np.array([1.37 + 1.29 * math.cos(math.radians(58.0)), 1.29 * math.sin(math.radians(58.0)), 0.0])
        c3 = np.array([1.37 + 1.50 * math.cos(math.radians(60.0)), -1.50 * math.sin(math.radians(60.0)), 0.0])
        o1 = np.array([1.37 * math.cos(math.radians(120.0)), 1.37 * math.sin(math.radians(120.0)), 0.0])
        h_c1 = np.array([-1.09 * math.cos(math.radians(60.0)), -1.09 * math.sin(math.radians(60.0)), 0.0])
        h_o1 = _place_atom(c2, c1, o1, 1.00, 105.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.43, 110.0, 60.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 108.0, -50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_o1, h_c1, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2303)
        return syms, coords_p, {
            "charge": -1, "spin": 0, "sigma_ideal": 1,
            "formula_name": "C3 Z-1,2-enediolate (HOCH2-C(O-)=CHOH)",
            "connectivity": "HOCH2-C(O-)=CH(OH)",
            "atom_balance_note": "Deprotonated glyceraldehyde/dihydroxyacetone common enolate (C3H5O3-, q=-1); exact isomer of glycolaldehyde_enolate- (C2H3O2-) + CH2O (CH2O).",
            "perturb": pinfo,
        }

    if name == "C3_alkoxide_SVPD":
        # Glyceraldehyde C2-alkoxide: HO-CH2(3)-CH(2)(O2-)-CH(1)=O1 -> C3H5O3- (11 atoms, q=-1)
        # Strict atom conservation: C2H3O2- (glycolaldehyde_enolate-) + CH2O = C3H5O3-.
        # NOTE: Direct aldol C-C adduct of glycolaldehyde_enolate- + CH2O is O=CH-CH(OH)-CH2O- (C3-alkoxide, C3H5O3-),
        # which is an intramolecular H-transfer tautomer of this C2-alkoxide HOCH2-CH(O-)-CHO.
        syms = ["C", "C", "C", "O", "O", "O", "H", "H", "H", "H", "H"]
        assert formula_counts(syms) == {"C": 3, "H": 5, "O": 3}, "C3_alkoxide_SVPD must be C3H5O3-"
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.53, 0.0, 0.0])
        c3 = np.array([1.53 + 1.53 * math.cos(math.radians(70.5)), 1.53 * math.sin(math.radians(70.5)), 0.0])
        o1 = _place_atom(c3, c2, c1, 1.22, 121.0, 180.0)
        h_c1 = _place_atom(c3, c2, c1, 1.10, 117.0, 0.0)
        o2 = _place_atom(o1, c1, c2, 1.37, 110.0, 60.0)
        h_c2 = _place_atom(o1, c1, c2, 1.11, 108.0, -60.0)
        o3 = _place_atom(c1, c2, c3, 1.43, 110.0, 60.0)
        h_c3a = _place_atom(c1, c2, c3, 1.10, 109.5, 180.0)
        h_c3b = _place_atom(c1, c2, c3, 1.10, 109.5, -60.0)
        h_o3 = _place_atom(c2, c3, o3, 0.98, 107.0, 50.0)
        coords = np.vstack([c1, c2, c3, o1, o2, o3, h_c1, h_c2, h_o3, h_c3a, h_c3b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2304)
        return syms, coords_p, {
            "charge": -1, "spin": 0, "sigma_ideal": 1,
            "formula_name": "C3 glyceraldehyde-2-alkoxide (HOCH2-CH(O-)-CHO)",
            "connectivity": "HOCH2-CH(O-)-CH=O",
            "atom_balance_note": "Strictly C3H5O3- (q=-1) = glycolaldehyde_enolate- (C2H3O2-) + CH2O (CH2O); intramolecular tautomer of direct aldol C3-alkoxide adduct O=CH-CH(OH)-CH2O-.",
            "perturb": pinfo,
        }

    if name == "erythrulose":
        # 1,3,4-trihydroxybutan-2-one: HO-CH2(1)-C(2)(=O2)-CH(3)(O3H)-CH2(4)-O4H -> C4H8O4 (16 atoms, q=0)
        syms = ["C", "C", "C", "C", "O", "O", "O", "O", "H", "H", "H", "H", "H", "H", "H", "H"]
        assert formula_counts(syms) == {"C": 4, "H": 8, "O": 4}, "erythrulose must be C4H8O4"
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.51, 0.0, 0.0])
        c3 = np.array([1.51 + 1.52 * math.cos(math.radians(63.0)), 1.52 * math.sin(math.radians(63.0)), 0.0])
        c4 = _place_atom(c1, c2, c3, 1.53, 111.0, 175.0)
        v_bis = -((c1 - c2) / np.linalg.norm(c1 - c2) + (c3 - c2) / np.linalg.norm(c3 - c2))
        o2 = c2 + 1.22 * (v_bis / np.linalg.norm(v_bis))
        o1 = _place_atom(c3, c2, c1, 1.42, 111.0, 180.0)
        h_c1a = _place_atom(c3, c2, c1, 1.10, 109.5, 60.0)
        h_c1b = _place_atom(c3, c2, c1, 1.10, 109.5, -60.0)
        h_o1 = _place_atom(c2, c1, o1, 0.97, 107.0, 0.0)
        o3 = _place_atom(c1, c2, c3, 1.42, 109.5, 55.0)
        h_c3 = _place_atom(c1, c2, c3, 1.10, 109.0, -65.0)
        h_o3 = _place_atom(c2, c3, o3, 0.97, 107.0, 45.0)
        o4 = _place_atom(c2, c3, c4, 1.42, 110.0, -65.0)
        h_c4a = _place_atom(c2, c3, c4, 1.10, 109.5, 175.0)
        h_c4b = _place_atom(c2, c3, c4, 1.10, 109.5, 55.0)
        h_o4 = _place_atom(c3, c4, o4, 0.97, 107.0, 60.0)
        coords = np.vstack([c1, c2, c3, c4, o1, o2, o3, o4, h_o1, h_c1a, h_c1b, h_o3, h_c3, h_o4, h_c4a, h_c4b])
        coords_p, pinfo = _perturb_coords(coords, syms, seed=2305)
        return syms, coords_p, {
            "charge": 0, "spin": 0, "sigma_ideal": 1,
            "formula_name": "erythrulose (HOCH2-CO-CH(OH)-CH2OH)",
            "connectivity": "HOCH2-C(=O)-CH(OH)-CH2OH",
            "atom_balance_note": "Strictly C4H8O4 (q=0) = 2 * glycolaldehyde (C2H4O2) = glyceraldehyde (C3H6O3) + CH2O (CH2O).",
            "perturb": pinfo,
        }

    raise ValueError(f"Unknown valley species: {name}")


def std_1atm_to_1m_kcal(T_K: float) -> float:
    return float(R_KCAL_MOL_K * T_K * math.log(R_L_ATM_MOL_K * T_K))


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


def harmonic_analysis_sorted(mol: gto.Mole, hess_4d: np.ndarray, imag_thresh_cm1: float = -0.5) -> Dict[str, Any]:
    har = pyscf_thermo.harmonic_analysis(mol, hess_4d)
    freq_au_raw = np.asarray(har["freq_au"])
    freq_cm1_raw = np.asarray(har["freq_wavenumber"])
    norm_modes = np.asarray(har["norm_mode"])

    imag_items: List[Tuple[float, int, float]] = []
    real_items: List[Tuple[float, float]] = []
    for idx, (fa, fc) in enumerate(zip(freq_au_raw, freq_cm1_raw)):
        if abs(float(np.imag(fc))) > 1e-6 or float(np.real(fc)) < 0.0:
            mag = abs(float(np.imag(fc))) if abs(float(np.imag(fc))) > 1e-6 else abs(float(np.real(fc)))
            imag_items.append((-mag, idx, float(np.real(fa)) if abs(np.imag(fa)) < 1e-9 else -abs(float(np.imag(fa)))))
        else:
            real_items.append((float(np.real(fc)), float(np.real(fa))))
    imag_items.sort(key=lambda x: x[0])
    real_items.sort(key=lambda x: x[0])
    sig_imag = [x for x in imag_items if x[0] < imag_thresh_cm1]
    all_neg = [x for x in imag_items if x[0] < 0.0]

    imag_mode_cart = None
    if all_neg:
        vec = np.real(norm_modes[all_neg[0][1]]).astype(float)
        nrm = float(np.linalg.norm(vec))
        if nrm > 0.0:
            vec = vec / nrm
        imag_mode_cart = vec

    return {
        "n_imag": len(sig_imag),
        "n_imag_all_neg": len(all_neg),
        "n_real_modes": len(real_items),
        "freqs_imag_cm1": [round(x[0], 3) for x in sig_imag],
        "freqs_all_neg_cm1": [round(x[0], 3) for x in all_neg],
        "freqs_real_cm1": [round(x[0], 3) for x in real_items],
        "freq_au_real": [round(x[1], 8) for x in real_items],
        "freq_au_pos_arr": np.array([x[1] for x in real_items if x[1] > 0.0], dtype=float),
        "freq_cm1_pos_arr": np.array([x[0] for x in real_items if x[1] > 0.0], dtype=float),
        "imag_mode_cart": imag_mode_cart,
    }


def compute_thermo_block(
    mol: gto.Mole,
    energy_opt_ha: float,
    freq_au_pos: np.ndarray,
    freq_cm1_pos: np.ndarray,
    sigma_ideal: int,
    T_K: float,
    qrrho: bool = False,
    e_tzvp_ha: Optional[float] = None,
    e_tzvpd_ha: Optional[float] = None,
    e_tzvp_eps60p9_ha: Optional[float] = None,
    e_tzvpd_eps60p9_ha: Optional[float] = None,
) -> Dict[str, Any]:
    class _MockMF:
        def __init__(self, m: gto.Mole, e: float) -> None:
            self.mol = m
            self.e_tot = float(e)
            self.spin = m.spin

    th = pyscf_thermo.thermo(_MockMF(mol, energy_opt_ha), freq_au_pos, float(T_K), 101325.0)
    sigma_pyscf = int(th["sym_number"][0]) if "sym_number" in th else 1
    zpe_ha = float(th["ZPE"][0])
    h_1atm_ha = float(th["H_tot"][0])
    g_1atm_raw_ha = float(th["G_tot"][0])
    s_tot_cal = float(th["S_tot"][0]) * HA_TO_KCAL * 1000.0
    s_rot_cal = float(th["S_rot"][0]) * HA_TO_KCAL * 1000.0 if "S_rot" in th else 0.0

    g_corr_1atm_ha = g_1atm_raw_ha - float(energy_opt_ha)
    if qrrho:
        ds_j = 0.0
        for w in freq_cm1_pos:
            if w > 0.0:
                wt = 1.0 / (1.0 + (QRRHO_OMEGA0_CM1 / float(w)) ** 4)
                ds_j += (wt * s_vib_ho_j(float(w), T_K) + (1.0 - wt) * s_vib_rr_j(float(w), T_K)) - s_vib_ho_j(float(w), T_K)
        dg_qrrho_ha = -T_K * (ds_j / NA_SI) / J_PER_HA
        g_corr_1atm_ha += dg_qrrho_ha
        g_1atm_raw_ha += dg_qrrho_ha
        s_tot_cal += ds_j / CAL_TO_J

    std_kcal = std_1atm_to_1m_kcal(T_K)
    sigma_corr_kcal = R_KCAL_MOL_K * T_K * math.log(float(sigma_ideal) / float(sigma_pyscf))
    shift_1m_ha = std_kcal / HA_TO_KCAL
    shift_sig_ha = sigma_corr_kcal / HA_TO_KCAL

    g_1m_raw_ha = float(energy_opt_ha) + g_corr_1atm_ha + shift_1m_ha
    g_1m_sig_ha = g_1m_raw_ha + shift_sig_ha

    def _sp_g(e_sp: Optional[float]) -> Optional[float]:
        return None if e_sp is None else float(e_sp) + g_corr_1atm_ha + shift_1m_ha + shift_sig_ha

    return {
        "T_K": float(T_K),
        "P_atm": 1.0,
        "qrrho": bool(qrrho),
        "sigma_pyscf": sigma_pyscf,
        "sigma_ideal": int(sigma_ideal),
        "sigma_mismatch": bool(sigma_pyscf != int(sigma_ideal)),
        "sigma_corr_to_ideal_kcal_mol": round(sigma_corr_kcal, 6),
        "n_pos_modes": int(len(freq_au_pos)),
        "ZPE_kcal_mol": round(zpe_ha * HA_TO_KCAL, 6),
        "ZPE_ha": zpe_ha,
        "S_tot_cal_mol_K": round(s_tot_cal, 4),
        "S_rot_cal_mol_K": round(s_rot_cal, 4),
        "G_corr_1atm_raw_ha": g_corr_1atm_ha,
        "G_corr_1atm_raw_kcal_mol": round(g_corr_1atm_ha * HA_TO_KCAL, 6),
        "std_1atm_to_1M_kcal_mol": round(std_kcal, 6),
        "H_1atm_raw_ha": h_1atm_ha,
        "G_1atm_raw_ha": g_1atm_raw_ha,
        "G_1M_raw_ha": g_1m_raw_ha,
        "G_1M_sigma_ideal_ha": g_1m_sig_ha,
        "G_tzvp_1M_sigma_ideal_ha": _sp_g(e_tzvp_ha),
        "G_tzvpd_1M_sigma_ideal_ha": _sp_g(e_tzvpd_ha),
        "G_tzvp_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvp_eps60p9_ha),
        "G_tzvpd_eps60p9_1M_sigma_ideal_ha": _sp_g(e_tzvpd_eps60p9_ha),
    }


class AdaptivePySCFPCMCalc(Calculator):
    """DF-B3LYP + IEF-PCM calculator built strictly on `src/quantum_core.py`."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        basis: str,
        charge: int,
        spin: int,
        eps: float = EPS_298,
        grid_level: int = OPT_GRID,
        lebedev_order: int = LEB_ORDER,
        conv_tol: float = COARSE_SCF_TOL,
    ) -> None:
        super().__init__()
        self.basis = basis
        self.charge = int(charge)
        self.spin = int(spin)
        self.eps = float(eps)
        self.grid_level = int(grid_level)
        self.lebedev_order = int(lebedev_order)
        self.conv_tol = float(conv_tol)
        self.dm0: Optional[np.ndarray] = None
        self.last_mf: Any = None
        self.n_evals = 0

    def calculate(self, atoms: Atoms = None, properties: List[str] = None, system_changes: List[str] = all_changes) -> None:
        super().calculate(atoms, properties or ["energy", "forces"], system_changes)
        syms = atoms.get_chemical_symbols()
        coords = np.asarray(atoms.get_positions(), dtype=float)
        mf = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis=self.basis, charge=self.charge, spin=self.spin,
            solvent_model="IEF-PCM", eps=self.eps, conv_tol=self.conv_tol,
            grid_level=self.grid_level, lebedev_order=self.lebedev_order, dm0=self.dm0,
        )
        if not mf.converged and self.dm0 is not None:
            mf = qc.build_df_solvent_mf(
                syms, coords, xc="B3LYP", basis=self.basis, charge=self.charge, spin=self.spin,
                solvent_model="IEF-PCM", eps=self.eps, conv_tol=self.conv_tol,
                grid_level=self.grid_level, lebedev_order=self.lebedev_order, dm0=None,
            )
        if not mf.converged:
            raise RuntimeError(f"SCF failed ({self.basis}, q={self.charge}, eps={self.eps}, tol={self.conv_tol})")
        grad_ha_bohr = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
        self.dm0 = mf.make_rdm1()
        self.last_mf = mf
        self.n_evals += 1
        self.results["energy"] = float(mf.e_tot) * HA_TO_EV
        self.results["forces"] = -grad_ha_bohr * HA_BOHR_TO_EV_A


def _ckpt_paths(name: str) -> Dict[str, Path]:
    return {
        "seed": CKPT_DIR / f"exp24_s1_c3c4_{name}_s1_seed.json",
        "s2_partial": CKPT_DIR / f"exp24_s1_c3c4_{name}_s2_partial.json",
        "exp23_partial": CKPT_DIR / f"exp23_s1_valley_{name}_s2_partial.json",
        "opt": CKPT_DIR / f"exp24_s1_c3c4_{name}_opt.json",
        "hess": CKPT_DIR / f"exp24_s1_c3c4_{name}_hess.json",
        "final": CKPT_DIR / f"exp24_s1_c3c4_{name}.json",
    }


def run_seed_phase(name: str) -> Dict[str, Any]:
    paths = _ckpt_paths(name)
    if paths["seed"].exists():
        return load_json(paths["seed"])
    syms, coords_init, meta = build_valley_seed(name)
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    t1 = time.time()
    atoms_g = Atoms(symbols=syms, positions=coords_init.copy())

    class _GasRHF(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self) -> None:
            super().__init__()
            self.dm0 = None

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties or ["energy", "forces"], system_changes)
            m = qc.build_pyscf_mol(atoms.get_chemical_symbols(), atoms.get_positions(), basis="sto-3g", charge=charge, spin=spin)
            mf = scf.RHF(m) if spin == 0 else scf.UHF(m)
            mf.conv_tol = 1e-7
            mf.max_cycle = 100
            mf.verbose = 0
            mf.kernel(dm0=self.dm0) if self.dm0 is not None else mf.kernel()
            self.dm0 = mf.make_rdm1()
            g = np.asarray(mf.nuc_grad_method().kernel(), dtype=float)
            self.results["energy"] = float(mf.e_tot) * HA_TO_EV
            self.results["forces"] = -g * HA_BOHR_TO_EV_A

    atoms_g.calc = _GasRHF()
    opt1 = BFGS(atoms_g, logfile=None, maxstep=0.22)
    opt1.run(fmax=0.10, steps=25)
    coords_s1 = np.asarray(atoms_g.get_positions(), dtype=float)
    coords_s1 = coords_s1 - qc.center_of_mass_ang(syms, coords_s1)
    frags = connected_fragments(syms, coords_s1)
    rec = {
        "name": name,
        "symbols": syms,
        "charge": charge,
        "spin": spin,
        "formula": formula_str(syms, charge),
        "formula_counts": formula_counts(syms),
        "seed_method": "RHF/sto-3g gas [geometry seed ONLY; zero RHF energies in thermo]",
        "initial_perturb": meta["perturb"],
        "bonds_initial": bond_type_list(syms, coords_init),
        "bonds_after_s1": bond_type_list(syms, coords_s1),
        "n_fragments_after_s1": len(frags),
        "coords_ang": [[round(float(z), 8) for z in row] for row in coords_s1],
        "opt1_steps": int(opt1.nsteps),
        "stage1_wall_s": round(time.time() - t1, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(paths["seed"], rec)
    log(f"[{name}] Stage1 RHF/sto-3g gas seed done: steps={opt1.nsteps}, frags={len(frags)}, wall={rec['stage1_wall_s']:.2f}s")
    return rec


def run_opt_phase(name: str, max_wall_s: float = 410.0, max_steps: int = 45, bfgs_maxstep: float = 0.12) -> Dict[str, Any]:
    paths = _ckpt_paths(name)
    if paths["opt"].exists():
        rec = load_json(paths["opt"])
        log(f"[{name}] Reusing opt checkpoint: E={rec['E_opt_ha']:.8f}, maxF={rec['max_force_eV_A']:.5f} eV/A")
        return rec

    syms, coords_init, meta = build_valley_seed(name)
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    opt_basis, _ = qc.choose_basis_for_charge(charge)
    bonds_init = bond_type_list(syms, coords_init)

    resume_source = None
    if paths["s2_partial"].exists():
        prec = load_json(paths["s2_partial"])
        resume_source = paths["s2_partial"].name
    elif paths["exp23_partial"].exists():
        prec = load_json(paths["exp23_partial"])
        resume_source = paths["exp23_partial"].name
    else:
        prec = None

    if prec is not None:
        coords_start = np.asarray(prec["coords_ang"], dtype=float)
        opt1_steps = int(prec["opt1_steps"])
        stage1_wall = float(prec["stage1_wall_s"])
        prev_s2 = int(prec["opt2_steps"])
        stage2_wall = float(prec["stage2_wall_s"])
        saved_H = prec.get("bfgs_H")
        prev_max_f = float(prec.get("max_force_eV_A", 99.0))
        log(f"[{name}] Resuming {opt_basis} g{OPT_GRID}/l{LEB_ORDER} from {resume_source} (step={prev_s2}, maxF={prev_max_f:.4f} eV/A)")
    else:
        srec = run_seed_phase(name)
        coords_start = np.asarray(srec["coords_ang"], dtype=float)
        opt1_steps = int(srec["opt1_steps"])
        stage1_wall = float(srec["stage1_wall_s"])
        prev_s2 = 0
        stage2_wall = 0.0
        saved_H = None
        prev_max_f = 99.0
        log(f"[{name}] Starting fresh {opt_basis} g{OPT_GRID}/l{LEB_ORDER} opt from RHF/sto-3g seed")

    t2 = time.time()
    init_tol = TIGHT_SCF_TOL if prev_max_f <= TIGHTEN_FMAX else COARSE_SCF_TOL
    atoms2 = Atoms(symbols=syms, positions=coords_start.copy())
    calc2 = AdaptivePySCFPCMCalc(
        basis=opt_basis, charge=charge, spin=spin, eps=EPS_298,
        grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=init_tol,
    )
    atoms2.calc = calc2
    opt2 = BFGS(atoms2, logfile=None, maxstep=bfgs_maxstep, alpha=70.0)
    if saved_H is not None:
        h_arr = np.asarray(saved_H, dtype=float)
        ev = np.linalg.eigvalsh(0.5 * (h_arr + h_arr.T))
        if float(ev.min()) > 0.1 and float(ev.max()) < 500.0:
            orig_init = opt2.initialize

            def _init_with_h(_o=orig_init, _h=0.5 * (h_arr + h_arr.T), _opt=opt2) -> None:
                _o()
                _opt.H0 = _h

            opt2.initialize = _init_with_h
            log(f"[{name}] Loaded healthy bfgs_H (eig=[{ev.min():.2f}, {ev.max():.2f}])")
        else:
            log(f"[{name}] Discarded ill-conditioned bfgs_H (eig=[{ev.min():.2f}, {ev.max():.2f}])")

    converged = False
    flat_accepted = False
    max_f = prev_max_f
    rms_f = 99.0
    e_opt = float(prec["E_opt_ha"]) if prec is not None else 0.0
    opt2_steps = prev_s2
    coords = coords_start.copy()

    for _conv in opt2.irun(fmax=TARGET_FMAX_VALLEY, steps=max_steps):
        if opt2.nsteps == 0:
            continue
        opt2_steps = prev_s2 + int(opt2.nsteps)
        coords = np.asarray(atoms2.get_positions(), dtype=float)
        coords = coords - qc.center_of_mass_ang(syms, coords)
        fnorms = np.linalg.norm(atoms2.get_forces(), axis=1)
        max_f = float(np.max(fnorms))
        rms_f = float(np.sqrt(np.mean(fnorms**2)))
        e_opt = float(calc2.last_mf.e_tot)
        used_tol = float(calc2.conv_tol)

        # Tighten SCF tolerance once approaching minimum
        if max_f <= TIGHTEN_FMAX and calc2.conv_tol > TIGHT_SCF_TOL:
            calc2.conv_tol = TIGHT_SCF_TOL

        save_json(paths["s2_partial"], {
            "name": name,
            "symbols": syms,
            "basis_opt": opt_basis,
            "charge": charge,
            "spin": spin,
            "coords_ang": coords.tolist(),
            "E_opt_ha": e_opt,
            "scf_conv_tol_last": used_tol,
            "max_force_eV_A": max_f,
            "rms_force_eV_A": rms_f,
            "opt1_steps": opt1_steps,
            "opt2_steps": opt2_steps,
            "stage1_wall_s": round(stage1_wall, 2),
            "stage2_wall_s": round(stage2_wall + (time.time() - t2), 2),
            "bfgs_H": opt2.H.tolist() if getattr(opt2, "H", None) is not None else None,
            "timestamp_utc": utc_now(),
        })
        log(f"[{name}] S2 #{opt2_steps} (tol={used_tol:.0e}): E={e_opt:.8f} maxF={max_f:.5f} rmsF={rms_f:.5f} eV/A (wall+{time.time()-t2:.1f}s)")

        if max_f <= TARGET_FMAX_VALLEY:
            if used_tol > TIGHT_SCF_TOL:
                # Re-verify gradient at strict 1e-9 SCF tolerance before declaring converged
                mf_v = qc.build_df_solvent_mf(
                    syms, coords, xc="B3LYP", basis=opt_basis, charge=charge, spin=spin,
                    solvent_model="IEF-PCM", eps=EPS_298, conv_tol=TIGHT_SCF_TOL,
                    grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=calc2.dm0,
                )
                if not mf_v.converged:
                    raise RuntimeError(f"[{name}] tight 1e-9 verification SCF failed")
                g_v = np.asarray(mf_v.nuc_grad_method().kernel(), dtype=float)
                fn_v = np.linalg.norm(g_v, axis=1) * HA_BOHR_TO_EV_A
                max_f = float(np.max(fn_v))
                rms_f = float(np.sqrt(np.mean(fn_v**2)))
                e_opt = float(mf_v.e_tot)
                log(f"[{name}] Tight 1e-9 verification: E={e_opt:.8f} maxF={max_f:.5f} eV/A")
                if max_f <= TARGET_FMAX_VALLEY:
                    converged = True
                    break
            else:
                converged = True
                break
        elif opt2_steps >= 40 and max_f <= RUBRIC_FMAX_VALLEY and used_tol <= TIGHT_SCF_TOL:
            converged = True
            flat_accepted = True
            break

        if (time.time() - t2) >= max_wall_s:
            break

    stage2_wall += time.time() - t2
    if not converged:
        log(f"[{name}] Opt paused cleanly at step={opt2_steps}, maxF={max_f:.5f}, wall_total={stage2_wall:.1f}s")
        return {
            "name": name, "status": "s2_partial", "opt2_steps": opt2_steps,
            "E_opt_ha": e_opt, "max_force_eV_A": round(max_f, 6), "rms_force_eV_A": round(rms_f, 6),
            "verified_n_imag_0": False,
        }

    rec = {
        "name": name,
        "symbols": syms,
        "basis_opt": opt_basis,
        "charge": charge,
        "spin": spin,
        "coords_ang": coords.tolist(),
        "E_opt_ha": e_opt,
        "scf_conv_tol_final": TIGHT_SCF_TOL,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "flat_valley_0p015_accepted": flat_accepted,
        "bonds_initial": bonds_init,
        "bonds_final": bond_type_list(syms, coords),
        "opt1_steps": opt1_steps,
        "opt2_steps": opt2_steps,
        "stage1_wall_s": round(stage1_wall, 2),
        "stage2_wall_s": round(stage2_wall, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(paths["opt"], rec)
    if paths["s2_partial"].exists():
        paths["s2_partial"].unlink(missing_ok=True)
    log(f"[{name}] Stage2 {opt_basis} CONVERGED: step={opt2_steps}, E={e_opt:.8f}, maxF={max_f:.5f}, wall={stage2_wall:.1f}s")
    return rec


def run_hess_phase(name: str, n_threads: int = 1, max_hess_retries: int = 1) -> Dict[str, Any]:
    paths = _ckpt_paths(name)
    if paths["hess"].exists():
        rec = load_json(paths["hess"])
        log(f"[{name}] Reusing Hessian checkpoint: N_imag={rec['n_imag']}")
        return rec
    if not paths["opt"].exists():
        raise RuntimeError(f"[{name}] Cannot run Hessian without converged opt checkpoint {paths['opt'].name}")

    orec = load_json(paths["opt"])
    syms, _, meta = build_valley_seed(name)
    charge, spin = int(meta["charge"]), int(meta["spin"])
    opt_basis, _ = qc.choose_basis_for_charge(charge)
    coords = np.asarray(orec["coords_ang"], dtype=float)
    max_f = float(orec["max_force_eV_A"])
    rms_f = float(orec["rms_force_eV_A"])
    opt2_steps = int(orec["opt2_steps"])
    hess_retries = 0
    hess_wall = 0.0
    dm_cur = None

    while True:
        th0 = time.time()
        mf_h = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis=opt_basis, charge=charge, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=TIGHT_SCF_TOL,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, dm0=dm_cur,
        )
        if not mf_h.converged:
            raise RuntimeError(f"[{name}] tight Hessian SCF failed")
        dm_cur = mf_h.make_rdm1()
        e_opt = float(mf_h.e_tot)
        dip_opt_mag, dip_opt_vec = qc.com_dipole_debye(mf_h, syms, coords)
        log(f"[{name}] Analytical {opt_basis} g{OPT_GRID}/l{LEB_ORDER} Hessian starting (E={e_opt:.8f}, threads={n_threads})...")
        h_4d = qc.hess_2d_to_4d(mf_h.Hessian().kernel(), len(syms))
        hess_wall += time.time() - th0
        har = harmonic_analysis_sorted(mf_h.mol, h_4d, imag_thresh_cm1=-0.5)
        log(f"[{name}] Hessian done ({time.time()-th0:.1f}s): N_imag={har['n_imag']}, neg={har['freqs_all_neg_cm1']}, min4={har['freqs_real_cm1'][:4]}")
        if har["n_imag"] == 0 or hess_retries >= max_hess_retries or har["imag_mode_cart"] is None:
            break
        hess_retries += 1
        coords = coords + 0.16 * har["imag_mode_cart"]
        atoms_r = Atoms(symbols=syms, positions=coords.copy())
        calc_r = AdaptivePySCFPCMCalc(
            basis=opt_basis, charge=charge, spin=spin, eps=EPS_298,
            grid_level=OPT_GRID, lebedev_order=LEB_ORDER, conv_tol=TIGHT_SCF_TOL,
        )
        calc_r.dm0 = dm_cur
        atoms_r.calc = calc_r
        opt_r = BFGS(atoms_r, logfile=None, maxstep=0.14)
        opt_r.run(fmax=0.006, steps=20)
        coords = np.asarray(atoms_r.get_positions(), dtype=float)
        coords = coords - qc.center_of_mass_ang(syms, coords)
        fnorms = np.linalg.norm(atoms_r.get_forces(), axis=1)
        max_f = float(np.max(fnorms))
        rms_f = float(np.sqrt(np.mean(fnorms**2)))
        e_opt = float(calc_r.last_mf.e_tot)
        dm_cur = calc_r.dm0
        opt2_steps += int(opt_r.nsteps)
        log(f"[{name}] Retry #{hess_retries} done: steps={opt_r.nsteps}, E={e_opt:.8f}, maxF={max_f:.5f}")

    rec = {
        "name": name,
        "symbols": syms,
        "basis_opt": opt_basis,
        "coords_ang": coords.tolist(),
        "E_opt_ha": e_opt,
        "max_force_eV_A": round(max_f, 6),
        "rms_force_eV_A": round(rms_f, 6),
        "opt2_steps": opt2_steps,
        "dipole_opt_com_debye": round(dip_opt_mag, 4),
        "dipole_opt_com_vec_debye": dip_opt_vec,
        "hess_wall_s": round(hess_wall, 2),
        "hess_retries": hess_retries,
        "n_imag": int(har["n_imag"]),
        "hess_4d": h_4d.tolist(),
        "timestamp_utc": utc_now(),
    }
    save_json(paths["hess"], rec)
    return rec


def run_sp_phase(name: str) -> Dict[str, Any]:
    paths = _ckpt_paths(name)
    if paths["final"].exists():
        cached = load_json(paths["final"])
        if cached.get("verified_n_imag_0"):
            log(f"[{name}] Reusing completed final checkpoint {paths['final'].name}")
            return cached
    if not paths["hess"].exists() or not paths["opt"].exists():
        raise RuntimeError(f"[{name}] Need opt + hess checkpoints before SP phase")

    syms, coords_init, meta = build_valley_seed(name)
    charge, spin = int(meta["charge"]), int(meta["spin"])
    sigma_ideal = int(meta["sigma_ideal"])
    opt_basis, sp_primary = qc.choose_basis_for_charge(charge)
    orec = load_json(paths["opt"])
    hrec = load_json(paths["hess"])
    coords = np.asarray(hrec["coords_ang"], dtype=float)
    h_4d = np.asarray(hrec["hess_4d"], dtype=float)
    e_opt = float(hrec["E_opt_ha"])

    mol_h = qc.build_pyscf_mol(syms, coords, basis=opt_basis, charge=charge, spin=spin)
    har = harmonic_analysis_sorted(mol_h, h_4d, imag_thresh_cm1=-0.5)

    t_sp = time.time()
    e_tzvp_78 = e_tzvp_60 = dip_tzvp_78 = None
    if charge == 0:
        mf_p78 = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_298, conv_tol=TIGHT_SCF_TOL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER,
        )
        if not mf_p78.converged:
            raise RuntimeError(f"[{name}] def2-TZVP eps=78.4 SP failed")
        e_tzvp_78 = float(mf_p78.e_tot)
        dip_tzvp_78, _ = qc.com_dipole_debye(mf_p78, syms, coords)
        mf_p60 = qc.build_df_solvent_mf(
            syms, coords, xc="B3LYP", basis="def2-TZVP", charge=0, spin=spin,
            solvent_model="IEF-PCM", eps=EPS_353, conv_tol=TIGHT_SCF_TOL,
            grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=mf_p78.make_rdm1(),
        )
        if not mf_p60.converged:
            raise RuntimeError(f"[{name}] def2-TZVP eps=60.9 SP failed")
        e_tzvp_60 = float(mf_p60.e_tot)

    mf_d78 = qc.build_df_solvent_mf(
        syms, coords, xc="B3LYP", basis="def2-TZVPD", charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=EPS_298, conv_tol=TIGHT_SCF_TOL,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER,
    )
    if not mf_d78.converged:
        raise RuntimeError(f"[{name}] def2-TZVPD eps=78.4 SP failed")
    e_tzvpd_78 = float(mf_d78.e_tot)
    dip_tzvpd_78, dip_tzvpd_vec = qc.com_dipole_debye(mf_d78, syms, coords)

    mf_d60 = qc.build_df_solvent_mf(
        syms, coords, xc="B3LYP", basis="def2-TZVPD", charge=charge, spin=spin,
        solvent_model="IEF-PCM", eps=EPS_353, conv_tol=TIGHT_SCF_TOL,
        grid_level=SP_GRID, lebedev_order=LEB_ORDER, dm0=mf_d78.make_rdm1(),
    )
    if not mf_d60.converged:
        raise RuntimeError(f"[{name}] def2-TZVPD eps=60.9 SP failed")
    e_tzvpd_60 = float(mf_d60.e_tot)
    sp_wall = time.time() - t_sp

    bonds_init = bond_type_list(syms, coords_init)
    bonds_final = bond_type_list(syms, coords)
    frags_final = connected_fragments(syms, coords)
    bond_diag: Dict[str, Any] = {
        "n_fragments": len(frags_final),
        "fragment_formulas": [f["formula"] for f in frags_final],
    }
    if name in ("C3_enolate_SVPD", "C3_alkoxide_SVPD"):
        bond_diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C1_O1_A": round(dist_a(coords, 0, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 4), 4),
            "C3_O3_A": round(dist_a(coords, 2, 5), 4),
            "O1_O2_A": round(dist_a(coords, 3, 4), 4),
            "O2_O3_A": round(dist_a(coords, 4, 5), 4),
        })
        if name == "C3_enolate_SVPD":
            bond_diag["O1_H6_A"] = round(dist_a(coords, 3, 6), 4)
            bond_diag["O2_H6_A"] = round(dist_a(coords, 4, 6), 4)
            bond_diag["C1_H7_A"] = round(dist_a(coords, 0, 7), 4)
            bond_diag["O3_H8_A"] = round(dist_a(coords, 5, 8), 4)
        else:
            bond_diag["C1_H6_A"] = round(dist_a(coords, 0, 6), 4)
            bond_diag["C2_H7_A"] = round(dist_a(coords, 1, 7), 4)
            bond_diag["O2_H7_A"] = round(dist_a(coords, 4, 7), 4)
            bond_diag["O3_H8_A"] = round(dist_a(coords, 5, 8), 4)
            bond_diag["O2_H8_A"] = round(dist_a(coords, 4, 8), 4)
            bond_diag["proton_transfer_check"] = (
                "intramolecular_H8_transfer_O3_to_O2_forms_C3_alkoxide" if dist_a(coords, 4, 8) < 1.2
                else ("intramolecular_H7_shift_to_enediolate" if dist_a(coords, 1, 7) > 1.35 else "intact_C2_alkoxide")
            )
    elif name == "erythrulose":
        bond_diag.update({
            "C1_C2_A": round(dist_a(coords, 0, 1), 4),
            "C2_C3_A": round(dist_a(coords, 1, 2), 4),
            "C3_C4_A": round(dist_a(coords, 2, 3), 4),
            "C2_O2_A": round(dist_a(coords, 1, 5), 4),
        })

    native_th = qc.native_pyscf_thermo_summary(
        syms, coords, e_opt, qc.hess_4d_to_2d(h_4d), basis=opt_basis, charge=charge, spin=spin, T_K=298.15
    )
    th298_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th298_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=298.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_r = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=False, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )
    th353_q = compute_thermo_block(
        mol_h, e_opt, har["freq_au_pos_arr"], har["freq_cm1_pos_arr"], sigma_ideal=sigma_ideal, T_K=353.15,
        qrrho=True, e_tzvp_ha=e_tzvp_78, e_tzvpd_ha=e_tzvpd_78, e_tzvp_eps60p9_ha=e_tzvp_60, e_tzvpd_eps60p9_ha=e_tzvpd_60,
    )

    payload: Dict[str, Any] = {
        "name": name,
        "formula_name": meta["formula_name"],
        "connectivity": meta["connectivity"],
        "atom_balance_note": meta.get("atom_balance_note"),
        "formula": formula_str(syms, charge),
        "formula_counts": formula_counts(syms),
        "n_atoms": len(syms),
        "charge": charge,
        "spin": spin,
        "basis_opt": opt_basis,
        "basis_sp_primary": sp_primary,
        "method_opt_hess": f"DF-B3LYP/{opt_basis} + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp": (
            f"DF-B3LYP/def2-TZVP & def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})"
            if charge == 0 else
            f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})"
        ),
        "symmetry_pyscf_flag": False,
        "dipole_origin": "center_of_mass",
        "seed_method": "RHF/sto-3g gas [geometry seed ONLY; zero RHF energies in thermo]",
        "initial_perturb": meta["perturb"],
        "symbols": syms,
        "coords_ang": [[round(float(z), 8) for z in row] for row in coords],
        "xyz_ang": format_xyz(syms, coords, f"{name} q={charge} basis={opt_basis} N_imag={har['n_imag']} E_TZVPD={e_tzvpd_78:.8f}"),
        "bonds_initial": bonds_init,
        "bonds_final": bonds_final,
        "bonds_match_initial": bool(bonds_init == bonds_final),
        "diagnostics": bond_diag,
        "opt1_steps": int(orec["opt1_steps"]),
        "opt2_steps": int(hrec["opt2_steps"]),
        "hess_retries": int(hrec["hess_retries"]),
        "max_force_eV_A": float(hrec["max_force_eV_A"]),
        "rms_force_eV_A": float(hrec["rms_force_eV_A"]),
        "converged_fmax_0p008": bool(float(hrec["max_force_eV_A"]) <= TARGET_FMAX_VALLEY),
        "converged_fmax_0p015": bool(float(hrec["max_force_eV_A"]) <= RUBRIC_FMAX_VALLEY),
        "E_opt_ha": e_opt,
        "E_tzvp_ha": e_tzvp_78,
        "E_tzvp_eps60p9_ha": e_tzvp_60,
        "E_tzvpd_ha": e_tzvpd_78,
        "E_tzvpd_eps60p9_ha": e_tzvpd_60,
        "dipole_opt_com_debye": float(hrec["dipole_opt_com_debye"]),
        "dipole_opt_com_vec_debye": list(hrec["dipole_opt_com_vec_debye"]),
        "dipole_tzvp_debye": round(dip_tzvp_78, 4) if dip_tzvp_78 is not None else None,
        "dipole_tzvpd_debye": round(dip_tzvpd_78, 4),
        "dipole_tzvpd_vec_debye": dip_tzvpd_vec,
        "verified_n_imag_0": bool(har["n_imag"] == 0),
        "n_imag": int(har["n_imag"]),
        "n_imag_all_neg": int(har["n_imag_all_neg"]),
        "n_real_modes": int(har["n_real_modes"]),
        "freqs_imag_cm1": har["freqs_imag_cm1"],
        "freqs_real_min5_cm1": har["freqs_real_cm1"][:5],
        "freqs_real_max3_cm1": har["freqs_real_cm1"][-3:],
        "freq_au_real": har["freq_au_real"],
        "sigma_ideal": sigma_ideal,
        "native_pyscf_thermo_check_298K": native_th,
        "thermo_298K_rrho": th298_r,
        "thermo_298K_qrrho": th298_q,
        "thermo_353K_rrho": th353_r,
        "thermo_353K_qrrho": th353_q,
        "stage1_wall_s": float(orec["stage1_wall_s"]),
        "stage2_wall_s": float(orec["stage2_wall_s"]),
        "hess_wall_s": float(hrec["hess_wall_s"]),
        "sp_wall_s": round(sp_wall, 2),
        "timestamp_utc": utc_now(),
    }
    save_json(paths["final"], payload)
    log(f"[{name} COMPLETE] q={charge} {opt_basis} N_imag={har['n_imag']} maxF={payload['max_force_eV_A']:.5f} E_TZVPD={e_tzvpd_78:.8f}")
    return payload


def _sum_counts(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    keys = sorted(set(a) | set(b))
    return {k: int(a.get(k, 0)) + int(b.get(k, 0)) for k in keys}


def compute_reaction_thermochemistry(valleys: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if "glyceraldehyde" in valleys and "dihydroxyacetone" in valleys:
        ga, dha = valleys["glyceraldehyde"], valleys["dihydroxyacetone"]
        assert ga["formula_counts"] == dha["formula_counts"]
        out["DHA_minus_GA"] = {
            "balanced_atom_counts": ga["formula_counts"],
            "dE_tzvp_eps78p4_kcal_mol": round((dha["E_tzvp_ha"] - ga["E_tzvp_ha"]) * HA_TO_KCAL, 4),
            "dE_tzvpd_eps78p4_kcal_mol": round((dha["E_tzvpd_ha"] - ga["E_tzvpd_ha"]) * HA_TO_KCAL, 4),
            "dE_tzvpd_eps60p9_kcal_mol": round((dha["E_tzvpd_eps60p9_ha"] - ga["E_tzvpd_eps60p9_ha"]) * HA_TO_KCAL, 4),
            "dG298_rrho_tzvp_kcal_mol": round((dha["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvp_kcal_mol": round((dha["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"] - ga["thermo_298K_qrrho"]["G_tzvp_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvpd_kcal_mol": round((dha["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - ga["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
            "dG353_qrrho_tzvpd_eps60p9_kcal_mol": round((dha["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - ga["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
        }

    if "C3_enolate_SVPD" in valleys and "C3_alkoxide_SVPD" in valleys:
        en, ak = valleys["C3_enolate_SVPD"], valleys["C3_alkoxide_SVPD"]
        assert en["formula_counts"] == ak["formula_counts"]
        out["C3_alkoxide_minus_C3_enolate"] = {
            "balanced_atom_counts": en["formula_counts"],
            "dE_tzvpd_eps78p4_kcal_mol": round((ak["E_tzvpd_ha"] - en["E_tzvpd_ha"]) * HA_TO_KCAL, 4),
            "dG298_qrrho_tzvpd_kcal_mol": round((ak["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - en["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
            "dG353_qrrho_tzvpd_eps60p9_kcal_mol": round((ak["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - en["thermo_353K_qrrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"]) * HA_TO_KCAL, 4),
        }

    if REF_VALLEYS_C.exists() and REF_VALLEYS_A.exists():
        sc = load_json(REF_VALLEYS_C)["species"]
        sa = load_json(REF_VALLEYS_A)["valleys"]
        ch2o = sa.get("CH2O")
        ga_c2 = sc.get("glycolaldehyde")
        ga_en = sc.get("glycolaldehyde_enolate_SVPD")

        if ch2o is not None and ga_en is not None and "C3_alkoxide_SVPD" in valleys:
            ak = valleys["C3_alkoxide_SVPD"]
            lhs_counts = _sum_counts(formula_counts(ga_en["symbols"]), ch2o["formula_counts"])
            assert lhs_counts == ak["formula_counts"], f"Atom mismatch: {lhs_counts} vs {ak['formula_counts']}"
            out["glycolaldehyde_enolate_plus_CH2O_to_C3_alkoxide"] = {
                "equation": "C2H3O2- + CH2O -> C3H5O3-",
                "balanced_atom_counts": lhs_counts,
                "reference_provenance": {
                    "glycolaldehyde_enolate_SVPD": "sprint4_formose_valleys_c.json (def2-SVPD g2/l17 opt/hess -> def2-TZVPD g2/l17 SP)",
                    "CH2O": "sprint4_formose_valleys.json (def2-SVP g3/l11 opt/hess -> def2-TZVPD g3/l17 SP)",
                    "C3_alkoxide_SVPD": "exp24_s1_c3c4_valleys (def2-SVPD g2/l17 opt/hess -> def2-TZVPD g3/l17 SP)",
                    "grid_mismatch_note": "glycolaldehyde_enolate_SVPD SP uses grid=2 vs grid=3 on CH2O and C3_alkoxide_SVPD (~<0.1 kcal/mol typical); refresh to grid=3 recommended before final Rung 4 publication.",
                },
                "dE_tzvpd_eps78p4_kcal_mol": round((ak["E_tzvpd_ha"] - (ga_en["energy_ha_tzvpd_eps784"] + ch2o["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
                "dE_tzvpd_eps60p9_kcal_mol": round((ak["E_tzvpd_eps60p9_ha"] - (ga_en["energy_ha_tzvpd_eps609"] + ch2o["E_tzvpd_eps60p9_ha"])) * HA_TO_KCAL, 4),
                "dG298_rrho_tzvpd_eps78p4_kcal_mol": round((ak["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (ga_en["G_1M_composite_tzvpd_298K_eps784_ha"] + ch2o["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL, 4),
                "dG353_rrho_tzvpd_eps60p9_kcal_mol": round((ak["thermo_353K_rrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - (ga_en["G_1M_composite_tzvpd_353K_eps609_ha"] + ch2o["thermo_353K_rrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"])) * HA_TO_KCAL, 4),
            }

        if ch2o is not None and ga_c2 is not None and "glyceraldehyde" in valleys:
            c3 = valleys["glyceraldehyde"]
            lhs_counts = _sum_counts(formula_counts(ga_c2["symbols"]), ch2o["formula_counts"])
            assert lhs_counts == c3["formula_counts"]
            out["glycolaldehyde_plus_CH2O_to_glyceraldehyde"] = {
                "equation": "C2H4O2 + CH2O -> C3H6O3",
                "balanced_atom_counts": lhs_counts,
                "reference_grid_note": "glycolaldehyde SP uses grid=2 in sprint4_formose_valleys_c.json vs grid=3 in CH2O and glyceraldehyde.",
                "dE_tzvp_eps78p4_kcal_mol": round((c3["E_tzvp_ha"] - (ga_c2["energy_ha_sp_eps784"] + ch2o["E_tzvp_ha"])) * HA_TO_KCAL, 4),
                "dE_tzvpd_eps78p4_kcal_mol": round((c3["E_tzvpd_ha"] - (ga_c2["energy_ha_tzvpd_eps784"] + ch2o["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
                "dG298_rrho_tzvpd_eps78p4_kcal_mol": round((c3["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (ga_c2["G_1M_composite_tzvpd_298K_eps784_ha"] + ch2o["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL, 4),
            }

        if ga_c2 is not None and "erythrulose" in valleys:
            er = valleys["erythrulose"]
            lhs_counts = _sum_counts(formula_counts(ga_c2["symbols"]), formula_counts(ga_c2["symbols"]))
            assert lhs_counts == er["formula_counts"]
            out["two_glycolaldehyde_to_erythrulose"] = {
                "equation": "2 C2H4O2 -> C4H8O4",
                "balanced_atom_counts": lhs_counts,
                "reference_grid_note": "glycolaldehyde SP uses grid=2 in sprint4_formose_valleys_c.json vs grid=3 in erythrulose.",
                "dE_tzvp_eps78p4_kcal_mol": round((er["E_tzvp_ha"] - 2.0 * ga_c2["energy_ha_sp_eps784"]) * HA_TO_KCAL, 4),
                "dE_tzvpd_eps78p4_kcal_mol": round((er["E_tzvpd_ha"] - 2.0 * ga_c2["energy_ha_tzvpd_eps784"]) * HA_TO_KCAL, 4),
                "dG298_rrho_tzvp_eps78p4_kcal_mol": round((er["thermo_298K_rrho"]["G_tzvp_1M_sigma_ideal_ha"] - 2.0 * ga_c2["G_1M_composite_298K_eps784_ha"]) * HA_TO_KCAL, 4),
                "dG298_rrho_tzvpd_eps78p4_kcal_mol": round((er["thermo_298K_rrho"]["G_tzvpd_1M_sigma_ideal_ha"] - 2.0 * ga_c2["G_1M_composite_tzvpd_298K_eps784_ha"]) * HA_TO_KCAL, 4),
                "dG353_rrho_tzvpd_eps60p9_kcal_mol": round((er["thermo_353K_rrho"]["G_tzvpd_eps60p9_1M_sigma_ideal_ha"] - 2.0 * ga_c2["G_1M_composite_tzvpd_353K_eps609_ha"]) * HA_TO_KCAL, 4),
            }

        if ch2o is not None and "glyceraldehyde" in valleys and "erythrulose" in valleys:
            c3, er = valleys["glyceraldehyde"], valleys["erythrulose"]
            lhs_counts = _sum_counts(c3["formula_counts"], ch2o["formula_counts"])
            assert lhs_counts == er["formula_counts"]
            out["glyceraldehyde_plus_CH2O_to_erythrulose"] = {
                "equation": "C3H6O3 + CH2O -> C4H8O4",
                "balanced_atom_counts": lhs_counts,
                "dE_tzvp_eps78p4_kcal_mol": round((er["E_tzvp_ha"] - (c3["E_tzvp_ha"] + ch2o["E_tzvp_ha"])) * HA_TO_KCAL, 4),
                "dE_tzvpd_eps78p4_kcal_mol": round((er["E_tzvpd_ha"] - (c3["E_tzvpd_ha"] + ch2o["E_tzvpd_ha"])) * HA_TO_KCAL, 4),
                "dG298_qrrho_tzvpd_eps78p4_kcal_mol": round((er["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] - (c3["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"] + ch2o["thermo_298K_qrrho"]["G_tzvpd_1M_sigma_ideal_ha"])) * HA_TO_KCAL, 4),
            }

    return out


def write_combined_outputs(sprint: int = 1) -> Dict[str, Any]:
    valleys: Dict[str, Dict[str, Any]] = {}
    status_by_species: Dict[str, Dict[str, Any]] = {}

    for nm in VALLEY_ORDER:
        paths = _ckpt_paths(nm)
        _, _, meta = build_valley_seed(nm)
        opt_b, sp_b = qc.choose_basis_for_charge(meta["charge"])
        if paths["final"].exists():
            rec = load_json(paths["final"])
            valleys[nm] = rec
            status_by_species[nm] = {
                "stage": "complete",
                "basis_opt": rec["basis_opt"],
                "basis_sp_primary": rec["basis_sp_primary"],
                "charge": rec["charge"],
                "verified_n_imag_0": bool(rec.get("verified_n_imag_0")),
                "n_imag": rec.get("n_imag"),
                "max_force_eV_A": rec.get("max_force_eV_A"),
                "E_opt_ha": rec.get("E_opt_ha"),
                "E_tzvp_ha": rec.get("E_tzvp_ha"),
                "E_tzvpd_ha": rec.get("E_tzvpd_ha"),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['final'].name}",
            }
        elif paths["hess"].exists():
            rec = load_json(paths["hess"])
            status_by_species[nm] = {
                "stage": "hess_done_awaiting_sp",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": bool(rec.get("n_imag") == 0),
                "n_imag": rec.get("n_imag"),
                "max_force_eV_A": rec.get("max_force_eV_A"),
                "E_opt_ha": rec.get("E_opt_ha"),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['hess'].name}",
            }
        elif paths["opt"].exists():
            rec = load_json(paths["opt"])
            status_by_species[nm] = {
                "stage": "opt_converged_awaiting_hess",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": False,
                "max_force_eV_A": rec.get("max_force_eV_A"),
                "rms_force_eV_A": rec.get("rms_force_eV_A"),
                "opt2_steps": rec.get("opt2_steps"),
                "E_opt_ha": rec.get("E_opt_ha"),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['opt'].name}",
            }
        elif paths["s2_partial"].exists():
            rec = load_json(paths["s2_partial"])
            status_by_species[nm] = {
                "stage": "s2_partial",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": False,
                "max_force_eV_A": round(float(rec["max_force_eV_A"]), 6),
                "rms_force_eV_A": round(float(rec["rms_force_eV_A"]), 6),
                "opt2_steps": int(rec["opt2_steps"]),
                "E_opt_ha": float(rec["E_opt_ha"]),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['s2_partial'].name}",
            }
        elif paths["exp23_partial"].exists():
            rec = load_json(paths["exp23_partial"])
            status_by_species[nm] = {
                "stage": "s2_partial_from_exp23",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": False,
                "max_force_eV_A": round(float(rec["max_force_eV_A"]), 6),
                "opt2_steps": int(rec["opt2_steps"]),
                "E_opt_ha": float(rec["E_opt_ha"]),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['exp23_partial'].name}",
            }
        elif paths["seed"].exists():
            rec = load_json(paths["seed"])
            status_by_species[nm] = {
                "stage": "s1_seed_ready",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": False,
                "opt1_steps": int(rec["opt1_steps"]),
                "n_fragments_after_s1": int(rec["n_fragments_after_s1"]),
                "checkpoint": f"results/rung4_self_copying_loop/checkpoints/{paths['seed'].name}",
            }
        else:
            status_by_species[nm] = {
                "stage": "unstarted",
                "basis_opt": opt_b, "basis_sp_primary": sp_b, "charge": meta["charge"],
                "verified_n_imag_0": False,
            }

    rxn_thermo = compute_reaction_thermochemistry(valleys)
    verified_n0 = [nm for nm, st in status_by_species.items() if st.get("verified_n_imag_0")]
    opt_done = [nm for nm, st in status_by_species.items() if st["stage"] in ("opt_converged_awaiting_hess", "hess_done_awaiting_sp", "complete")]
    seeded_or_further = [nm for nm, st in status_by_species.items() if st["stage"] != "unstarted"]

    payload: Dict[str, Any] = {
        "schema_version": f"1.0-exp24-s{sprint}",
        "mission": "Mission Spine II — The Quantum Protocell Ladder",
        "rung": 4,
        "cycle_id": CYCLE_ID,
        "sprint": int(sprint),
        "expert_id": "quantum_chemist",
        "generated_utc": utc_now(),
        "exp23_seed_method_label_fixed": True,
        "s2_partial_symbols_persisted": True,
        "method_neutral_opt_hess": f"DF-B3LYP/def2-SVP + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_anion_opt_hess": f"DF-B3LYP/def2-SVPD + IEF-PCM(eps=78.4, leb={LEB_ORDER}, grid={OPT_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_neutral": f"DF-B3LYP/def2-TZVP & def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "method_sp_anion": f"DF-B3LYP/def2-TZVPD + IEF-PCM(eps=78.4 & 60.9, leb={LEB_ORDER}, grid={SP_GRID}, {qc.DF_AUXBASIS})",
        "zero_non_diffuse_anion_energies": True,
        "zero_hardcoded_home_paths": True,
        "symmetry_flag": False,
        "dipole_origin": "center_of_mass",
        "status_by_species": status_by_species,
        "valleys_completed": list(valleys.keys()),
        "valleys_opt_converged": opt_done,
        "valleys_verified_n_imag_0": verified_n0,
        "valleys_seeded_or_further": seeded_or_further,
        "c3_c4_valleys": valleys,
        "c3_c4_reaction_thermochemistry": rxn_thermo,
    }
    save_json(OUT_JSON, payload)
    snapshot_json = RUNG_DIR / f"exp24_s{sprint}_c3c4_valleys.json"
    if snapshot_json != OUT_JSON:
        save_json(snapshot_json, payload)

    all_five_ok = len(verified_n0) == len(VALLEY_ORDER)
    key_findings = [
        "Persisted symbols in s2_partial, opt, and hess checkpoint payloads in src/exp24_s1_c3c4_valleys.py (Sprint #1 Safdi note).",
        f"Progress across 5 C3/C4 valleys: {len(seeded_or_further)}/5 seeded+, {len(opt_done)}/5 opt-converged (maxF <= 0.015 eV/A), {len(verified_n0)}/5 analytical-Hessian N_imag=0 verified.",
    ]
    for nm in VALLEY_ORDER:
        st = status_by_species[nm]
        if st["stage"] == "complete":
            key_findings.append(
                f"{nm} ({st['basis_opt']}->{st['basis_sp_primary']}, q={st['charge']}): N_imag={st['n_imag']}, maxF={st['max_force_eV_A']:.5f} eV/A, E_TZVP={st.get('E_tzvp_ha')}, E_TZVPD={st['E_tzvpd_ha']:.8f} Ha."
            )
        else:
            extra = f", step={st.get('opt2_steps')}, maxF={st.get('max_force_eV_A')}, E={st.get('E_opt_ha')}" if "E_opt_ha" in st else ""
            key_findings.append(f"{nm} ({st['basis_opt']}, q={st['charge']}): stage={st['stage']}{extra}.")

    board_path = BOARD_DIR / f"sprint{sprint}_quantum_chemist.json"
    board = {
        "sprint": int(sprint),
        "rung": 4,
        "cycle_id": CYCLE_ID,
        "expert_id": "quantum_chemist",
        "verdict": "PASS" if all_five_ok else "PARTIAL",
        "key_findings": key_findings,
        "quantitative_receipts": {
            "exp23_seed_label_fixed": True,
            "s2_partial_symbols_persisted": True,
            "zero_non_diffuse_anion_energies": True,
            "symmetry_disabled": True,
            "c3_c4_valleys_target": len(VALLEY_ORDER),
            "c3_c4_valleys_seeded_or_further": len(seeded_or_further),
            "c3_c4_valleys_opt_converged": len(opt_done),
            "c3_c4_valleys_verified_n_imag_0": len(verified_n0),
            "species_stages": {nm: st["stage"] for nm, st in status_by_species.items()},
            "reaction_thermochemistry_available": list(rxn_thermo.keys()),
            "dha_minus_ga_kcal_mol": rxn_thermo.get("DHA_minus_GA"),
            "erythrulose_minus_2GA_kcal_mol": rxn_thermo.get("two_glycolaldehyde_to_erythrulose"),
            "c3_alkoxide_minus_ga_enolate_CH2O_kcal_mol": rxn_thermo.get("glycolaldehyde_enolate_plus_CH2O_to_C3_alkoxide"),
        },
        "declared_assumptions": [
            "PySCF symmetry=False, DF-B3LYP (def2-universal-jkfit), IEF-PCM eps=78.4 (298.15 K) and eps=60.9 (353.15 K), 1 M standard state.",
            "Strict diffuse basis for anions: def2-SVPD opt/Hessian + def2-TZVPD SP for C3_enolate_SVPD and C3_alkoxide_SVPD (q=-1); neutrals use def2-SVP -> def2-TZVP & def2-TZVPD.",
            "C3_alkoxide_SVPD (HOCH2-CH(O-)-CHO, C3H5O3-) is strictly atom-conserving with glycolaldehyde_enolate- (C2H3O2-) + CH2O and is an intramolecular H-shift tautomer of direct aldol adduct O=CH-CH(OH)-CH2O-.",
            "1-CPU-core budget (OMP_NUM_THREADS=1, mol.max_memory=3000) with pure-JSON checkpoints; unverified molecules stay honestly marked partial (never inflated to N_imag=0).",
        ],
        "risks_or_tar_warnings": [
            "Reference glycolaldehyde and glycolaldehyde_enolate_SVPD SPs in sprint4_formose_valleys_c.json were evaluated at grid=2 while CH2O and exp24 SPs use grid=3; refresh monomers to grid=3 before final publication.",
            "Single relaxed conformers per C3/C4 sugar; intramolecular H-bond conformer ensembles remain a declared caveat.",
            "Direct aldol C3-alkoxide adduct O=CH-CH(OH)-CH2O- should also be connected via the base-catalyzed aldol TS IRC in subsequent sprints.",
        ],
        "next_sprint_handoff": (
            "Resume remaining incomplete species in src/exp24_s1_c3c4_valleys.py from pure-JSON checkpoints (glyceraldehyde if unfinished, plus C3_enolate_SVPD, C3_alkoxide_SVPD, and erythrulose)."
        ),
    }
    save_json(board_path, board)
    log(f"[COMBINE] Wrote {OUT_JSON.name}, {snapshot_json.name}, and {board_path.name} (verified_n_imag_0={len(verified_n0)}/{len(VALLEY_ORDER)})")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["seed", "opt", "hess", "sp", "all", "combine"], default="combine")
    parser.add_argument("--valleys", default=",".join(VALLEY_ORDER))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--mem-mb", type=int, default=3000)
    parser.add_argument("--max-wall-s", type=float, default=410.0)
    parser.add_argument("--max-steps", type=int, default=45)
    parser.add_argument("--maxstep", type=float, default=0.12)
    parser.add_argument("--max-hess-retries", type=int, default=1)
    parser.add_argument("--sprint", type=int, default=1)
    parser.add_argument("--no-combine", action="store_true")
    args = parser.parse_args()

    set_worker_limits(args.threads, args.mem_mb)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    names = [v.strip() for v in args.valleys.split(",") if v.strip()]

    if args.phase == "seed":
        for nm in names:
            run_seed_phase(nm)
    elif args.phase == "opt":
        for nm in names:
            run_opt_phase(nm, max_wall_s=args.max_wall_s, max_steps=args.max_steps, bfgs_maxstep=args.maxstep)
    elif args.phase == "hess":
        for nm in names:
            run_hess_phase(nm, n_threads=args.threads, max_hess_retries=args.max_hess_retries)
    elif args.phase == "sp":
        for nm in names:
            run_sp_phase(nm)
    elif args.phase == "all":
        for nm in names:
            orec = run_opt_phase(nm, max_wall_s=args.max_wall_s, max_steps=args.max_steps, bfgs_maxstep=args.maxstep)
            if orec.get("status") == "s2_partial":
                continue
            run_hess_phase(nm, n_threads=args.threads, max_hess_retries=args.max_hess_retries)
            run_sp_phase(nm)

    if not args.no_combine:
        write_combined_outputs(sprint=args.sprint)


if __name__ == "__main__":
    main()
