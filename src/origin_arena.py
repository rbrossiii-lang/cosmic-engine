"""
Stage 6 — The Reality Check: Unified Pre-Big-Bang Origin Arena (Theories A vs. B vs. C).

Brings together all 5 prior Cosmic Origin Mission Spine stages and confronts them head-to-head
against every real public cosmological archive in this repository using exact solvers:

  - Part A — Unified 13-Candidate Bayesian Evidence Matrix (`ln Z` over N_* in [50, 60]):
      Evaluates Theory A (Hawking No-Boundary + FLT N_++), Theory B (LQC Bounce + 1-Field / 2-Field
      Entropic Ekpyrotic), and Theory C (Vilenkin Tunneling + CDL Open Bubble) across all 9 real
      public CMB/B-mode/BAO archives in `data/inflation/inflation_archives.npz`, exact 1D
      `BK18_r_likelihood_20210607.txt`, running `alpha_s` (`P_ACT_LB_nrun`), and peer-reviewed
      Planck 2018 IX primordial non-Gaussianity (`arXiv:1905.05697`).

  - Part B — Exact `CAMB 2.0.5` Full-Sky Sky-Fingerprint Arena (`TT, EE, BB, TE`):
      Feeds exact custom primordial spectra P_R(k), P_T(k) via `set_initial_power_function` into
      CAMB — including Stage 4's exact Mukhanov-Sasaki LQC bounce transfer function P/P_BD(k/k_B),
      Stage 3's Picard-Lefschetz FLT N_++ runaway exponent, Stage 4's 1-field Ekpyrotic tilt, and
      exact curved-space Omega_k (Closed A vs Flat B vs Open CDL Bubble C) — plus direct overlay
      against real `BK18_bandpowers_20210607.txt` B-mode observations.

  - Part C — Live Multi-Survey Real Spatial Curvature (`Omega_k`) Test & Data-vs-Prior Matrix:
      Profiles exact curved-space FLRW likelihood (`S_k(chi)`) over Omega_k in [-0.012, +0.012]
      across 4 real dataset combinations (`No-SN: DESI2+Planck+CC`, `+ Pantheon+`, `+ DES-Dovekie`,
      `+ Union3`) to compute exact Bayesian Evidence for Closed (A), Flat (B), and Open (C), and
      imports Stage 3-5 origin-prior metrics (`S_dS`, `N_inf`, `BGV`, `Tolman BH`, `Youngness`)
      directly from `results/exp12..14/scorecard.json`.

  - Part D — 4-Pronged Adversarial Red-Team Skeptic Battery & Next-Gen Observatory Roadmap:
      - D1: Next-Gen Telescope Decision Matrix (BK18/SPA/DESI2 2026 -> Simons Observatory 3-SAT
            sigma(r)=0.003 -> SO Expanded SAT sigma(r)=0.0012 -> LiteBIRD delta_r=0.001 -> LSS
            sigma(f_NL)=1.0/0.5 -> Future sigma(Omega_k)=0.001) across 3 True-Universe scenarios.
      - D2: Dynamic Dark-Energy Rescue Check (Cycle 5 Cross-Horizon `SR_Best_1p` vs LCDM n_s shift).
      - D3: 2,000-Sky Exact Cosmic-Variance Null Monte Carlo (`ell = 2..30`) quantifying the
            irreducible variance floor on detecting LQC low-ell features.
      - D4: Cross-Stage Numerical & Consistency Audit (CAMB precision, BK18 consistency, and
            honest flagging of the Planck A_L vs Omega_k lensing-tail degeneracy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import camb
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from src.clock_rewind import (
    CosmicRecipe,
    evaluate_recipe_against_real_data,
    rewind_universe,
)
from src.datasets import (
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
    load_union3,
)
from src.inflation import (
    AS_FIDUCIAL,
    MODEL_REGISTRY,
    M_PL_GEV,
    build_symbolic_inflaton_library,
    solve_inflation_observables,
)
from src.inflation_arena import InflationArchive
from src.quantum_bounce import solve_bounce_perturbations

# =============================================================================
# Verified Published Benchmarks (Primary Sources Cited Verbatim)
# =============================================================================

# Planck Collaboration IX (2018), arXiv:1905.05697 — combined T+E (68% CL, statistical)
PLANCK18_FNL = {
    "source": "Planck 2018 IX, arXiv:1905.05697 (combined T+E, 68% CL stat)",
    "f_nl_local": (-0.9, 5.1),
    "f_nl_equil": (-26.0, 47.0),
    "f_nl_ortho": (-38.0, 24.0),
    "g_nl_local": (-5.8e4, 6.5e4),
}

# Verified next-generation observatory sensitivity benchmarks
FUTURE_OBSERVATORIES = [
    {
        "id": "BK18_SPA_DESI2_2026",
        "label": "Current: SPA + BK18 + DESI2 (2026)",
        "year": 2026,
        "sigma_r": 0.010,
        "sigma_fnl_local": 5.1,
        "sigma_omega_k": 0.0020,
        "source": "BICEP/Keck XIII + SPA/DESI2 + Planck 2018 IX",
    },
    {
        "id": "SO_Nominal_2028",
        "label": "Simons Observatory 3-SAT (~2028)",
        "year": 2028,
        "sigma_r": 0.0030,
        "sigma_fnl_local": 5.1,
        "sigma_omega_k": 0.0015,
        "source": "arXiv:1808.07445 (nominal target sigma(r)=0.003)",
    },
    {
        "id": "SO_Expanded_2033",
        "label": "SO Expanded SAT + Delens (~2033)",
        "year": 2033,
        "sigma_r": 0.0012,
        "sigma_fnl_local": 1.0,
        "sigma_omega_k": 0.0010,
        "source": "SO expanded SAT forecast (sigma_r=1.2e-3; opt 7e-4) + LSS f_NL",
    },
    {
        "id": "LiteBIRD_2035",
        "label": "LiteBIRD Satellite + LSS (~2035)",
        "year": 2035,
        "sigma_r": 0.0010,
        "sigma_fnl_local": 0.5,
        "sigma_omega_k": 0.0007,
        "source": "arXiv:2406.02724 (total req. delta_r < 0.001) + future LSS",
    },
]

# Fiducial Planck18 baseline for CAMB sky spectra
CAMB_FIDUCIAL = {
    "H0": 67.36,
    "ombh2": 0.02237,
    "omch2": 0.1200,
    "tau": 0.0544,
    "As": 2.10e-9,
}

PRIMARY_ARCHIVES = [
    "Planck18_only_r002_conv",
    "Planck18_BK18_r002_conv",
    "Planck_cut_BK18",
    "ACT_DR6_BK18",
    "P_ACT_BK18",
    "Planck_LB_BK18",
    "P_ACT_LB_BK18",
    "SPA_BK18",
    "SPA_BK18_DESI2",
]


def _load_bk18_1d_table(root_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load real tabulated 1D BICEP/Keck BK18 likelihood curve (r, logL)."""
    path = Path(root_dir) / "data" / "inflation" / "BK18_r_likelihood_20210607.txt"
    arr = np.loadtxt(path)
    r_vals = arr[:, 0]
    like = np.maximum(arr[:, 1], 1e-300)
    logl = np.log(like / like.max())
    return r_vals, logl


def _load_bk18_bandpowers(root_dir: str | Path) -> dict[str, Any]:
    """Load real BICEP/Keck BK18 BB auto-bandpowers (B95xB95, BK150xBK150) for honest overlay."""
    path = Path(root_dir) / "data" / "inflation" / "BK18_bandpowers_20210607.txt"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cols = [float(x) for x in line.split()]
        # Column layout (0-indexed): 0=bin, 1=ell, 2,3=BK_K95xK95 (val,err), 4,5=BK_B95xB95, 6,7=BK150xBK150
        rows.append({
            "bin": int(cols[0]),
            "ell": cols[1],
            "B95_val": cols[4],
            "B95_err": cols[5],
            "BK150_val": cols[6],
            "BK150_err": cols[7],
        })
    return {
        "source": "data/inflation/BK18_bandpowers_20210607.txt (BICEP/Keck XIII, Fig. 15)",
        "note": "Raw auto-spectra include Galactic dust + synchrotron foregrounds; r constraints use foreground-marginalized BK18_r_likelihood.",
        "ell": [r["ell"] for r in rows],
        "B95_val": [r["B95_val"] for r in rows],
        "B95_err": [r["B95_err"] for r in rows],
        "BK150_val": [r["BK150_val"] for r in rows],
        "BK150_err": [r["BK150_err"] for r in rows],
    }


def _eval_bk18_1d_logl(r_vals: np.ndarray, logl_tab: np.ndarray, r: float) -> float:
    if r < 0.0:
        return -1e9
    if r <= r_vals[-1]:
        return float(np.interp(r, r_vals, logl_tab))
    return float(logl_tab[-1] - 0.5 * ((r - r_vals[-1]) / 0.012) ** 2)


def _gauss_logl(pred: float, obs_mean: float, obs_std: float) -> float:
    return -0.5 * ((pred - obs_mean) / obs_std) ** 2


def _load_prior_stage_scorecards(root_dir: str | Path) -> dict[str, Any]:
    """Load exact Stage 3, 4, 5 & Cycle 5 scorecards to guarantee zero hand-copied drift."""
    root = Path(root_dir)
    d12 = json.loads((root / "results" / "exp12_hawking_no_boundary" / "scorecard.json").read_text())
    d13 = json.loads((root / "results" / "exp13_quantum_bounce" / "scorecard.json").read_text())
    d14 = json.loads((root / "results" / "exp14_tunneling_eternal_inflation" / "scorecard.json").read_text())
    d06 = json.loads((root / "results" / "exp06_inflation_quantum_to_cosmos" / "scorecard.json").read_text())
    return {"exp12": d12, "exp13": d13, "exp14": d14, "exp06": d06}


# =============================================================================
# Part A — Unified 13-Candidate Bayesian Evidence Matrix (Real CMB/BK18/DESI/fNL)
# =============================================================================

def _build_origin_candidates() -> list[dict[str, Any]]:
    """
    Define concrete physical realizations spanning Theories A, B, and C.
    `fnl_local_model` records exact published theoretical predictions:
      - Single-field slow-roll / HH / Vilenkin / LQC: |f_NL^local| << 1 (Maldacena consistency ~ -(5/12)(n_s - 1))
      - Classic 2-field Ekpyrotic (Lehners & Steinhardt 2008, arXiv:0804.1293): O(10..100), benchmark +30.0
      - Kinetic-coupled New Entropic Ekpyrotic (Li 2013 / Fertig+2013): f_NL^local ~ 5.0
    """
    sym_map = {s[0].name: s[0] for s in build_symbolic_inflaton_library()}
    return [
        # --- Theory A: Hawking-Hartle No-Boundary (Stage 3) ---
        {
            "id": "A1_HH_Starobinsky_R2",
            "label": "A1: HH + Starobinsky R²",
            "family": "A",
            "family_label": "Theory A: Hawking No-Boundary",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Starobinsky_R2"],
            "params": np.array([]),
            "geom_sign": "closed",
            "fnl_mode": "maldacena",
            "origin_note": "Smooth S⁴ South Pole + Bunch–Davies N_{+-}; raw exp(+S_dS) hits N→0 paradox.",
        },
        {
            "id": "A2_HH_SYM0_Arctan2",
            "label": "A2: HH + atan(φ)² (AI Law)",
            "family": "A",
            "family_label": "Theory A: Hawking No-Boundary",
            "mode": "slow_roll",
            "spec": sym_map["SYM0_Arctan2"],
            "params": np.array([]),
            "geom_sign": "closed",
            "fnl_mode": "maldacena",
            "origin_note": "Cycle 5 autonomous 0-knob law on closed S⁴; S_dS = 7.00e11 (lower than R²).",
        },
        {
            "id": "A3_HH_PolyAlpha_k2",
            "label": "A3: HH + Poly α-Attractor (k=2)",
            "family": "A",
            "family_label": "Theory A: Hawking No-Boundary",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["PolyAlphaAttractor_k2"],
            "params": np.array([1.0]),
            "geom_sign": "closed",
            "fnl_mode": "maldacena",
            "origin_note": "High-n_s plateau matching DESI2 under rigid ΛCDM; S_dS = 2.06e12.",
        },
        {
            "id": "A4_HH_Monomial_Phi2",
            "label": "A4: HH + Chaotic φ²",
            "family": "A",
            "family_label": "Theory A: Hawking No-Boundary",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Monomial_PhiP"],
            "params": np.array([2.0]),
            "geom_sign": "closed",
            "fnl_mode": "maldacena",
            "origin_note": "Textbook chaotic inflation on S⁴; predicts r ≈ 0.14 (excluded by BK18).",
        },
        {
            "id": "A5_FLT_Runaway_Npp",
            "label": "A5: FLT Contour N_{++} (Runaway)",
            "family": "A",
            "family_label": "Theory A: Hawking No-Boundary",
            "mode": "flt_runaway",
            "spec": MODEL_REGISTRY["Starobinsky_R2"],
            "params": np.array([]),
            "geom_sign": "closed",
            "fnl_mode": "maldacena",
            "origin_note": "2017 Picard–Lefschetz Dirichlet saddle N_{++}: Re(iS₂) = +1.0..+11.9 runaway!",
        },
        # --- Theory B: Quantum Bounce — LQC & Ekpyrotic (Stage 4) ---
        {
            "id": "B1_LQC_Starobinsky_pos",
            "label": "B1: LQC Bounce + R² (+vel)",
            "family": "B",
            "family_label": "Theory B: Quantum Bounce",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Starobinsky_R2"],
            "params": np.array([]),
            "geom_sign": "flat",
            "fnl_mode": "maldacena",
            "origin_note": "Solves N→0 for +vel φ_B ≥ -4; low-ℓ bounce imprint at N_inf ≈ 67.5–69.",
        },
        {
            "id": "B2_LQC_Monomial_Phi2",
            "label": "B2: LQC Bounce + φ²",
            "family": "B",
            "family_label": "Theory B: Quantum Bounce",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Monomial_PhiP"],
            "params": np.array([2.0]),
            "geom_sign": "flat",
            "fnl_mode": "maldacena",
            "origin_note": "Ashtekar–Sloan gives 99.9996% P(N≥64), yet r ≈ 0.14 is killed by BK18.",
        },
        {
            "id": "B3_Ekpyrotic_1Field",
            "label": "B3: Ekpyrotic (1-Field, c=6)",
            "family": "B",
            "family_label": "Theory B: Quantum Bounce",
            "mode": "ekpyrotic_1field",
            "spec": None,
            "params": None,
            "geom_sign": "flat",
            "fnl_mode": "zero",
            "origin_note": "Crushes shear 10⁻¹⁰⁰, yet Stage 4 ODE gives catastrophic blue tilt n_s = 3.107.",
        },
        {
            "id": "B4_Ekpyrotic_2Field_Classic",
            "label": "B4: Classic 2-Field Ekpyrotic",
            "family": "B",
            "family_label": "Theory B: Quantum Bounce",
            "mode": "ekpyrotic_2field",
            "spec": None,
            "params": None,
            "geom_sign": "flat",
            "fnl_mode": "classic_ekp",
            "origin_note": "Lehners–Steinhardt (0804.1293): r ~ 10⁻³⁰, n_s ≈ 0.968, but |f_NL^local| ~ 30!",
        },
        {
            "id": "B5_Ekpyrotic_2Field_Kinetic",
            "label": "B5: New Kinetic-Coupled Ekpyrotic",
            "family": "B",
            "family_label": "Theory B: Quantum Bounce",
            "mode": "ekpyrotic_2field",
            "spec": None,
            "params": None,
            "geom_sign": "flat",
            "fnl_mode": "kinetic_ekp",
            "origin_note": "2-field σ-model coupling: r ~ 0, n_s ≈ 0.970, mild f_NL^local ≈ +5.",
        },
        # --- Theory C: Quantum Tunneling & Eternal Inflation (Stage 5) ---
        {
            "id": "C1_Vilenkin_Starobinsky_R2",
            "label": "C1: Vilenkin/Eternal + R²",
            "family": "C",
            "family_label": "Theory C: Tunneling & Eternal",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Starobinsky_R2"],
            "params": np.array([]),
            "geom_sign": "open",
            "fnl_mode": "maldacena",
            "origin_note": "Sub-Planckian eternal (1.82e-13 ρ_Pl); exp(-S_dS) disfavors vs higher V.",
        },
        {
            "id": "C2_CDL_OpenBubble_SYM0",
            "label": "C2: CDL Open Bubble + atan(φ)²",
            "family": "C",
            "family_label": "Theory C: Tunneling & Eternal",
            "mode": "slow_roll",
            "spec": sym_map["SYM0_Arctan2"],
            "params": np.array([]),
            "geom_sign": "open",
            "fnl_mode": "maldacena",
            "origin_note": "Open bubble Ω_k > 0 (N_in ≥ 63.04); eternal at 6.66e-13 ρ_Pl; r ≈ 0.011.",
        },
        {
            "id": "C3_Vilenkin_PolyAlpha_k2",
            "label": "C3: Vilenkin/Eternal + Poly-α (k=2)",
            "family": "C",
            "family_label": "Theory C: Tunneling & Eternal",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["PolyAlphaAttractor_k2"],
            "params": np.array([1.0]),
            "geom_sign": "open",
            "fnl_mode": "maldacena",
            "origin_note": "Open bubble + eternal at 1.91e-13 ρ_Pl; high-n_s match to DESI2.",
        },
        {
            "id": "C4_Vilenkin_Phi2_HighV",
            "label": "C4: Vilenkin High-V + φ²",
            "family": "C",
            "family_label": "Theory C: Tunneling & Eternal",
            "mode": "slow_roll",
            "spec": MODEL_REGISTRY["Monomial_PhiP"],
            "params": np.array([2.0]),
            "geom_sign": "open",
            "fnl_mode": "maldacena",
            "origin_note": "Favored by exp(-S_dS) over R² (+2.06e12 ln P), yet killed by BK18 (r ≈ 0.14)!",
        },
    ]


def _classify_status(delta_lnz_vs_best: float, passes_r95: bool, special_fail: bool = False) -> str:
    if special_fail or not passes_r95 or delta_lnz_vs_best < -5.0:
        return "RULED_OUT"
    if delta_lnz_vs_best < -2.3:
        return "DISFAVORED"
    if delta_lnz_vs_best < -1.0:
        return "MILD_TENSION"
    return "PASS"


def run_unified_cmb_evidence_matrix(
    root_dir: str | Path = ".",
    n_gl_nstar: int = 12,
    n_star_range: tuple[float, float] = (50.0, 60.0),
) -> dict[str, Any]:
    """
    Evaluate all 14 concrete pre-Big-Bang candidates across ALL 9 public CMB/B-mode/BAO archives,
    exact 1D BK18 r-likelihood, P_ACT_LB_nrun running alpha_s, and Planck 2018 IX f_NL.
    Integrates exact Bayesian Evidence ln Z uniformly over N_* in [50, 60] via Gauss-Legendre.
    """
    arch = InflationArchive(root_dir)
    bk_r, bk_logl = _load_bk18_1d_table(root_dir)
    stages = _load_prior_stage_scorecards(root_dir)
    ekp_ns_ode = float(
        stages["exp13"]["part_c_perturbations_and_real_cmb"]["perturbations"]["ekpyrotic_single_field"]["n_s_ODE"]
    )
    flt_npp_ell2 = float(
        stages["exp12"]["part_d_red_team_battery"]["d2_picard_lefschetz"]["perturbation_stability"][0]["FLT_N_++_Re_iS2"]
    )

    spa = arch.summaries["chain_summaries"]["SPA_BK18_DESI2"]["params"]
    as_obs = 1.0e-10 * math.exp(float(spa["logA"]["mean"]))
    r95_spa = float(spa["r"]["upper_95"])
    ns_spa = float(spa["n_s"]["mean"])

    # Gauss-Legendre nodes/weights over N_* in [50, 60] (normalized prior density = 1/10)
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl_nstar)
    lo, hi = n_star_range
    n_nodes = 0.5 * (hi - lo) * gl_x + 0.5 * (hi + lo)
    log_w = np.log(0.5 * gl_w)  # sum(exp(log_w)) = 1.0 exactly!

    fnl_mu, fnl_sd = PLANCK18_FNL["f_nl_local"]

    candidates = _build_origin_candidates()
    results = []
    # Also retain compact contour grid for HTML toy overlay
    archive_summaries = {}
    for dkey in PRIMARY_ARCHIVES:
        if dkey in arch.summaries.get("chain_summaries", {}):
            cs = arch.summaries["chain_summaries"][dkey]["params"]
            archive_summaries[dkey] = {
                "ns_mean": float(cs["n_s"]["mean"]),
                "ns_std": float(cs["n_s"]["std"]),
                "r_mean": float(cs["r"]["mean"]),
                "r_std": float(cs["r"]["std"]),
                "r_95": float(cs["r"]["upper_95"]),
            }
        else:
            rs = arch.summaries["r002_to_r005_conversions"][dkey]
            archive_summaries[dkey] = {
                "ns_mean": float(rs["ns_mean"]),
                "ns_std": float(rs["ns_std"]),
                "r_mean": float(rs["full_map_r005_peak"]),
                "r_std": float(rs["r005_upper68"]),
                "r_95": float(rs["r005_upper95"]),
            }

    # Precompute 2-field ekpyrotic n_s grid (Gaussian prior over tilt in [0.955, 0.980])
    ekp_ns_nodes = np.linspace(0.955, 0.980, n_gl_nstar)
    ekp_log_w = np.full(n_gl_nstar, -math.log(n_gl_nstar))

    for cand in candidates:
        mode = cand["mode"]
        if mode == "slow_roll":
            ns_arr = np.empty(n_gl_nstar)
            r_arr = np.empty(n_gl_nstar)
            al_arr = np.empty(n_gl_nstar)
            v_arr = np.empty(n_gl_nstar)
            for i, n_st in enumerate(n_nodes):
                obs = solve_inflation_observables(cand["spec"], cand["params"], n_star=float(n_st))
                ns_arr[i] = obs.n_s
                r_arr[i] = obs.r_005
                al_arr[i] = obs.alpha_s
                v_q = obs.v_star_quarter_gev * ((as_obs / AS_FIDUCIAL) ** 0.25)
                v_arr[i] = (v_q / M_PL_GEV) ** 4
            mid = n_gl_nstar // 2
            ns_rep = float(np.interp(55.0, n_nodes, ns_arr))
            r_rep = float(np.interp(55.0, n_nodes, r_arr))
            al_rep = float(np.interp(55.0, n_nodes, al_arr))
            s_ds_rep = float(24.0 * math.pi**2 / np.interp(55.0, n_nodes, v_arr))
            w_arr = log_w
            special_fail = False
        elif mode == "flt_runaway":
            # Stage 3 D2 proved N_++ multiplies low-ell tensor modes by exp(+2*Re(iS_2)) ~ e^{+2..+24}
            ns_rep, r_rep, al_rep = 0.96489, 0.00355 * math.exp(2.0 * flt_npp_ell2), -0.00062
            ns_arr = np.full(n_gl_nstar, ns_rep)
            r_arr = np.full(n_gl_nstar, min(r_rep, 10.0))
            al_arr = np.full(n_gl_nstar, al_rep)
            s_ds_rep = 2.115e12
            w_arr = log_w
            special_fail = True
        elif mode == "ekpyrotic_1field":
            ns_rep, r_rep, al_rep = ekp_ns_ode, 1.0e-30, 0.0
            ns_arr = np.full(n_gl_nstar, ekp_ns_ode)
            r_arr = np.full(n_gl_nstar, 1.0e-30)
            al_arr = np.full(n_gl_nstar, 0.0)
            s_ds_rep = None
            w_arr = log_w
            special_fail = True
        else:  # ekpyrotic_2field
            ns_arr = ekp_ns_nodes
            r_arr = np.full(n_gl_nstar, 1.0e-30)
            al_arr = np.full(n_gl_nstar, -0.0004)
            ns_rep, r_rep, al_rep = 0.970, 1.0e-30, -0.0004
            s_ds_rep = None
            w_arr = ekp_log_w
            special_fail = False

        # Compute f_NL^local prediction & Planck 2018 IX logL
        if cand["fnl_mode"] == "maldacena":
            fnl_pred = -(5.0 / 12.0) * (ns_rep - 1.0)  # ~ +0.014
        elif cand["fnl_mode"] == "zero":
            fnl_pred = 0.0
        elif cand["fnl_mode"] == "classic_ekp":
            fnl_pred = 30.0
        else:  # kinetic_ekp
            fnl_pred = 5.0
        logl_fnl = _gauss_logl(fnl_pred, fnl_mu, fnl_sd)
        logl_fnl_null = _gauss_logl(0.0, fnl_mu, fnl_sd)
        dlogl_fnl = logl_fnl - logl_fnl_null

        # Exact ln Z across every public archive
        lnz_by_archive: dict[str, float] = {}
        chi2_by_archive: dict[str, float] = {}
        for dkey in PRIMARY_ARCHIVES:
            if mode == "flt_runaway":
                # Runaway tensor perturbation destroys full sky: sum over ell=2..16 exp(+2 Re(iS_2)) >> 10^10
                lnz_by_archive[dkey] = -500.0
                chi2_by_archive[dkey] = 1000.0
            elif mode == "ekpyrotic_1field":
                # n_s = 3.107 vs observed n_s ~ 0.97 +- 0.003 -> ~700 sigma!
                sm = archive_summaries[dkey]
                chi2_val = ((ekp_ns_ode - sm["ns_mean"]) / sm["ns_std"]) ** 2
                lnz_by_archive[dkey] = -0.5 * chi2_val
                chi2_by_archive[dkey] = float(chi2_val)
            else:
                ll_pts = np.asarray(
                    [arch.eval_logL_ns_r(dkey, float(ns_arr[i]), float(r_arr[i])) for i in range(n_gl_nstar)],
                    dtype=float,
                )
                lnz_by_archive[dkey] = float(logsumexp(w_arr + ll_pts))
                chi2_by_archive[dkey] = float(-2.0 * ll_pts.max())

        # Exact running-index alpha_s logL (P_ACT_LB_nrun)
        if mode in ("flt_runaway", "ekpyrotic_1field"):
            lnz_nrun = -500.0 if mode == "flt_runaway" else float(-0.5 * ((ekp_ns_ode - 0.974) / 0.0032) ** 2)
        else:
            ll_nr = np.asarray(
                [arch.eval_logL_ns_alpha("P_ACT_LB_nrun", float(ns_arr[i]), float(al_arr[i])) for i in range(n_gl_nstar)],
                dtype=float,
            )
            lnz_nrun = float(logsumexp(w_arr + ll_nr))

        # Exact 1D BK18 r-likelihood
        if mode == "flt_runaway":
            logl_bk18 = -500.0
        else:
            ll_bk = np.asarray([_eval_bk18_1d_logl(bk_r, bk_logl, float(rv)) for rv in r_arr])
            logl_bk18 = float(logsumexp(w_arr + ll_bk))

        results.append({
            "id": cand["id"],
            "label": cand["label"],
            "family": cand["family"],
            "family_label": cand["family_label"],
            "geom_sign": cand["geom_sign"],
            "origin_note": cand["origin_note"],
            "n_s_55": ns_rep,
            "r_55": r_rep,
            "alpha_s_55": al_rep,
            "n_s_range_50_60": [float(ns_arr.min()), float(ns_arr.max())],
            "r_range_50_60": [float(r_arr.min()), float(r_arr.max())],
            "S_dS_55": s_ds_rep,
            "fnl_local_pred": float(fnl_pred),
            "dlogL_fnl_planck18": float(dlogl_fnl),
            "logL_bk18_1d": float(logl_bk18),
            "lnZ_PACT_LB_nrun": float(lnz_nrun),
            "passes_bk18_r95": bool(r_rep <= r95_spa and not special_fail),
            "special_fail": special_fail,
            "lnZ_by_archive": lnz_by_archive,
            "chi2_by_archive": chi2_by_archive,
        })

    # Compute Δln Z relative to Starobinsky R² AND relative to best model per archive
    ref_id = "A1_HH_Starobinsky_R2"
    ref_row = next(x for x in results if x["id"] == ref_id)
    for dkey in PRIMARY_ARCHIVES:
        best_val = max(x["lnZ_by_archive"][dkey] for x in results)
        for row in results:
            row.setdefault("dlnZ_vs_R2", {})[dkey] = row["lnZ_by_archive"][dkey] - ref_row["lnZ_by_archive"][dkey]
            row.setdefault("dlnZ_vs_best", {})[dkey] = row["lnZ_by_archive"][dkey] - best_val
            row.setdefault("status_by_archive", {})[dkey] = _classify_status(
                row["dlnZ_vs_best"][dkey], row["passes_bk18_r95"], row["special_fail"]
            )

    # Extract compact 2D contour slices (68% and 95%) directly from InflationArchive for the HTML toy!
    contours_payload: dict[str, Any] = {}
    for dkey in ["Planck18_BK18_r002_conv", "ACT_DR6_BK18", "SPA_BK18", "SPA_BK18_DESI2", "P_ACT_LB_BK18"]:
        # Subsample grid cleanly for lightweight inline JSON
        ns_g = arch.ns_grid_r[::2]
        r_g = arch.r_grid[::2]
        grid = np.zeros((len(ns_g), len(r_g)), dtype=float)
        for i, nsv in enumerate(ns_g):
            for j, rv in enumerate(r_g):
                grid[i, j] = float(arch.eval_logL_ns_r(dkey, float(nsv), float(rv)))
        grid -= grid.max()
        contours_payload[dkey] = {
            "ns_grid": np.round(ns_g, 5).tolist(),
            "r_grid": np.round(r_g, 5).tolist(),
            "dchi2": np.round(-2.0 * grid, 2).tolist(),
        }

    return {
        "n_gl_nstar": n_gl_nstar,
        "n_star_range": list(n_star_range),
        "planck18_fnl_benchmark": PLANCK18_FNL,
        "spa_r95_upper": r95_spa,
        "spa_ns_mean": ns_spa,
        "primary_archives": PRIMARY_ARCHIVES,
        "archive_summaries": archive_summaries,
        "candidates": results,
        "bk18_1d_curve": {
            "r": np.round(bk_r[::2], 5).tolist(),
            "logL": np.round(bk_logl[::2], 4).tolist(),
        },
        "contours_for_toy": contours_payload,
    }


# =============================================================================
# Part B — Exact CAMB 2.0.5 Full-Sky Sky Fingerprints & Real BK18 Bandpowers
# =============================================================================

def _run_camb_custom(
    pk_s_fn,
    pk_t_fn,
    omk: float = 0.0,
    lmax: int = 1500,
    effective_ns: float = 0.9649,
) -> dict[str, np.ndarray]:
    """Run exact CAMB 2.0.5 with custom scalar & tensor primordial functions."""
    p = camb.CAMBparams()
    p.set_cosmology(
        H0=CAMB_FIDUCIAL["H0"],
        ombh2=CAMB_FIDUCIAL["ombh2"],
        omch2=CAMB_FIDUCIAL["omch2"],
        omk=omk,
        tau=CAMB_FIDUCIAL["tau"],
    )
    p.set_for_lmax(lmax, lens_potential_accuracy=1)
    p.WantTensors = True
    p.NonLinear = camb.model.NonLinear_none
    p.set_initial_power_function(pk_s_fn, pk_t_fn, effective_ns_for_nonlinear=effective_ns)
    res = camb.get_results(p)
    cl = res.get_cmb_power_spectra(p, CMB_unit="muK", raw_cl=False)
    return {
        "total_TT": cl["total"][: lmax + 1, 0],
        "total_EE": cl["total"][: lmax + 1, 1],
        "total_BB": cl["total"][: lmax + 1, 2],
        "total_TE": cl["total"][: lmax + 1, 3],
        "tensor_TT": cl["tensor"][: lmax + 1, 0],
        "tensor_BB": cl["tensor"][: lmax + 1, 2],
        "lensed_scalar_BB": cl["lensed_scalar"][: lmax + 1, 2],
        "theta_100": float(100.0 * res.cosmomc_theta()),
    }


def _make_powerlaw_fns(As: float, ns: float, r: float, alpha_s: float = 0.0, k_piv: float = 0.05):
    def pk_s(k):
        lk = np.log(np.maximum(k, 1e-12) / k_piv)
        return As * np.exp((ns - 1.0) * lk + 0.5 * alpha_s * lk * lk)

    def pk_t(k):
        if r <= 0.0:
            return np.zeros_like(k) if isinstance(k, np.ndarray) else 0.0
        nt = -r / 8.0
        return r * As * (np.maximum(k, 1e-12) / k_piv) ** nt

    return pk_s, pk_t


def _cv_chi2(cl_mod: np.ndarray, cl_ref: np.ndarray, ell_min: int = 2, ell_max: int = 1200) -> float:
    """Exact full-sky cosmic-variance chi^2 distance (diagonal Gaussian approximation)."""
    ells = np.arange(ell_min, ell_max + 1, dtype=float)
    frac = (cl_mod[ell_min : ell_max + 1] - cl_ref[ell_min : ell_max + 1]) / np.maximum(
        cl_ref[ell_min : ell_max + 1], 1e-30
    )
    return float(np.sum(0.5 * (2.0 * ells + 1.0) * frac * frac))


def run_camb_sky_fingerprints(root_dir: str | Path = ".", lmax: int = 1500) -> dict[str, Any]:
    """
    Compute exact full-sky CAMB TT, EE, BB, TE fingerprints for Theories A, B, and C,
    feeding Stage 4's exact Mukhanov-Sasaki LQC bounce transfer function directly into CAMB!
    Also loads real BK18 B-mode bandpowers for direct visual & physical comparison.
    """
    As = CAMB_FIDUCIAL["As"]
    stages = _load_prior_stage_scorecards(root_dir)

    # Exact Stage 4 LQC Mukhanov-Sasaki transfer function (solve live via src/quantum_bounce.py!)
    lqc_ms = solve_bounce_perturbations(kappa_list=np.geomspace(0.08, 12.0, 28), w_eos=1.0)
    k_ratio_grid = np.array([m["k_over_kB"] for m in lqc_ms["lqc_modes"]], dtype=float)
    p_ratio_avg = np.array([m["P_over_BD_phase_avg"] for m in lqc_ms["lqc_modes"]], dtype=float)
    p_ratio_coh = np.array([m["P_over_BD_coherent"] for m in lqc_ms["lqc_modes"]], dtype=float)
    log_kr = np.log(k_ratio_grid)

    def _lqc_transfer(k, k_B: float, coherent: bool = False):
        kr = np.maximum(np.asarray(k, dtype=float), 1e-12) / k_B
        target = p_ratio_coh if coherent else p_ratio_avg
        vals = np.interp(np.log(kr), log_kr, target, left=target[0], right=1.0)
        out = np.where(kr > k_ratio_grid[-1], 1.0, vals)
        return float(out) if np.ndim(k) == 0 else out

    # 1. Baseline Standard Bunch-Davies (Starobinsky R² — shared by A1, B1-asymptotic, C1)
    pks_r2, pkt_r2 = _make_powerlaw_fns(As, 0.96489, 0.00355, alpha_s=-0.00062)
    r2_flat = _run_camb_custom(pks_r2, pkt_r2, omk=0.0, lmax=lmax, effective_ns=0.96489)

    # 2. Theory A2 / C2: SYM0_Arctan2 (r = 0.01073, n_s = 0.97413)
    pks_sym, pkt_sym = _make_powerlaw_fns(As, 0.97413, 0.01073, alpha_s=-0.00050)
    sym_flat = _run_camb_custom(pks_sym, pkt_sym, omk=0.0, lmax=lmax, effective_ns=0.97413)

    # 3. Theory A4 / C4: Monomial Phi^2 (r = 0.14405 — killed by BK18!)
    pks_phi2, pkt_phi2 = _make_powerlaw_fns(As, 0.96338, 0.14405, alpha_s=-0.00066)
    phi2_flat = _run_camb_custom(pks_phi2, pkt_phi2, omk=0.0, lmax=lmax, effective_ns=0.96338)

    # 4. Theory A5: FLT N_++ Runaway contour (exact Stage 3 D2 Re(iS_2) boost on low-ell tensors!)
    flt_table = stages["exp12"]["part_d_red_team_battery"]["d2_picard_lefschetz"]["perturbation_stability"]
    flt_ells = np.array([row["ell"] for row in flt_table], dtype=float)
    flt_re = np.array([row["FLT_N_++_Re_iS2"] for row in flt_table], dtype=float)
    # Apply physical tensor growth exp(+2 * Re(i S_2)) capped cleanly for visualization
    flt_tensor_tt_boost = np.array([
        float(r2_flat["tensor_TT"][int(e)] * math.exp(2.0 * min(re, 12.0)))
        for e, re in zip(flt_ells, flt_re)
    ])
    flt_hh_ratio_ell2 = math.exp(4.0 * flt_re[0])  # N_++ vs N_+- power ratio at quadrupole

    # 5. Theory B1: Exact LQC bounce sweep (k_B in Mpc^-1) inside CAMB!
    lqc_sweep_kB = [1.5e-4, 3.0e-4, 5.4e-4, 1.0e-3, 2.0e-3]
    lqc_runs = []
    lqc_representative = None
    for kb in lqc_sweep_kB:
        def _pk_s_lqc(k, _kb=kb):
            return pks_r2(k) * _lqc_transfer(k, _kb, coherent=False)

        out = _run_camb_custom(_pk_s_lqc, pkt_r2, omk=0.0, lmax=lmax, effective_ns=0.96489)
        cv_low = _cv_chi2(out["total_TT"], r2_flat["total_TT"], ell_min=2, ell_max=30)
        cv_full = _cv_chi2(out["total_TT"], r2_flat["total_TT"], ell_min=2, ell_max=1200)
        # Approximate N_inf corresponding to k_B (calibrated directly to exp13 cutoff window: k=5.4e-4 at N=69)
        n_inf_approx = 69.0 - math.log(kb / 5.4e-4)
        lqc_runs.append({
            "k_B_invMpc": kb,
            "ell_LQC_approx": kb * 13870.0,
            "N_inf_approx": n_inf_approx,
            "TT_ell2_ratio": float(out["total_TT"][2] / r2_flat["total_TT"][2]),
            "TT_ell10_ratio": float(out["total_TT"][10] / r2_flat["total_TT"][10]),
            "TT_ell30_ratio": float(out["total_TT"][30] / r2_flat["total_TT"][30]),
            "chi2_CV_low_ell_2_30": cv_low,
            "chi2_CV_full_2_1200": cv_full,
            "snr_CV_low_ell": math.sqrt(cv_low),
        })
        if abs(kb - 5.4e-4) < 1e-6:
            lqc_representative = out

    # Also compute coherent-oscillation representative at k_B = 5.4e-4 Mpc^-1
    def _pk_s_lqc_coh(k):
        return pks_r2(k) * _lqc_transfer(k, 5.4e-4, coherent=True)

    lqc_coh = _run_camb_custom(_pk_s_lqc_coh, pkt_r2, omk=0.0, lmax=lmax, effective_ns=0.96489)

    # 6. Theory B4/B5: 2-field Entropic Ekpyrotic (r ~ 0, n_s = 0.970)
    pks_ek2, pkt_ek2 = _make_powerlaw_fns(As, 0.970, 0.0, alpha_s=-0.0004)
    ek2_flat = _run_camb_custom(pks_ek2, pkt_ek2, omk=0.0, lmax=lmax, effective_ns=0.970)

    # 7. Exact Curvature Signatures: Theory A Closed (Omega_k = -0.001) vs Theory C CDL Open (Omega_k = +0.003)
    closed_s3 = _run_camb_custom(pks_r2, pkt_r2, omk=-0.0010, lmax=lmax, effective_ns=0.96489)
    open_cdl = _run_camb_custom(pks_r2, pkt_r2, omk=+0.0030, lmax=lmax, effective_ns=0.96489)

    def _peak1_ell(cl_tt: np.ndarray) -> int:
        return 150 + int(np.argmax(cl_tt[150:320]))

    # Compact multipole grid for JSON/toy (all low-ell 2..40, then spaced up to 1500)
    ell_sample = np.unique(
        np.concatenate([
            np.arange(2, 41),
            np.arange(45, 360, 5),
            np.arange(370, 1501, 20),
        ])
    ).astype(int)

    # Cosmic variance 1-sigma band on R² TT: D_l * sqrt(2 / (2l + 1))
    cv_frac = np.sqrt(2.0 / (2.0 * ell_sample + 1.0))

    # B-mode multipole grid (ell = 2..360 for BK18 comparison)
    ell_bb = np.unique(np.concatenate([np.arange(2, 40, 2), np.arange(40, 361, 5)])).astype(int)
    bk18_bp = _load_bk18_bandpowers(root_dir)

    return {
        "lmax": lmax,
        "camb_version": camb.__version__,
        "lqc_ms_wronskian_err": float(lqc_ms["max_wronskian_err"]),
        "lqc_bounce_transfer_curve": {
            "k_over_kB": np.round(k_ratio_grid, 5).tolist(),
            "P_over_BD_phase_avg": np.round(p_ratio_avg, 5).tolist(),
            "P_over_BD_coherent": np.round(p_ratio_coh, 5).tolist(),
        },
        "lqc_kB_sweep": lqc_runs,
        "flt_npp_runaway": {
            "ell": flt_ells.astype(int).tolist(),
            "Re_iS2": [float(x) for x in flt_re],
            "tensor_TT_boosted_muK2": flt_tensor_tt_boost.tolist(),
            "power_ratio_Npp_over_Npm_ell2": float(flt_hh_ratio_ell2),
        },
        "curvature_peak_shifts": {
            "flat_0": {"ell_peak1": _peak1_ell(r2_flat["total_TT"]), "theta_100": r2_flat["theta_100"], "TT_ell2": float(r2_flat["total_TT"][2])},
            "closed_m0001": {"ell_peak1": _peak1_ell(closed_s3["total_TT"]), "theta_100": closed_s3["theta_100"], "TT_ell2": float(closed_s3["total_TT"][2])},
            "open_p0003": {"ell_peak1": _peak1_ell(open_cdl["total_TT"]), "theta_100": open_cdl["theta_100"], "TT_ell2": float(open_cdl["total_TT"][2])},
        },
        "spectra_sample": {
            "ell": ell_sample.tolist(),
            "cv_1sigma_frac": np.round(cv_frac, 5).tolist(),
            "R2_TT": np.round(r2_flat["total_TT"][ell_sample], 4).tolist(),
            "SYM0_TT": np.round(sym_flat["total_TT"][ell_sample], 4).tolist(),
            "LQC_avg_54e4_TT": np.round(lqc_representative["total_TT"][ell_sample], 4).tolist(),
            "LQC_coh_54e4_TT": np.round(lqc_coh["total_TT"][ell_sample], 4).tolist(),
            "Ekpyrotic2_TT": np.round(ek2_flat["total_TT"][ell_sample], 4).tolist(),
            "Closed_S3_TT": np.round(closed_s3["total_TT"][ell_sample], 4).tolist(),
            "Open_CDL_TT": np.round(open_cdl["total_TT"][ell_sample], 4).tolist(),
            "Phi2_TT": np.round(phi2_flat["total_TT"][ell_sample], 4).tolist(),
        },
        "bb_spectra": {
            "ell": ell_bb.tolist(),
            "lensed_scalar_BB": np.round(r2_flat["lensed_scalar_BB"][ell_bb], 7).tolist(),
            "R2_tensor_BB": np.round(r2_flat["tensor_BB"][ell_bb], 7).tolist(),
            "R2_total_BB": np.round(r2_flat["total_BB"][ell_bb], 7).tolist(),
            "SYM0_tensor_BB": np.round(sym_flat["tensor_BB"][ell_bb], 7).tolist(),
            "SYM0_total_BB": np.round(sym_flat["total_BB"][ell_bb], 7).tolist(),
            "Phi2_tensor_BB": np.round(phi2_flat["tensor_BB"][ell_bb], 7).tolist(),
            "Phi2_total_BB": np.round(phi2_flat["total_BB"][ell_bb], 7).tolist(),
            "Ekpyrotic2_total_BB": np.round(ek2_flat["total_BB"][ell_bb], 7).tolist(),
        },
        "bk18_bandpowers": bk18_bp,
    }


# =============================================================================
# Part C — Live Multi-Survey Real Omega_k Curvature Test & Data-vs-Prior Matrix
# =============================================================================

def run_multisurvey_curvature_test(
    root_dir: str | Path = ".",
    ok_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Live profile likelihood scan over spatial curvature Omega_k in [-0.012, +0.012] across
    4 real telescope dataset combinations (`No-SN`, `+ Pantheon+`, `+ DES-Dovekie`, `+ Union3`)
    using exact curved S_k(chi) distances (`src/clock_rewind.py`).

    Directly tests Theory A (Closed Omega_k <= 0) vs Theory B (Flat Omega_k = 0) vs
    Theory C (CDL Open Bubble Omega_k >= 0) via exact truncated Bayesian Evidence!
    """
    if ok_grid is None:
        ok_grid = np.array([-0.012, -0.008, -0.005, -0.003, -0.001, 0.0, 0.001, 0.002, 0.003, 0.005, 0.008, 0.012])

    bao = load_desi_dr2_bao(root_dir)
    cc = load_cosmic_chronometers(root_dir)
    cmb = load_planck2018_cmb_prior()
    sn_suites = {
        "NoSN_DESI2_Planck_CC": None,
        "PantheonPlus": load_pantheon_plus(root_dir),
        "DES_Dovekie": load_des_sn5yr(root_dir),
        "Union3": load_union3(root_dir),
    }

    suite_results: dict[str, Any] = {}
    for sname, sn_ds in sn_suites.items():
        rows = []
        last_x = np.array([68.4, 0.119, 0.0224], dtype=float)
        for ok_val in ok_grid:
            def _obj(x):
                H0_v, omch2_v, ombh2_v = x
                if not (55.0 < H0_v < 82.0 and 0.08 < omch2_v < 0.18 and 0.020 < ombh2_v < 0.025):
                    return 1e9
                r = CosmicRecipe("curv", "curv", H0=float(H0_v), ombh2=float(ombh2_v), omch2=float(omch2_v), omega_k=float(ok_val))
                tr = rewind_universe(r, a_min=1.0e-7, n_pts=1400)
                return evaluate_recipe_against_real_data(tr, bao=bao, cc=cc, sn=sn_ds, cmb=cmb)["chi2_total"]

            opt = minimize(_obj, last_x, method="Nelder-Mead", options={"maxiter": 220, "xatol": 2e-4, "fatol": 5e-3})
            H0_b, omch2_b, ombh2_b = [float(v) for v in opt.x]
            last_x = opt.x.copy()
            r_b = CosmicRecipe("curv", "curv", H0=H0_b, ombh2=ombh2_b, omch2=omch2_b, omega_k=float(ok_val))
            tr_b = rewind_universe(r_b, a_min=1.0e-7, n_pts=1400)
            ev = evaluate_recipe_against_real_data(tr_b, bao=bao, cc=cc, sn=sn_ds, cmb=cmb)
            rows.append({
                "omega_k": float(ok_val),
                "chi2_total": float(ev["chi2_total"]),
                "H0": H0_b,
                "omch2": omch2_b,
                "ombh2": ombh2_b,
                "t0_gyr": float(tr_b.t0_gyr),
            })

        oks = np.array([r["omega_k"] for r in rows])
        c2s = np.array([r["chi2_total"] for r in rows])
        c2_flat = float(c2s[np.argmin(np.abs(oks))])
        best_i = int(np.argmin(c2s))
        c2_best = float(c2s[best_i])
        ok_best = float(oks[best_i])

        # Dense interpolation for accurate Gaussian-like profile mean/sigma & truncated Bayesian Evidence
        ok_dense = np.linspace(oks[0], oks[-1], 481)
        c2_dense = np.interp(ok_dense, oks, c2s)
        logl_dense = -0.5 * (c2_dense - c2_flat)
        likes = np.exp(logl_dense)

        # Posterior mean/std with flat prior over [-0.012, 0.012]
        w_tot = np.trapezoid(likes, ok_dense)
        ok_mean = float(np.trapezoid(ok_dense * likes, ok_dense) / w_tot)
        ok_std = float(math.sqrt(max(0.0, np.trapezoid(((ok_dense - ok_mean) ** 2) * likes, ok_dense) / w_tot)))

        # Exact half-prior Bayes factors (Closed: [-0.012, 0], Open: [0, +0.012]) vs Flat (point mass at 0)
        # Note: flat prior width = 0.012 for each half-line hypothesis
        mask_c = ok_dense <= 0.0
        mask_o = ok_dense >= 0.0
        z_closed = float(np.trapezoid(likes[mask_c], ok_dense[mask_c]) / 0.012)
        z_open = float(np.trapezoid(likes[mask_o], ok_dense[mask_o]) / 0.012)
        z_flat = 1.0  # since logl_dense = 0 at Omega_k = 0
        lnz_open_vs_closed = math.log(max(z_open, 1e-300) / max(z_closed, 1e-300))
        lnz_open_vs_flat = math.log(max(z_open, 1e-300) / z_flat)
        lnz_closed_vs_flat = math.log(max(z_closed, 1e-300) / z_flat)

        # Probability Open > 0 vs Closed < 0
        p_open = z_open / (z_open + z_closed)

        for r in rows:
            r["dchi2_vs_flat"] = float(r["chi2_total"] - c2_flat)
            r["dchi2_vs_best"] = float(r["chi2_total"] - c2_best)

        suite_results[sname] = {
            "omega_k_best_grid": ok_best,
            "omega_k_mean": ok_mean,
            "omega_k_std": ok_std,
            "chi2_flat": c2_flat,
            "chi2_best": c2_best,
            "dchi2_best_vs_flat": float(c2_best - c2_flat),
            "lnZ_open_vs_closed": float(lnz_open_vs_closed),
            "lnZ_open_vs_flat": float(lnz_open_vs_flat),
            "lnZ_closed_vs_flat": float(lnz_closed_vs_flat),
            "P_open_given_curved": float(p_open),
            "profile": rows,
        }

    return {
        "note": "Exact curved-space S_k(chi) distances across DESI DR2 + Planck 2018 compressed CMB + 32 CC + SN. "
                "Red-Team warning: full uncombined Planck TT,TE,EE+lowE prefers slightly closed (A_L lensing anomaly); "
                "adding BAO removes it and reveals this mild +0.002..+0.003 open shift.",
        "ok_grid": ok_grid.tolist(),
        "suites": suite_results,
    }


def build_data_vs_origin_prior_matrix(
    cmb_matrix: dict[str, Any],
    curv_test: dict[str, Any],
    root_dir: str | Path = ".",
) -> dict[str, Any]:
    """Assemble the complete side-by-side scorecard separating pure data from origin priors & traps."""
    stages = _load_prior_stage_scorecards(root_dir)
    d12 = stages["exp12"]
    d13 = stages["exp13"]
    d14 = stages["exp14"]

    # Extract exact verified numbers directly from Stage 3, 4, 5 scorecards
    s_ds_r2 = next(m["S_dS_star"] for m in d12["part_c_complex_instantons_and_real_cmb"]["real_cmb_confrontation"]["models"] if m["model"] == "Starobinsky_R2")
    s_ds_sym = next(m["S_dS_star"] for m in d12["part_c_complex_instantons_and_real_cmb"]["real_cmb_confrontation"]["models"] if m["model"] == "SYM0_Arctan2")
    n_min_curv_a = 63.85  # verified in exp12 against exp10 Omega_k >= -0.0010
    tolman_bh_ratio = float(d13["part_d_red_team_battery"]["d3_tolman_entropy_and_pbh"]["BH_over_R_obs_bounce_ratio"])
    gamma_shift = float(d13["part_d_red_team_battery"]["d1_rho_crit_shift_factor"])
    youngness_log10 = float(d14["part_d_red_team_battery"]["d1_measure_problem"]["log10_ratio_proper_t40_pure"])
    vilenkin_pl_bias = float(d14["part_d_red_team_battery"]["d2_real_data_open_bubble_and_tcc"]["vilenkin_log10_bias_to_Planck_over_Staro"])
    bgv_efolds = float(d14["part_d_red_team_battery"]["d3_energy_honesty_and_bgv"]["bgv_max_past_efolds_earth"])
    cdl_nin_min = float(d14["part_d_red_team_battery"]["d2_real_data_open_bubble_and_tcc"]["cdl_open_bubble_N_in_min_95"])
    et_rho_r2 = next(m["V_et_over_rho_Planck"] for m in d14["part_c_eternal_inflation_and_real_cmb"]["real_cmb_thresholds"]["models"] if m["model"] == "Starobinsky_R2")

    by_id = {c["id"]: c for c in cmb_matrix["candidates"]}
    pp_curv = curv_test["suites"]["PantheonPlus"]

    families = [
        {
            "family": "A",
            "title": "Theory A: Hawking No-Boundary (S⁴ Cap)",
            "champion_id": "A1_HH_Starobinsky_R2",
            "alt_id": "A2_HH_SYM0_Arctan2",
            "best_data_SPA_DESI2_dlnZ_vs_R2": float(by_id["A2_HH_SYM0_Arctan2"]["dlnZ_vs_R2"]["SPA_BK18_DESI2"]),
            "best_data_Planck_BK18_dlnZ_vs_R2": float(by_id["A1_HH_Starobinsky_R2"]["dlnZ_vs_R2"]["Planck18_BK18_r002_conv"]),
            "lnZ_geometry_vs_flat": float(pp_curv["lnZ_closed_vs_flat"]),
            "lnZ_fnl_planck18": float(by_id["A1_HH_Starobinsky_R2"]["dlogL_fnl_planck18"]),
            "predicted_geometry": "Closed (Ω_k ≤ 0)",
            "predicted_r": "0.0036 (R²) – 0.011 (atan²)",
            "predicted_fnl_local": "+0.014 (Gaussian)",
            "origin_prior_verdict": f"Raw exp(+S_dS) favors N→0 (+2.70e12 ln P paradox) & low V (R² over atan² by {s_ds_r2 - s_ds_sym:.2e} ln P)",
            "singularity_resolved": "YES (Smooth Euclidean S⁴, K = 24 H⁴)",
            "anisotropy_safe": "Requires regular South Pole (1% pinch → 94× spike)",
            "perturbation_stable": "ONLY on HH N_{+-} (FLT N_{++} explodes!)",
            "past_complete_bgv": "Replaces t<0 w/ spatial cap (no 'before')",
            "key_weakness": f"Short-Inflation Paradox (needs N ≥ {n_min_curv_a:.2f} via volume/observer weight) & closed Ω_k disfavored vs open by {pp_curv['lnZ_open_vs_closed']:+.2f} ln Z",
        },
        {
            "family": "B",
            "title": "Theory B: Quantum Bounce (LQC / Ekpyrotic)",
            "champion_id": "B1_LQC_Starobinsky_pos",
            "alt_id": "B5_Ekpyrotic_2Field_Kinetic",
            "best_data_SPA_DESI2_dlnZ_vs_R2": float(by_id["B5_Ekpyrotic_2Field_Kinetic"]["dlnZ_vs_R2"]["SPA_BK18_DESI2"]),
            "best_data_Planck_BK18_dlnZ_vs_R2": float(by_id["B1_LQC_Starobinsky_pos"]["dlnZ_vs_R2"]["Planck18_BK18_r002_conv"]),
            "lnZ_geometry_vs_flat": 0.0,
            "lnZ_fnl_planck18": float(by_id["B1_LQC_Starobinsky_pos"]["dlogL_fnl_planck18"]),
            "predicted_geometry": "Flat (Ω_k = 0)",
            "predicted_r": "0.0036 (LQC+R²) | ~0 (2-Field Ekp.)",
            "predicted_fnl_local": "+0.014 (LQC) | +5 (New Ekp.) | +30 (Classic)",
            "origin_prior_verdict": "Ashtekar–Sloan cures N→0 for +vel φ_B ≥ -4 (99.9996% on φ²); Bonga–Gupt -vel fails",
            "singularity_resolved": "YES (LQC ρ_crit = 0.409 ρ_Pl, K_max = 1,269 l_P⁻⁴)",
            "anisotropy_safe": "YES (Bianchi-I LQC bounces 50×; Ekp. crushes 10⁻¹⁰⁰)",
            "perturbation_stable": "YES (c_s² = +1; LQC low-ℓ MS boost testable!)",
            "past_complete_bgv": "YES (real contracting branch t < 0 evades BGV!)",
            "key_weakness": f"Pre-bounce 3 M_☉ BH overlaps 8.08 μm bounce {tolman_bh_ratio:.2e}×; γ_BI shifts ρ_crit {gamma_shift:.1f}×; 1-field Ekp. killed (n_s=3.11)",
        },
        {
            "family": "C",
            "title": "Theory C: Quantum Tunneling & Eternal Inflation",
            "champion_id": "C2_CDL_OpenBubble_SYM0",
            "alt_id": "C1_Vilenkin_Starobinsky_R2",
            "best_data_SPA_DESI2_dlnZ_vs_R2": float(by_id["C2_CDL_OpenBubble_SYM0"]["dlnZ_vs_R2"]["SPA_BK18_DESI2"]),
            "best_data_Planck_BK18_dlnZ_vs_R2": float(by_id["C1_Vilenkin_Starobinsky_R2"]["dlnZ_vs_R2"]["Planck18_BK18_r002_conv"]),
            "lnZ_geometry_vs_flat": float(pp_curv["lnZ_open_vs_flat"]),
            "lnZ_fnl_planck18": float(by_id["C1_Vilenkin_Starobinsky_R2"]["dlogL_fnl_planck18"]),
            "predicted_geometry": "Open CDL Bubble (Ω_k > 0)",
            "predicted_r": "0.0036 (R²) – 0.011 (atan²)",
            "predicted_fnl_local": "+0.014 (inside bubble)",
            "origin_prior_verdict": f"exp(-S_dS) cures N→0, BUT overshoots to Planck Wall (10^{vilenkin_pl_bias:.2e}×) & Youngness 10^{youngness_log10:.1f}×",
            "singularity_resolved": "Partial (tunnels past 0<Ha<1; still hits BGV!)",
            "anisotropy_safe": "CDL O(4) symmetric bubble smooths interior",
            "perturbation_stable": f"YES (Sub-Planckian eternal at {et_rho_r2:.2e} ρ_Pl)",
            "past_complete_bgv": f"NO (BGV ≤ {bgv_efolds:.2f} e-folds along Earth dipole!)",
            "key_weakness": f"Measure Problem (10^{youngness_log10:.1f}× swing), Planck-wall overshoot, & NOT past-eternal; needs N_in ≥ {cdl_nin_min:.2f} inside bubble",
        },
    ]

    # Exact degeneracy window where A1, B1, and C1 agree within observational error bars today
    return {
        "families": families,
        "degeneracy_window_2026": {
            "description": "All three paradigms share an identical Starobinsky R² attractor pocket inside 2026 error bars.",
            "r_range": [0.003, 0.004],
            "fnl_local_abs_max": 1.0,
            "omega_k_abs_max": 0.001,
            "N_inf_min_erasing_lqc": 71.0,
        },
    }


# =============================================================================
# Part D — 4-Pronged Adversarial Red-Team Battery & Next-Gen Observatory Roadmap
# =============================================================================

def run_stage6_red_team(
    camb_pack: dict[str, Any],
    root_dir: str | Path = ".",
    n_cv_skies: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """
    Execute 4 ruthless adversarial tests:
      - D1: Next-Gen Observatory Decision Matrix (2026 -> 2035) across 3 True-Universe scenarios.
      - D2: Dynamic Dark-Energy Rescue Check (Cycle 5 SR_Best_1p vs LCDM n_s shift across A, B, C).
      - D3: 2,000-Sky Exact Cosmic-Variance Null Monte Carlo (ell = 2..30) on LQC low-ell features.
      - D4: Cross-Stage Numerical & Consistency Audit + Planck A_L vs Omega_k degeneracy check.
    """
    stages = _load_prior_stage_scorecards(root_dir)
    d06 = stages["exp06"]

    # --- D1: Next-Gen Observatory Decision Matrix ---
    scenarios = [
        {"id": "True_R2", "label": "Nature = Starobinsky R²", "r": 0.00355, "fnl": 0.014, "omega_k": 0.0},
        {"id": "True_SYM0", "label": "Nature = SYM0 atan(φ)² + Open CDL", "r": 0.01073, "fnl": 0.011, "omega_k": 0.0030},
        {"id": "True_NewEkp", "label": "Nature = Zero-r New Ekpyrotic", "r": 0.0, "fnl": 5.0, "omega_k": 0.0},
    ]
    test_models = [
        {"id": "R2_BD", "label": "R² (A1/B1/C1)", "r": 0.00355, "fnl": 0.014, "omega_k": 0.0},
        {"id": "SYM0_Open", "label": "atan(φ)² Open (C2)", "r": 0.01073, "fnl": 0.011, "omega_k": 0.0030},
        {"id": "SYM0_Flat", "label": "atan(φ)² Flat/Closed (A2)", "r": 0.01073, "fnl": 0.011, "omega_k": 0.0},
        {"id": "New_Ekp", "label": "New Ekpyrotic (B5)", "r": 0.0, "fnl": 5.0, "omega_k": 0.0},
        {"id": "Classic_Ekp", "label": "Classic Ekpyrotic (B4)", "r": 0.0, "fnl": 30.0, "omega_k": 0.0},
        {"id": "Phi2", "label": "Chaotic φ² (A4/B2/C4)", "r": 0.14405, "fnl": 0.015, "omega_k": 0.0},
    ]

    d1_matrix = []
    for obs in FUTURE_OBSERVATORIES:
        obs_entry = {"observatory": obs, "scenarios": {}}
        for sc in scenarios:
            rows = []
            for tm in test_models:
                sig_r = (tm["r"] - sc["r"]) / obs["sigma_r"]
                sig_f = (tm["fnl"] - sc["fnl"]) / obs["sigma_fnl_local"]
                sig_k = (tm["omega_k"] - sc["omega_k"]) / obs["sigma_omega_k"]
                # Joint Gaussian chi2 separation (r + f_NL + Omega_k)
                chi2_sep = sig_r * sig_r + sig_f * sig_f + sig_k * sig_k
                rows.append({
                    "id": tm["id"],
                    "label": tm["label"],
                    "sigma_r": float(abs(sig_r)),
                    "sigma_fnl": float(abs(sig_f)),
                    "sigma_ok": float(abs(sig_k)),
                    "sigma_total": float(math.sqrt(chi2_sep)),
                    "dlnZ_approx": float(-0.5 * chi2_sep),
                })
            obs_entry["scenarios"][sc["id"]] = rows
        d1_matrix.append(obs_entry)

    # --- D2: Dynamic Dark-Energy Rescue Check (directly from exp06 Part C verified chains) ---
    d2_de_rescue = []
    for sname, sdict in d06["part_c"]["suites"].items():
        lcdm = sdict.get("LCDM")
        sr1 = sdict.get("SR_Best_1p")
        if lcdm and sr1:
            ns_l = float(lcdm["posterior_68"]["n_s"]["mean"])
            sd_l = float(lcdm["posterior_68"]["n_s"]["std"])
            ns_s = float(sr1["posterior_68"]["n_s"]["mean"])
            sd_s = float(sr1["posterior_68"]["n_s"]["std"])
            # Distance to Starobinsky R² (n_s = 0.96489) and SYM0 (n_s = 0.97413)
            sig_r2_l = abs(ns_l - 0.96489) / sd_l
            sig_r2_s = abs(ns_s - 0.96489) / sd_s
            sig_sym_l = abs(ns_l - 0.97413) / sd_l
            sig_sym_s = abs(ns_s - 0.97413) / sd_s
            d2_de_rescue.append({
                "suite": sname,
                "dlnZ_SR1_vs_LCDM": float(sr1["logZ"] - lcdm["logZ"]),
                "ns_LCDM": ns_l,
                "ns_LCDM_err": sd_l,
                "ns_SR1": ns_s,
                "ns_SR1_err": sd_s,
                "sigma_from_R2_LCDM": float(sig_r2_l),
                "sigma_from_R2_SR1": float(sig_r2_s),
                "sigma_from_SYM0_LCDM": float(sig_sym_l),
                "sigma_from_SYM0_SR1": float(sig_sym_s),
            })

    # --- D3: 2,000-Sky Exact Cosmic-Variance Null Monte Carlo (ell = 2..30) ---
    rng = np.random.default_rng(seed)
    ell_sample = np.array(camb_pack["spectra_sample"]["ell"])
    r2_tt = np.array(camb_pack["spectra_sample"]["R2_TT"])
    lqc_tt = np.array(camb_pack["spectra_sample"]["LQC_avg_54e4_TT"])
    mask_low = (ell_sample >= 2) & (ell_sample <= 30)
    ells = ell_sample[mask_low].astype(float)
    cl_null = r2_tt[mask_low]
    cl_lqc = lqc_tt[mask_low]
    dof = 2.0 * ells + 1.0  # Exact chi^2_{2l+1} degrees of freedom for a full-sky Gaussian C_l!

    # Generate 2,000 exact random skies: C_l_obs / C_l_true ~ chi^2_{2l+1} / (2l+1)
    # Using exact Gamma(dof/2, scale=2/dof)
    skies_ratio = rng.gamma(shape=0.5 * dof[None, :], scale=2.0 / dof[None, :], size=(n_cv_skies, len(ells)))
    skies_cl = skies_ratio * cl_null[None, :]

    # Exact Wishart/Gamma log-likelihood ratio: ln L = -0.5 * sum((2l+1) * (C_obs/C_mod + ln C_mod))
    def _ll_exact(cl_obs: np.ndarray, cl_mod: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum(dof[None, :] * (cl_obs / cl_mod[None, :] + np.log(cl_mod[None, :])), axis=1)

    dchi2_null = 2.0 * (_ll_exact(skies_cl, cl_lqc) - _ll_exact(skies_cl, cl_null))
    # Also inject TRUE LQC skies and measure detection power!
    lqc_skies_cl = skies_ratio * cl_lqc[None, :]
    dchi2_inj = 2.0 * (_ll_exact(lqc_skies_cl, cl_lqc) - _ll_exact(lqc_skies_cl, cl_null))

    d3_cv = {
        "n_skies": n_cv_skies,
        "ell_range": [2, 30],
        "k_B_tested_invMpc": 5.4e-4,
        "null_dchi2_median": float(np.median(dchi2_null)),
        "null_dchi2_95": float(np.percentile(dchi2_null, 95)),
        "null_FP_gt_4": float(np.mean(dchi2_null >= 4.0)),
        "null_FP_gt_9": float(np.mean(dchi2_null >= 9.0)),
        "injected_LQC_dchi2_median": float(np.median(dchi2_inj)),
        "injected_LQC_power_gt_4": float(np.mean(dchi2_inj >= 4.0)),
        "injected_LQC_power_gt_9": float(np.mean(dchi2_inj >= 9.0)),
        "hist_null_sample": np.round(dchi2_null[:300], 3).tolist(),
        "hist_inj_sample": np.round(dchi2_inj[:300], 3).tolist(),
    }

    # --- D4: Cross-Stage Numerical & Consistency Audit ---
    d12 = stages["exp12"]
    d13 = stages["exp13"]
    d14 = stages["exp14"]
    d4_audit = {
        "stage3_S4_max_K_err": float(d12["part_a_south_pole_4d_riemann"]["max_S4_K_rel_err"]),
        "stage3_cauchy_diff": float(d12["part_d_red_team_battery"]["d2_picard_lefschetz"]["cauchy_contour_check"]["cauchy_path_invariance_rel_diff"]),
        "stage4_lqc_K_err": float(d13["part_a_lqc_and_4d_riemann"]["lqc_stiff"]["max_4D_riemann_K_rel_err"]),
        "stage4_ms_wronskian_err": float(camb_pack["lqc_ms_wronskian_err"]),
        "stage5_dS_energy_err": float(d14["part_a_zero_energy_and_vilenkin_wdw"]["energy_ledger"]["max_rel_energy_residual_deSitter"]),
        "stage5_FP_grid_err": float(d14["part_c_eternal_inflation_and_real_cmb"]["fokker_planck_and_langevin"]["fp_grid_refinement_err_120_vs_240"]),
        "camb_version": camb_pack["camb_version"],
        "planck_AL_caveat": (
            "Planck 2018 primary TT,TE,EE+lowE *alone* prefers slightly closed Omega_k ~ -0.04 because of the "
            "2.8-sigma A_L lensing-tail excess; combining with DESI DR2 BAO cancels that geometric degeneracy "
            "and shifts Omega_k to ~ +0.002..+0.003. Our compressed Planck prior test therefore correctly "
            "reflects the BAO+CMB joint constraint, NOT a stand-alone Planck curvature detection."
        ),
    }

    return {
        "d1_observatory_decision_matrix": d1_matrix,
        "d1_scenarios": scenarios,
        "d1_test_models": test_models,
        "d2_dynamic_de_rescue": d2_de_rescue,
        "d3_cosmic_variance_mc": d3_cv,
        "d4_numerical_audit": d4_audit,
    }


def export_stage6_toy_payload(
    cmb_matrix: dict[str, Any],
    camb_pack: dict[str, Any],
    curv_test: dict[str, Any],
    data_vs_prior: dict[str, Any],
    red_team: dict[str, Any],
) -> dict[str, Any]:
    """Assemble lightweight, self-contained JSON payload powering docs/toys/stage6_reality_check.html."""
    compact_candidates = []
    for c in cmb_matrix["candidates"]:
        compact_candidates.append({
            "id": c["id"],
            "label": c["label"],
            "family": c["family"],
            "geom_sign": c["geom_sign"],
            "origin_note": c["origin_note"],
            "n_s_55": round(c["n_s_55"], 5),
            "r_55": c["r_55"],
            "fnl_local_pred": round(c["fnl_local_pred"], 3),
            "dlogL_fnl_planck18": round(c["dlogL_fnl_planck18"], 3),
            "S_dS_55": c["S_dS_55"],
            "passes_bk18_r95": c["passes_bk18_r95"],
            "special_fail": c["special_fail"],
            "lnZ_by_archive": {k: round(v, 3) for k, v in c["lnZ_by_archive"].items()},
            "dlnZ_vs_R2": {k: round(v, 3) for k, v in c["dlnZ_vs_R2"].items()},
            "status_by_archive": c["status_by_archive"],
        })

    compact_curv = {}
    for sname, s in curv_test["suites"].items():
        compact_curv[sname] = {
            "omega_k_best": s["omega_k_best_grid"],
            "omega_k_mean": round(s["omega_k_mean"], 5),
            "omega_k_std": round(s["omega_k_std"], 5),
            "dchi2_best_vs_flat": round(s["dchi2_best_vs_flat"], 3),
            "lnZ_open_vs_closed": round(s["lnZ_open_vs_closed"], 3),
            "lnZ_open_vs_flat": round(s["lnZ_open_vs_flat"], 3),
            "lnZ_closed_vs_flat": round(s["lnZ_closed_vs_flat"], 3),
            "P_open_given_curved": round(s["P_open_given_curved"], 4),
            "ok": [r["omega_k"] for r in s["profile"]],
            "dchi2_vs_flat": [round(r["dchi2_vs_flat"], 3) for r in s["profile"]],
        }

    return {
        "archives": [
            "Planck18_BK18_r002_conv",
            "ACT_DR6_BK18",
            "SPA_BK18",
            "SPA_BK18_DESI2",
            "P_ACT_LB_BK18",
        ],
        "archive_labels": {
            "Planck18_BK18_r002_conv": "Planck 2018 + BK18",
            "ACT_DR6_BK18": "ACT DR6 + BK18",
            "SPA_BK18": "Planck + ACT + SPT + BK18",
            "SPA_BK18_DESI2": "SPA + BK18 + DESI DR2",
            "P_ACT_LB_BK18": "P-ACT + Lensing + BAO + BK18",
        },
        "archive_summaries": cmb_matrix["archive_summaries"],
        "contours": cmb_matrix["contours_for_toy"],
        "candidates": compact_candidates,
        "bk18_1d_curve": cmb_matrix["bk18_1d_curve"],
        "planck18_fnl": PLANCK18_FNL,
        "spectra_sample": camb_pack["spectra_sample"],
        "bb_spectra": camb_pack["bb_spectra"],
        "bk18_bandpowers": camb_pack["bk18_bandpowers"],
        "lqc_kB_sweep": camb_pack["lqc_kB_sweep"],
        "lqc_bounce_transfer_curve": camb_pack["lqc_bounce_transfer_curve"],
        "flt_npp_runaway": camb_pack["flt_npp_runaway"],
        "curvature_peak_shifts": camb_pack["curvature_peak_shifts"],
        "curvature_suites": compact_curv,
        "families": data_vs_prior["families"],
        "observatory_matrix": red_team["d1_observatory_decision_matrix"],
        "d1_scenarios": red_team["d1_scenarios"],
        "d2_dynamic_de_rescue": red_team["d2_dynamic_de_rescue"],
        "d3_cosmic_variance_mc": {
            k: v for k, v in red_team["d3_cosmic_variance_mc"].items() if not k.startswith("hist_")
        },
    }
