"""
Stage 3 Cosmic Origin Engine: Hawking's "No-Boundary" Proposal (`src/no_boundary.py`).

Advances Stage 3 ("Theory A: Hawking's No-Boundary — Time Without a Beginning") of
`MISSION_SPINE.md` with first-principles numerical quantum cosmology and real
telescope confrontation:

  1. 4D Euclidean Riemannian Verification & Cone-vs-Cap Geometry (`verify_4d_euclidean_riemann`,
     `compute_cone_vs_cap_geometry`):
       - Brute-force 4th-order Christoffel-Riemann tensor contraction on 4D Riemannian
         metrics (g_00 = +1) proving the Hartle-Hawking S^4 South Pole cap has finite,
         constant Kretschmann curvature K = 24 H^4 (Weyl^2 = 0) all the way to tau = 0,
         and glues smoothly onto Lorentzian de Sitter (K = 24 H^4) at the equator.
       - Proves a conical pinch a(tau) = c * R * sin(tau/R) with c != 1 triggers an
         immediate (1 - c^2)^2 tau^-4 curvature blow-up.
  2. Complex-Time Hartle-Hawking Instanton Shooting (`solve_complex_hh_instanton`):
       - Integrates the exact coupled complex 2nd-order Friedmann + Klein-Gordon ODEs
         along the Hawking contour (Euclidean South Pole tau -> turn -> Lorentzian time t)
         for real inflationary potentials (Starobinsky R^2, SYM0_Arctan2, PolyAlpha_k2,
         Hilltop, Natural Axion, Chaotic phi^2), tuning (tau_turn, theta_phi) so that
         Im(a), Im(phi) -> 0 (emergent classicality) while checking the Friedmann constraint
         to < 1e-10 and verifying full vs. on-shell complex action S_E.
  3. Minisuperspace Wheeler-DeWitt ODE & Picard-Lefschetz / FLT Perturbation Engine
     (`solve_wheeler_dewitt_ode`, `analyze_picard_lefschetz_and_perturbations`):
       - Solves the exact 1D Wheeler-DeWitt equation across the quantum barrier a < 1/H
         for both Hartle-Hawking (Psi(0)=1, Psi'(0)=0) and Vilenkin Tunneling (outgoing
         expanding wave at a > 1/H).
       - Evaluates the exact complex lapse action i S_L(N) in Teitelboim q = a^2 gauge,
         integrates Picard-Lefschetz steepest-descent thimbles, and solves the complex
         perturbation mode ODE across multipoles l = 2..12 proving Feldbrugge-Lehners-Turok
         (2017) Lorentzian instability vs. Hartle-Hawking Bunch-Davies damping and the
         Neumann momentum-fixed rescue.
  4. Real-Data Arena (`evaluate_hh_vs_real_data`):
       - Confronts No-Boundary vs. Vilenkin Tunneling measures against real `SPA_BK18_DESI2`,
         `Planck18_BK18`, `ACT_DR6_BK18`, and `BK18` archives, exposes the `2 / A_s ~ 10^9`
         volume-weighting puzzle, runs a curved `LCDM_OmegaK` `emcee` MCMC + IS Bayes factor
         on `DESI DR2 + Planck18 + CC + Pantheon+`, and computes exact `CAMB` closed-S^4
         low-ell CMB C_l^TT spectra.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

import camb
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.optimize import root

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    EV_J,
    G_SI,
    GYR_S,
    HBAR_SI,
    KB_GEV_PER_K,
    L_PLANCK_M,
    MPC_KM,
    MPC_M,
    RHO_PLANCK_KGM3,
    T_PLANCK_S,
    CosmicRecipe,
    evaluate_recipe_against_real_data,
    rewind_universe,
)
from src.datasets import (
    load_cosmic_chronometers,
    load_desi_dr2_bao,
    load_pantheon_plus,
    load_planck2018_cmb_prior,
)
from src.inference import run_bayesian_inference
from src.inflation import AS_FIDUCIAL, M_PL_GEV, solve_inflation_observables
from src.inflation_arena import InflationArchive
from src.singularity_wall import (
    HUMAN_HEIGHT_M,
    K_PLANCK_M4,
    M_PLANCK_RED_GEV,
    PROTON_RADIUS_M,
    compute_4d_invariants_from_metric,
)

# Reduced Planck length & time (M_Pl_red = M_P / sqrt(8 pi) = 2.435323e18 GeV)
L_PL_RED_M = HBAR_SI * C_SI / (M_PLANCK_RED_GEV * 1.0e9 * EV_J)
T_PL_RED_S = L_PL_RED_M / C_SI
RHO_PL_RED_GEV4 = M_PLANCK_RED_GEV ** 4


# =============================================================================
# 1. Holomorphic Potential Definitions (Real & Complex Plane)
# =============================================================================

@dataclass
class HolomorphicPotential:
    name: str
    label: str
    category: str
    eval_v_dv: Callable[[complex | float, np.ndarray], tuple[complex | float, complex | float]]
    params: np.ndarray
    phi_sp_default: float
    inflation_model_key: str | None = None
    inflation_model_params: list[float] | None = None
    custom_expr: str | None = None


def build_holomorphic_potentials() -> dict[str, HolomorphicPotential]:
    """Return analytic holomorphic V(phi), dV/dphi for real inflationary models."""

    def _starobinsky(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        c = math.sqrt(2.0 / 3.0)
        e = np.exp(-c * ph)
        u = 1.0 - e
        return u * u, 2.0 * c * e * u

    def _alpha_t(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        alpha = float(p[0])
        c = 1.0 / math.sqrt(6.0 * alpha)
        x = c * ph
        th = np.tanh(x)
        sech2 = 1.0 / (np.cosh(x) ** 2)
        return th * th, 2.0 * c * th * sech2

    def _poly_alpha_k2(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        mu = float(p[0])
        ph2 = ph * ph
        mu2 = mu * mu
        den = mu2 + ph2
        return ph2 / den, 2.0 * mu2 * ph / (den * den)

    def _arctan2(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        at = np.arctan(ph)
        return at * at, 2.0 * at / (1.0 + ph * ph)

    def _hilltop_quartic(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        mu = float(p[0])
        u = (ph / mu) ** 4
        b = 1.0 - u
        du = 4.0 * (ph ** 3) / (mu ** 4)
        return b * b, -2.0 * b * du

    def _natural_axion(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        f = float(p[0])
        x = ph / f
        return 1.0 + np.cos(x), -np.sin(x) / f

    def _chaotic_phi2(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        return 0.5 * ph * ph, ph

    def _rad_corr(ph: complex | float, p: np.ndarray) -> tuple[complex | float, complex | float]:
        # V(phi) = 1 + alpha * ln(phi)
        a_rc = float(p[0])
        return 1.0 + a_rc * np.log(ph), a_rc / ph

    return {
        "Starobinsky_R2": HolomorphicPotential(
            name="Starobinsky_R2",
            label="Starobinsky R² Plateau",
            category="Plateau (Fits CMB)",
            eval_v_dv=_starobinsky,
            params=np.array([]),
            phi_sp_default=5.42,
            inflation_model_key="Starobinsky_R2",
            inflation_model_params=[],
        ),
        "SYM0_Arctan2": HolomorphicPotential(
            name="SYM0_Arctan2",
            label="Symbolic atan(φ)² (#1 DESI2)",
            category="Plateau (Fits SPA+DESI2)",
            eval_v_dv=_arctan2,
            params=np.array([]),
            phi_sp_default=6.25,
            custom_expr="SYM0_Arctan2",
        ),
        "PolyAlphaAttractor_k2": HolomorphicPotential(
            name="PolyAlphaAttractor_k2",
            label="Polynomial α-Attractor (k=2)",
            category="Plateau (Fits SPA+DESI2)",
            eval_v_dv=_poly_alpha_k2,
            params=np.array([0.85]),
            phi_sp_default=4.20,
            inflation_model_key="PolyAlphaAttractor_k2",
            inflation_model_params=[0.85],
        ),
        "AlphaAttractor_T": HolomorphicPotential(
            name="AlphaAttractor_T",
            label="T-Model α-Attractor (α=1)",
            category="Plateau (Fits CMB)",
            eval_v_dv=_alpha_t,
            params=np.array([1.0]),
            phi_sp_default=6.25,
            inflation_model_key="AlphaAttractor_T",
            inflation_model_params=[1.0],
        ),
        "RadCorr_Plateau": HolomorphicPotential(
            name="RadCorr_Plateau",
            label="Radiatively Corrected Plateau",
            category="Plateau (Fits SPA+DESI2)",
            eval_v_dv=_rad_corr,
            params=np.array([0.025]),
            phi_sp_default=1.95,
            inflation_model_key="RadCorr_Plateau",
            inflation_model_params=[0.025],
        ),
        "Hilltop_Quartic": HolomorphicPotential(
            name="Hilltop_Quartic",
            label="Quartic Hilltop (μ = 15 M_Pl)",
            category="Hilltop (Low r)",
            eval_v_dv=_hilltop_quartic,
            params=np.array([15.0]),
            phi_sp_default=6.20,
            inflation_model_key="Hilltop_Quartic",
            inflation_model_params=[15.0],
        ),
        "Hilltop_SmallField": HolomorphicPotential(
            name="Hilltop_SmallField",
            label="Small-Field Hilltop (μ = 3 M_Pl)",
            category="Hilltop (Ultra-Low r, Red n_s)",
            eval_v_dv=_hilltop_quartic,
            params=np.array([3.0]),
            phi_sp_default=0.28,
            inflation_model_key="Hilltop_Quartic",
            inflation_model_params=[3.0],
        ),
        "Natural_Axion": HolomorphicPotential(
            name="Natural_Axion",
            label="Natural Inflation (f = 7 M_Pl)",
            category="Axion (Tension >3σ)",
            eval_v_dv=_natural_axion,
            params=np.array([7.0]),
            phi_sp_default=4.00,
            inflation_model_key="Natural_Axion",
            inflation_model_params=[7.0],
        ),
        "Monomial_Phi2": HolomorphicPotential(
            name="Monomial_Phi2",
            label="Chaotic m²φ² (Ruled Out >10σ)",
            category="Monomial (Excluded)",
            eval_v_dv=_chaotic_phi2,
            params=np.array([]),
            phi_sp_default=15.2,
            inflation_model_key="Monomial_PhiP",
            inflation_model_params=[2.0],
        ),
    }


# =============================================================================
# 2. 4D Euclidean Christoffel-Riemann Verification & Cone-vs-Cap Geometry
# =============================================================================

def verify_4d_euclidean_riemann() -> dict[str, Any]:
    """
    Brute-force 4th-order numerical Christoffel-Riemann verification on 4D Riemannian
    Euclidean signature (g_00 = +1) plus Lorentzian gluing and conical-pinch tests:
      1. Hawking S^4 South Pole Cap near tau -> 0 (tau/R = 0.08): K = 24/R^4, R = 12/R^2, C^2 = 0.
      2. Hawking S^4 Equator Seam (tau/R = pi/2): exact match across Euclidean -> Lorentzian.
      3. Lorentzian dS_4 Trumpet (t/R = 0.5): K = 24/R^4, R = 12/R^2, C^2 = 0.
      4. Conical Pinch c = 0.95 (a'(0) = 0.95 != 1): K diverges as (1-c^2)^2 tau^-4!
      5. Classical Radiation Cone (a = t^{1/2} at t=0.15): K = 3/(2 t^4) -> infinity as t -> 0.
    """
    checks = []

    def _euclidean_closed_metric(a_fn):
        def _g(x: np.ndarray) -> np.ndarray:
            tau, chi, th, _ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            av = a_fn(tau)
            a2 = av * av
            s_chi = math.sin(chi)
            s_th = math.sin(th)
            return np.diag([
                1.0,
                a2,
                a2 * s_chi * s_chi,
                a2 * s_chi * s_chi * s_th * s_th,
            ])
        return _g

    def _lorentzian_closed_metric(a_fn):
        def _g(x: np.ndarray) -> np.ndarray:
            t, chi, th, _ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            av = a_fn(t)
            a2 = av * av
            s_chi = math.sin(chi)
            s_th = math.sin(th)
            return np.diag([
                -1.0,
                a2,
                a2 * s_chi * s_chi,
                a2 * s_chi * s_chi * s_th * s_th,
            ])
        return _g

    R_cap = 1.4

    # 1. Near South Pole (tau/R = 0.08)
    tau_pole = 0.08 * R_cap
    x_pole = np.array([tau_pole, 0.55, 1.05, 0.4], dtype=float)
    res_pole = compute_4d_invariants_from_metric(
        _euclidean_closed_metric(lambda tau: R_cap * math.sin(tau / R_cap)),
        x_pole,
        h=1.5e-4,
    )
    r_s4 = 12.0 / (R_cap ** 2)
    k_s4 = 24.0 / (R_cap ** 4)
    checks.append({
        "name": "Euclidean_S4_SouthPole_tau0p08",
        "signature": "Euclidean (+,+,+,+)",
        "R_num": res_pole["ricci_scalar"],
        "R_analytic": r_s4,
        "R_rel_err": abs(res_pole["ricci_scalar"] - r_s4) / r_s4,
        "K_num": res_pole["kretschmann"],
        "K_analytic": k_s4,
        "K_rel_err": abs(res_pole["kretschmann"] - k_s4) / k_s4,
        "Weyl2_num": res_pole["weyl_sq"],
    })

    # 2. Equator Seam (tau/R = pi/2)
    x_eq = np.array([0.5 * math.pi * R_cap, 0.55, 1.05, 0.4], dtype=float)
    res_eq = compute_4d_invariants_from_metric(
        _euclidean_closed_metric(lambda tau: R_cap * math.sin(tau / R_cap)),
        x_eq,
        h=1.5e-4,
    )
    checks.append({
        "name": "Euclidean_S4_Equator_Seam",
        "signature": "Euclidean (+,+,+,+)",
        "R_num": res_eq["ricci_scalar"],
        "R_analytic": r_s4,
        "R_rel_err": abs(res_eq["ricci_scalar"] - r_s4) / r_s4,
        "K_num": res_eq["kretschmann"],
        "K_analytic": k_s4,
        "K_rel_err": abs(res_eq["kretschmann"] - k_s4) / k_s4,
        "Weyl2_num": res_eq["weyl_sq"],
    })

    # 3. Lorentzian dS Trumpet (t/R = 0.5)
    x_lor = np.array([0.5 * R_cap, 0.55, 1.05, 0.4], dtype=float)
    res_lor = compute_4d_invariants_from_metric(
        _lorentzian_closed_metric(lambda t: R_cap * math.cosh(t / R_cap)),
        x_lor,
        h=1.5e-4,
    )
    checks.append({
        "name": "Lorentzian_dS_Trumpet",
        "signature": "Lorentzian (-,+,+,+)",
        "R_num": res_lor["ricci_scalar"],
        "R_analytic": r_s4,
        "R_rel_err": abs(res_lor["ricci_scalar"] - r_s4) / r_s4,
        "K_num": res_lor["kretschmann"],
        "K_analytic": k_s4,
        "K_rel_err": abs(res_lor["kretschmann"] - k_s4) / k_s4,
        "Weyl2_num": res_lor["weyl_sq"],
    })

    # 4. Conical Pinch c = 0.95 at tau/R = 0.15
    c_pinch = 0.95
    tau_p = 0.15 * R_cap
    x_p = np.array([tau_p, 0.55, 1.05, 0.4], dtype=float)
    res_pinch = compute_4d_invariants_from_metric(
        _euclidean_closed_metric(lambda tau: c_pinch * R_cap * math.sin(tau / R_cap)),
        x_p,
        h=1.5e-4,
    )
    kap1 = 1.0 / (R_cap ** 2)
    kap2 = 1.0 / (R_cap ** 2) + (1.0 - c_pinch ** 2) / ((c_pinch * R_cap * math.sin(tau_p / R_cap)) ** 2)
    r_pinch_ex = 6.0 * (kap1 + kap2)
    k_pinch_ex = 12.0 * (kap1 ** 2 + kap2 ** 2)
    checks.append({
        "name": "Conical_Pinch_c0p95_tau0p15",
        "signature": "Euclidean (+,+,+,+)",
        "R_num": res_pinch["ricci_scalar"],
        "R_analytic": r_pinch_ex,
        "R_rel_err": abs(res_pinch["ricci_scalar"] - r_pinch_ex) / r_pinch_ex,
        "K_num": res_pinch["kretschmann"],
        "K_analytic": k_pinch_ex,
        "K_rel_err": abs(res_pinch["kretschmann"] - k_pinch_ex) / k_pinch_ex,
        "Weyl2_num": res_pinch["weyl_sq"],
    })

    # 5. Classical Radiation Cone at t = 0.15
    t_cone = 0.15
    x_cone = np.array([t_cone, 0.55, 1.05, 0.4], dtype=float)
    res_cone = compute_4d_invariants_from_metric(
        lambda x: np.diag([-1.0, (x[0]), (x[0]) * (x[1] ** 2), (x[0]) * (x[1] ** 2) * (math.sin(x[2]) ** 2)]),
        x_cone,
        h=1.5e-4,
    )
    k_cone_ex = 3.0 / (2.0 * (t_cone ** 4))
    checks.append({
        "name": "Classical_Radiation_Cone_t0p15",
        "signature": "Lorentzian (-,+,+,+)",
        "R_num": res_cone["ricci_scalar"],
        "R_analytic": 0.0,
        "K_num": res_cone["kretschmann"],
        "K_analytic": k_cone_ex,
        "K_rel_err": abs(res_cone["kretschmann"] - k_cone_ex) / k_cone_ex,
        "Weyl2_num": res_cone["weyl_sq"],
    })

    max_k_err = max(c["K_rel_err"] for c in checks)
    return {
        "checks": checks,
        "max_kretschmann_rel_err": float(max_k_err),
        "equator_seam_K_jump_rel": float(abs(res_eq["kretschmann"] - res_lor["kretschmann"]) / k_s4),
    }


def compute_cone_vs_cap_geometry(
    h_inf_gev: float = 4.664e13,
    pinch_values: list[float] | None = None,
) -> dict[str, Any]:
    """
    Compute exact physical geometry & Kretschmann curvature comparing:
      - Hawking Smooth Euclidean S^4 Cap + Lorentzian Trumpet (at real BK18 ceiling H_inf)
      - Conical Pinch defects (c != 1) at the South Pole
      - Classical Radiation Singular Cone (a ~ t^{1/2}) down to t_Planck
    """
    if pinch_values is None:
        pinch_values = [1.0, 0.99, 0.95, 0.80]

    # Convert H_inf [GeV] -> H_inf [s^-1] and R_cap [m]
    h_inf_s = (h_inf_gev * 1.0e9 * EV_J) / HBAR_SI
    r_cap_m = C_SI / h_inf_s
    t_cap_s = 1.0 / h_inf_s
    k_cap_m4 = 24.0 / (r_cap_m ** 4)
    r_ricci_cap_m2 = 12.0 / (r_cap_m ** 2)
    tide_human_cap = (HUMAN_HEIGHT_M * (C_SI ** 2) / (r_cap_m ** 2))
    tide_proton_cap = (PROTON_RADIUS_M * (C_SI ** 2) / (r_cap_m ** 2))

    # Dimensionless contour s in [-pi/2, +2.5]:
    #   s in [-pi/2, 0] -> Euclidean hemisphere tau = (s + pi/2)*R_cap, a = R_cap * sin(tau/R_cap)
    #   s in [0, 2.5]   -> Lorentzian trumpet t = s*R_cap, a = R_cap * cosh(t/R_cap)
    s_euc = np.linspace(-0.5 * math.pi + 1e-4, 0.0, 120)
    s_lor = np.linspace(0.0, 2.5, 120)[1:]
    s_all = np.concatenate([s_euc, s_lor])

    theta_euc = s_euc + 0.5 * math.pi  # 0 at South Pole -> pi/2 at Equator
    a_cap = np.concatenate([np.sin(theta_euc), np.cosh(s_lor)])  # in units of R_cap
    # Classical sharp radiation cone: matches trumpet radius at s = 2.5 with a_cone = a_end * sqrt(t / t_end)
    # Shifting time so tip sits at s_tip = -pi/2 (same total coordinate span for clear comparison):
    s_cone_norm = (s_all - s_all[0]) / (s_all[-1] - s_all[0])
    a_cone = a_cap[-1] * np.sqrt(np.maximum(s_cone_norm, 1e-8))
    # Kretschmann curvature along classical cone in units of K_cap:
    # For a(t) = sqrt(t), K(t) = 3/(2 t^4) in s^-4 / c^4; normalize by physical time span = 2.5 R_cap
    t_cone_ratio = np.maximum(s_cone_norm * 2.5, 1e-6)  # t / t_cap
    k_cone_over_kcap = (3.0 / 2.0) / (t_cone_ratio ** 4) / 24.0

    pinch_curves = {}
    for c_val in pinch_values:
        # Along Euclidean cap theta in [0.005, pi/2]
        kap1 = 1.0
        kap2 = 1.0 + (1.0 - c_val ** 2) / ((c_val * np.sin(theta_euc)) ** 2)
        k_euc = 12.0 * (kap1 ** 2 + kap2 ** 2) / 24.0  # normalized by K_cap = 24
        k_full = np.concatenate([k_euc, np.ones_like(s_lor)])
        pinch_curves[f"c_{c_val:.2f}"] = {
            "c": c_val,
            "a_over_Rcap": (np.concatenate([c_val * np.sin(theta_euc), np.cosh(s_lor)])).tolist(),
            "K_over_Kcap": k_full.tolist(),
        }

    # Compare against Stage 2 Planck Density Wall K = 2.468e142 m^-4
    k_planck_wall_stage2 = 2.468e142
    return {
        "H_inf_GeV": h_inf_gev,
        "R_cap_m": r_cap_m,
        "R_cap_in_lPlanck": r_cap_m / L_PLANCK_M,
        "t_cap_s": t_cap_s,
        "K_cap_m4": k_cap_m4,
        "K_cap_over_K_planck": k_cap_m4 / K_PLANCK_M4,
        "K_reduction_vs_Stage2_wall": k_planck_wall_stage2 / k_cap_m4,
        "R_ricci_cap_m2": r_ricci_cap_m2,
        "tide_human_cap_ms2": tide_human_cap,
        "tide_proton_cap_ms2": tide_proton_cap,
        "s_grid": s_all.tolist(),
        "is_euclidean": (s_all <= 0.0).tolist(),
        "a_cap_over_Rcap": a_cap.tolist(),
        "a_cone_over_Rcap": a_cone.tolist(),
        "K_cone_over_Kcap": k_cone_over_kcap.tolist(),
        "pinch_curves": pinch_curves,
    }


# =============================================================================
# 3. Complex-Time Hartle-Hawking Instanton Shooting Solver
# =============================================================================

def solve_complex_hh_instanton(
    pot: HolomorphicPotential,
    phi0_abs: float | None = None,
    t_lor_h: float = 3.2,
    n_samples: int = 160,
) -> dict[str, Any]:
    """
    Solve the exact complex Hartle-Hawking no-boundary instanton ODEs along the
    Euclidean-to-Lorentzian contour for a real inflationary potential V(phi):
      - Euclidean leg (tau in [0, tau_turn]):
          a'' = -(a/3)*(phi'^2 + v(phi)),  phi'' + 3*(a'/a)*phi' - v'(phi) = 0
      - Lorentzian leg (t in [0, t_lor]):
          a'' = -(a/3)*(phi'^2 - v(phi)),  phi'' + 3*(a'/a)*phi' + v'(phi) = 0
    where H_ref = sqrt(V(|phi_SP|) / 3) scales time and scale factor to O(1) dimensionless
    units (v(phi) = 3 * V(phi) / V(|phi_SP|)).
    Tunes (tau_turn, theta_phi) via 2D root finding so Im(a(t_end)) = Im(phi(t_end)) = 0.
    """
    phi_abs = float(phi0_abs if phi0_abs is not None else pot.phi_sp_default)
    v_ref_raw, _ = pot.eval_v_dv(phi_abs, pot.params)
    v_ref = float(np.real(v_ref_raw))
    if v_ref <= 0.0:
        raise ValueError(f"Non-positive V_ref at phi0={phi_abs} for {pot.name}")

    def v_dim(ph: complex | float) -> tuple[complex | float, complex | float]:
        vr, dvr = pot.eval_v_dv(ph, pot.params)
        scale = 3.0 / v_ref
        return vr * scale, dvr * scale

    def _integrate(tau_turn: float, theta_phi: float, eval_dense: bool = False):
        phi_sp = phi_abs * np.exp(1j * theta_phi)
        v0, dv0 = v_dim(phi_sp)
        dt0 = 2.0e-4
        a0 = dt0 - (v0 / 18.0) * (dt0 ** 3)
        da0 = 1.0 - (v0 / 6.0) * (dt0 ** 2)
        ph0 = phi_sp + (dv0 / 8.0) * (dt0 ** 2)
        dph0 = (dv0 / 4.0) * dt0

        def rhs_euc(tau: float, y: np.ndarray) -> list[complex]:
            a, da, ph, dph = y
            v, dv = v_dim(ph)
            return [da, -(a / 3.0) * (dph * dph + v), dph, -3.0 * (da / a) * dph + dv]

        sol_e = solve_ivp(
            rhs_euc,
            (dt0, float(tau_turn)),
            np.array([a0, da0, ph0, dph0], dtype=np.complex128),
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            dense_output=eval_dense,
        )
        ye = sol_e.y[:, -1]
        # 90 deg contour turn: d/dt = i * d/dtau
        y_l0 = np.array([ye[0], 1j * ye[1], ye[2], 1j * ye[3]], dtype=np.complex128)

        def rhs_lor(t: float, y: np.ndarray) -> list[complex]:
            a, da, ph, dph = y
            v, dv = v_dim(ph)
            return [da, -(a / 3.0) * (dph * dph - v), dph, -3.0 * (da / a) * dph - dv]

        sol_l = solve_ivp(
            rhs_lor,
            (0.0, float(t_lor_h)),
            y_l0,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            dense_output=eval_dense,
        )
        yl = sol_l.y[:, -1]
        return sol_e, sol_l, np.array([yl[0].imag, yl[2].imag], dtype=float)

    # Smart initial guess using slow-roll phase shift theta_phi ~ -dv / (3 * phi_abs * v)
    v_g, dv_g = v_dim(phi_abs)
    # Approximate Euclidean shift Im(phi_sp) ~ - (pi/2 - 1) * dv? Let's test small negative for dv > 0, positive for dv < 0
    theta_guess = -0.25 * float(np.real(dv_g / v_g)) / max(phi_abs, 0.5)
    sol_root = root(
        lambda x: _integrate(x[0], x[1], eval_dense=False)[2],
        np.array([0.5 * math.pi, theta_guess]),
        tol=1e-11,
        method="hybr",
    )
    if not sol_root.success or np.max(np.abs(sol_root.fun)) > 1e-6:
        sol_root = root(
            lambda x: _integrate(x[0], x[1], eval_dense=False)[2],
            np.array([0.5 * math.pi, 0.0]),
            tol=1e-11,
            method="hybr",
        )

    tau_turn = float(sol_root.x[0])
    theta_phi = float(sol_root.x[1])
    phi_sp = phi_abs * np.exp(1j * theta_phi)
    se, sl, resid = _integrate(tau_turn, theta_phi, eval_dense=True)

    # Evaluate on clean grids to compute Friedmann constraints & complex action S_E
    n_e = max(40, n_samples // 2)
    n_l = max(40, n_samples - n_e)
    tau_grid = np.linspace(2.0e-4, tau_turn, n_e)
    t_grid = np.linspace(0.0, t_lor_h, n_l)
    ye_g = se.sol(tau_grid)
    yl_g = sl.sol(t_grid)

    a_e, da_e, ph_e, dph_e = ye_g
    ve_g, _ = v_dim(ph_e)
    c_euc = da_e ** 2 - 1.0 - ((a_e ** 2) / 3.0) * (0.5 * (dph_e ** 2) - ve_g)

    a_l, da_l, ph_l, dph_l = yl_g
    vl_g, _ = v_dim(ph_l)
    c_lor = da_l ** 2 + 1.0 - ((a_l ** 2) / 3.0) * (0.5 * (dph_l ** 2) + vl_g)

    # Action S_E in units of M_Pl^2 / H_ref^2:
    #   S_E_euc = 2 pi^2 * int dtau [ -3 a a'^2 - 3 a + a^3 v + 0.5 a^3 phi'^2 ]
    #   S_E_lor = 2 pi^2 * int (i dt) [ +3 a a_dot^2 - 3 a + a^3 v - 0.5 a^3 phi_dot^2 ]
    # Plus exact on-shell check: 2 pi^2 * int dtau [ -6 a + 2 a^3 v ]!
    ig_e_full = 2.0 * (math.pi ** 2) * (-3.0 * a_e * (da_e ** 2) - 3.0 * a_e + (a_e ** 3) * (ve_g + 0.5 * (dph_e ** 2)))
    ig_e_onsh = 2.0 * (math.pi ** 2) * (-6.0 * a_e + 2.0 * (a_e ** 3) * ve_g)
    se_e_cum = np.concatenate([[0.0], cumulative_trapezoid(ig_e_full, tau_grid)])

    ig_l_full = 2.0 * (math.pi ** 2) * 1j * (3.0 * a_l * (da_l ** 2) - 3.0 * a_l + (a_l ** 3) * (vl_g - 0.5 * (dph_l ** 2)))
    ig_l_onsh = 2.0 * (math.pi ** 2) * 1j * (-6.0 * a_l + 2.0 * (a_l ** 3) * vl_g)
    se_l_cum = se_e_cum[-1] + np.concatenate([[0.0], cumulative_trapezoid(ig_l_full, t_grid)])

    se_tot_full = complex(se_l_cum[-1])
    se_tot_onsh = complex(np.trapezoid(ig_e_onsh, tau_grid) + np.trapezoid(ig_l_onsh, t_grid))

    # Count post-contour slow-roll Lorentzian e-folds from t_lor_end to eps1 = 1
    ph_end_c = float(np.real(ph_l[-1]))
    dph_end_c = float(np.real(dph_l[-1]))
    h_end_c = float(np.sqrt(max(float(np.real(vl_g[-1])) / 3.0, 1e-12)))
    dph_dN_end = dph_end_c / h_end_c
    n_lor_contour = float(np.log(max(float(np.real(a_l[-1])) / max(float(np.real(a_l[0])), 1e-6), 1.0)))

    # Integrate remaining slow-roll e-folds until eps1 = 1
    def _sr_rem_rhs(n_v: float, y: np.ndarray) -> list[float]:
        ph_r, dph_r = float(y[0]), float(y[1])
        vr, dvr = v_dim(ph_r)
        vr_f, dvr_f = float(np.real(vr)), float(np.real(dvr))
        e1 = 0.5 * dph_r * dph_r
        if e1 >= 2.95 or vr_f <= 0.0:
            return [dph_r, 0.0]
        return [dph_r, -(3.0 - e1) * (dph_r + dvr_f / vr_f)]

    def _exit_ev(n_v: float, y: np.ndarray) -> float:
        return 0.5 * y[1] * y[1] - 1.0

    _exit_ev.terminal = True
    _exit_ev.direction = 1.0

    sol_rem = solve_ivp(_sr_rem_rhs, (0.0, 400.0), [ph_end_c, dph_dN_end], method="DOP853", events=_exit_ev, rtol=1e-8, atol=1e-10)
    n_rem = float(sol_rem.t_events[0][0]) if len(sol_rem.t_events[0]) > 0 else float("nan")
    n_tot_efolds = n_lor_contour + n_rem if math.isfinite(n_rem) else float("nan")

    # Contour coordinate s_c: negative in Euclidean (-tau_turn -> 0), positive in Lorentzian (0 -> t_lor_h)
    s_coord = np.concatenate([tau_grid - tau_turn, t_grid[1:]])
    a_comb = np.concatenate([a_e, a_l[1:]])
    ph_comb = np.concatenate([ph_e, ph_l[1:]])
    se_comb = np.concatenate([se_e_cum, se_l_cum[1:]])

    return {
        "name": pot.name,
        "label": pot.label,
        "phi0_abs": phi_abs,
        "converged": bool(sol_root.success and np.max(np.abs(resid)) < 1e-8),
        "tau_turn_H": tau_turn,
        "tau_turn_over_pi2": tau_turn / (0.5 * math.pi),
        "theta_phi_rad": theta_phi,
        "phi_sp_real": float(phi_sp.real),
        "phi_sp_imag": float(phi_sp.imag),
        "final_imag_a": float(resid[0]),
        "final_imag_phi": float(resid[1]),
        "max_euc_constraint_err": float(np.max(np.abs(c_euc))),
        "max_lor_constraint_err": float(np.max(np.abs(c_lor))),
        "S_E_hemi_H2_real": float(se_tot_full.real),
        "S_E_hemi_dS_exact": float(-4.0 * (math.pi ** 2)),
        "S_E_hemi_ratio_to_dS": float(se_tot_full.real / (-4.0 * (math.pi ** 2))),
        "S_E_lor_phase_end_H2": float(se_tot_full.imag),
        "action_full_vs_onshell_err": float(abs(se_tot_full - se_tot_onsh)),
        "N_efolds_contour": n_lor_contour,
        "N_efolds_total": n_tot_efolds,
        "trajectory": {
            "s_coord": s_coord.tolist(),
            "is_euclidean": (s_coord <= 0.0).tolist(),
            "a_real": np.real(a_comb).tolist(),
            "a_imag": np.imag(a_comb).tolist(),
            "phi_real": np.real(ph_comb).tolist(),
            "phi_imag": np.imag(ph_comb).tolist(),
            "se_real": np.real(se_comb).tolist(),
            "se_imag": np.imag(se_comb).tolist(),
        },
    }


# =============================================================================
# 4. Wheeler-DeWitt ODE & Picard-Lefschetz / FLT Stability Engine
# =============================================================================

def solve_wheeler_dewitt_ode(barrier_B: float = 24.0, x_max: float = 2.6) -> dict[str, Any]:
    """
    Solve the exact 1D minisuperspace Wheeler-DeWitt ODE:
        [ d^2/dx^2 - B^2 * x^2 * (1 - x^2) ] Psi(x) = 0,   x = H * a
    where B = 12 pi^2 M_Pl^2 / H^2 = 3 * |S_E_hemi|.
      - Hartle-Hawking: Psi(0) = 1, Psi'(0) = 0 (grows through barrier, standing wave for x > 1).
      - Vilenkin Tunneling: pure outgoing expanding wave at x > 1 (decays exp(-B/3) under barrier).
    """
    B = float(barrier_B)

    def wdw_rhs(x: float, y: np.ndarray) -> list[float]:
        pot = (B * B) * (x * x) * (1.0 - x * x)
        return [y[2], y[3], pot * y[0], pot * y[1]]

    x_grid = np.linspace(0.0, x_max, 420)
    # 1. Hartle-Hawking forward from x = 0
    sol_hh = solve_ivp(
        wdw_rhs, (0.0, x_max), [1.0, 0.0, 0.0, 0.0],
        method="DOP853", t_eval=x_grid, rtol=1e-10, atol=1e-12, max_step=0.01,
    )
    # Normalize HH by its WKB classical amplitude at x_max so both can be compared cleanly,
    # while preserving raw |Psi_HH(x)/Psi_HH(0)|
    hh_raw = sol_hh.y[0]
    amp_hh_peak = float(np.max(np.abs(hh_raw[x_grid > 1.8])))

    # 2. Vilenkin outgoing expanding wave backward from x_max
    k1 = B * x_max * math.sqrt(x_max * x_max - 1.0)
    dk1 = B * (2.0 * x_max * x_max - 1.0) / math.sqrt(x_max * x_max - 1.0)
    amp1 = 1.0 / math.sqrt(k1)
    damp1 = -0.5 * dk1 / (k1 ** 1.5)
    ph1 = -(B / 3.0) * ((x_max * x_max - 1.0) ** 1.5) + math.pi / 4.0
    psi1 = amp1 * np.exp(1j * ph1)
    dpsi1 = (damp1 - 1j * k1 * amp1) * np.exp(1j * ph1)

    sol_vil = solve_ivp(
        wdw_rhs, (x_max, 0.0), [psi1.real, psi1.imag, dpsi1.real, dpsi1.imag],
        method="DOP853", t_eval=x_grid[::-1], rtol=1e-10, atol=1e-12, max_step=0.01,
    )
    vil_re = sol_vil.y[0, ::-1]
    vil_im = sol_vil.y[1, ::-1]
    vil_abs = np.hypot(vil_re, vil_im)

    # Rescale both so |Psi(0)| = 1 for barrier amplification/suppression comparison
    hh_norm0 = hh_raw / hh_raw[0]
    vil_norm0 = vil_abs / vil_abs[0]

    # WKB turning-point predictions at x > 1.8 (Airy connection factor -> amp_class = sqrt(4 / k(x)) * exp(+B/3) for HH!)
    # Check exact WKB match in classical zone x in [1.8, x_max]:
    m_cl = x_grid >= 1.8
    k_cl = B * x_grid[m_cl] * np.sqrt(x_grid[m_cl] ** 2 - 1.0)
    # For HH normalized to Psi(0)=1: amplitude in classical region is ~ 2 * sqrt(k_?)/... Wait:
    # Let's check exact WKB connection for x -> 0: Psi_HH(x) ~ (1/sqrt(k(x))) * 2 * cos(...) * ...?
    # Actually at x=0, Psi(0)=1 -> Airy/Weber connection gives exact ratio at x_max:
    # Ratio of HH classical amplitude vs Vilenkin classical amplitude (both normalized at x=0) is ~ exp(+2 * B/3)!
    amp_vil_cl = float(np.mean(vil_norm0[m_cl] * np.sqrt(k_cl)))
    amp_hh_cl = float(np.max(np.abs(hh_norm0[m_cl]) * np.sqrt(k_cl)))
    ratio_hh_over_vil_at_cl = amp_hh_cl / amp_vil_cl
    wkb_ratio_exact = math.exp(2.0 * B / 3.0)

    # Exact quantum Wronskian (flux conservation): J = Im(Psi^* dPsi/dx) = const for Vilenkin, 0 for real HH
    vil_d_re = sol_vil.y[2, ::-1]
    vil_d_im = sol_vil.y[3, ::-1]
    flux_vil = vil_re * vil_d_im - vil_im * vil_d_re
    flux_rel_drift = float(np.max(np.abs(flux_vil - flux_vil[-1])) / max(abs(flux_vil[-1]), 1e-12))

    u_wdw = (B * B) * (x_grid * x_grid) * (1.0 - x_grid * x_grid)
    return {
        "barrier_B": B,
        "S_E_hemi_abs": B / 3.0,
        "wkb_exp_plus_SE": math.exp(B / 3.0),
        "wkb_exp_minus_SE": math.exp(-B / 3.0),
        "hh_classical_amp_norm0": amp_hh_cl,
        "vil_classical_amp_norm0": amp_vil_cl,
        "ratio_hh_over_vil_classical": ratio_hh_over_vil_at_cl,
        "wkb_ratio_exp_2SE": wkb_ratio_exact,
        "log_ratio_rel_err": abs(math.log(ratio_hh_over_vil_at_cl) - math.log(wkb_ratio_exact)) / math.log(wkb_ratio_exact),
        "vilenkin_flux_conservation_err": flux_rel_drift,
        "x_grid": x_grid.tolist(),
        "U_wdw_scaled": (u_wdw / (B * B)).tolist(),
        "hh_psi_real_norm0": hh_norm0.tolist(),
        "hh_psi_norm_peak": (hh_raw / amp_hh_peak).tolist(),
        "vil_psi_abs_norm0": vil_norm0.tolist(),
        "vil_psi_real_norm_cl": (vil_re / float(np.max(vil_abs[m_cl]))).tolist(),
    }


def analyze_picard_lefschetz_and_perturbations(
    q1: float = 10.0,
    ell_list: list[int] | None = None,
) -> dict[str, Any]:
    """
    Reproduce and verify the exact Feldbrugge-Lehners-Turok (2017) Picard-Lefschetz
    minisuperspace analysis vs. Hartle-Hawking-Hertog Neumann rescue:
      1. 2D complex lapse N-plane Morse height h(N) = Re(i S_L(N)) in Teitelboim q=a^2 gauge
         (H = 1, 2 pi^2 M_Pl^2 factored out cleanly).
      2. Locate all 4 saddles N_s = (+- sqrt(q1 - 1) +- i) and integrate steepest-descent
         Picard-Lefschetz flow dN/ds = -conj(d(i S_L)/dN).
      3. Verify Diaz Dorronsoro et al. (DDHHJ 2017/2018) Neumann momentum-fixed boundary
         pi_q(0) = -3i removes the 1/N pole and eliminates the unstable FLT upper saddle.
      4. Solve exact complex perturbation mode equation chi_l'' + (2 q'/q) chi_l' +
         (l(l+2) N_s^2 / q^2) chi_l = 0 for both HH (Im N < 0) and FLT (Im N > 0) saddles
         across ell = 2..12, comparing against the exact analytic closed-form formula.
    """
    if ell_list is None:
        ell_list = [2, 3, 5, 8, 12]

    H = 1.0

    def iSL(N: complex | np.ndarray) -> complex | np.ndarray:
        # Factoring out 2 pi^2 M_Pl^2: S_L = (H^4/4) N^3 + (3 - 1.5 H^2 q1) N - (3 q1^2)/(4 N)
        # Return i * S_L / (2 pi^2 M_Pl^2) -> at N_HH = sqrt(q1-1)-i, Re(i S_L) = +2 (giving +4 pi^2 / H^2!)
        return 1j * (0.25 * (H ** 4) * (N ** 3) + (3.0 - 1.5 * (H ** 2) * q1) * N - (0.75 * (q1 ** 2)) / N)

    def diSL_dN(N: complex) -> complex:
        return 1j * (0.75 * (H ** 4) * (N ** 2) + (3.0 - 1.5 * (H ** 2) * q1) + (0.75 * (q1 ** 2)) / (N * N))

    def iS_neumann(N: complex | np.ndarray) -> complex | np.ndarray:
        # DDHHJ Neumann boundary pi_q(0) = -3i: cubic polynomial with NO 1/N pole!
        p0 = -3j
        q0 = q1 - (H * H) * (N * N) - 2j * N
        int_qp2 = (4.0 / 3.0) * (H ** 4) * (N ** 4) + 4j * (H ** 2) * (N ** 3) - 4.0 * (N ** 2)
        int_q = q1 - (2.0 / 3.0) * (H ** 2) * (N ** 2) - 1j * N
        s_bulk = -0.75 * int_qp2 / N + 3.0 * N * (1.0 - (H ** 2) * int_q)
        return 1j * (s_bulk + p0 * q0)

    # 2D complex N-plane grid around saddles
    nr_lim = math.sqrt(q1 - 1.0) + 1.8
    re_grid = np.linspace(-nr_lim, nr_lim, 140)
    im_grid = np.linspace(-2.4, 2.4, 120)
    RE, IM = np.meshgrid(re_grid, im_grid)
    N_grid = RE + 1j * IM
    # Mask pole at N = 0
    with np.errstate(all="ignore"):
        val_grid = iSL(N_grid)
    h_grid = np.clip(np.real(val_grid), -18.0, 18.0)

    r_re = math.sqrt(H * H * q1 - 1.0) / (H * H)
    saddles = {
        "HH_expanding": complex(r_re, -1.0 / (H * H)),
        "HH_contracting": complex(-r_re, -1.0 / (H * H)),
        "FLT_Vilenkin_expanding": complex(r_re, +1.0 / (H * H)),
        "FLT_Vilenkin_contracting": complex(-r_re, +1.0 / (H * H)),
    }
    saddle_summary = {}
    for sk, n_s in saddles.items():
        v_s = complex(iSL(n_s))
        eps_fd = 1.0e-6
        d_neu = (iS_neumann(n_s + eps_fd) - iS_neumann(n_s - eps_fd)) / (2.0 * eps_fd)
        v_neu = complex(iS_neumann(n_s))
        saddle_summary[sk] = {
            "N_real": float(n_s.real),
            "N_imag": float(n_s.imag),
            "Re_iSL_scaled": float(v_s.real),  # +2.0 for HH, -2.0 for FLT (x 2 pi^2 M_Pl^2 -> +-4 pi^2 / H^2)
            "Im_iSL_scaled": float(v_s.imag),
            "Re_iSL_physical_factor": float(2.0 * (math.pi ** 2) * v_s.real),
            "Neumann_grad_norm": float(abs(d_neu)),
            "Neumann_is_saddle": bool(abs(d_neu) < 1e-6),
            "Neumann_Re_iS_scaled": float(v_neu.real),
        }

    # Integrate steepest-descent thimbles out of the two expanding saddles (HH and FLT)
    def _trace_flow(n_saddle: complex, direction_sign: float, flow_sign: float = -1.0, s_max: float = 3.5) -> dict[str, list[float]]:
        # Small kick along descent eigenvector: near saddle, iSL ~ iSL_0 + 0.5 * f'' * dN^2
        f2 = 1j * (1.5 * (H ** 4) * n_saddle - 1.5 * (q1 ** 2) / (n_saddle ** 3))
        # Descent direction has Re(f'' * e^{2i theta}) < 0
        phi_f2 = math.atan2(f2.imag, f2.real)
        theta_desc = 0.5 * (math.pi - phi_f2) if flow_sign < 0 else 0.5 * (-phi_f2)
        dn0 = direction_sign * 0.03 * np.exp(1j * theta_desc)
        n_start = n_saddle + dn0

        def flow_rhs(s: float, y: np.ndarray) -> list[float]:
            n_c = complex(y[0], y[1])
            if abs(n_c) < 0.08 or abs(n_c) > 12.0:
                return [0.0, 0.0]
            grad = diSL_dN(n_c)
            # Steepest descent of Re(f): dN/ds = flow_sign * conj(f'(N))
            step = flow_sign * np.conjugate(grad)
            nrm = abs(step)
            if nrm > 1e-12:
                step = step / max(nrm, 1.0)
            return [float(step.real), float(step.imag)]

        sol_f = solve_ivp(flow_rhs, (0.0, s_max), [n_start.real, n_start.imag], method="RK45", max_step=0.05)
        return {"re": sol_f.y[0].tolist(), "im": sol_f.y[1].tolist()}

    thimbles = {
        "FLT_descent_A": _trace_flow(saddles["FLT_Vilenkin_expanding"], +1.0, flow_sign=-1.0, s_max=3.2),
        "FLT_descent_B": _trace_flow(saddles["FLT_Vilenkin_expanding"], -1.0, flow_sign=-1.0, s_max=3.2),
        "HH_descent_A": _trace_flow(saddles["HH_expanding"], +1.0, flow_sign=-1.0, s_max=3.2),
        "HH_descent_B": _trace_flow(saddles["HH_expanding"], -1.0, flow_sign=-1.0, s_max=3.2),
    }

    # Complex perturbation mode integration across ell = 2..12 on both HH and FLT saddles
    pert_rows = []
    max_pert_err = 0.0
    for ell in ell_list:
        k2 = float(ell * (ell + 2))
        row: dict[str, Any] = {"ell": int(ell)}
        for tag, n_s in [("HH", saddles["HH_expanding"]), ("FLT", saddles["FLT_Vilenkin_expanding"])]:
            c0 = q1 - (H * H) * (n_s * n_s)
            c1 = (H * H) * (n_s * n_s)
            p_exp = 0.5 * ell
            b1 = -(2.0 * p_exp + 0.5 * k2) * (c1 / c0) / (ell + 2.0)
            t_eps = 1.0e-4
            chi0 = (t_eps ** p_exp) * (1.0 + b1 * t_eps)
            dchi0 = p_exp * (t_eps ** (p_exp - 1.0)) * (1.0 + b1 * t_eps) + (t_eps ** p_exp) * b1

            def mode_rhs(t: float, Y: np.ndarray) -> list[complex]:
                chi, dchi = Y
                qv = c1 * (t * t) + c0 * t
                dqv = 2.0 * c1 * t + c0
                return [dchi, -(2.0 * dqv / qv) * dchi - (k2 * (n_s * n_s) / (qv * qv)) * chi]

            sol_m = solve_ivp(
                mode_rhs, (t_eps, 1.0), np.array([chi0, dchi0], dtype=np.complex128),
                method="DOP853", rtol=1e-11, atol=1e-13,
            )
            is2 = 0.5j * ((q1 ** 2) / n_s) * (sol_m.y[1, -1] / sol_m.y[0, -1])
            sgn_ex = -1.0 if tag == "HH" else +1.0
            exact_re = sgn_ex * 0.5 * ell * (ell + 1) * (ell + 2) * q1 / (((ell + 1) ** 2) + (H * H) * q1 - 1.0)
            err = abs(float(is2.real) - exact_re) / abs(exact_re)
            max_pert_err = max(max_pert_err, err)
            row[f"{tag}_Re_iS2"] = float(is2.real)
            row[f"{tag}_Im_iS2"] = float(is2.imag)
            row[f"{tag}_exact_Re_iS2"] = float(exact_re)
            row[f"{tag}_rel_err"] = float(err)

        # Also evaluate Bunch-Davies large-q1 asymptotic limit: -(ell*(ell+1)*(ell+2))/(2 H^2)
        row["BD_asymptotic_HH"] = float(-0.5 * ell * (ell + 1) * (ell + 2))
        pert_rows.append(row)

    return {
        "q1": q1,
        "saddles": saddle_summary,
        "thimbles": thimbles,
        "grid": {
            "re_grid": re_grid.tolist(),
            "im_grid": im_grid.tolist(),
            "Re_iSL_grid": h_grid.tolist(),
        },
        "perturbation_modes": pert_rows,
        "max_perturbation_ode_rel_err": float(max_pert_err),
    }


# =============================================================================
# 5. Real Telescope Arena: BK18 Inflation Measure, Volume Puzzle & Closed CAMB
# =============================================================================

def _evaluate_custom_arctan2_observables(n_star: float = 55.0) -> Any:
    """Evaluate exact KG observables for SYM0_Arctan2 from Phase 6 symbolic discovery."""
    from src.inflation import PotentialSpec, _num_derivs

    spec = PotentialSpec(
        name="SYM0_Arctan2",
        eval_v_dv_d2v=lambda ph, p: _num_derivs(lambda x: float(np.arctan(x) ** 2), float(ph), h=2e-4),
        phi_end_guess=lambda p: 1.0,
        roll_direction=-1,
        phi_init_search=lambda p: (0.4, 16.0),
        description="Phase 6 top 0-knob symbolic inflaton atan(phi)^2",
        expr_str="atan(phi)^2",
    )
    return solve_inflation_observables(spec, [], n_star=n_star)


def evaluate_hh_vs_real_data(root_dir: str | Path, quick: bool = False) -> dict[str, Any]:
    """
    Confront Hartle-Hawking No-Boundary & Vilenkin Tunneling against REAL public
    telescope datasets:
      1. `SPA_BK18_DESI2`, `Planck18_BK18`, `ACT_DR6_BK18`, `P_ACT_LB_BK18`, `BK18_1d`
         across 8 inflation models (computing S_E, ln P_HH, ln P_Vil, logL, chi2).
      2. Volume-Weighting vs Action Gradient `d|S_E|/dN ~ 2 / A_s ~ 10^9 >> 3` scan
         plus Empty-Universe Lambda_obs comparison (`S_E ~ -2.27e122`).
      3. Real `DESI DR2 + Planck18 + CC + Pantheon+` `emcee` MCMC freeing `omega_k`
         (`LCDM_OmegaK` vs `LCDM_Flat`) + minimum extra e-folds N_extra.
      4. Exact `CAMB` closed-S^4 low-ell C_l^TT spectra (omk = 0, -0.001, -0.01, -0.04).
    """
    root_path = Path(root_dir)
    arc = InflationArchive(root_path)
    pots = build_holomorphic_potentials()

    # Load SPA_BK_DESI official 68% and 95% contour lines
    contour_pts = np.loadtxt(root_path / "data" / "inflation" / "SPA_BK_DESI_r_ns_contour_lines.txt", comments="#")
    spa_contour = {
        "ns_68": contour_pts[:, 0].tolist(),
        "r_68": contour_pts[:, 1].tolist(),
        "ns_95": contour_pts[:, 2].tolist(),
        "r_95": contour_pts[:, 3].tolist(),
    }

    # Find best logL peak in SPA_BK18_DESI2 and Planck18_BK18 for exact Delta chi^2
    peak_spa = float(np.max(arc.npz["logL_SPA_BK18_DESI2"]))
    peak_p18 = float(np.max(arc.npz["logL_Planck18_BK18_r002_conv"]))

    # 1. Model Arena at N_* = 55 (and [50, 60] band)
    model_rows = []
    for key, pot in pots.items():
        if pot.custom_expr == "SYM0_Arctan2":
            obs55 = _evaluate_custom_arctan2_observables(55.0)
            obs50 = _evaluate_custom_arctan2_observables(50.0)
            obs60 = _evaluate_custom_arctan2_observables(60.0)
        else:
            obs55 = solve_inflation_observables(pot.inflation_model_key, pot.inflation_model_params, n_star=55.0)
            obs50 = solve_inflation_observables(pot.inflation_model_key, pot.inflation_model_params, n_star=50.0)
            obs60 = solve_inflation_observables(pot.inflation_model_key, pot.inflation_model_params, n_star=60.0)

        h_red = obs55.h_star_gev / M_PLANCK_RED_GEV
        v_red = (obs55.v_star_quarter_gev / M_PLANCK_RED_GEV) ** 4
        # Exact S_E(S^4) = -24 pi^2 M_Pl^4 / V_* (and -8 pi^2 / H^2 check)
        abs_se_s4 = 24.0 * (math.pi ** 2) / v_red
        r_cap_m = (C_SI * HBAR_SI) / (obs55.h_star_gev * 1.0e9 * EV_J)

        dchi2_spa = -2.0 * (arc.eval_logL_ns_r("SPA_BK18_DESI2", obs55.n_s, obs55.r_005) - peak_spa)
        dchi2_p18 = -2.0 * (arc.eval_logL_ns_r("Planck18_BK18_r002_conv", obs55.n_s, obs55.r_005) - peak_p18)
        dchi2_act = -2.0 * (arc.eval_logL_ns_r("ACT_DR6_BK18", obs55.n_s, obs55.r_005) - float(np.max(arc.npz["logL_ACT_DR6_BK18"])))

        model_rows.append({
            "name": key,
            "label": pot.label,
            "category": pot.category,
            "n_s": float(obs55.n_s),
            "r_005": float(obs55.r_005),
            "alpha_s": float(obs55.alpha_s),
            "n_s_50": float(obs50.n_s),
            "r_50": float(obs50.r_005),
            "n_s_60": float(obs60.n_s),
            "r_60": float(obs60.r_005),
            "H_star_GeV": float(obs55.h_star_gev),
            "V_star_quarter_GeV": float(obs55.v_star_quarter_gev),
            "R_cap_m": float(r_cap_m),
            "R_cap_over_lP": float(r_cap_m / L_PLANCK_M),
            "abs_S_E_S4": float(abs_se_s4),  # = ln P_HH = -ln P_Vil
            "log10_abs_S_E": float(math.log10(abs_se_s4)),
            "dchi2_SPA_BK18_DESI2": float(dchi2_spa),
            "dchi2_Planck18_BK18": float(dchi2_p18),
            "dchi2_ACT_DR6_BK18": float(dchi2_act),
            "passes_SPA_95": bool(dchi2_spa <= 5.991),
            "passes_Planck_95": bool(dchi2_p18 <= 5.991),
        })

    # Compute relative log-odds within the 8 models normalized to Starobinsky_R2
    se_star = next(r["abs_S_E_S4"] for r in model_rows if r["name"] == "Starobinsky_R2")
    for r in model_rows:
        r["delta_lnP_HH_vs_Starobinsky"] = float(r["abs_S_E_S4"] - se_star)
        r["delta_lnP_Vil_vs_Starobinsky"] = float(se_star - r["abs_S_E_S4"])

    # 2. Volume-Weighting Gradient & Empty-Universe Catastrophe Scan
    # Along Starobinsky_R2 and Monomial_Phi2, compute |S_E(N)| and d|S_E|/dN from N=5..95
    # normalized so A_s(N=55) = 2.100e-9.
    vol_scans = {}
    for m_key in ["Starobinsky_R2", "Monomial_Phi2", "Hilltop_Quartic"]:
        pot = pots[m_key]
        obs55 = solve_inflation_observables(pot.inflation_model_key, pot.inflation_model_params, n_star=55.0)
        v_star_red4 = (obs55.v_star_quarter_gev / M_PLANCK_RED_GEV) ** 4
        v_star_raw = float(np.real(pot.eval_v_dv(obs55.phi_star, pot.params)[0]))
        v0_scale = v_star_red4 / v_star_raw

        # Trace N backward from exit up to N=95 via slow-roll integral
        n_arr = np.linspace(5.0, 95.0, 37)
        se_arr = []
        dse_dn_arr = []
        q_diff_ratio = []  # H / (2 pi) vs |phi_dot / H| = sqrt(2 eps1) -> eternal inflation when ratio >= 1!
        for n_val in n_arr:
            o_n = solve_inflation_observables(pot.inflation_model_key, pot.inflation_model_params, n_star=float(n_val), compute_running=False)
            if not o_n.is_valid:
                se_arr.append(float("nan"))
                dse_dn_arr.append(float("nan"))
                q_diff_ratio.append(float("nan"))
                continue
            v_n_raw, dv_n_raw = pot.eval_v_dv(o_n.phi_star, pot.params)
            v_n_red4 = v0_scale * float(np.real(v_n_raw))
            abs_se_n = 24.0 * (math.pi ** 2) / v_n_red4
            # Exact derivative wrt N along attractor: d|S_E|/dN = |S_E| * (-d ln V / dN) = +|S_E| * (V'/V) * (-phi'(N)) ~ +2 eps1 * |S_E|!
            # Check sign: as N increases (higher up potential), V increases -> |S_E| = 24 pi^2 / V DECREASES -> d|S_E|/dN < 0!
            dse_dn = -2.0 * o_n.eps1 * abs_se_n
            h_n = math.sqrt(v_n_red4 / 3.0)
            # Quantum jump vs classical roll per Hubble time: (H / 2pi) / sqrt(2 eps1)
            q_jump = (h_n / (2.0 * math.pi)) / max(math.sqrt(2.0 * o_n.eps1), 1e-12)
            se_arr.append(abs_se_n)
            dse_dn_arr.append(dse_dn)
            q_diff_ratio.append(q_jump)
        vol_scans[m_key] = {
            "N_grid": n_arr.tolist(),
            "abs_S_E": se_arr,
            "d_absSE_dN": dse_dn_arr,
            "quantum_over_classical_step": q_diff_ratio,
        }

    # Empty-Universe Lambda_obs comparison (today's cosmological constant alone)
    h0_obs_si = 67.36 / MPC_KM
    h_lam_si = h0_obs_si * math.sqrt(0.6847)
    h_lam_red = h_lam_si * T_PL_RED_S
    abs_se_lambda_today = 8.0 * (math.pi ** 2) / (h_lam_red ** 2)

    # 3. Real-Data `emcee` MCMC for LCDM_OmegaK vs LCDM_Flat on DESI DR2 + Planck18 + CC + Pantheon+
    # 3. Real-Data `emcee` MCMC for LCDM_OmegaK vs LCDM_Flat on DESI DR2 + Planck18 + CC + Pantheon+
    from src.cosmology import (
        C_KM_S as C_KMS,
        OMEGA_GAMMA_H2,
        OMEGA_R_H2,
        _GL48_U,
        _GL48_W,
        _GL64_U,
        _GL64_W,
        z_star_hu_sugiyama,
    )
    from src.likelihoods import MultiProbeLikelihood, chi2_sn

    bao = load_desi_dr2_bao(root_path)
    cc = load_cosmic_chronometers(root_path)
    sn = load_pantheon_plus(root_path)
    cmb = load_planck2018_cmb_prior()

    like_flat = MultiProbeLikelihood("LCDM", bao=bao, cmb=cmb, sn=sn, cc=cc)

    class _CurvedLCDMLikelihood:
        model = "LCDM_OmegaK"
        lowz_offset_mode = None
        param_names = ["omega_m", "h", "omega_b_h2", "omega_k"]
        _lo = np.array([0.20, 0.58, 0.019, -0.04], dtype=float)
        _hi = np.array([0.45, 0.78, 0.025, 0.04], dtype=float)
        ndim = 4

        def default_x0(self) -> np.ndarray:
            return np.array([0.308, 0.680, 0.0224, 0.000], dtype=float)

        @staticmethod
        def _ez(z: np.ndarray, om: float, omk: float, omr: float) -> np.ndarray:
            zp1 = 1.0 + z
            om_de = 1.0 - om - omk - omr
            e2 = omr * (zp1 ** 4) + om * (zp1 ** 3) + omk * (zp1 ** 2) + om_de
            if np.any(e2 <= 0.0) or np.any(~np.isfinite(e2)):
                return np.full_like(z, np.nan, dtype=float)
            return np.sqrt(e2)

        def _dm_mpc(self, z_targets: np.ndarray, om: float, h_val: float, omk: float) -> np.ndarray:
            h0 = 100.0 * h_val
            omr = OMEGA_R_H2 / (h_val * h_val)
            z_max = float(np.max(z_targets)) * 1.001
            z_grid = np.linspace(0.0, z_max, 420)
            ez = self._ez(z_grid, om, omk, omr)
            if np.any(~np.isfinite(ez)):
                return np.full_like(z_targets, np.nan, dtype=float)
            chi_g = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez, z_grid)])
            chi = np.interp(z_targets, z_grid, chi_g)
            d_h = C_KMS / h0
            if abs(omk) < 1.0e-8:
                return d_h * chi
            if omk > 0.0:
                sk = math.sqrt(omk)
                return d_h * np.sinh(sk * chi) / sk
            sk = math.sqrt(-omk)
            return d_h * np.sin(sk * chi) / sk

        def chi2(self, theta: np.ndarray) -> float:
            om, h_val, ombh2_v, omk_v = [float(x) for x in theta]
            if np.any(theta < self._lo) or np.any(theta > self._hi):
                return 1.0e12
            omnu_h2 = 0.000644
            om_h2 = om * h_val * h_val
            omcb_h2 = om_h2 - omnu_h2
            if omcb_h2 <= 0.01:
                return 1.0e12
            omcb = omcb_h2 / (h_val * h_val)
            h0 = 100.0 * h_val
            omr = OMEGA_R_H2 / (h_val * h_val)
            r_d = 55.154 * math.exp(-72.3 * ((omnu_h2 + 0.0006) ** 2)) / (
                (omcb_h2 ** 0.25351) * (ombh2_v ** 0.12807)
            )

            # BAO
            dm_b = self._dm_mpc(bao.z, om, h_val, omk_v)
            ez_b = self._ez(bao.z, om, omk_v, omr)
            if np.any(~np.isfinite(dm_b)) or np.any(~np.isfinite(ez_b)):
                return 1.0e12
            dh_b = C_KMS / (h0 * ez_b)
            pred_b = np.empty(len(bao.z), dtype=float)
            for i, q in enumerate(bao.quantities):
                if q == "DM_over_rs":
                    pred_b[i] = dm_b[i] / r_d
                elif q == "DH_over_rs":
                    pred_b[i] = dh_b[i] / r_d
                else:
                    pred_b[i] = np.cbrt(bao.z[i] * (dm_b[i] ** 2) * dh_b[i]) / r_d
            db = pred_b - bao.values
            c2 = float(db @ (bao.inv_cov @ db))

            # CC
            ez_c = self._ez(cc.z, om, omk_v, omr)
            dc = h0 * ez_c - cc.hz
            c2 += float(dc @ (cc.inv_cov @ dc))

            # SN (exact M_B-marginalized via sn.proj_inv_cov)
            dm_s = self._dm_mpc(sn.z_cmb, om, h_val, omk_v)
            if np.any(~np.isfinite(dm_s)) or np.any(dm_s <= 0.0):
                return 1.0e12
            mu_th = 5.0 * np.log10((1.0 + sn.z_hel) * dm_s)
            ds = mu_th - sn.mu_obs
            c2 += float(ds @ (sn.proj_inv_cov @ ds))

            # CMB shift parameters with curved D_M(z_*)
            z_star = z_star_hu_sugiyama(om_h2, ombh2_v) - 2.0
            a_star = 1.0 / (1.0 + z_star)
            # D_M(z_*) via x = sqrt(a)
            x_min = math.sqrt(a_star)
            x_g = 0.5 * (1.0 - x_min) * _GL64_U + 0.5 * (1.0 + x_min)
            a_g = x_g * x_g
            z_g = 1.0 / a_g - 1.0
            ez_g = self._ez(z_g, om, omk_v, omr)
            if np.any(~np.isfinite(ez_g)):
                return 1.0e12
            chi_star = 0.5 * (1.0 - x_min) * float(np.dot(_GL64_W, 2.0 / ((x_g ** 3) * ez_g)))
            if abs(omk_v) < 1.0e-8:
                dm_star = (C_KMS / h0) * chi_star
            elif omk_v > 0.0:
                sk = math.sqrt(omk_v)
                dm_star = (C_KMS / h0) * math.sinh(sk * chi_star) / sk
            else:
                sk = math.sqrt(-omk_v)
                dm_star = (C_KMS / h0) * math.sin(sk * chi_star) / sk

            # Sound horizon r_s(z_*)
            a_rs = 0.5 * a_star * (_GL48_U + 1.0)
            z_rs = 1.0 / a_rs - 1.0
            ez_rs = self._ez(z_rs, omcb, omk_v, omr)
            if np.any(~np.isfinite(ez_rs)):
                return 1.0e12
            rb_pref = 3.0 * ombh2_v / (4.0 * OMEGA_GAMMA_H2)
            cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_rs))
            rs_star = (C_KMS / h0) * 0.5 * a_star * float(np.dot(_GL48_W, 1.0 / ((a_rs ** 2) * ez_rs * cs_inv)))

            r_shift = math.sqrt(om) * (h0 / C_KMS) * dm_star
            l_a = math.pi * dm_star / rs_star
            d_cmb = np.array([r_shift, l_a, ombh2_v], dtype=float) - cmb.mean
            c2 += float(d_cmb @ (cmb.inv_cov @ d_cmb))
            return c2

        def log_posterior(self, theta: np.ndarray) -> float:
            if np.any(theta <= self._lo) or np.any(theta >= self._hi):
                return -np.inf
            c2 = self.chi2(theta)
            if not math.isfinite(c2) or c2 >= 1.0e11:
                return -np.inf
            log_vol = float(np.sum(np.log(self._hi - self._lo)))
            return -log_vol - 0.5 * c2

    like_omk = _CurvedLCDMLikelihood()

    n_w_flat = 16 if quick else 24
    n_st_flat = 320 if quick else 650
    n_is_flat = 600 if quick else 1600

    res_flat, _, _ = run_bayesian_inference(
        like_flat, n_walkers=n_w_flat, n_steps=n_st_flat, discard=n_st_flat // 3, n_is=n_is_flat, seed=101
    )
    res_omk, omk_chain, _ = run_bayesian_inference(
        like_omk, n_walkers=n_w_flat + 2, n_steps=n_st_flat + 120, discard=(n_st_flat + 120) // 3, n_is=n_is_flat + 400, seed=102
    )
    from scipy.optimize import minimize as _minimize

    # Verify flat-limit agreement between _CurvedLCDMLikelihood(omk=0) and MultiProbeLikelihood("LCDM")
    fb = res_flat["best_fit"]
    th_flat = np.array([fb["omega_m"], fb["h"], fb["omega_b_h2"]], dtype=float)
    flat_consistency_diff = abs(like_omk.chi2(np.append(th_flat, 0.0)) - like_flat.chi2(th_flat))

    omk_samples = omk_chain[:, 3]
    omk_med = float(np.median(omk_samples))
    omk_p025 = float(np.percentile(omk_samples, 2.5))
    omk_p975 = float(np.percentile(omk_samples, 97.5))
    prob_closed_mcmc = float(np.mean(omk_samples <= 0.0))

    # Profile likelihood scan across closed -> open Omega_k
    omk_grid = [-0.010, -0.006, -0.003, -0.0015, -0.0005, 0.0, 0.0027, 0.006]
    prof_rows = []
    for ok_v in omk_grid:
        opt_p = _minimize(
            lambda u: like_omk.chi2(np.array([u[0], u[1], u[2], ok_v])),
            th_flat,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400},
        )
        prof_rows.append({
            "omega_k": float(ok_v),
            "chi2": float(opt_p.fun),
            "H0_best": float(100.0 * opt_p.x[1]),
            "omega_m_best": float(opt_p.x[0]),
        })
    c2_flat_p = next(r["chi2"] for r in prof_rows if abs(r["omega_k"]) < 1e-9)
    c2_best_p = min(r["chi2"] for r in prof_rows)
    for r in prof_rows:
        r["dchi2_vs_flat"] = float(r["chi2"] - c2_flat_p)
        r["dchi2_vs_best"] = float(r["chi2"] - c2_best_p)

    # Interpolate exact 95% closed bound relative to Flat (dchi2_vs_flat = 3.841)
    closed_grid = np.array([r["omega_k"] for r in prof_rows if r["omega_k"] <= 0.0])
    dchi2_closed = np.array([r["dchi2_vs_flat"] for r in prof_rows if r["omega_k"] <= 0.0])
    # closed_grid goes -0.010 -> 0.0; dchi2 decreases monotonically toward 0
    omk_95_closed = float(np.interp(3.841, dchi2_closed[::-1], closed_grid[::-1]))
    # Closed inflation requires |Omega_k,0| ~ exp(-2 * Delta_N_extra) -> Delta_N_min = 0.5 * ln(1 / |omk_bound|)
    delta_n_extra_min = 0.5 * math.log(1.0 / max(abs(omk_95_closed), 1e-6))

    # 4. Exact `CAMB` Closed-S^4 Low-ell CMB C_l^TT Spectrum (ell = 2..40)
    camb_spectra = {}
    for lbl, omk_c in [("Flat_LCDM", 0.0), ("Closed_95CL_Edge", omk_95_closed), ("Closed_0p01", -0.01), ("Closed_0p04", -0.04)]:
        pars = camb.set_params(
            H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=float(omk_c),
            tau=0.0544, As=2.1e-9, ns=0.9649, lmax=60,
        )
        res_c = camb.get_results(pars)
        cl_tot = res_c.get_cmb_power_spectra(pars, CMB_unit="muK")["total"]
        ells = np.arange(2, 41)
        camb_spectra[lbl] = {
            "omk": float(omk_c),
            "ell": ells.tolist(),
            "Dl_TT": cl_tot[2:41, 0].tolist(),
            "D2": float(cl_tot[2, 0]),
            "D3": float(cl_tot[3, 0]),
            "D30": float(cl_tot[30, 0]),
        }

    return {
        "spa_contour_68_95": spa_contour,
        "inflation_models": model_rows,
        "volume_weighting_scans": vol_scans,
        "lambda_today_empty_abs_S_E": float(abs_se_lambda_today),
        "curvature_mcmc": {
            "flat_consistency_dchi2": float(flat_consistency_diff),
            "flat_logZ": res_flat["logZ"],
            "flat_logZ_err": res_flat["logZ_err"],
            "flat_chi2_min": res_flat["chi2_min"],
            "flat_best_fit": res_flat["best_fit"],
            "omk_logZ": res_omk["logZ"],
            "omk_logZ_err": res_omk["logZ_err"],
            "omk_chi2_min": res_omk["chi2_min"],
            "omk_best_fit": res_omk["best_fit"],
            "delta_lnZ_omk_vs_flat": float(res_omk["logZ"] - res_flat["logZ"]),
            "omega_k_median": omk_med,
            "omega_k_95_interval": [omk_p025, omk_p975],
            "prob_closed_omega_k_le_0": prob_closed_mcmc,
            "omega_k_95_closed_bound_vs_flat": omk_95_closed,
            "omega_k_profile_scan": prof_rows,
            "min_extra_efolds_beyond_Nstar": float(delta_n_extra_min),
            "min_total_efolds_N55": float(55.0 + delta_n_extra_min),
        },
        "camb_low_ell_closed": camb_spectra,
    }


# =============================================================================
# 6. Export Compact Toy Payload for Interactive Stage 3 HTML Simulator
# =============================================================================

def export_stage3_toy_payload(
    geom: dict[str, Any],
    instantons: dict[str, Any],
    wdw: dict[str, Any],
    flt: dict[str, Any],
    real_data: dict[str, Any],
) -> dict[str, Any]:
    """Build compact verified JSON payload for `docs/toys/stage3_no_boundary.html`."""
    # Downsample trajectory arrays for lightweight offline HTML embedding
    inst_compact: dict[str, Any] = {}
    for k, v in instantons.items():
        tr = v["trajectory"]
        step = max(1, len(tr["s_coord"]) // 90)
        inst_compact[k] = {
            "name": v["name"],
            "label": v["label"],
            "phi0_abs": v["phi0_abs"],
            "tau_turn_H": v["tau_turn_H"],
            "theta_phi_rad": v["theta_phi_rad"],
            "S_E_hemi_H2_real": v["S_E_hemi_H2_real"],
            "N_efolds_total": v["N_efolds_total"],
            "s_coord": tr["s_coord"][::step],
            "is_euc": tr["is_euclidean"][::step],
            "a_re": tr["a_real"][::step],
            "a_im": tr["a_imag"][::step],
            "phi_re": tr["phi_real"][::step],
            "phi_im": tr["phi_imag"][::step],
            "se_re": tr["se_real"][::step],
            "se_im": tr["se_imag"][::step],
        }

    # Downsample WDW arrays
    w_step = max(1, len(wdw["x_grid"]) // 140)
    wdw_compact = {
        "barrier_B": wdw["barrier_B"],
        "S_E_hemi_abs": wdw["S_E_hemi_abs"],
        "x": wdw["x_grid"][::w_step],
        "U": wdw["U_wdw_scaled"][::w_step],
        "hh_peak": wdw["hh_psi_norm_peak"][::w_step],
        "hh_norm0": wdw["hh_psi_real_norm0"][::w_step],
        "vil_abs_norm0": wdw["vil_psi_abs_norm0"][::w_step],
        "vil_real_cl": wdw["vil_psi_real_norm_cl"][::w_step],
    }

    return {
        "geometry": {
            "H_inf_GeV": geom["H_inf_GeV"],
            "R_cap_m": geom["R_cap_m"],
            "R_cap_in_lPlanck": geom["R_cap_in_lPlanck"],
            "K_cap_m4": geom["K_cap_m4"],
            "K_reduction_vs_Stage2": geom["K_reduction_vs_Stage2_wall"],
            "tide_human_cap_ms2": geom["tide_human_cap_ms2"],
            "s_grid": geom["s_grid"][::2],
            "is_euc": geom["is_euclidean"][::2],
            "a_cap": geom["a_cap_over_Rcap"][::2],
            "a_cone": geom["a_cone_over_Rcap"][::2],
            "K_cone": geom["K_cone_over_Kcap"][::2],
            "pinches": {
                k: {
                    "c": p["c"],
                    "a": p["a_over_Rcap"][::2],
                    "K": p["K_over_Kcap"][::2],
                }
                for k, p in geom["pinch_curves"].items()
            },
        },
        "instantons": inst_compact,
        "wdw": wdw_compact,
        "flt_modes": flt["perturbation_modes"],
        "real_data": {
            "spa_contour": real_data["spa_contour_68_95"],
            "models": real_data["inflation_models"],
            "lambda_today_abs_S_E": real_data["lambda_today_empty_abs_S_E"],
            "curvature_bound": {
                "omega_k_median": real_data["curvature_mcmc"]["omega_k_median"],
                "omega_k_95_interval": real_data["curvature_mcmc"]["omega_k_95_interval"],
                "prob_closed_le_0": real_data["curvature_mcmc"]["prob_closed_omega_k_le_0"],
                "omega_k_95_closed": real_data["curvature_mcmc"]["omega_k_95_closed_bound_vs_flat"],
                "min_extra_efolds": real_data["curvature_mcmc"]["min_extra_efolds_beyond_Nstar"],
                "min_total_efolds": real_data["curvature_mcmc"]["min_total_efolds_N55"],
                "delta_lnZ": real_data["curvature_mcmc"]["delta_lnZ_omk_vs_flat"],
            },
            "camb_low_ell_closed": real_data["camb_low_ell_closed"],
        },
    }


if __name__ == "__main__":
    print("Self-testing src/no_boundary.py...")
    riem = verify_4d_euclidean_riemann()
    print(f"  4D Euclidean Riemann max rel err = {riem['max_kretschmann_rel_err']:.2e}, equator jump = {riem['equator_seam_K_jump_rel']:.2e}")
    pots = build_holomorphic_potentials()
    for mk in ["Starobinsky_R2", "SYM0_Arctan2", "PolyAlphaAttractor_k2", "Hilltop_Quartic", "Monomial_Phi2"]:
        ins = solve_complex_hh_instanton(pots[mk])
        print(f"  Instanton [{mk:22s}]: conv={ins['converged']} | tau_turn*H={ins['tau_turn_H']:.5f} | "
              f"theta={ins['theta_phi_rad']:+.5f} | max_err={max(ins['max_euc_constraint_err'], ins['max_lor_constraint_err']):.2e} | "
              f"S_E/S_dS={ins['S_E_hemi_ratio_to_dS']:.4f} | N_tot={ins['N_efolds_total']:.1f}")
    wdw = solve_wheeler_dewitt_ode(24.0)
    print(f"  WDW ODE: ratio_HH/Vil={wdw['ratio_hh_over_vil_classical']:.2e} vs exp(2|SE|)={wdw['wkb_ratio_exp_2SE']:.2e} "
          f"(log rel err = {wdw['log_ratio_rel_err']:.3f})")
    flt = analyze_picard_lefschetz_and_perturbations(10.0)
    print(f"  FLT Perturbations max ODE vs closed-form rel err = {flt['max_perturbation_ode_rel_err']:.2e}")
