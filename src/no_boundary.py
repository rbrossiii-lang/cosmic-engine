"""
Stage 3 Cosmic Origin Engine: Hawking's "No-Boundary" Proposal (`src/no_boundary.py`).

Advances Stage 3 ("Theory A: Hawking's No-Boundary — Time Without a Beginning")
of `MISSION_SPINE.md` with first-principles quantum cosmology & real CMB checks:

  1. 4D Euclidean vs. Lorentzian Tensor Verification (`verify_no_boundary_geometry`):
       - Uses `compute_4d_invariants_from_metric` from Stage 2 (`src/singularity_wall.py`)
         across smooth Euclidean S^4 cap, Lorentzian dS_4 flare, sharp conical
         deficits (alpha < 1 -> K ~ tau^-4), and classical FLRW radiation cones.
  2. Smooth South-Pole Cap <-> Lorentzian Embedding & Gibbons-Hawking Action
     (`build_geometric_gluing_profile`):
       - Exact 5D isometric embedding (R, Z_E, T_L), Israel-Darmois seam check
         at the equator tau = pi/(2H), and numerical Euclidean action matching
         S_E(S^4) = -24 pi^2 M_Pl^4 / V = -S_dS (Gibbons-Hawking horizon entropy).
  3. Complex "Fuzzy Instanton" Solver (`solve_fuzzy_instanton`, `scan_fuzzy_instanton_family`):
       - Integrates coupled complex Einstein + Klein-Gordon ODEs from South Pole
         tau = 0 into real Lorentzian inflation, shooting for classicality
         (Im(phi) -> 0, Im(a)/|a| -> 0), discovering the Hartle-Hawking-Hertog
         classicality wall, and quantifying Bare vs. Volume-Weighted probabilities.
  4. 1D Minisuperspace Wheeler-DeWitt Solver (`solve_wheeler_dewitt_1d`):
       - Integrates [d^2/da^2 + (p/a)d/da - (12 pi^2)^2 a^2 (1 - H^2 a^2)] Psi = 0
         across factor orderings p in {-1, 0, +1, +2}, verified against exact
         Airy functions Ai(z)/Bi(z) at p = -1, contrasting Hartle-Hawking vs.
         Vilenkin Tunneling wavefunctions.
  5. Picard-Lefschetz Complex Lapse & Perturbation Stability (`analyze_picard_lefschetz_and_perturbations`):
       - Maps all 4 complex lapse saddles N_s = (+/- sqrt(H^2 q1 - 1) +/- i)/H^2
         and integrates linear scalar/tensor perturbations along both HH
         (Im N < 0 -> Gaussian damping) and Feldbrugge-Lehners-Turok Lorentzian
         (Im N > 0 -> inverse-Gaussian runaway) saddles.
  6. Real CMB / BAO Confrontation (`confront_no_boundary_with_real_data`):
       - Evaluates Starobinsky R^2, Alpha-Attractor T, Poly-Attractor k=2,
         Hilltop Quartic, SYM0 Arctan^2, and ruled-out Phi^2 against real
         `SPA_BK18_DESI2`, `Planck18_BK18`, and `P_ACT_LB_BK18` archives plus
         Stage 1's DESI2+Planck flatness bound |Omega_k| < 0.0010.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, root
from scipy.special import airy

from src.clock_rewind import E_PLANCK_GEV, L_PLANCK_M, T_PLANCK_S
from src.inflation import AS_FIDUCIAL, M_PL_GEV, MODEL_REGISTRY, solve_inflation_observables
from src.inflation_arena import InflationArchive
from src.singularity_wall import K_PLANCK_M4, compute_4d_invariants_from_metric

M_PL_RED_GEV = M_PL_GEV  # 2.435323e18 GeV (reduced Planck mass)
HBAR_GEV_S = 6.582119569e-25  # hbar in GeV * s


# =============================================================================
# 1. Complexified Real-Universe Inflation Potentials
# =============================================================================

@dataclass(frozen=True)
class ComplexPotentialSpec:
    name: str
    label: str
    registry_name: str
    registry_params: tuple[float, ...]
    phi_ref_55: float
    phi_scan_range: tuple[float, float]
    roll_direction: int  # -1: rolls down toward small phi; +1: rolls off hilltop toward larger phi
    u_and_du: Callable[[complex], tuple[complex, complex]]


def _build_complex_potentials() -> dict[str, ComplexPotentialSpec]:
    """
    Construct dimensionless complex-analytic potentials u(phi) = V(phi) / V(phi_ref)
    for 6 benchmark models calibrated directly to `src/inflation.py`!
    """
    specs: dict[str, ComplexPotentialSpec] = {}

    # 1. Starobinsky R^2 / Higgs (phi_55 ~ 5.35 M_Pl)
    c_st = math.sqrt(2.0 / 3.0)
    obs_st = solve_inflation_observables("Starobinsky_R2", [], n_star=55.0, compute_running=False)
    phi_st_55 = float(obs_st.phi_star)
    norm_st = (1.0 - math.exp(-c_st * phi_st_55)) ** 2

    def _u_staro(ph: complex) -> tuple[complex, complex]:
        if abs(ph.real) > 35.0 or abs(ph.imag) > 15.0:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        e = np.exp(-c_st * ph)
        w = 1.0 - e
        return (w * w) / norm_st, (2.0 * c_st * e * w) / norm_st

    specs["Starobinsky_R2"] = ComplexPotentialSpec(
        name="Starobinsky_R2",
        label=r"Starobinsky $R^2$ / Higgs",
        registry_name="Starobinsky_R2",
        registry_params=(),
        phi_ref_55=phi_st_55,
        phi_scan_range=(6.2, 1.5),
        roll_direction=-1,
        u_and_du=_u_staro,
    )

    # 2. Alpha-Attractor T-Model (alpha = 1.0)
    c_at = 1.0 / math.sqrt(6.0 * 1.0)
    obs_at = solve_inflation_observables("AlphaAttractor_T", [1.0], n_star=55.0, compute_running=False)
    phi_at_55 = float(obs_at.phi_star)
    norm_at = math.tanh(c_at * phi_at_55) ** 2

    def _u_alpha_t(ph: complex) -> tuple[complex, complex]:
        if abs(ph.real) > 35.0 or abs(ph.imag) > 1.2:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        z = c_at * ph
        ch = np.cosh(z)
        if abs(ch) < 1e-6:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        th = np.tanh(z)
        sech2 = 1.0 / (ch * ch)
        return (th * th) / norm_at, (2.0 * c_at * th * sech2) / norm_at

    specs["AlphaAttractor_T_a1"] = ComplexPotentialSpec(
        name="AlphaAttractor_T_a1",
        label=r"$\alpha$-Attractor T ($\alpha=1$)",
        registry_name="AlphaAttractor_T",
        registry_params=(1.0,),
        phi_ref_55=phi_at_55,
        phi_scan_range=(6.4, 1.4),
        roll_direction=-1,
        u_and_du=_u_alpha_t,
    )

    # 3. Polynomial Alpha-Attractor k=2 (mu = 0.6 M_Pl — top SPA+DESI2 contender in Cycle 5!)
    mu_pa = 0.6
    obs_pa = solve_inflation_observables("PolyAlphaAttractor_k2", [mu_pa], n_star=55.0, compute_running=False)
    phi_pa_55 = float(obs_pa.phi_star)
    norm_pa = (phi_pa_55 ** 2) / (mu_pa ** 2 + phi_pa_55 ** 2)

    def _u_poly_k2(ph: complex) -> tuple[complex, complex]:
        den = mu_pa ** 2 + ph * ph
        if abs(den) < 1e-6 or abs(ph) > 40.0:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        u = (ph * ph) / (den * norm_pa)
        du = (2.0 * (mu_pa ** 2) * ph) / (den * den * norm_pa)
        return u, du

    specs["PolyAlphaAttractor_k2"] = ComplexPotentialSpec(
        name="PolyAlphaAttractor_k2",
        label=r"Poly $\alpha$-Attractor ($k=2, \mu=0.6$)",
        registry_name="PolyAlphaAttractor_k2",
        registry_params=(mu_pa,),
        phi_ref_55=phi_pa_55,
        phi_scan_range=(6.2, 1.2),
        roll_direction=-1,
        u_and_du=_u_poly_k2,
    )

    # 4. Quartic Hilltop (mu = 16.0 M_Pl — CMB-viable small/medium-field hilltop, r=0.015)
    mu_ht = 16.0
    obs_ht = solve_inflation_observables("Hilltop_Quartic", [mu_ht], n_star=55.0, compute_running=False)
    phi_ht_55 = float(obs_ht.phi_star)
    norm_ht = (1.0 - (phi_ht_55 / mu_ht) ** 4) ** 2

    def _u_hilltop(ph: complex) -> tuple[complex, complex]:
        if abs(ph) > 35.0:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        w = 1.0 - (ph / mu_ht) ** 4
        dw = -4.0 * (ph ** 3) / (mu_ht ** 4)
        return (w * w) / norm_ht, (2.0 * w * dw) / norm_ht

    specs["Hilltop_Quartic"] = ComplexPotentialSpec(
        name="Hilltop_Quartic",
        label=r"Quartic Hilltop ($\mu = 16 M_{\rm Pl}$)",
        registry_name="Hilltop_Quartic",
        registry_params=(mu_ht,),
        phi_ref_55=phi_ht_55,
        phi_scan_range=(5.0, 14.5),
        roll_direction=+1,
        u_and_du=_u_hilltop,
    )

    # 5. Cycle 5 Symbolic Discovery #1: SYM0_Arctan2 (V ~ arctan(phi)^2)
    def _arctan2_eval(ph: float, _p: np.ndarray) -> tuple[float, float, float]:
        at = math.atan(ph)
        d1 = 1.0 / (1.0 + ph * ph)
        d2 = -2.0 * ph * d1 * d1
        return at * at, 2.0 * at * d1, 2.0 * (d1 * d1 + at * d2)

    from src.inflation import PotentialSpec
    spec_sym0 = PotentialSpec(
        name="SYM0_Arctan2",
        eval_v_dv_d2v=_arctan2_eval,
        phi_end_guess=lambda _p: 0.72,
        roll_direction=-1,
        phi_init_search=lambda _p: (0.4, 8.0),
        description="Cycle 5 #1 0-param symbolic potential arctan(phi)^2",
        expr_str="arctan(phi)^2",
    )
    obs_sym0 = solve_inflation_observables(spec_sym0, [], n_star=55.0, compute_running=False)
    phi_sym0_55 = float(obs_sym0.phi_star)
    norm_sym0 = math.atan(phi_sym0_55) ** 2

    def _u_sym0(ph: complex) -> tuple[complex, complex]:
        den = 1.0 + ph * ph
        if abs(den) < 1e-5 or abs(ph) > 30.0:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        at = np.arctan(ph)
        return (at * at) / norm_sym0, (2.0 * at / den) / norm_sym0

    specs["SYM0_Arctan2"] = ComplexPotentialSpec(
        name="SYM0_Arctan2",
        label=r"Cycle 5 Symbolic $\arctan(\phi)^2$",
        registry_name="SYM0_Arctan2",
        registry_params=(),
        phi_ref_55=phi_sym0_55,
        phi_scan_range=(5.6, 1.2),
        roll_direction=-1,
        u_and_du=_u_sym0,
    )

    # 6. Chaotic Monomial m^2 phi^2 (Lyons 1992 classic benchmark, excluded >10 sigma by BK18!)
    obs_p2 = solve_inflation_observables("Monomial_PhiP", [2.0], n_star=55.0, compute_running=False)
    phi_p2_55 = float(obs_p2.phi_star)
    norm_p2 = phi_p2_55 ** 2

    def _u_phi2(ph: complex) -> tuple[complex, complex]:
        if abs(ph) > 50.0:
            return complex(np.nan, np.nan), complex(np.nan, np.nan)
        return (ph * ph) / norm_p2, (2.0 * ph) / norm_p2

    specs["Monomial_Phi2"] = ComplexPotentialSpec(
        name="Monomial_Phi2",
        label=r"Chaotic $m^2 \phi^2$ (Ruled out by BK18)",
        registry_name="Monomial_PhiP",
        registry_params=(2.0,),
        phi_ref_55=phi_p2_55,
        phi_scan_range=(17.0, 2.0),
        roll_direction=-1,
        u_and_du=_u_phi2,
    )

    return specs


# =============================================================================
# 2. 4D Euclidean vs. Lorentzian Geometry & Conical Defect Tensor Audit
# =============================================================================

def verify_no_boundary_geometry(H_val: float = 0.5) -> dict[str, Any]:
    """
    Use brute-force 4D Christoffel-Riemann tensor contraction (`compute_4d_invariants_from_metric`)
    to contrast:
      1. Smooth Hartle-Hawking Euclidean S^4 Cap: a(tau) = (1/H) sin(H tau), k = +1
      2. Lorentzian de Sitter Flare: a(t) = (1/H) cosh(H t), k = +1
      3. Sharp Conical Defect Cone: a(tau) = alpha * tau, k = +1 (alpha = 0.7 -> K ~ tau^-4!)
      4. Classical FLRW Radiation Cone: a(t) = sqrt(2 t), k = 0 (R = 0 mirage, K ~ t^-4!)
    """
    def _euclid_metric(a_fn, k_val: float):
        def _g(x: np.ndarray) -> np.ndarray:
            tau, r, th, _ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            a_v = a_fn(tau)
            a2 = a_v * a_v
            return np.diag([
                +1.0,
                a2 / (1.0 - k_val * r * r),
                a2 * r * r,
                a2 * r * r * (math.sin(th) ** 2),
            ])
        return _g

    def _lorentz_metric(a_fn, k_val: float):
        def _g(x: np.ndarray) -> np.ndarray:
            t, r, th, _ = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            a_v = a_fn(t)
            a2 = a_v * a_v
            return np.diag([
                -1.0,
                a2 / (1.0 - k_val * r * r),
                a2 * r * r,
                a2 * r * r * (math.sin(th) ** 2),
            ])
        return _g

    r_exact = 12.0 * (H_val ** 2)
    k_exact = 24.0 * (H_val ** 4)
    checks = []

    # 1. Smooth S^4 cap at 3 points moving toward South Pole (tau -> 0)
    a_s4 = lambda tau: math.sin(H_val * tau) / H_val
    g_s4 = _euclid_metric(a_s4, 1.0)
    for tag, tau_val in [
        ("S4_SouthPole_Near", 0.08 / H_val),
        ("S4_MidCap", 0.65 / H_val),
        ("S4_Equator_Seam", math.pi / (2.0 * H_val)),
    ]:
        h_step = min(1.0e-3, 0.05 * tau_val)
        inv = compute_4d_invariants_from_metric(g_s4, np.array([tau_val, 0.30, 1.05, 0.70]), h=h_step)
        checks.append({
            "name": tag,
            "signature": "Euclidean (++++)",
            "coord_time": float(tau_val),
            "R_num": inv["ricci_scalar"],
            "R_exact": r_exact,
            "K_num": inv["kretschmann"],
            "K_exact": k_exact,
            "K_rel_err": abs(inv["kretschmann"] - k_exact) / k_exact,
            "Weyl2_num": inv["weyl_sq"],
        })

    # 2. Lorentzian de Sitter flare glued at seam t = 0 and t = 0.8/H
    a_ds = lambda t: math.cosh(H_val * t) / H_val
    g_ds = _lorentz_metric(a_ds, 1.0)
    for tag, t_val in [("dS4_Equator_Seam_t0", 0.0), ("dS4_Lorentzian_Flare", 0.80 / H_val)]:
        inv = compute_4d_invariants_from_metric(g_ds, np.array([t_val, 0.30, 1.05, 0.70]), h=1.0e-3)
        checks.append({
            "name": tag,
            "signature": "Lorentzian (-+++)",
            "coord_time": float(t_val),
            "R_num": inv["ricci_scalar"],
            "R_exact": r_exact,
            "K_num": inv["kretschmann"],
            "K_exact": k_exact,
            "K_rel_err": abs(inv["kretschmann"] - k_exact) / k_exact,
            "Weyl2_num": inv["weyl_sq"],
        })

    # 3. Sharp Conical Defect Tip: a(tau) = alpha * tau, k = +1 (alpha = 0.7)
    alpha_cone = 0.70
    g_cone = _euclid_metric(lambda tau: alpha_cone * tau, 1.0)
    tau_cone = 0.25
    inv_cone = compute_4d_invariants_from_metric(g_cone, np.array([tau_cone, 0.30, 1.05, 0.70]), h=1.0e-3)
    k_cone_exact = 12.0 * (((1.0 - alpha_cone ** 2) / ((alpha_cone * tau_cone) ** 2)) ** 2)
    checks.append({
        "name": "Sharp_Conical_Tip_alpha07",
        "signature": "Euclidean Cone",
        "coord_time": float(tau_cone),
        "R_num": inv_cone["ricci_scalar"],
        "R_exact": 6.0 * (1.0 - alpha_cone ** 2) / ((alpha_cone * tau_cone) ** 2),
        "K_num": inv_cone["kretschmann"],
        "K_exact": k_cone_exact,
        "K_rel_err": abs(inv_cone["kretschmann"] - k_cone_exact) / k_cone_exact,
        "Weyl2_num": inv_cone["weyl_sq"],
    })

    # 4. Classical FLRW Radiation Cone: a(t) = sqrt(2 t), k = 0
    t_rad = 0.25
    g_rad = _lorentz_metric(lambda t: math.sqrt(2.0 * t), 0.0)
    inv_rad = compute_4d_invariants_from_metric(g_rad, np.array([t_rad, 0.30, 1.05, 0.70]), h=1.0e-3)
    k_rad_exact = 3.0 / (2.0 * (t_rad ** 4))
    checks.append({
        "name": "Classical_Radiation_Singularity",
        "signature": "Lorentzian FLRW",
        "coord_time": float(t_rad),
        "R_num": inv_rad["ricci_scalar"],
        "R_exact": 0.0,
        "K_num": inv_rad["kretschmann"],
        "K_exact": k_rad_exact,
        "K_rel_err": abs(inv_rad["kretschmann"] - k_rad_exact) / k_rad_exact,
        "Weyl2_num": inv_rad["weyl_sq"],
    })

    max_err = max(float(c["K_rel_err"]) for c in checks)

    # Smooth vs Conical curvature blow-up curve as tau -> 0
    tau_grid = np.geomspace(0.02 / H_val, 1.4 / H_val, 60)
    k_smooth_curve = [k_exact for _ in tau_grid]
    k_cone07_curve = [float(12.0 * (((1.0 - 0.7 ** 2) / ((0.7 * tv) ** 2)) ** 2)) for tv in tau_grid]
    k_rad_curve = [float(3.0 / (2.0 * (tv ** 4))) for tv in tau_grid]

    return {
        "H_test": float(H_val),
        "checks": checks,
        "max_kretschmann_rel_err": max_err,
        "tau_grid": tau_grid.tolist(),
        "K_smooth_S4": k_smooth_curve,
        "K_conical_alpha07": k_cone07_curve,
        "K_classical_rad": k_rad_curve,
    }


# =============================================================================
# 3. Isometric Embedding Profile & Exact Gibbons-Hawking Action
# =============================================================================

def build_geometric_gluing_profile(H_val: float = 0.5, t_lor_max: float = 1.6) -> dict[str, Any]:
    """
    Build exact smooth Euclidean S^4 cap + Lorentzian dS_4 flare coordinates,
    verify Israel-Darmois junction condition at equator tau_eq = pi/(2H),
    and verify Euclidean action S_E^half numerically against -4 pi^2 / H^2.
    """
    tau_eq = math.pi / (2.0 * H_val)
    tau_euc = np.linspace(0.0, tau_eq, 120)
    a_euc = np.sin(H_val * tau_euc) / H_val
    da_dtau = np.cos(H_val * tau_euc)
    z_euc = -np.cos(H_val * tau_euc) / H_val  # South Pole at Z = -1/H, Equator at Z = 0

    t_lor = np.linspace(0.0, t_lor_max / H_val, 120)
    a_lor = np.cosh(H_val * t_lor) / H_val
    da_dt = np.sinh(H_val * t_lor)
    t_emb = np.sinh(H_val * t_lor) / H_val    # Vertical coordinate above equator Z = 0

    # Classical sharp radiation cone normalized to pass through same equator radius a_eq = 1/H
    a_eq = 1.0 / H_val
    t_cone = np.linspace(0.0, t_lor_max / H_val + 1.0 / H_val, 120)
    a_cone = a_eq * np.sqrt(np.maximum(t_cone * H_val, 0.0))

    # Numerical integration of Euclidean action S_E^half on S^4 cap
    def _lag_e(tau: float) -> float:
        av = math.sin(H_val * tau) / H_val
        ap = math.cos(H_val * tau)
        v_val = 3.0 * (H_val ** 2)
        return 2.0 * (math.pi ** 2) * (-3.0 * av * (ap * ap + 1.0) + (av ** 3) * v_val)

    s_e_half_num, _ = quad(_lag_e, 0.0, tau_eq, epsrel=1e-10)
    s_e_half_exact = -4.0 * (math.pi ** 2) / (H_val ** 2)
    s_gh_entropy = 2.0 * abs(s_e_half_exact)

    return {
        "H": float(H_val),
        "R_equator": float(a_eq),
        "tau_equator": float(tau_eq),
        "junction_a_gap": float(abs(a_euc[-1] - a_lor[0])),
        "junction_extrinsic_K_euc": float(da_dtau[-1]),
        "junction_extrinsic_K_lor": float(da_dt[0]),
        "S_E_half_num": float(s_e_half_num),
        "S_E_half_exact": float(s_e_half_exact),
        "S_E_rel_err": float(abs(s_e_half_num - s_e_half_exact) / abs(s_e_half_exact)),
        "gibbons_hawking_entropy": float(s_gh_entropy),
        "log_P_HH": float(s_gh_entropy),
        "log_P_Vilenkin": float(-s_gh_entropy),
        "euclidean_cap": {
            "tau": tau_euc.tolist(),
            "a": a_euc.tolist(),
            "Z_emb": z_euc.tolist(),
            "da_dtau": da_dtau.tolist(),
        },
        "lorentzian_flare": {
            "t": t_lor.tolist(),
            "a": a_lor.tolist(),
            "T_emb": t_emb.tolist(),
            "da_dt": da_dt.tolist(),
        },
        "classical_rad_cone": {
            "t": t_cone.tolist(),
            "a": a_cone.tolist(),
        },
    }


# =============================================================================
# 4. Complex "Fuzzy Instanton" Solver (Dynamical Inflaton V(phi))
# =============================================================================

@dataclass
class FuzzyInstantonResult:
    model_name: str
    phi_R0: float
    classical_exists: bool
    phi_I0: float
    tau_m: float
    Im_phi_end: float
    Im_a_rel_end: float
    S_E_tilde_real: float
    S_E_tilde_static_approx: float
    N_total_classical: float
    phi_end_real: float
    trajectory: dict[str, list[float]] | None = None


def _integrate_fuzzy_contour(
    u_fn: Callable[[complex], tuple[complex, complex]],
    phi_r0: float,
    phi_i0: float,
    tau_m: float,
    t_lor_max: float = 5.5,
    capture_traj: bool = False,
) -> dict[str, Any] | None:
    """Integrate Euclidean South Pole (0 -> tau_m) + Lorentzian flare (0 -> t_lor_max)."""
    if not (0.2 < tau_m < 20.0) or abs(phi_i0) > 8.0:
        return None
    phi0 = complex(phi_r0, phi_i0)
    u0, du0 = u_fn(phi0)
    if not (np.isfinite(u0.real) and np.isfinite(u0.imag) and np.isfinite(du0.real)):
        return None

    te = 1.0e-3
    a0 = te - (u0 / 6.0) * (te ** 3)
    ap0 = 1.0 - (u0 / 2.0) * (te ** 2)
    ph0 = phi0 + (3.0 / 8.0) * du0 * (te ** 2)
    php0 = (3.0 / 4.0) * du0 * te

    def _ev_pole(tau: float, y: np.ndarray) -> float:
        return abs(complex(y[0], y[1])) - 1.0e-4 if tau > 0.05 else 1.0
    _ev_pole.terminal = True
    _ev_pole.direction = -1.0

    def _ev_blow(_tau: float, y: np.ndarray) -> float:
        return 30.0 - max(abs(y[4]), abs(y[5]))
    _ev_blow.terminal = True
    _ev_blow.direction = -1.0

    def _rhs_euc(_tau: float, y: np.ndarray) -> list[float]:
        a = complex(y[0], y[1])
        ap = complex(y[2], y[3])
        ph = complex(y[4], y[5])
        php = complex(y[6], y[7])
        if abs(a) < 1.0e-7:
            return [0.0] * 10
        u, du = u_fn(ph)
        if not (np.isfinite(u.real) and np.isfinite(du.real)):
            return [0.0] * 10
        app = -a * ((php * php) / 3.0 + u)
        phpp = -3.0 * (ap / a) * php + 3.0 * du
        dS = 2.0 * (math.pi ** 2) * (-3.0 * a * (ap * ap + 1.0) + (a ** 3) * (0.5 * php * php + 3.0 * u))
        return [ap.real, ap.imag, app.real, app.imag, php.real, php.imag, phpp.real, phpp.imag, dS.real, dS.imag]

    y_init_e = [a0.real, a0.imag, ap0.real, ap0.imag, ph0.real, ph0.imag, php0.real, php0.imag, 0.0, 0.0]
    t_eval_e = np.linspace(te, tau_m, 70) if capture_traj else None
    sol_e = solve_ivp(
        _rhs_euc, (te, tau_m), y_init_e,
        t_eval=t_eval_e, events=[_ev_pole, _ev_blow],
        rtol=1.0e-8, atol=1.0e-10, max_step=0.12,
    )
    if (not sol_e.success) or len(sol_e.t_events[0]) > 0 or len(sol_e.t_events[1]) > 0:
        return None
    ye = sol_e.y[:, -1]

    a_m = complex(ye[0], ye[1])
    ad_m = 1j * complex(ye[2], ye[3])
    ph_m = complex(ye[4], ye[5])
    phd_m = 1j * complex(ye[6], ye[7])
    s_m = complex(ye[8], ye[9])

    def _ev_pole_l(_t: float, y: np.ndarray) -> float:
        return abs(complex(y[0], y[1])) - 1.0e-4
    _ev_pole_l.terminal = True
    _ev_pole_l.direction = -1.0

    def _rhs_lor(_t: float, y: np.ndarray) -> list[float]:
        a = complex(y[0], y[1])
        ad = complex(y[2], y[3])
        ph = complex(y[4], y[5])
        phd = complex(y[6], y[7])
        if abs(a) < 1.0e-7:
            return [0.0] * 10
        u, du = u_fn(ph)
        if not (np.isfinite(u.real) and np.isfinite(du.real)):
            return [0.0] * 10
        add = a * (u - (phd * phd) / 3.0)
        phdd = -3.0 * (ad / a) * phd - 3.0 * du
        dS = 1j * 2.0 * (math.pi ** 2) * (-3.0 * a * (-(ad * ad) + 1.0) + (a ** 3) * (-0.5 * phd * phd + 3.0 * u))
        return [ad.real, ad.imag, add.real, add.imag, phd.real, phd.imag, phdd.real, phdd.imag, dS.real, dS.imag]

    y_init_l = [a_m.real, a_m.imag, ad_m.real, ad_m.imag, ph_m.real, ph_m.imag, phd_m.real, phd_m.imag, s_m.real, s_m.imag]
    t_eval_l = np.linspace(0.0, t_lor_max, 80) if capture_traj else None
    sol_l = solve_ivp(
        _rhs_lor, (0.0, t_lor_max), y_init_l,
        t_eval=t_eval_l, events=[_ev_pole_l, _ev_blow],
        rtol=1.0e-8, atol=1.0e-10, max_step=0.12,
    )
    if (not sol_l.success) or len(sol_l.t_events[0]) > 0 or len(sol_l.t_events[1]) > 0:
        return None
    yl = sol_l.y[:, -1]

    out: dict[str, Any] = {
        "a_end": complex(yl[0], yl[1]),
        "phi_end": complex(yl[4], yl[5]),
        "S_end": complex(yl[8], yl[9]),
        "S_mid": s_m,
    }
    if capture_traj:
        out["traj"] = {
            "euc_tau": sol_e.t.tolist(),
            "euc_a_R": sol_e.y[0].tolist(),
            "euc_a_I": sol_e.y[1].tolist(),
            "euc_phi_R": sol_e.y[4].tolist(),
            "euc_phi_I": sol_e.y[5].tolist(),
            "euc_S_R": sol_e.y[8].tolist(),
            "euc_S_I": sol_e.y[9].tolist(),
            "lor_t": sol_l.t.tolist(),
            "lor_a_R": sol_l.y[0].tolist(),
            "lor_a_I": sol_l.y[1].tolist(),
            "lor_phi_R": sol_l.y[4].tolist(),
            "lor_phi_I": sol_l.y[5].tolist(),
            "lor_S_R": sol_l.y[8].tolist(),
            "lor_S_I": sol_l.y[9].tolist(),
        }
    return out


def _classical_efolds_from_phi0(spec: ComplexPotentialSpec, phi_start: float) -> float:
    """Count classical slow-roll + exact KG inflationary e-folds N_tot from phi_start to eps1 = 1."""
    def _rhs(_n: float, y: np.ndarray) -> list[float]:
        ph, dph = float(y[0]), float(y[1])
        u, du = spec.u_and_du(complex(ph, 0.0))
        ur, dur = u.real, du.real
        if (not math.isfinite(ur)) or ur <= 1e-14:
            return [dph, 0.0]
        e1 = 0.5 * dph * dph
        if e1 >= 2.95:
            return [dph, 0.0]
        return [dph, -(3.0 - e1) * (dph + dur / ur)]

    def _ev_end(_n: float, y: np.ndarray) -> float:
        return 0.5 * float(y[1]) ** 2 - 1.0
    _ev_end.terminal = True
    _ev_end.direction = 1.0

    u0, du0 = spec.u_and_du(complex(phi_start, 0.0))
    if (not math.isfinite(u0.real)) or u0.real <= 1e-14:
        return 0.0
    dph0 = -du0.real / u0.real
    if 0.5 * dph0 * dph0 >= 1.0:
        return 0.0
    sol = solve_ivp(_rhs, (0.0, 400.0), [phi_start, dph0], events=_ev_end, rtol=1e-7, atol=1e-9, max_step=0.5)
    if len(sol.t_events[0]) == 0:
        return float(sol.t[-1])
    return float(sol.t_events[0][0])


def solve_fuzzy_instanton(
    spec: ComplexPotentialSpec,
    phi_r0: float,
    guess: tuple[float, float] | None = None,
    t_lor_max: float = 5.5,
    capture_traj: bool = False,
) -> FuzzyInstantonResult:
    """Solve for the complex South Pole instanton yielding a real classical universe."""
    u_r, du_r = spec.u_and_du(complex(phi_r0, 0.0))
    if (not math.isfinite(u_r.real)) or u_r.real <= 1e-12:
        return FuzzyInstantonResult(spec.name, phi_r0, False, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 0.0, np.nan)

    tau_guess = math.pi / (2.0 * math.sqrt(max(u_r.real, 1e-6)))
    if guess is None:
        # Analytic slow-roll Lyons estimate: phi_I0 ~ -0.5 * pi * du / (3 u)
        phi_i_guess = -0.5 * (du_r.real / max(u_r.real, 1e-6))
        guess = (float(np.clip(phi_i_guess, -2.5, 2.5)), tau_guess)

    n_cl = _classical_efolds_from_phi0(spec, phi_r0)
    # Use shorter Lorentzian leg if potential finishes inflating before t_lor_max
    t_use = min(t_lor_max, max(2.2, 0.8 * n_cl / math.sqrt(max(u_r.real, 0.05)))) if n_cl > 1.0 else 2.5

    def _res(x: np.ndarray) -> list[float]:
        out = _integrate_fuzzy_contour(spec.u_and_du, phi_r0, float(x[0]), float(x[1]), t_lor_max=t_use)
        if out is None:
            return [20.0, 20.0]
        a_e, ph_e = out["a_end"], out["phi_end"]
        return [float(ph_e.imag), float(a_e.imag / max(abs(a_e), 1.0e-12))]

    sol_r = root(_res, list(guess), method="hybr", tol=1.0e-8, options={"maxfev": 45})
    out_f = _integrate_fuzzy_contour(
        spec.u_and_du, phi_r0, float(sol_r.x[0]), float(sol_r.x[1]),
        t_lor_max=t_use, capture_traj=capture_traj,
    )

    static_s = -4.0 * (math.pi ** 2) / max(u_r.real, 1e-12)
    if out_f is None:
        return FuzzyInstantonResult(spec.name, phi_r0, False, float(sol_r.x[0]), float(sol_r.x[1]), np.nan, np.nan, np.nan, static_s, n_cl, np.nan)

    im_ph = abs(out_f["phi_end"].imag)
    im_a_rel = abs(out_f["a_end"].imag / max(abs(out_f["a_end"]), 1e-12))
    classical_ok = bool(sol_r.success and im_ph < 1.0e-4 and im_a_rel < 1.0e-4)

    return FuzzyInstantonResult(
        model_name=spec.name,
        phi_R0=float(phi_r0),
        classical_exists=classical_ok,
        phi_I0=float(sol_r.x[0]),
        tau_m=float(sol_r.x[1]),
        Im_phi_end=float(out_f["phi_end"].imag),
        Im_a_rel_end=float(out_f["a_end"].imag / max(abs(out_f["a_end"]), 1e-12)),
        S_E_tilde_real=float(out_f["S_end"].real),
        S_E_tilde_static_approx=float(static_s),
        N_total_classical=float(n_cl),
        phi_end_real=float(out_f["phi_end"].real),
        trajectory=out_f.get("traj"),
    )


def scan_fuzzy_instanton_family(
    spec: ComplexPotentialSpec,
    n_points: int = 24,
) -> dict[str, Any]:
    """Scan across South Pole phi_R0 from high N down toward the classicality threshold."""
    phi_hi, phi_lo = spec.phi_scan_range
    phi_grid = np.linspace(phi_hi, phi_lo, n_points)
    results: list[dict[str, Any]] = []
    guess = None
    consecutive_fails = 0

    for i, pr in enumerate(phi_grid):
        pr_f = float(pr)
        if consecutive_fails >= 3:
            u_r, _ = spec.u_and_du(complex(pr_f, 0.0))
            st_s = -4.0 * (math.pi ** 2) / max(u_r.real, 1e-12) if u_r.real > 1e-12 else np.nan
            results.append({
                "phi_R0": pr_f, "classical_exists": False, "phi_I0": None, "tau_m": None,
                "S_E_tilde_real": None, "S_E_tilde_static": st_s,
                "N_total": _classical_efolds_from_phi0(spec, pr_f),
            })
            continue
        res = solve_fuzzy_instanton(spec, pr_f, guess=guess, capture_traj=(i == 2))
        if res.classical_exists:
            guess = (res.phi_I0, res.tau_m)
            consecutive_fails = 0
        else:
            consecutive_fails += 1
        results.append({
            "phi_R0": res.phi_R0,
            "classical_exists": res.classical_exists,
            "phi_I0": res.phi_I0 if res.classical_exists else None,
            "tau_m": res.tau_m if res.classical_exists else None,
            "Im_phi_end": res.Im_phi_end if res.classical_exists else None,
            "Im_a_rel_end": res.Im_a_rel_end if res.classical_exists else None,
            "S_E_tilde_real": res.S_E_tilde_real if res.classical_exists else None,
            "S_E_tilde_static": res.S_E_tilde_static_approx,
            "N_total": res.N_total_classical,
        })

    valid = [r for r in results if r["classical_exists"]]
    n_min_class = min((r["N_total"] for r in valid), default=None)
    phi_min_class = valid[-1]["phi_R0"] if valid else None
    return {
        "model_name": spec.name,
        "label": spec.label,
        "phi_ref_55": spec.phi_ref_55,
        "roll_direction": spec.roll_direction,
        "classicality_wall_phi0": phi_min_class,
        "classicality_wall_N_efolds": n_min_class,
        "scan": results,
    }


# =============================================================================
# 5. Exact 1D Minisuperspace Wheeler-DeWitt Solver
# =============================================================================

def solve_wheeler_dewitt_1d(
    H_val: float = 0.85,
    a_max: float | None = None,
    ordering_p: int = -1,
    n_pts: int = 500,
) -> dict[str, Any]:
    """
    Solve the exact 1D Minisuperspace Wheeler-DeWitt ODE:
        d^2 Psi / da^2 + (p / a) dPsi / da - (12 pi^2)^2 a^2 (1 - H^2 a^2) Psi = 0
    for Hartle-Hawking (regular at a = 0, Psi(0) = 1) across factor ordering p,
    and compare with exact Airy solution at p = -1 plus Vilenkin Tunneling Psi_T.
    """
    a_eq = 1.0 / H_val
    if a_max is None:
        a_max = 1.95 * a_eq

    c_wdw = 12.0 * (math.pi ** 2)
    a0 = 1.0e-3 * a_eq
    # Regular power series at a -> 0: Psi(a) = 1 + c4 * a^4, c4 = (12 pi^2)^2 / (4*(3 + p))
    c4 = (c_wdw ** 2) / (4.0 * (3.0 + float(ordering_p)))
    y0 = [1.0 + c4 * (a0 ** 4), 4.0 * c4 * (a0 ** 3)]

    def _rhs(a: float, y: np.ndarray) -> list[float]:
        psi, dpsi = float(y[0]), float(y[1])
        pot = (c_wdw ** 2) * (a * a) * (1.0 - (H_val * a) ** 2)
        d2psi = -(float(ordering_p) / a) * dpsi + pot * psi
        return [dpsi, d2psi]

    a_grid = np.linspace(a0, a_max, n_pts)
    sol = solve_ivp(_rhs, (a0, a_max), y0, method="DOP853", t_eval=a_grid, rtol=1.0e-10, atol=1.0e-12)
    psi_hh = sol.y[0]

    # Normalize by peak/equator scale so plotting is crystal-clear across any H!
    idx_eq = int(np.argmin(np.abs(a_grid - a_eq)))
    psi_scale = max(abs(float(psi_hh[idx_eq])), 1.0e-12)
    psi_hh_norm = psi_hh / psi_scale

    # Exact Airy reference for ordering p = -1:
    # z(a) = (6 pi^2 / H^2)^(2/3) * (1 - H^2 a^2)
    z_fac = (6.0 * (math.pi ** 2) / (H_val ** 2)) ** (2.0 / 3.0)
    z_arr = z_fac * (1.0 - (H_val * a_grid) ** 2)
    z0 = z_fac * (1.0 - (H_val * a0) ** 2)
    ai_arr, _, bi_arr, _ = airy(z_arr)
    ai_0, _, _, _ = airy(z0)
    psi_hh_airy = ai_arr / max(abs(float(ai_0)), 1.0e-300)
    psi_hh_airy_norm = psi_hh_airy / max(abs(float(psi_hh_airy[idx_eq])), 1.0e-12)

    airy_rel_err = None
    if ordering_p == -1 and abs(float(ai_0)) > 1.0e-250:
        airy_rel_err = float(np.max(np.abs(psi_hh_norm - psi_hh_airy_norm)))

    # Vilenkin Tunneling wavefunction (outgoing expanding wave: Bi - i Ai at p = -1; normalized at equator!)
    # Check amplitude at equator vs a -> 0: |Psi_T(a_eq)| / |Psi_T(0)| ~ exp(-4 pi^2 / H^2)
    bi_0 = float(airy(z0)[2])
    psi_t_complex = (bi_arr - 1j * ai_arr) / max(abs(bi_0 - 1j * float(ai_0)), 1.0e-300)
    psi_t_abs_over_eq = np.abs(psi_t_complex) / max(abs(psi_t_complex[idx_eq]), 1.0e-300)

    # WdW barrier potential V_WdW(a) = (12 pi^2)^2 a^2 (1 - H^2 a^2)
    u_wdw = (c_wdw ** 2) * (a_grid ** 2) * (1.0 - (H_val * a_grid) ** 2)

    return {
        "H": float(H_val),
        "a_equator": float(a_eq),
        "ordering_p": int(ordering_p),
        "barrier_tunnel_exponent": float(4.0 * (math.pi ** 2) / (H_val ** 2)),
        "log10_HH_amplification_to_equator": float(math.log10(max(abs(float(psi_hh[idx_eq])), 1.0))),
        "airy_max_rel_err": airy_rel_err,
        "a_grid": a_grid.tolist(),
        "a_over_a_eq": (a_grid / a_eq).tolist(),
        "U_wdw_norm": (u_wdw / max(float(np.max(u_wdw)), 1.0)).tolist(),
        "psi_HH_norm": psi_hh_norm.tolist(),
        "psi_HH_airy_norm": psi_hh_airy_norm.tolist(),
        "psi_T_real_eq_norm": (psi_t_complex.real / max(abs(psi_t_complex[idx_eq]), 1.0e-300)).tolist(),
        "psi_T_abs_eq_norm": psi_t_abs_over_eq.tolist(),
    }


# =============================================================================
# 6. Picard-Lefschetz Complex Lapse & Perturbation Stability Audit
# =============================================================================

def analyze_picard_lefschetz_and_perturbations(
    H_val: float = 0.5,
    q1_over_qeq: float = 2.5,
    ells: tuple[int, ...] = (2, 4, 6, 10, 16),
) -> dict[str, Any]:
    """
    Reproduce the exact Feldbrugge-Lehners-Turok (2017) Lorentzian Path Integral
    vs. Hartle-Hawking stability analysis:
      1. Evaluates complex exponent W(N) = i * S_L(N) across the complex N-plane
         and locates all 4 complex saddle points.
      2. Integrates linear scalar/tensor perturbation modes ell in `ells` along
         both the Hartle-Hawking saddle (Im N = -1/H^2) and the Lorentzian
         Picard-Lefschetz saddle (Im N = +1/H^2) to measure Re(i S_pert / h^2).
      3. Sweeps Wick rotation angle theta_W in [0, 90 deg] connecting the
         Lorentzian contour to the Euclidean Hartle-Hawking contour!
    """
    q1 = float(q1_over_qeq) / (H_val ** 2)
    root_q = math.sqrt(max(H_val * H_val * q1 - 1.0, 1.0e-9))

    def _s_lor(N: complex) -> complex:
        return 2.0 * (math.pi ** 2) * (
            0.25 * (H_val ** 4) * (N ** 3)
            + 3.0 * N * (1.0 - 0.5 * (H_val ** 2) * q1)
            - 0.75 * (q1 ** 2) / N
        )

    saddles = {}
    for name, sr, si in [
        ("HH_Right_Lower", +1.0, -1.0),
        ("HH_Left_Lower", -1.0, -1.0),
        ("FLT_Right_Upper", +1.0, +1.0),
        ("FLT_Left_Upper", -1.0, +1.0),
    ]:
        N_s = complex(sr * root_q, si) / (H_val ** 2)
        W_s = 1j * _s_lor(N_s)
        saddles[name] = {
            "N_real": float(N_s.real),
            "N_imag": float(N_s.imag),
            "Re_iS_L": float(W_s.real),
            "Im_iS_L": float(W_s.imag),
            "expected_mag": float(4.0 * (math.pi ** 2) / (H_val ** 2)),
        }

    # 2D map of Re(i S_L(N)) on complex N-plane
    n_re = np.linspace(-2.2 * root_q / (H_val ** 2), 2.2 * root_q / (H_val ** 2), 120)
    n_im = np.linspace(-2.4 / (H_val ** 2), 2.4 / (H_val ** 2), 96)
    NR, NI = np.meshgrid(n_re, n_im)
    NC = NR + 1j * NI
    # Avoid singularity exactly at N = 0
    safe = np.abs(NC) > 0.08 / (H_val ** 2)
    W_grid = np.full(NC.shape, np.nan, dtype=float)
    W_vals = (1j * _s_lor(NC[safe])).real
    W_grid[safe] = np.clip(W_vals, -600.0, 600.0)

    # Perturbation ODE solver along any complex lapse N_val!
    def _solve_pert_stability(N_val: complex, ell: int) -> float:
        def q_fn(t: float) -> complex:
            return (H_val ** 2) * (N_val ** 2) * (t ** 2) + (q1 - (H_val ** 2) * (N_val ** 2)) * t

        t0 = 2.0e-4
        q0 = q_fn(t0)
        phi0 = complex(t0 ** (0.5 * ell), 0.0)
        dphi0 = complex(0.5 * ell * (t0 ** (0.5 * ell - 1.0)), 0.0)
        p0 = (q0 * q0 / N_val) * dphi0

        def _rhs(t: float, y: np.ndarray) -> list[float]:
            ph = complex(y[0], y[1])
            p = complex(y[2], y[3])
            qt = q_fn(t)
            if abs(qt) < 1.0e-12:
                return [0.0, 0.0, 0.0, 0.0]
            dph = p * N_val / (qt * qt)
            dp = -N_val * float(ell * (ell + 2)) * ph
            return [dph.real, dph.imag, dp.real, dp.imag]

        sol = solve_ivp(_rhs, (t0, 1.0), [phi0.real, phi0.imag, p0.real, p0.imag], rtol=1.0e-9, atol=1.0e-11)
        ph1 = complex(sol.y[0, -1], sol.y[1, -1])
        p1 = complex(sol.y[2, -1], sol.y[3, -1])
        # Quadratic action: i * S_2 / h1^2 = (i / 2) * (p1 / ph1)
        return float((0.5j * (p1 / ph1)).real)

    pert_rows = []
    N_hh = complex(root_q, -1.0) / (H_val ** 2)
    N_flt = complex(root_q, +1.0) / (H_val ** 2)
    for ell in ells:
        c_hh = _solve_pert_stability(N_hh, int(ell))
        c_flt = _solve_pert_stability(N_flt, int(ell))
        pert_rows.append({
            "ell": int(ell),
            "HH_Re_iS2_over_h2": c_hh,
            "FLT_Re_iS2_over_h2": c_flt,
            "HH_is_stable": bool(c_hh < 0.0),
            "FLT_is_unstable": bool(c_flt > 0.0),
        })

    # Wick contour rotation scan: N(theta) moving from FLT upper saddle (+i) to HH lower saddle (-i)
    thetas_deg = np.linspace(-90.0, 90.0, 37)  # -90 = FLT upper (+i), +90 = HH lower (-i)? Let's define phase explicitly:
    # Let Im(N) = -sin(phi_rot)/H^2 so phi_rot = -90 deg -> FLT (+i), phi_rot = +90 deg -> HH (-i)!
    #Wait: keep it intuitive! Let Wick angle theta_W in [0, 90 deg] represent rotating from Lorentzian saddle (+i at theta_W=0) to Euclidean HH saddle (-i at theta_W=90)!
    wick_scan = []
    for th in np.linspace(0.0, 90.0, 19):
        # Smooth path in Im(N): +1/H^2 at theta=0 (FLT Lorentzian) -> -1/H^2 at theta=90 (HH Euclidean)
        im_norm = math.cos(math.radians(th * 2.0))
        N_cur = complex(root_q, im_norm) / (H_val ** 2)
        c2 = _solve_pert_stability(N_cur, 2)
        w_cur = float((1j * _s_lor(N_cur)).real)
        wick_scan.append({
            "angle_deg": float(th),
            "N_imag_H2": float(im_norm),
            "Re_iS_L": w_cur,
            "ell2_Re_iS2": c2,
        })

    return {
        "H": float(H_val),
        "q1_over_qeq": float(q1_over_qeq),
        "saddles": saddles,
        "perturbation_stability": pert_rows,
        "wick_contour_scan": wick_scan,
        "complex_plane": {
            "n_re": n_re.tolist(),
            "n_im": n_im.tolist(),
            "Re_iS_L_grid": np.where(np.isfinite(W_grid), W_grid, 0.0).tolist(),
        },
    }


# =============================================================================
# 7. Real Telescope Archive Confrontation (SPA+BK18+DESI2 + Planck + Flatness)
# =============================================================================

def confront_no_boundary_with_real_data(
    root_dir: str | Path = ".",
    potentials: dict[str, ComplexPotentialSpec] | None = None,
) -> dict[str, Any]:
    """
    Evaluate real-universe inflation candidates calibrated to `AS_FIDUCIAL = 2.10e-9`
    against `SPA_BK18_DESI2`, `Planck18_BK18`, and `P_ACT_LB_BK18`, plus Stage 1's
    flatness floor N_min >= 54.4 from |Omega_k| < 0.0010 (`DESI2 + Planck`).
    """
    if potentials is None:
        potentials = _build_complex_potentials()
    arc = InflationArchive(root_dir)
    max_logL_spa = float(np.max(arc.eval_logL_ns_r("SPA_BK18_DESI2", arc.ns_grid_r[:, None], arc.r_grid[None, :])))
    max_logL_plk = float(np.max(arc.eval_logL_ns_r("Planck18_BK18_r002_conv", arc.ns_grid_r[:, None], arc.r_grid[None, :])))
    max_logL_pact = float(np.max(arc.eval_logL_ns_r("P_ACT_LB_BK18", arc.ns_grid_r[:, None], arc.r_grid[None, :])))

    # From Stage 1 (exp10): |Omega_k| <= 0.0010 (95% CL) requires N_* >= ~54.4 for GUT reheating
    # Specifically, Omega_k_today ~ exp(-2*(N_tot - N_star)) => N_extra >= 0.5 * ln(1/0.0010) = 3.45 e-folds above N_star!
    N_star_pivot = 55.0
    N_extra_flatness = 0.5 * math.log(1.0 / 0.0010)  # ~3.45
    N_min_flatness = N_star_pivot + N_extra_flatness  # ~58.45 total e-folds from South Pole!

    # Reference SYM0_Arctan2 PotentialSpec for solve_inflation_observables
    from src.inflation import PotentialSpec
    def _arctan2_eval(ph: float, _p: np.ndarray) -> tuple[float, float, float]:
        at = math.atan(ph)
        d1 = 1.0 / (1.0 + ph * ph)
        d2 = -2.0 * ph * d1 * d1
        return at * at, 2.0 * at * d1, 2.0 * (d1 * d1 + at * d2)
    sym0_spec = PotentialSpec(
        name="SYM0_Arctan2", eval_v_dv_d2v=_arctan2_eval,
        phi_end_guess=lambda _p: 0.72, roll_direction=-1, phi_init_search=lambda _p: (0.4, 8.0),
    )

    model_rows = []
    for name, cspec in potentials.items():
        if cspec.registry_name == "SYM0_Arctan2":
            obs = solve_inflation_observables(sym0_spec, [], n_star=N_star_pivot)
        else:
            obs = solve_inflation_observables(cspec.registry_name, list(cspec.registry_params), n_star=N_star_pivot)

        # Real-data delta chi2 = -2 * (logL - logL_max) on real CMB/BAO archives
        dchi2_spa = float(-2.0 * (arc.eval_logL_ns_r("SPA_BK18_DESI2", obs.n_s, obs.r_005) - max_logL_spa))
        dchi2_plk = float(-2.0 * (arc.eval_logL_ns_r("Planck18_BK18_r002_conv", obs.n_s, obs.r_005) - max_logL_plk))
        dchi2_pact = float(-2.0 * (arc.eval_logL_ns_r("P_ACT_LB_BK18", obs.n_s, obs.r_005) - max_logL_pact))

        # Physical South-Pole Cap properties at V_* = 3 M_Pl^2 H_*^2
        h_mpl = obs.h_star_gev / M_PL_RED_GEV
        r_cap_mpl_inv = 1.0 / h_mpl
        # Convert M_Pl_red^-1 to meters: hbar*c / E_GeV -> L_Planck_M * sqrt(8*pi) / h_mpl
        r_cap_m = (L_PLANCK_M * math.sqrt(8.0 * math.pi)) / h_mpl
        r_cap_lP = r_cap_m / L_PLANCK_M
        # 4D Kretschmann curvature at South Pole: K_E = 24 H^4
        k_e_m4 = 24.0 / (r_cap_m ** 4)
        k_over_kplanck = k_e_m4 / K_PLANCK_M4
        # Exact Gibbons-Hawking Entropy = Hartle-Hawking exponent ln(P_HH) = 8 pi^2 / H_mpl^2!
        s_ds_logP = 8.0 * (math.pi ** 2) / (h_mpl ** 2)

        # Evaluate fuzzy instanton at N_tot = 55 vs N_tot = 85
        u_55, _ = cspec.u_and_du(complex(cspec.phi_ref_55, 0.0))
        phi_80 = cspec.phi_ref_55
        step = 0.08 * (-1.0 if cspec.roll_direction == 1 else 1.0)
        for _ in range(150):
            if _classical_efolds_from_phi0(cspec, phi_80) >= 85.0:
                break
            phi_80 = max(phi_80 + step, 0.05) if cspec.roll_direction == 1 else (phi_80 + step)
        u_85, _ = cspec.u_and_du(complex(phi_80, 0.0))
        # Difference in Bare HH logP: S_ds(N=55) - S_ds(N=85) = s_ds * (1/u_55 - 1/u_85)
        delta_logP_hh_55_vs_85 = float(s_ds_logP * (1.0 / max(u_55.real, 1e-6) - 1.0 / max(u_85.real, 1e-6)))
        # Volume-weighted comparison: delta_logP_vol = delta_logP_hh + 3 * (55 - 85) = delta_logP_hh - 90
        delta_logP_vol_55_vs_85 = float(delta_logP_hh_55_vs_85 + 3.0 * (55.0 - 85.0))

        model_rows.append({
            "model_name": name,
            "label": cspec.label,
            "n_s": float(obs.n_s),
            "r_005": float(obs.r_005),
            "alpha_s": float(obs.alpha_s),
            "V_star_quarter_GeV": float(obs.v_star_quarter_gev),
            "H_star_GeV": float(obs.h_star_gev),
            "H_star_over_MPl_red": float(h_mpl),
            "R_cap_lP": float(r_cap_lP),
            "R_cap_m": float(r_cap_m),
            "K_E_m4": float(k_e_m4),
            "K_E_over_K_planck": float(k_over_kplanck),
            "log_P_HH_S_dS": float(s_ds_logP),
            "dchi2_SPA_BK18_DESI2": dchi2_spa,
            "dchi2_Planck18_BK18": dchi2_plk,
            "dchi2_P_ACT_LB_BK18": dchi2_pact,
            "delta_logP_HH_N55_vs_N85": delta_logP_hh_55_vs_85,
            "delta_logP_Vol_N55_vs_N85": delta_logP_vol_55_vs_85,
            "bare_HH_prefers_low_N": bool(delta_logP_hh_55_vs_85 > 0.0),
            "volume_weighted_rescues_high_N": bool(delta_logP_vol_55_vs_85 < 0.0),
        })

    # Real BK18 95% CL ceiling cap size (from Stage 2 SPA_BK18_DESI2 r < 0.03489)
    r95_spa = float(arc.summaries["chain_summaries"]["SPA_BK18_DESI2"]["params"]["r"]["upper_95"])
    h_ceil_mpl = math.pi * math.sqrt(0.5 * AS_FIDUCIAL * r95_spa)
    r_cap_min_lP = math.sqrt(8.0 * math.pi) / h_ceil_mpl
    s_ds_min = 8.0 * (math.pi ** 2) / (h_ceil_mpl ** 2)

    return {
        "N_star_pivot": N_star_pivot,
        "N_min_flatness_DESI2": float(N_min_flatness),
        "real_bk18_ceiling": {
            "r005_upper_95": r95_spa,
            "H_max_over_MPl_red": float(h_ceil_mpl),
            "R_cap_min_lP": float(r_cap_min_lP),
            "R_cap_min_m": float(r_cap_min_lP * L_PLANCK_M),
            "S_dS_min_exponent": float(s_ds_min),
            "K_E_max_over_K_planck": float(24.0 / (r_cap_min_lP ** 4)),
        },
        "models": model_rows,
    }


# =============================================================================
# 8. Compact Toy Payload Exporter (`docs/toys/stage3_no_boundary.html`)
# =============================================================================

def export_stage3_toy_payload(
    geom: dict[str, Any],
    tensor_audit: dict[str, Any],
    wdw_default: dict[str, Any],
    flt_res: dict[str, Any],
    fuzzy_scans: dict[str, Any],
    real_data: dict[str, Any],
) -> dict[str, Any]:
    """Export lean, physics-verified JSON payload for the Stage 3 interactive explorer."""
    # Downsample curves neatly for fast inline HTML embedding
    def _decim(arr: list[float], step: int = 2) -> list[float]:
        return [round(float(v), 6) if (abs(v) > 1e-4 and abs(v) < 1e6) else float(f"{v:.4e}") for v in arr[::step]]

    pot_scans_compact = {}
    for k, sc in fuzzy_scans.items():
        pot_scans_compact[k] = {
            "label": sc["label"],
            "phi_ref_55": round(float(sc["phi_ref_55"]), 4),
            "wall_phi0": round(float(sc["classicality_wall_phi0"]), 4) if sc["classicality_wall_phi0"] is not None else None,
            "wall_N": round(float(sc["classicality_wall_N_efolds"]), 2) if sc["classicality_wall_N_efolds"] is not None else None,
            "phi_R0": [round(float(r["phi_R0"]), 3) for r in sc["scan"]],
            "N_tot": [round(float(r["N_total"]), 2) for r in sc["scan"]],
            "ok": [bool(r["classical_exists"]) for r in sc["scan"]],
            "S_E": [round(float(r["S_E_tilde_real"]), 3) if r["S_E_tilde_real"] is not None else None for r in sc["scan"]],
            "S_stat": [round(float(r["S_E_tilde_static"]), 3) if np.isfinite(r["S_E_tilde_static"]) else None for r in sc["scan"]],
        }

    return {
        "geom": {
            "H": geom["H"],
            "R_eq": geom["R_equator"],
            "S_dS": round(geom["gibbons_hawking_entropy"], 3),
            "tau": _decim(geom["euclidean_cap"]["tau"], 2),
            "a_euc": _decim(geom["euclidean_cap"]["a"], 2),
            "Z_euc": _decim(geom["euclidean_cap"]["Z_emb"], 2),
            "t_lor": _decim(geom["lorentzian_flare"]["t"], 2),
            "a_lor": _decim(geom["lorentzian_flare"]["a"], 2),
            "T_lor": _decim(geom["lorentzian_flare"]["T_emb"], 2),
            "t_cone": _decim(geom["classical_rad_cone"]["t"], 2),
            "a_cone": _decim(geom["classical_rad_cone"]["a"], 2),
        },
        "curvature": {
            "max_K_err": tensor_audit["max_kretschmann_rel_err"],
            "tau": _decim(tensor_audit["tau_grid"], 1),
            "K_smooth": _decim(tensor_audit["K_smooth_S4"], 1),
            "K_cone07": _decim(tensor_audit["K_conical_alpha07"], 1),
            "K_rad": _decim(tensor_audit["K_classical_rad"], 1),
        },
        "wdw": {
            "H": wdw_default["H"],
            "a_over_aeq": _decim(wdw_default["a_over_a_eq"], 3),
            "U_norm": _decim(wdw_default["U_wdw_norm"], 3),
            "psi_HH": _decim(wdw_default["psi_HH_norm"], 3),
            "psi_T_abs": _decim(wdw_default["psi_T_abs_eq_norm"], 3),
            "psi_T_real": _decim(wdw_default["psi_T_real_eq_norm"], 3),
            "airy_err": wdw_default["airy_max_rel_err"],
        },
        "flt": {
            "pert": flt_res["perturbation_stability"],
            "wick_scan": flt_res["wick_contour_scan"],
        },
        "real_data": real_data,
        "fuzzy_scans": pot_scans_compact,
    }
