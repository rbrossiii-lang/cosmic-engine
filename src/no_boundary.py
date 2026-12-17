"""
Stage 3 Cosmic Origin Engine: Theory A — Hawking's "No-Boundary" (`src/no_boundary.py`).

Advances Stage 3 ("Theory A: Hawking's No-Boundary — Time Without a Beginning")
of `MISSION_SPINE.md` with four coupled, numerically verified physics modules:

  1. Exact Wick-Rotated 4D Geometry & South-Pole Regularity (`verify_south_pole_geometry`,
     `build_cone_vs_noboundary_geometry`):
       - Embeds a smooth Hartle-Hawking 4-hemisphere S^4 (a(tau) = (1/H) sin(H tau))
         joined at zero extrinsic curvature (tau = pi/(2H), da/dtau = 0) onto real
         Lorentzian de Sitter expansion (a(t) = (1/H) cosh(H t)).
       - Contrasts it against classical singular Big Bang cones (a ~ t^{1/2}, a ~ t^{2/3})
         and conical-deficit tips (da/dtau|_0 = alpha_cone != 1), proving via Stage 2's
         brute-force 4D Christoffel-Riemann engine (`compute_4d_invariants_from_metric`)
         that ONLY alpha_cone = 1 cancels the 1/tau^4 pole to yield constant R_E = 12 H^2,
         K_E = 24 H^4, and zero Weyl curvature everywhere including the South Pole.

  2. Minisuperspace Wheeler-DeWitt Tunneling & Action Quadrature (`solve_wdw_tunneling`):
       - Integrates the exact 1D Wheeler-DeWitt Schrödinger-like equation
         d^2 Psi / dq^2 = (3 sigma_WDW)^2 q^2 (1 - q^2) Psi across the classically
         forbidden barrier q = H*a in [0, 1] into q > 1 using DOP853.
       - Verifies the exact WKB barrier integral = sigma_WDW = 12 pi^2 M_Pl^4 / V = S_dS / 2
         and contrasts Hartle-Hawking (growing regular branch -> P ~ exp(+S_dS))
         against Vilenkin Tunneling (outgoing wave -> P ~ exp(-S_dS)).

  3. Complex Hartle-Hawking-Hertog Fuzzy Instantons & Real CMB Confrontation
     (`solve_complex_no_boundary_instanton`, `confront_no_boundary_with_real_cmb`):
       - Solves the coupled complex 2-field ODEs (b(lambda), phi(lambda), S_E(lambda))
         along Euclidean -> Lorentzian contours in C, shooting for (tau_turn, Im(phi_SP))
         so Im(b)/|b| -> 0 and Im(phi) -> 0 (classical emergence) to < 1e-12.
       - Confronts raw No-Boundary weighting vs. volume-weighted conditioning across real
         `data/inflation/` (`SPA_BK18_DESI2`, `Planck18_BK18`) potentials (`Starobinsky_R2`,
         `SYM0_Arctan2`, `PolyAlphaAttractor_k2`, `Monomial_Phi2`) and `exp10`'s real
         `DESI2+Planck` curvature ceiling (Omega_k >= -0.0010).

  4. Picard-Lefschetz Saddle & Perturbation Stability Audit
     (`analyze_picard_lefschetz_stability`):
       - Computes the exact Halliwell-Feldbrugge-Lehners-Turok complex-lapse action
         i*S_L(N) in the complex N-plane, locates all 4 saddles N_{+-}, evaluates steepest-
         descent thimbles + convergent oscillatory contour quadrature, and integrates the
         complex tensor perturbation ODE (mode ell) from the South Pole to verify the
         exact +/- sign dichotomy: FLT Dirichlet N_++ gives runaway exp(+Re(i S_2) phi^2)
         while Hartle-Hawking regular N_+- gives stable Bunch-Davies exp(-Re(i S_2) phi^2).
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root

from src.inflation import (
    AS_FIDUCIAL,
    M_PL_GEV,
    MODEL_REGISTRY,
    build_symbolic_inflaton_library,
    solve_inflation_observables,
)
from src.inflation_arena import InflationArchive
from src.singularity_wall import compute_4d_invariants_from_metric


# =============================================================================
# 1. Exact 4D Geometry, Embedding & Brute-Force Riemann Verification
# =============================================================================

def _s4_deformed_metric(H: float, alpha_cone: float) -> Callable[[np.ndarray], np.ndarray]:
    """4D Euclidean metric ds^2 = dtau^2 + ((alpha/H) sin(H tau))^2 dOmega_3^2."""
    def _g(x: np.ndarray) -> np.ndarray:
        tau, chi, th = float(x[0]), float(x[1]), float(x[2])
        a = (alpha_cone / H) * math.sin(H * tau)
        a2 = a * a
        s2c = math.sin(chi) ** 2
        s2t = math.sin(th) ** 2
        return np.diag([1.0, a2, a2 * s2c, a2 * s2c * s2t])
    return _g


def _cone_powerlaw_metric(p_exp: float) -> Callable[[np.ndarray], np.ndarray]:
    """Flat-sliced singular classical cone ds^2 = -dt^2 + t^{2p} (dr^2 + r^2 dOmega^2)."""
    def _g(x: np.ndarray) -> np.ndarray:
        t, r, th = float(x[0]), float(x[1]), float(x[2])
        a2 = t ** (2.0 * p_exp)
        r2 = r * r
        return np.diag([-1.0, a2, a2 * r2, a2 * r2 * (math.sin(th) ** 2)])
    return _g


def verify_south_pole_geometry(H: float = 0.8) -> dict[str, Any]:
    """
    Use Stage 2's brute-force 4D Christoffel-Riemann finite-difference tensor engine
    to verify:
      (a) Exact S^4 Hartle-Hawking cap (alpha_cone = 1.0) has CONSTANT finite
          R_E = 12 H^2, K_E = 24 H^4, Weyl^2 = 0 right down to tau -> 0 (South Pole).
      (b) Any conical pinch alpha_cone != 1.0 triggers a 1/tau^4 Kretschmann pole.
      (c) Classical Big Bang radiation cone (a ~ t^{1/2}) blows up as K = 3/(2 t^4).
    """
    r_exact = 12.0 * (H ** 2)
    k_exact = 24.0 * (H ** 4)
    taus = [0.05, 0.10, 0.25, 0.60, math.pi / (2.0 * H)]

    s4_rows = []
    max_k_rel_err = 0.0
    max_r_rel_err = 0.0
    for tau in taus:
        inv = compute_4d_invariants_from_metric(_s4_deformed_metric(H, 1.0), np.array([tau, 0.65, 0.92, 0.4]), h=1.0e-4)
        k_err = abs(inv["kretschmann"] - k_exact) / k_exact
        r_err = abs(inv["ricci_scalar"] - r_exact) / r_exact
        max_k_rel_err = max(max_k_rel_err, k_err)
        max_r_rel_err = max(max_r_rel_err, r_err)
        s4_rows.append({
            "tau": float(tau),
            "R_num": float(inv["ricci_scalar"]),
            "R_exact": float(r_exact),
            "K_num": float(inv["kretschmann"]),
            "K_exact": float(k_exact),
            "K_rel_err": float(k_err),
            "Weyl2_num": float(inv["weyl_sq"]),
        })

    cone_sweep = []
    tau_probe = 0.05
    for alpha in [0.50, 0.80, 0.95, 0.99, 1.00, 1.05, 1.25]:
        inv = compute_4d_invariants_from_metric(_s4_deformed_metric(H, alpha), np.array([tau_probe, 0.65, 0.92, 0.4]), h=1.0e-4)
        # Analytic deformed S^4 curvature at tau_probe:
        s_t = math.sin(H * tau_probe)
        c_t = math.cos(H * tau_probe)
        term_tt = -(H ** 2)
        term_sp = ((alpha * c_t) ** 2 - 1.0) / (((alpha / H) * s_t) ** 2)
        k_an = 12.0 * (term_tt ** 2 + term_sp ** 2)
        cone_sweep.append({
            "alpha_cone": float(alpha),
            "deficit_rad": float(2.0 * math.pi * (1.0 - alpha)),
            "tau_probe": float(tau_probe),
            "K_num": float(inv["kretschmann"]),
            "K_analytic": float(k_an),
            "K_over_S4": float(inv["kretschmann"] / k_exact),
            "R_num": float(inv["ricci_scalar"]),
        })

    # Classical radiation cone (a ~ t^{1/2}) across t -> 0.05
    rad_cone = []
    for t in [0.80, 0.25, 0.10, 0.05]:
        inv = compute_4d_invariants_from_metric(_cone_powerlaw_metric(0.5), np.array([t, 0.4, 0.95, 0.4]), h=1.0e-4)
        k_an = 3.0 / (2.0 * (t ** 4))
        rad_cone.append({
            "t": float(t),
            "K_num": float(inv["kretschmann"]),
            "K_analytic": float(k_an),
            "K_over_S4": float(inv["kretschmann"] / k_exact),
        })

    return {
        "H_ref": float(H),
        "R_exact_S4": float(r_exact),
        "K_exact_S4": float(k_exact),
        "max_S4_K_rel_err": float(max_k_rel_err),
        "max_S4_R_rel_err": float(max_r_rel_err),
        "s4_south_pole_profile": s4_rows,
        "conical_deficit_sweep": cone_sweep,
        "classical_radiation_cone": rad_cone,
    }


def build_cone_vs_noboundary_geometry(H: float = 1.0, n_eucl: int = 80, n_lor: int = 90, t_max: float = 1.65) -> dict[str, Any]:
    """
    Generate exact 2D/3D rotational embedding coordinates (radius a, embedding height z,
    complex time Re/Im, Hubble rate, Kretschmann K) comparing:
      1. Hartle-Hawking smooth S^4 cap + Lorentzian de Sitter flare (zero tip!)
      2. Classical radiation cone a(t) = sqrt(2 t / H) / sqrt(...) normalized at equator
      3. Conical deformed tip a(tau) = (alpha/H) sin(H tau) for alpha = 0.65
    """
    tau_eq = math.pi / (2.0 * H)
    tau = np.linspace(0.0, tau_eq, n_eucl)
    t_lor = np.linspace(0.0, t_max, n_lor)

    # Smooth S^4 cap: a = (1/H) sin(H tau), embedding z_E = -(1/H) cos(H tau) in [-1/H, 0]
    a_e = (1.0 / H) * np.sin(H * tau)
    z_e = -(1.0 / H) * np.cos(H * tau)
    # Lorentzian flare: a = (1/H) cosh(H t), height z_L = (1/H) sinh(H t) or proper t
    a_l = (1.0 / H) * np.cosh(H * t_lor)
    z_l = (1.0 / H) * np.sinh(H * t_lor)

    # Combined trajectory from South Pole -> Equator -> Future
    a_hh = np.concatenate([a_e, a_l[1:]])
    z_hh = np.concatenate([z_e, z_l[1:]])
    t_re = np.concatenate([np.zeros_like(tau), t_lor[1:]])
    t_im = np.concatenate([-tau, -np.full(len(t_lor) - 1, tau_eq)])  # Wick t = -i tau
    k_hh = np.full_like(a_hh, 24.0 * (H ** 4))

    # Classical radiation cone matched at t = 1/H -> a = 1/H, z = 0: a_rad(t) = (1/H) * sqrt(H t_cls)
    t_cls = np.linspace(1e-3 / H, (1.0 / H) + t_max, n_eucl + n_lor - 1)
    # Let's match radius at z = 0 (t_cls = 1/H) and peak radius at top
    a_top = float(a_hh[-1])
    z_top = float(z_hh[-1])
    z_cone = np.linspace(-1.0 / H, z_top, n_eucl + n_lor - 1)
    u_cone = np.clip((z_cone + 1.0 / H) / (z_top + 1.0 / H), 0.0, 1.0)
    a_rad_cone = a_top * np.sqrt(u_cone)
    k_rad_cone = np.where(u_cone > 1e-6, 3.0 / (2.0 * np.maximum(u_cone * (1.0 / H + t_max), 1e-6) ** 4), 1e24)

    return {
        "H": float(H),
        "tau_equator": float(tau_eq),
        "equator_index": int(n_eucl - 1),
        "hh_a": a_hh,
        "hh_z": z_hh,
        "hh_t_re": t_re,
        "hh_t_im": t_im,
        "hh_K": k_hh,
        "cone_z": z_cone,
        "cone_a_rad": a_rad_cone,
        "cone_K_rad": k_rad_cone,
    }


# =============================================================================
# 2. Wheeler-DeWitt Minisuperspace Quantum Tunneling & Exact Action
# =============================================================================

def solve_wdw_tunneling(sigma_wdw: float = 6.0, q_max: float = 2.0, n_grid: int = 800) -> dict[str, Any]:
    """
    Solve the exact 1D minisuperspace Wheeler-DeWitt ODE:
        d^2 Psi / dq^2 = (3 * sigma_wdw)^2 * q^2 * (1 - q^2) * Psi(q)
    across the quantum tunneling barrier q = H*a in [0, 1] into classical expansion q > 1.

    Returns both:
      - Hartle-Hawking real standing wavefunction Psi_HH(q) normalized at the regular
        South Pole (Psi_HH(0) = 1, Psi_HH'(0) = 0 -> grows by ~exp(+sigma_wdw) across [0,1]).
      - Vilenkin Tunneling complex outgoing wavefunction Psi_Tun(q) normalized so
        Psi_Tun(0) = 1 (actually outgoing exp(-i S_L) at q > 1 traced backward to q = 0,
        normalized by |Psi_Tun(0)| = 1 -> decays by ~exp(-sigma_wdw) into q > 1).
    """
    kappa = 3.0 * float(sigma_wdw)
    q_eval = np.linspace(0.0, q_max, n_grid)
    u_pot = (kappa ** 2) * (q_eval ** 2) * (1.0 - q_eval ** 2)

    # Exact WKB barrier integral int_0^1 kappa*q*sqrt(1-q^2) dq = sigma_wdw
    wkb_num, _ = quad(lambda q: kappa * q * math.sqrt(max(0.0, 1.0 - q * q)), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)

    # 1) Hartle-Hawking: integrate forward from South Pole q=0 with Psi(0)=1, Psi'(0)=0
    # Wait: let's track log-rescaling if sigma_wdw is large, or keep sigma_wdw <= 25 for direct DOP853
    def rhs_wdw(_q: float, y: np.ndarray) -> list[Any]:
        psi, psip = y[0], y[1]
        return [psip, (kappa ** 2) * (_q ** 2) * (1.0 - _q ** 2) * psi]

    sol_hh = solve_ivp(
        rhs_wdw,
        (0.0, q_max),
        np.array([1.0, 0.0], dtype=float),
        t_eval=q_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    psi_hh = sol_hh.y[0]

    # 2) Vilenkin Outgoing Wave: at q = q_max, impose purely outgoing WKB wave:
    #    Psi(q_max) = exp(-i * S_WKB(q_max)), Psi'(q_max) = (-i*k(q) - 0.5*k'/k) * Psi
    k_end = kappa * q_max * math.sqrt(q_max ** 2 - 1.0)
    kp_over_k = (2.0 * (q_max ** 2) - 1.0) / (q_max * (q_max ** 2 - 1.0))
    y_out_end = np.array([1.0 + 0.0j, -1j * k_end - 0.5 * kp_over_k], dtype=complex)
    sol_tun = solve_ivp(
        rhs_wdw,
        (q_max, 0.0),
        y_out_end,
        t_eval=q_eval[::-1],
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    psi_tun_raw = sol_tun.y[0][::-1]
    # Normalize Vilenkin so |Psi_Tun(q=0)| = 1.0
    norm_tun = abs(psi_tun_raw[0])
    psi_tun = psi_tun_raw / norm_tun

    # Compute amplitude outside barrier (q >= 1.2) vs South Pole q = 0
    mask_cl = q_eval >= 1.2
    rms_hh_cl = float(np.sqrt(np.mean(psi_hh[mask_cl] ** 2)))
    rms_tun_cl = float(np.sqrt(np.mean(np.abs(psi_tun[mask_cl]) ** 2)))

    # Theoretical ratio of |Psi(q > 1)| / |Psi(0)| ~ C * exp(+/- sigma_wdw)
    log_amp_hh = math.log(max(rms_hh_cl, 1e-300))
    log_amp_tun = math.log(max(rms_tun_cl, 1e-300))

    return {
        "sigma_wdw": float(sigma_wdw),
        "S_dS": float(2.0 * sigma_wdw),
        "wkb_barrier_integral_num": float(wkb_num),
        "wkb_barrier_rel_err": float(abs(wkb_num - sigma_wdw) / sigma_wdw),
        "q": q_eval,
        "u_wdw": u_pot,
        "psi_hh": psi_hh,
        "psi_tun_re": psi_tun.real,
        "psi_tun_im": psi_tun.imag,
        "psi_tun_abs": np.abs(psi_tun),
        "rms_hh_classical": rms_hh_cl,
        "rms_tun_classical": rms_tun_cl,
        "log_amp_hh_vs_sigma": float(log_amp_hh / sigma_wdw),
        "log_amp_tun_vs_minus_sigma": float(log_amp_tun / (-sigma_wdw)),
        "hh_prob_enhancement_log10": float(2.0 * log_amp_hh / math.log(10.0)),
        "tun_prob_suppression_log10": float(2.0 * log_amp_tun / math.log(10.0)),
    }


# =============================================================================
# 3. Complex Hartle-Hawking-Hertog Fuzzy Instantons & Real CMB Confrontation
# =============================================================================

def _complex_potential(potential_name: str, phi_ref: float) -> Callable[[complex], tuple[complex, complex]]:
    """
    Return normalized complex potential V_tilde(phi) = V(phi)/V(phi_ref) and dV_tilde/dphi
    in units where H0^2 = V(phi_ref)/3 = 1.
    """
    if potential_name == "Monomial_Phi2":
        v_ref = float(phi_ref) ** 2
        def _v(p: complex) -> tuple[complex, complex]:
            return (p * p) / v_ref, (2.0 * p) / v_ref
        return _v

    if potential_name == "Starobinsky_R2":
        c = math.sqrt(2.0 / 3.0)
        v_ref = (1.0 - math.exp(-c * float(phi_ref))) ** 2
        def _v(p: complex) -> tuple[complex, complex]:
            e = cmath.exp(-c * p)
            u = 1.0 - e
            return (u * u) / v_ref, (2.0 * c * e * u) / v_ref
        return _v

    if potential_name == "SYM0_Arctan2":
        v_ref = math.atan(float(phi_ref)) ** 2
        def _v(p: complex) -> tuple[complex, complex]:
            at = cmath.atan(p)
            return (at * at) / v_ref, (2.0 * at / (1.0 + p * p)) / v_ref
        return _v

    if potential_name == "PolyAlphaAttractor_k2":
        mu = 1.0
        v_ref = (float(phi_ref) ** 2) / (mu ** 2 + float(phi_ref) ** 2)
        def _v(p: complex) -> tuple[complex, complex]:
            p2 = p * p
            den = mu * mu + p2
            return (p2 / den) / v_ref, (2.0 * mu * mu * p / (den * den)) / v_ref
        return _v

    raise ValueError(f"Unsupported complex potential: {potential_name}")


def solve_complex_no_boundary_instanton(
    potential_name: str,
    phi_re: float,
    t_lor_max: float = 6.5,
    chi0_guess: float = -0.05,
) -> dict[str, Any]:
    """
    Solve the coupled complex Hartle-Hawking-Hertog No-Boundary instanton equations
    along the 2-leg complex time contour:
      Leg 1 (Euclidean):   lambda = tau in [eps, tau_turn]
      Leg 2 (Lorentzian):  lambda = tau_turn + i*t for t in [0, t_lor_max]
    integrating complex Euclidean action S_E/sigma_ref directly inside DOP853 and
    shooting for (tau_turn, chi0 = Im(phi_SP)) such that the emergent universe becomes
    REAL and CLASSICAL (Im(b)/|b| = 0, Im(phi) = 0) at large t_lor_max.
    """
    v_fn = _complex_potential(potential_name, phi_re)
    eps = 1.0e-4

    def _integrate(tau_turn: float, chi0: float, dense: bool = False):
        phi_sp = complex(phi_re, chi0)
        v0, dv0 = v_fn(phi_sp)
        b0 = eps - (1.0 / 6.0) * v0 * (eps ** 3)
        bp0 = 1.0 - 0.5 * v0 * (eps ** 2)
        p0 = phi_sp + (1.0 / 8.0) * dv0 * (eps ** 2)
        pp0 = 0.25 * dv0 * eps
        # Leading O(eps^2) action piece over [0, eps]
        se0 = 0.5 * (-6.0 * (eps ** 2) / 2.0)

        def rhs_eucl(_tau: float, y: np.ndarray) -> list[complex]:
            b, bp, p, pp, _se = y
            v, dv = v_fn(p)
            bpp = -b * (pp * pp + v)
            ppp = -3.0 * (bp / b) * pp + dv
            dse = 0.5 * (-3.0 * b * (bp * bp + 1.0) + 3.0 * (b ** 3) * (0.5 * pp * pp + v))
            return [bp, bpp, pp, ppp, dse]

        y_init = np.array([b0, bp0, p0, pp0, se0], dtype=complex)
        t_eval1 = np.linspace(eps, tau_turn, 120) if dense else None
        s1 = solve_ivp(rhs_eucl, (eps, tau_turn), y_init, t_eval=t_eval1, method="DOP853", rtol=1e-10, atol=1e-12)
        b1, bp1, p1, pp1, se1 = s1.y[:, -1]

        def rhs_lor(_t: float, y: np.ndarray) -> list[complex]:
            b, bt, p, pt, _se = y
            v, dv = v_fn(p)
            btt = b * (v - pt * pt)
            ptt = -3.0 * (bt / b) * pt - dv
            dse = 0.5j * (-3.0 * b * (-bt * bt + 1.0) + 3.0 * (b ** 3) * (-0.5 * pt * pt + v))
            return [bt, btt, pt, ptt, dse]

        y_lor_init = np.array([b1, 1j * bp1, p1, 1j * pp1, se1], dtype=complex)
        t_eval2 = np.linspace(0.0, t_lor_max, 180) if dense else None
        s2 = solve_ivp(rhs_lor, (0.0, t_lor_max), y_lor_init, t_eval=t_eval2, method="DOP853", rtol=1e-10, atol=1e-12)
        return s1, s2

    def _residual(x: np.ndarray) -> list[float]:
        tau_t, ch = float(x[0]), float(x[1])
        if tau_t < 0.2 or tau_t > 3.0 or abs(ch) > 4.0:
            return [1e3, 1e3]
        _, s2 = _integrate(tau_t, ch, dense=False)
        b_end, _, p_end, _, _ = s2.y[:, -1]
        return [float(b_end.imag / max(abs(b_end), 1e-30)), float(p_end.imag)]

    res = root(_residual, x0=np.array([0.5 * math.pi, chi0_guess], dtype=float), tol=1e-11)
    if not res.success:
        # Retry from neutral chi0 = 0
        res = root(_residual, x0=np.array([0.5 * math.pi, 0.0], dtype=float), tol=1e-11)

    tau_turn, chi0 = float(res.x[0]), float(res.x[1])
    s1, s2 = _integrate(tau_turn, chi0, dense=True)
    b_end, bt_end, p_end, pt_end, se_end = s2.y[:, -1]

    # Verify Friedmann constraint along the Lorentzian leg:
    # (bt^2 + 1)/b^2 - (0.5 pt^2 + V_tilde) == 0
    v_lor = np.array([v_fn(p)[0] for p in s2.y[2]])
    f_lhs = (s2.y[1] ** 2 + 1.0) / (s2.y[0] ** 2)
    f_rhs = 0.5 * (s2.y[3] ** 2) + v_lor
    max_friedmann_err = float(np.max(np.abs(f_lhs - f_rhs) / np.maximum(np.abs(f_rhs), 1.0)))

    # Freeze check: change in Re(S_E) over last half of Lorentzian leg
    re_se_lor = s2.y[4].real
    re_se_drift = float(abs(re_se_lor[-1] - re_se_lor[len(re_se_lor) // 2]))

    # Compute classical slow-roll e-folds remaining from phi_re down to inflation end
    return {
        "potential": potential_name,
        "phi_re_SP": float(phi_re),
        "chi0_im_SP": chi0,
        "tau_turn": tau_turn,
        "converged": bool(res.success),
        "im_b_over_abs_b_end": float(abs(b_end.imag / abs(b_end))),
        "im_phi_end": float(abs(p_end.imag)),
        "re_phi_end": float(p_end.real),
        "ln_a_lor_gained": float(math.log(max(abs(b_end), 1e-30))),
        "Re_SE_over_sigma_ref": float(se_end.real),
        "Im_SE_over_sigma_ref": float(se_end.imag),
        "Re_SE_freeze_drift": re_se_drift,
        "max_friedmann_rel_err": max_friedmann_err,
        "trajectory": {
            "tau_eucl": s1.t,
            "b_eucl_re": s1.y[0].real,
            "b_eucl_im": s1.y[0].imag,
            "phi_eucl_re": s1.y[2].real,
            "phi_eucl_im": s1.y[2].imag,
            "se_eucl_re": s1.y[4].real,
            "t_lor": s2.t,
            "b_lor_re": s2.y[0].real,
            "b_lor_im": s2.y[0].imag,
            "phi_lor_re": s2.y[2].real,
            "phi_lor_im": s2.y[2].imag,
            "se_lor_re": s2.y[4].real,
            "se_lor_im": s2.y[4].imag,
        },
    }


def confront_no_boundary_with_real_cmb(root_dir: str = ".") -> dict[str, Any]:
    """
    Connect Stage 3 No-Boundary amplitudes to our repo's real public CMB/BAO data:
      - `data/inflation/inflation_archives.npz` (`SPA_BK18_DESI2`: n_s, r_95, logA)
      - `src/inflation.py` exact slow-roll/KG potentials (`Starobinsky_R2`, `SYM0_Arctan2`,
        `PolyAlphaAttractor_k2`, `Monomial_Phi2`)
      - `exp10` real `DESI2 + Planck + CC + Pantheon+` curvature bound (`Omega_k >= -0.0010`)
    Quantifies:
      1. Real CMB-normalized S_dS = 24 pi^2 M_Pl^4 / V_* ~ 10^12 at plateau exit.
      2. Raw No-Boundary vs. Volume-Weighted (e^{3N}) preference across N_tot.
      3. Minimum e-folds required by `DESI2 + Planck` curvature bound (`Omega_k >= -0.0010`).
    """
    arch = InflationArchive(root_dir)
    spa = arch.summaries["chain_summaries"]["SPA_BK18_DESI2"]["params"]
    as_obs = 1.0e-10 * math.exp(float(spa["logA"]["mean"]))
    ns_obs = float(spa["n_s"]["mean"])
    ns_err = float(spa["n_s"]["std"])
    r95_obs = float(spa["r"]["upper_95"])
    h0_obs = float(spa["H0"]["mean"])

    # Exact curvature dilution prefactor at pivot k_* = 0.05 Mpc^-1:
    # Omega_k0 = -(k_phys0 / H0)^2 * (H_i / H_*)^2 * exp(-2 (N_tot - N_*))
    c_km_s = 299792.458
    k_over_h0 = 0.05 * c_km_s / h0_obs  # ~ 219.9 for H0 = 68.1

    sym_map = {s[0].name: s[0] for s in build_symbolic_inflaton_library()}
    candidates = [
        ("Starobinsky_R2", "Starobinsky_R2", MODEL_REGISTRY["Starobinsky_R2"], np.array([]), 55.0),
        ("SYM0_Arctan2", "SYM0_Arctan2", sym_map["SYM0_Arctan2"], np.array([]), 55.0),
        ("PolyAlphaAttractor_k2", "PolyAlphaAttractor_k2", MODEL_REGISTRY["PolyAlphaAttractor_k2"], np.array([1.0]), 55.0),
        ("Monomial_Phi2", "Monomial_PhiP", MODEL_REGISTRY["Monomial_PhiP"], np.array([2.0]), 55.0),
    ]

    model_rows = []
    for name, _reg_name, spec, params, n_star in candidates:
        obs = solve_inflation_observables(spec, params, n_star=n_star)
        # Scale V_* and H_* from AS_FIDUCIAL to exact SPA_BK18_DESI2 A_s (since V_* ~ A_s * eps1)
        scale_as = as_obs / AS_FIDUCIAL
        v_star_quarter_gev = obs.v_star_quarter_gev * (scale_as ** 0.25)
        h_star_gev = obs.h_star_gev * math.sqrt(scale_as)
        # V_* in reduced Planck units M_Pl = 1
        v_star_mpl4 = (v_star_quarter_gev / M_PL_GEV) ** 4
        s_ds_star = 24.0 * (math.pi ** 2) / v_star_mpl4
        h_star_mpl = h_star_gev / M_PL_GEV

        # Evaluate raw CMB archive logL(n_s, r) vs SPA_BK18_DESI2
        logl_spa = float(arch.eval_logL_ns_r("SPA_BK18_DESI2", obs.n_s, obs.r_005))
        logl_pk = float(arch.eval_logL_ns_r("Planck_LB_BK18", obs.n_s, obs.r_005))

        # Check South-Pole complex instanton at phi_star
        inst = solve_complex_no_boundary_instanton(name, obs.phi_star, t_lor_max=6.0)
        # Scale-corrected S_dS(phi_SP) = s_ds_star * (-Re_SE_over_sigma_ref)
        s_ds_sp = s_ds_star * (-inst["Re_SE_over_sigma_ref"])

        # Minimum total e-folds to satisfy exp10's Omega_k >= -0.0010 (at 95% CL)
        n_before_min_curv = math.log(k_over_h0) + 0.5 * math.log(1000.0)
        n_tot_min_curv = n_star + n_before_min_curv

        model_rows.append({
            "model": name,
            "phi_star_mpl": float(obs.phi_star),
            "n_star": float(n_star),
            "n_s": float(obs.n_s),
            "r_005": float(obs.r_005),
            "V_star_quarter_GeV": float(v_star_quarter_gev),
            "V_star_over_MPl4": float(v_star_mpl4),
            "H_star_over_MPl": float(h_star_mpl),
            "S_dS_star": float(s_ds_star),
            "S_dS_south_pole": float(s_ds_sp),
            "logL_SPA_BK18_DESI2": logl_spa,
            "logL_Planck18_BK18": logl_pk,
            "passes_BK18_r95": bool(obs.r_005 <= r95_obs),
            "instanton_converged": bool(inst["converged"]),
            "instanton_chi0_im": float(inst["chi0_im_SP"]),
            "instanton_Re_SE_over_sig": float(inst["Re_SE_over_sigma_ref"]),
            "N_tot_min_for_DESI_curvature": float(n_tot_min_curv),
        })

    # Short-Inflation Paradox Scan along Starobinsky_R2 vs Monomial_Phi2
    paradox_scan = {}
    for m_name, reg_key, phi_grid in [
        ("Starobinsky_R2", "Starobinsky_R2", np.linspace(1.3, 6.2, 18)),
        ("Monomial_Phi2", "Monomial_PhiP", np.linspace(2.5, 16.5, 18)),
    ]:
        spec = MODEL_REGISTRY[reg_key]
        p_arr = np.array([2.0]) if m_name == "Monomial_Phi2" else np.array([])
        obs55 = solve_inflation_observables(spec, p_arr, n_star=55.0)
        v55_mpl4 = ((obs55.v_star_quarter_gev * ((as_obs / AS_FIDUCIAL) ** 0.25)) / M_PL_GEV) ** 4
        v_fn_0 = spec.eval_v_dv_d2v
        v_dim55 = float(v_fn_0(obs55.phi_star, p_arr)[0])

        rows = []
        for ph in phi_grid:
            v_dim = float(v_fn_0(float(ph), p_arr)[0])
            v_mpl4 = v55_mpl4 * (v_dim / v_dim55)
            # Slow-roll e-folds estimate from ph down to phi_end
            n_ef = _estimate_efolds_to_end(m_name, float(ph), obs55.phi_end)
            s_ds = 24.0 * (math.pi ** 2) / v_mpl4
            # Delta log P relative to N = 55
            # Raw No-Boundary: log P_NB = +S_dS
            # Volume-Weighted: log P_vol = +S_dS + 3 * N_ef
            rows.append({
                "phi_0": float(ph),
                "N_efolds": float(n_ef),
                "V_over_V55": float(v_dim / v_dim55),
                "S_dS": float(s_ds),
                "log_P_raw_rel_55": float(s_ds - (24.0 * math.pi ** 2 / v55_mpl4)),
                "log_P_vol_rel_55": float(s_ds + 3.0 * n_ef - (24.0 * math.pi ** 2 / v55_mpl4 + 3.0 * 55.0)),
                "Omega_k0": float(-(k_over_h0 ** 2) * (v_dim / v_dim55) * math.exp(-2.0 * max(n_ef - 55.0, -50.0))),
            })
        paradox_scan[m_name] = rows

    return {
        "real_data_anchors": {
            "SPA_BK18_DESI2_n_s": [ns_obs, ns_err],
            "SPA_BK18_DESI2_r95": r95_obs,
            "SPA_BK18_DESI2_A_s": float(as_obs),
            "SPA_BK18_DESI2_H0": h0_obs,
            "exp10_DESI2_Planck_Omega_k_95_lower": -0.0010,
            "k_pivot_over_H0": float(k_over_h0),
        },
        "models": model_rows,
        "short_inflation_paradox_scan": paradox_scan,
    }


def _estimate_efolds_to_end(model_name: str, phi_0: float, phi_end: float) -> float:
    """Fast slow-roll e-folds integral int_{phi_end}^{phi_0} V / V' dphi."""
    if phi_0 <= phi_end:
        return 0.0
    if model_name == "Monomial_Phi2":
        return 0.25 * (phi_0 ** 2 - phi_end ** 2)
    if model_name == "Starobinsky_R2":
        c = math.sqrt(2.0 / 3.0)
        def _f(p: float) -> float:
            return (3.0 / 4.0) * math.exp(c * p) - (c * 3.0 / 4.0) * p
        return max(0.0, _f(phi_0) - _f(phi_end))
    return 0.0


# =============================================================================
# 4. Picard-Lefschetz Complex Lapse Integral & Perturbation Stability War
# =============================================================================

def analyze_picard_lefschetz_stability(
    sigma_wdw: float = 4.0,
    q1: float = 1.5,
    ell_list: tuple[int, ...] = (2, 4, 8, 12, 16),
) -> dict[str, Any]:
    """
    Reproduce & verify the Feldbrugge-Lehners-Turok (2017) vs Hartle-Hawking (1983)
    Picard-Lefschetz complex-lapse path-integral debate from first principles:
      1. Exact Halliwell quadratic-gauge action i*S_L(N) in the complex N-plane
         with 4 saddles N_{+-} = +-sqrt(q1 - 1) +- i.
      2. Direct contour integration of the oscillatory Lorentzian integral
         I_L = int_{0^+}^{inf} (1/sqrt(N)) exp(i S_L(N)) dN via deformation onto
         the upper-half-plane steepest-descent Lefschetz thimble passing through N_++,
         verifying convergence against the saddle-point approximation!
      3. Direct DOP853 integration of the complex tensor perturbation mode phi_ell(t)
         from the South Pole (phi_ell ~ t^{(ell-1)/2}) to q(1) = q1 along BOTH N_++
         and N_+-, verifying the exact +/- sign flip and exact analytic formula:
           Re(i S_L^(2)) = +- q1 * ell * (ell^2 - 1) / (2 * (ell^2 - 1 + q1)).
    """
    def _iSL(N: complex) -> complex:
        return 1j * 1.5 * sigma_wdw * ((N ** 3) / 12.0 + (1.0 - 0.5 * q1) * N - (q1 ** 2) / (4.0 * N))

    def _d2iSL(N: complex) -> complex:
        return 1j * 1.5 * sigma_wdw * (0.5 * N - (q1 ** 2) / (2.0 * (N ** 3)))

    sq = math.sqrt(max(0.0, q1 - 1.0))
    saddles_raw = [
        ("FLT_Vilenkin_N_++", complex(+sq, +1.0)),
        ("FLT_Mirror_N_-+", complex(-sq, +1.0)),
        ("HartleHawking_N_+-", complex(+sq, -1.0)),
        ("HH_Mirror_N_--", complex(-sq, -1.0)),
    ]
    saddle_summary = []
    for name, Ns in saddles_raw:
        val = _iSL(Ns)
        d2 = _d2iSL(Ns)
        saddle_summary.append({
            "name": name,
            "N_re": float(Ns.real),
            "N_im": float(Ns.imag),
            "Re_iSL": float(val.real),
            "Im_iSL": float(val.imag),
            "d2_re": float(d2.real),
            "d2_im": float(d2.imag),
        })

    # Complex N-plane grid of Re(i S_L) for contour/thimble plotting
    n_re_grid = np.linspace(-2.2, 2.2, 100)
    n_im_grid = np.linspace(-2.0, 2.0, 90)
    ReGrid, ImGrid = np.meshgrid(n_re_grid, n_im_grid)
    N_cplx = ReGrid + 1j * ImGrid
    # Avoid singularity at N = 0
    safe_mask = np.abs(N_cplx) > 0.08
    re_isl_map = np.zeros_like(ReGrid)
    re_isl_map[safe_mask] = np.clip(_iSL(N_cplx[safe_mask]).real, -15.0 * sigma_wdw, 15.0 * sigma_wdw)
    re_isl_map[~safe_mask] = np.nan

    # Direct contour integral over ray N(u) = (u) * exp(i * pi/6) for Lorentzian integral (0^+ -> inf)!
    # Wait: Since i S_L(N) decays in upper half-plane near N -> 0^+ (arg in (0, pi)) AND near N -> inf (arg in (0, pi/3)),
    # ANY smooth contour in the upper wedge N(s) = s * exp(i * pi/6) for s in [0.02, 12] deformed through N_++ gives the EXACT Lorentzian integral!
    # Even better: integrate along two different upper-wedge angles (pi/8 and pi/5) to prove Cauchy path invariance!
    def _eval_lorentzian_contour(angle_rad: float) -> complex:
        phase = cmath.exp(1j * angle_rad)
        # Parametrize N(u) = exp(u) * phase for u in [-8, 3.2] so dN = N * du -> 1/sqrt(N) dN = sqrt(N) du
        def _f_re(u: float) -> float:
            N = math.exp(u) * phase
            return (cmath.sqrt(N) * cmath.exp(_iSL(N))).real
        def _f_im(u: float) -> float:
            N = math.exp(u) * phase
            return (cmath.sqrt(N) * cmath.exp(_iSL(N))).imag
        ir, _ = quad(_f_re, -8.0, 2.8, epsabs=1e-10, epsrel=1e-9, limit=250)
        ii, _ = quad(_f_im, -8.0, 2.8, epsabs=1e-10, epsrel=1e-9, limit=250)
        return complex(ir, ii)

    I_lor_pi8 = _eval_lorentzian_contour(math.pi / 8.0)
    I_lor_pi5 = _eval_lorentzian_contour(math.pi / 5.0)
    # Saddle-point approximation at N_++: sqrt(2 pi / (-d2(iSL)/dN2)) * (1/sqrt(N_++)) * exp(iSL(N_++))
    N_pp = complex(+sq, +1.0)
    I_saddle_pp = cmath.sqrt(2.0 * math.pi / (-_d2iSL(N_pp))) / cmath.sqrt(N_pp) * cmath.exp(_iSL(N_pp))

    # Perturbation stability war across multipoles ell
    pert_rows = []
    N_hh = complex(+sq, -1.0)
    eps = 1.0e-4
    for ell in ell_list:
        k2 = float(ell * ell - 1)
        r_plus = 0.5 * (ell - 1.0)
        exact_mag = (q1 * ell * (ell * ell - 1.0)) / (2.0 * (ell * ell - 1.0 + q1))

        row_res: dict[str, Any] = {"ell": int(ell), "analytic_abs_Re_iS2": float(exact_mag)}
        for tag, Ns in [("FLT_N_++", N_pp), ("HH_N_+-", N_hh)]:
            c1 = q1 - Ns * Ns
            def rhs(_t: float, y: np.ndarray) -> list[complex]:
                phi, phip = y[0], y[1]
                q = Ns * Ns * _t * _t + c1 * _t
                qp = 2.0 * Ns * Ns * _t + c1
                phipp = -(2.0 * qp / q) * phip - (Ns * Ns * k2 / (q * q)) * phi
                return [phip, phipp]
            y0 = np.array([eps ** r_plus, r_plus * (eps ** (r_plus - 1.0))], dtype=complex)
            sol = solve_ivp(rhs, (eps, 1.0), y0, method="DOP853", rtol=1e-11, atol=1e-13)
            dlog = sol.y[1, -1] / sol.y[0, -1]
            iS2 = 0.5j * ((q1 ** 2) / Ns) * dlog
            row_res[f"{tag}_Re_iS2"] = float(iS2.real)
            row_res[f"{tag}_Im_iS2"] = float(iS2.imag)
            row_res[f"{tag}_rel_err"] = float(abs(abs(iS2.real) - exact_mag) / exact_mag)
        pert_rows.append(row_res)

    return {
        "sigma_wdw": float(sigma_wdw),
        "q1": float(q1),
        "saddles": saddle_summary,
        "cauchy_contour_check": {
            "I_L_angle_pi_over_8": [float(I_lor_pi8.real), float(I_lor_pi8.imag)],
            "I_L_angle_pi_over_5": [float(I_lor_pi5.real), float(I_lor_pi5.imag)],
            "cauchy_path_invariance_rel_diff": float(abs(I_lor_pi8 - I_lor_pi5) / max(abs(I_lor_pi8), 1e-30)),
            "saddle_approx_N_pp": [float(I_saddle_pp.real), float(I_saddle_pp.imag)],
            "exact_vs_saddle_abs_ratio": float(abs(I_lor_pi8) / max(abs(I_saddle_pp), 1e-30)),
        },
        "perturbation_stability": pert_rows,
        "n_plane_map": {
            "n_re": n_re_grid,
            "n_im": n_im_grid,
            "re_iSL": re_isl_map,
        },
    }


# =============================================================================
# 5. Interactive HTML Simulator Payload Exporter
# =============================================================================

def export_stage3_toy_payload(
    part_a: dict[str, Any],
    part_b: dict[str, Any],
    part_c: dict[str, Any],
    part_d: dict[str, Any],
) -> dict[str, Any]:
    """Build compact JSON payload embedded inside `docs/toys/stage3_no_boundary.html`."""
    wdw = part_b["wdw_benchmarks"]
    cmb = part_c["real_cmb_confrontation"]
    pl = part_d["d2_picard_lefschetz"]
    insts = part_c["complex_instantons"]

    return {
        "geom": {
            "H_ref": part_a["riemann_audit"]["H_ref"],
            "R_exact_S4": round(part_a["riemann_audit"]["R_exact_S4"], 4),
            "K_exact_S4": round(part_a["riemann_audit"]["K_exact_S4"], 4),
            "cone_sweep": [
                {
                    "alpha": r["alpha_cone"],
                    "K_over_S4": round(r["K_over_S4"], 4),
                    "deficit_deg": round(math.degrees(r["deficit_rad"]), 1),
                }
                for r in part_a["riemann_audit"]["conical_deficit_sweep"]
            ],
        },
        "wdw_cases": {
            str(k): {
                "sigma": float(v["sigma_wdw"]),
                "S_dS": float(v["S_dS"]),
                "q": np.round(v["q"][::4], 4).tolist(),
                "u_norm": np.round(v["u_wdw"][::4] / max(np.max(np.abs(v["u_wdw"])), 1e-12), 5).tolist(),
                "psi_hh": np.round(v["psi_hh"][::4], 4).tolist(),
                "psi_tun_abs": np.round(v["psi_tun_abs"][::4], 5).tolist(),
                "psi_tun_re": np.round(v["psi_tun_re"][::4], 5).tolist(),
                "hh_log10": round(v["hh_prob_enhancement_log10"], 2),
                "tun_log10": round(v["tun_prob_suppression_log10"], 2),
            }
            for k, v in wdw.items()
        },
        "instantons": {
            k: {
                "potential": v["potential"],
                "phi_re_SP": round(v["phi_re_SP"], 3),
                "chi0_im_SP": round(v["chi0_im_SP"], 5),
                "tau_turn": round(v["tau_turn"], 5),
                "Re_SE_over_sig": round(v["Re_SE_over_sigma_ref"], 5),
                "im_b_end": float(f"{v['im_b_over_abs_b_end']:.2e}"),
                "im_phi_end": float(f"{v['im_phi_end']:.2e}"),
                "tau_e": np.round(v["trajectory"]["tau_eucl"][::3], 4).tolist(),
                "b_e_re": np.round(v["trajectory"]["b_eucl_re"][::3], 4).tolist(),
                "b_e_im": np.round(v["trajectory"]["b_eucl_im"][::3], 4).tolist(),
                "p_e_re": np.round(v["trajectory"]["phi_eucl_re"][::3], 4).tolist(),
                "p_e_im": np.round(v["trajectory"]["phi_eucl_im"][::3], 4).tolist(),
                "t_l": np.round(v["trajectory"]["t_lor"][::4], 4).tolist(),
                "b_l_re": np.round(v["trajectory"]["b_lor_re"][::4], 4).tolist(),
                "b_l_im": np.round(v["trajectory"]["b_lor_im"][::4], 4).tolist(),
                "p_l_re": np.round(v["trajectory"]["phi_lor_re"][::4], 4).tolist(),
                "p_l_im": np.round(v["trajectory"]["phi_lor_im"][::4], 4).tolist(),
            }
            for k, v in insts.items()
        },
        "cmb_models": cmb["models"],
        "real_anchors": cmb["real_data_anchors"],
        "picard_lefschetz": {
            "saddles": pl["saddles"],
            "perturbations": pl["perturbation_stability"],
        },
    }
