"""
Stage 2 Cosmic Origin Engine: Hitting the Singularity Wall (`src/singularity_wall.py`).

Advances Stage 2 ("Hitting the Singularity Wall") of `MISSION_SPINE.md` with:
  1. Brute-Force 4D Tensor Verification (`verify_4d_riemann_numerical`):
       - Computes Christoffel symbols Gamma^l_{mn} and Riemann tensor R^a_{bcd}
         directly by 4th-order numerical differentiation of the 4x4 metric g_{mn}
         across flat/curved FLRW, de Sitter, Milne (pure coordinate illusion K=0),
         and anisotropic Bianchi-I Kasner metrics (Weyl tensor C^2 > 0).
  2. Exact GR Curvature Blow-Up & Tidal Mechanics (`analyze_singularity_wall`):
       - Kretschmann tidal invariant K = R_{abcd} R^{abcd}, Ricci scalar R(t) with
         exact Standard-Model thermal mass trace anomaly (1 - 3w_SM), Ricci-squared
         R_{ab} R^{ab}, Weyl scalar C^2, 4D curvature radius R_curv = K^{-1/4}, and
         physical tidal acceleration across a 1.7 m human and a 1 fm proton.
  3. Hawking-Penrose Raychaudhuri Focusing & Classical Escape Tests:
       - Integrates exact Raychaudhuri equation d(theta)/dt = -(1/3)theta^2 - 2*sigma^2
         - 4*pi*G*(rho + 3P/c^2) backward in cosmic time with real Dark Energy SEC
         crossover (z_SEC), anisotropic shear (BKL collapse speedup), and closed
         spatial curvature (Omega_k < 0).
  4. Four Independent Quantum Breakdown Walls:
       - Planck Curvature / Density / Time / Temperature Walls
       - Heisenberg-Schwarzschild Particle Collision (lambda_C = R_s at sqrt(2) * l_P)
       - Causal Hubble Horizon vs. Quantum Thermal Wavelength (R_H = lambda_th)
       - Holographic Quantum Bits N_bits = pi*(R_H/l_P)^2 & Feynman Action S_EH/hbar
  5. Real Telescope Ceiling (`evaluate_inflation_singularity_bound`):
       - Uses real `data/inflation/` archives (SPA_BK18_DESI2, BK18, Planck18) to
         bound maximum post-inflation thermal density rho_inf / rho_Planck and runs
         the Borde-Guth-Vilenkin (BGV) past-geodesic incompleteness integral.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.integrate import quad, solve_ivp

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    G_SI,
    GYR_S,
    HBAR_SI,
    K_B_SI,
    KB_GEV_PER_K,
    L_PLANCK_M,
    M_PLANCK_KG,
    MPC_KM,
    MPC_M,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
    RewindTrajectory,
    get_sm_thermal_table,
    rewind_universe,
)
from src.inflation_arena import InflationArchive

# Reduced Planck scale (natural units M_Pl_red = sqrt(hbar*c / (8*pi*G)))
M_PLANCK_RED_GEV = E_PLANCK_GEV / math.sqrt(8.0 * math.pi)  # 2.43532e18 GeV
K_PLANCK_M4 = L_PLANCK_M ** (-4)                             # ~1.465e139 m^-4
PROTON_RADIUS_M = 0.8414e-15                                 # ~1 fm proton scale
HUMAN_HEIGHT_M = 1.70                                        # 1.7 m person


# =============================================================================
# 1. Brute-Force 4D Christoffel & Riemann Tensor Verification
# =============================================================================

def _finite_diff_4th(fn, x: np.ndarray, axis: int, h: float = 1.0e-3) -> np.ndarray:
    """Centered 4th-order finite difference derivative along coordinate `axis`."""
    xp1 = x.copy(); xp1[axis] += h
    xm1 = x.copy(); xm1[axis] -= h
    xp2 = x.copy(); xp2[axis] += 2.0 * h
    xm2 = x.copy(); xm2[axis] -= 2.0 * h
    return (-fn(xp2) + 8.0 * fn(xp1) - 8.0 * fn(xm1) + fn(xm2)) / (12.0 * h)


def compute_4d_invariants_from_metric(
    metric_fn,
    x0: np.ndarray,
    h: float = 2.0e-3,
) -> dict[str, float]:
    """
    Given an arbitrary 4x4 metric function g_ab(x^0, x^1, x^2, x^3), compute
    Christoffel symbols, Riemann tensor R^a_{bcd}, Ricci scalar R, Ricci^2,
    Kretschmann K = R_{abcd} R^{abcd}, and Weyl^2 numerically without approximations.
    """
    g = metric_fn(x0)
    g_inv = np.linalg.inv(g)

    def _christoffel(x: np.ndarray) -> np.ndarray:
        gx = metric_fn(x)
        gx_inv = np.linalg.inv(gx)
        dg = np.stack([_finite_diff_4th(metric_fn, x, mu, h=h) for mu in range(4)], axis=0)
        # Gamma^l_{mn} = 0.5 * g^{ls} * (d_m g_{ns} + d_n g_{ms} - d_s g_{mn})
        terms = dg + np.transpose(dg, (1, 0, 2)) - np.transpose(dg, (1, 2, 0))
        return 0.5 * np.einsum("ls,mns->lmn", gx_inv, terms)

    gamma = _christoffel(x0)
    dgamma = np.stack([_finite_diff_4th(_christoffel, x0, mu, h=h) for mu in range(4)], axis=0)
    # dgamma[mu, rho, nu, sigma] = d_mu Gamma^rho_{nu sigma}
    # R^rho_{sigma mu nu} = d_mu Gamma^rho_{nu sigma} - d_nu Gamma^rho_{mu sigma}
    #                       + Gamma^rho_{mu lam} Gamma^lam_{nu sigma} - Gamma^rho_{nu lam} Gamma^lam_{mu sigma}
    t1 = np.transpose(dgamma, (1, 3, 0, 2))
    t2 = np.transpose(dgamma, (1, 3, 2, 0))
    t3 = np.einsum("rml,lns->rsmn", gamma, gamma)
    t4 = np.transpose(t3, (0, 1, 3, 2))
    riem_up = t1 - t2 + t3 - t4

    # Fully covariant R_{abcd} = g_{ar} R^r_{bcd} and fully contravariant R^{abcd}
    riem_down = np.einsum("ar,rbcd->abcd", g, riem_up)
    riem_contra = np.einsum("ae,bf,cg,dh,efgh->abcd", g_inv, g_inv, g_inv, g_inv, riem_down)

    kretschmann = float(np.einsum("abcd,abcd->", riem_down, riem_contra))

    # Ricci tensor R_{sn} = R^r_{srn} and scalar R = g^{sn} R_{sn}
    ricci_down = np.einsum("rsrn->sn", riem_up)
    ricci_up = np.einsum("sa,nb,ab->sn", g_inv, g_inv, ricci_down)
    ricci_sq = float(np.einsum("sn,sn->", ricci_down, ricci_up))
    ricci_scalar = float(np.einsum("sn,sn->", g_inv, ricci_down))
    weyl_sq = float(kretschmann - 2.0 * ricci_sq + (ricci_scalar ** 2) / 3.0)

    return {
        "ricci_scalar": ricci_scalar,
        "ricci_sq": ricci_sq,
        "kretschmann": kretschmann,
        "weyl_sq": weyl_sq,
    }


def verify_4d_riemann_numerical() -> dict[str, Any]:
    """
    Independently verify our analytic FLRW Kretschmann & Ricci formulas against
    brute-force 4D Christoffel/Riemann contraction across 5 distinct spacetimes:
      1. Flat Radiation Era (a = sqrt(t)) -> R = 0, K = 3/(2 t^4)
      2. Flat Matter Era (a = t^{2/3})    -> R = 4/(3 t^2), K = 80/(27 t^4)
      3. Closed Curved Matter+Rad         -> exact curved k > 0 formula
      4. de Sitter Inflation (a = exp(Ht))-> R = 12 H^2, K = 24 H^4, C^2 = 0
      5. Milne Empty Universe (a = t, k=-1)-> pure coordinate illusion: R = 0, K = 0!
      6. Anisotropic Bianchi-I Kasner     -> C^2 > 0 (tidal Weyl curvature blows up!)
    """
    checks = []

    def _flrw_metric(a_fn, k_val: float):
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

    x_test = np.array([1.2, 0.32, 1.05, 0.7], dtype=float)

    # 1. Flat Radiation: a(t) = t^{1/2}
    res_rad = compute_4d_invariants_from_metric(_flrw_metric(lambda t: math.sqrt(t), 0.0), x_test)
    t0 = float(x_test[0])
    k_rad_exact = 3.0 / (2.0 * (t0 ** 4))
    checks.append({
        "name": "Flat_Radiation_a_t12",
        "R_num": res_rad["ricci_scalar"],
        "R_analytic": 0.0,
        "K_num": res_rad["kretschmann"],
        "K_analytic": k_rad_exact,
        "K_rel_err": abs(res_rad["kretschmann"] - k_rad_exact) / k_rad_exact,
        "Weyl2_num": res_rad["weyl_sq"],
    })

    # 2. Flat Matter: a(t) = t^{2/3}
    res_mat = compute_4d_invariants_from_metric(_flrw_metric(lambda t: t ** (2.0 / 3.0), 0.0), x_test)
    r_mat_exact = 4.0 / (3.0 * (t0 ** 2))
    k_mat_exact = 80.0 / (27.0 * (t0 ** 4))
    checks.append({
        "name": "Flat_Matter_a_t23",
        "R_num": res_mat["ricci_scalar"],
        "R_analytic": r_mat_exact,
        "R_rel_err": abs(res_mat["ricci_scalar"] - r_mat_exact) / r_mat_exact,
        "K_num": res_mat["kretschmann"],
        "K_analytic": k_mat_exact,
        "K_rel_err": abs(res_mat["kretschmann"] - k_mat_exact) / k_mat_exact,
        "Weyl2_num": res_mat["weyl_sq"],
    })

    # 3. Closed Curved FLRW: a(t) = 0.8 * t^{2/3}, k = +0.6
    a_c = lambda t: 0.8 * (t ** (2.0 / 3.0))
    av = a_c(t0)
    ad = 0.8 * (2.0 / 3.0) * (t0 ** (-1.0 / 3.0))
    add = 0.8 * (-2.0 / 9.0) * (t0 ** (-4.0 / 3.0))
    k_pos = 0.6
    r_c_exact = 6.0 * (add / av + (ad * ad + k_pos) / (av * av))
    k_c_exact = 12.0 * ((add / av) ** 2 + ((ad * ad + k_pos) / (av * av)) ** 2)
    res_c = compute_4d_invariants_from_metric(_flrw_metric(a_c, k_pos), x_test)
    checks.append({
        "name": "Closed_Curved_FLRW",
        "R_num": res_c["ricci_scalar"],
        "R_analytic": r_c_exact,
        "R_rel_err": abs(res_c["ricci_scalar"] - r_c_exact) / abs(r_c_exact),
        "K_num": res_c["kretschmann"],
        "K_analytic": k_c_exact,
        "K_rel_err": abs(res_c["kretschmann"] - k_c_exact) / k_c_exact,
        "Weyl2_num": res_c["weyl_sq"],
    })

    # 4. de Sitter Inflation: a(t) = exp(0.85 * t)
    H_ds = 0.85
    res_ds = compute_4d_invariants_from_metric(_flrw_metric(lambda t: math.exp(H_ds * t), 0.0), x_test)
    r_ds_exact = 12.0 * (H_ds ** 2)
    k_ds_exact = 24.0 * (H_ds ** 4)
    checks.append({
        "name": "de_Sitter_Inflation",
        "R_num": res_ds["ricci_scalar"],
        "R_analytic": r_ds_exact,
        "R_rel_err": abs(res_ds["ricci_scalar"] - r_ds_exact) / r_ds_exact,
        "K_num": res_ds["kretschmann"],
        "K_analytic": k_ds_exact,
        "K_rel_err": abs(res_ds["kretschmann"] - k_ds_exact) / k_ds_exact,
        "Weyl2_num": res_ds["weyl_sq"],
    })

    # 5. Milne Empty Universe: a(t) = t, k = -1 (Coordinate Illusion -> Minkowski!)
    res_milne = compute_4d_invariants_from_metric(_flrw_metric(lambda t: t, -1.0), x_test)
    checks.append({
        "name": "Milne_Coordinate_Illusion",
        "R_num": res_milne["ricci_scalar"],
        "R_analytic": 0.0,
        "K_num": res_milne["kretschmann"],
        "K_analytic": 0.0,
        "Weyl2_num": res_milne["weyl_sq"],
    })

    # 6. Anisotropic Bianchi-I Kasner: p1=2/3, p2=2/3, p3=-1/3 (exact vacuum Kasner!)
    # Vacuum Kasner has R = 0, R_ab = 0, YET Weyl C^2 = K = 16*(p1^2*p2^2 + p2^2*p3^2 + p3^2*p1^2 ... )
    # Exact Kasner Kretschmann: K = 16 * (p1*p2*p3) / t^4? Let's check exact formula:
    # K = 4*(p1^2(p1-1)^2 + p2^2(p2-1)^2 + p3^2(p3-1)^2 + p1^2 p2^2 + p2^2 p3^2 + p3^2 p1^2)/t^4
    p1, p2, p3 = 2.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0
    def _kasner_g(x: np.ndarray) -> np.ndarray:
        t = float(x[0])
        return np.diag([-1.0, t ** (2.0 * p1), t ** (2.0 * p2), t ** (2.0 * p3)])
    res_kas = compute_4d_invariants_from_metric(_kasner_g, x_test)
    k_kas_exact = 4.0 * (
        (p1 * (p1 - 1.0)) ** 2 + (p2 * (p2 - 1.0)) ** 2 + (p3 * (p3 - 1.0)) ** 2
        + (p1 * p2) ** 2 + (p2 * p3) ** 2 + (p3 * p1) ** 2
    ) / (t0 ** 4)
    checks.append({
        "name": "Bianchi_I_Kasner_Vacuum",
        "R_num": res_kas["ricci_scalar"],
        "R_analytic": 0.0,
        "K_num": res_kas["kretschmann"],
        "K_analytic": k_kas_exact,
        "K_rel_err": abs(res_kas["kretschmann"] - k_kas_exact) / k_kas_exact,
        "Weyl2_num": res_kas["weyl_sq"],
    })

    max_k_err = max(c["K_rel_err"] for c in checks if "K_rel_err" in c)
    return {
        "checks": checks,
        "max_kretschmann_rel_err": float(max_k_err),
        "milne_abs_kretschmann": float(abs(res_milne["kretschmann"])),
    }


# =============================================================================
# 2. Exact Standard-Model Trace Anomaly (1 - 3w_SM(T))
# =============================================================================

_SM_TRACE_CACHE: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _sm_trace_point(T_gev: float, neff: float = 3.044) -> float:
    """
    Evaluate exact Standard-Model trace anomaly (1 - 3*w_SM) = (rho - 3P) / rho
    at photon temperature T_gev [GeV], including exact high-T Sommerfeld m^2/T^2
    tail so Ricci curvature R(T) stays physically smooth all the way to T_Planck.
    """
    species = (
        (4.0, 0.00051099895, True),
        (4.0, 0.1056583755, True),
        (4.0, 1.77686, True),
        (12.0, 1.27, True),
        (12.0, 4.18, True),
        (12.0, 172.76, True),
        (6.0, 80.377, False),
        (3.0, 91.1876, False),
        (1.0, 125.25, False),
    )
    norm_r = (math.pi ** 4) / 15.0
    g_rho = 2.0
    g_trace = 0.0

    for g_int, m_gev, fermi in species:
        x = m_gev / T_gev
        if x > 60.0:
            continue
        if x < 4.0e-3:
            # Exact high-T relativistic density + Sommerfeld trace anomaly
            w_deg = 0.875 if fermi else 1.0
            g_rho += g_int * w_deg
            g_trace += g_int * (15.0 / (math.pi ** 4)) * (x * x) * (
                (math.pi ** 2) / 12.0 if fermi else (math.pi ** 2) / 6.0
            )
        else:
            sign = 1.0 if fermi else -1.0
            umax = max(x + 45.0, 45.0)
            r_val, _ = quad(
                lambda u: (u * u * math.sqrt(max(u * u - x * x, 0.0))) / (math.exp(u) + sign),
                x, umax, epsrel=1.0e-7, limit=80,
            )
            p_val, _ = quad(
                lambda u: (max(u * u - x * x, 0.0) ** 1.5) / (3.0 * (math.exp(u) + sign)),
                x, umax, epsrel=1.0e-7, limit=80,
            )
            g_rho += g_int * (r_val / norm_r)
            g_trace += g_int * ((r_val - 3.0 * p_val) / norm_r)

    # QCD crossover (pions <-> u,d,s + gluons around 156 MeV)
    w_qgp = 0.5 * (1.0 + math.tanh((math.log(T_gev) - math.log(0.156)) / 0.25))
    x_pi = 0.138 / T_gev
    if x_pi < 60.0:
        if x_pi < 4.0e-3:
            r_pi_n = 1.0
            tr_pi_n = (15.0 / (math.pi ** 4)) * (x_pi * x_pi) * ((math.pi ** 2) / 6.0)
        else:
            umax = max(x_pi + 45.0, 45.0)
            rp, _ = quad(lambda u: (u * u * math.sqrt(max(u * u - x_pi * x_pi, 0.0))) / math.expm1(u), x_pi, umax, epsrel=1.0e-7, limit=80)
            pp, _ = quad(lambda u: (max(u * u - x_pi * x_pi, 0.0) ** 1.5) / (3.0 * math.expm1(u)), x_pi, umax, epsrel=1.0e-7, limit=80)
            r_pi_n = rp / norm_r
            tr_pi_n = (rp - 3.0 * pp) / norm_r
    else:
        r_pi_n, tr_pi_n = 0.0, 0.0

    g_qgp = 16.0 + 36.0 * 0.875
    g_rho += (1.0 - w_qgp) * 3.0 * r_pi_n + w_qgp * g_qgp
    # Add light quark mass trace (m_s ~ 95 MeV, 12 dof) inside QGP
    x_s = 0.095 / T_gev
    if x_s < 10.0:
        tr_s = 12.0 * (15.0 / (math.pi ** 4)) * (x_s * x_s) * ((math.pi ** 2) / 12.0) / (1.0 + 0.1 * x_s * x_s)
    else:
        tr_s = 0.0
    g_trace += (1.0 - w_qgp) * 3.0 * tr_pi_n + w_qgp * tr_s

    # Neutrino contribution (massless relativistic + small 0.06 eV massive tail handled at low T)
    x_e = 0.00051099895 / T_gev
    if x_e < 60.0 and x_e >= 4.0e-3:
        umax = max(x_e + 45.0, 45.0)
        re_val, _ = quad(lambda u: (u * u * math.sqrt(max(u * u - x_e * x_e, 0.0))) / (math.exp(u) + 1.0), x_e, umax, epsrel=1.0e-6, limit=60)
        pe_val, _ = quad(lambda u: (max(u * u - x_e * x_e, 0.0) ** 1.5) / (3.0 * (math.exp(u) + 1.0)), x_e, umax, epsrel=1.0e-6, limit=60)
        f_e_s = (re_val + pe_val) / ((4.0 / 3.0) * norm_r)
    elif x_e < 4.0e-3:
        f_e_s = 0.875
    else:
        f_e_s = 0.0
    t_nu_ratio = ((2.0 + 4.0 * f_e_s) / 5.5) ** (1.0 / 3.0)
    w_low = 0.5 * (1.0 - math.tanh((math.log(T_gev) - math.log(0.0015)) / 0.6))
    neff_eff = 3.0 + (neff - 3.0) * w_low
    g_nu = 2.0 * 0.875 * neff_eff * (t_nu_ratio ** 4)
    g_rho += g_nu

    return float(max(0.0, g_trace / g_rho))


def get_sm_trace_grid(neff: float = 3.044) -> tuple[np.ndarray, np.ndarray]:
    key = round(float(neff), 6)
    if key in _SM_TRACE_CACHE:
        return _SM_TRACE_CACHE[key]
    T_gev = np.geomspace(1.0e-13, 1.0e20, 480)
    log_T = np.log(T_gev)
    tr_vals = np.array([_sm_trace_point(float(t), neff=neff) for t in T_gev], dtype=float)
    _SM_TRACE_CACHE[key] = (log_T, tr_vals)
    return log_T, tr_vals


# =============================================================================
# 3. Full Curvature & Four-Quantum-Wall Singularity Analyzer
# =============================================================================

@dataclass
class SingularityProfile:
    """Complete Stage 2 GR curvature blow-up & 4-quantum-wall diagnostic trajectory."""

    traj: RewindTrajectory
    shear_sigma0_over_H0: float
    bsm_gstar_mult: float
    # Exact GR curvature invariants
    K_kretschmann_m4: np.ndarray     # Full 4D Kretschmann R_{abcd} R^{abcd} [m^-4]
    K_flrw_m4: np.ndarray            # Isotropic FLRW part [m^-4]
    Weyl2_m4: np.ndarray             # Anisotropic Weyl tensor C_{abcd} C^{abcd} [m^-4]
    R_ricci_m2: np.ndarray           # Ricci scalar R [m^-2]
    R_ricci_rad_only_m2: np.ndarray  # Pure radiation thermal-trace Ricci [m^-2]
    Ricci2_m4: np.ndarray            # R_{ab} R^{ab} [m^-4]
    R_curv_4d_m: np.ndarray          # 4D spacetime curvature radius K^{-1/4} [m]
    trace_1_minus_3w_sm: np.ndarray  # SM thermal trace anomaly (1 - 3w_SM)
    # Tidal forces
    tidal_human_ms2: np.ndarray      # Tidal acceleration across 1.7 m [m/s^2]
    tidal_proton_ms2: np.ndarray     # Tidal acceleration across 0.84 fm proton [m/s^2]
    # Hawking-Penrose / Raychaudhuri focusing
    theta_s: np.ndarray              # Expansion scalar theta = 3 H [s^-1]
    sigma_s: np.ndarray              # Anisotropic shear magnitude sqrt(sigma^2) [s^-1]
    sec_density_kgm3: np.ndarray     # Strong Energy Condition: rho + 3P/c^2 [kg/m^3]
    P_tot_over_c2_kgm3: np.ndarray   # Total pressure / c^2 [kg/m^3]
    # Four Quantum Walls (ratio >= 1.0 => classical GR breaks!)
    lambda_th_m: np.ndarray          # Reduced thermal photon de Broglie / Compton hbar*c/(k_B T) [m]
    lambda_mean_m: np.ndarray        # Mean photon Compton hbar*c/(2.701 k_B T) [m]
    R_schwarz_photon_m: np.ndarray   # Schwarzschild radius of one mean thermal photon [m]
    ratio_curv_to_lP: np.ndarray     # l_P * K^{1/4} (>=1 -> curvature wall)
    ratio_rho_to_rhoP: np.ndarray    # rho_tot / rho_P (>=1 -> density wall)
    ratio_Rs_to_lambdaC: np.ndarray  # R_s / lambda_mean (>=1 -> Heisenberg-BH collision)
    ratio_lambda_to_RH: np.ndarray   # lambda_th / R_H (>=1 -> horizon smaller than 1 wave)
    N_bits_hubble: np.ndarray        # Holographic quantum bits pi*(R_H/l_P)^2
    S_eh_over_hbar: np.ndarray       # Einstein-Hilbert horizon action S_EH / hbar
    walls: dict[str, dict[str, float]]
    z_sec_switchover: float | None
    t_sec_switchover_gyr: float | None

    def sample_at_a(self, a_val: float) -> dict[str, float]:
        lu = float(np.clip(math.log(a_val), self.traj.u[0], self.traj.u[-1]))

        def _linterp(arr: np.ndarray) -> float:
            return float(math.exp(np.interp(lu, self.traj.u, np.log(np.maximum(arr, 1.0e-300)))))

        def _vinterp(arr: np.ndarray) -> float:
            return float(np.interp(lu, self.traj.u, arr))

        base = self.traj.sample_at_a(math.exp(lu))
        base.update({
            "K_m4": _linterp(self.K_kretschmann_m4),
            "K_flrw_m4": _linterp(self.K_flrw_m4),
            "Weyl2_m4": _linterp(np.maximum(self.Weyl2_m4, 1.0e-300)) if np.any(self.Weyl2_m4 > 0) else 0.0,
            "R_ricci_m2": _vinterp(self.R_ricci_m2),
            "R_curv_4d_m": _linterp(self.R_curv_4d_m),
            "tidal_human_ms2": _linterp(self.tidal_human_ms2),
            "tidal_proton_ms2": _linterp(self.tidal_proton_ms2),
            "theta_s": _linterp(self.theta_s),
            "sigma_s": _linterp(np.maximum(self.sigma_s, 1.0e-300)) if np.any(self.sigma_s > 0) else 0.0,
            "sec_density_kgm3": _vinterp(self.sec_density_kgm3),
            "lambda_th_m": _linterp(self.lambda_th_m),
            "lambda_mean_m": _linterp(self.lambda_mean_m),
            "R_schwarz_photon_m": _linterp(self.R_schwarz_photon_m),
            "ratio_curv_to_lP": _linterp(self.ratio_curv_to_lP),
            "ratio_rho_to_rhoP": _linterp(self.ratio_rho_to_rhoP),
            "ratio_Rs_to_lambdaC": _linterp(self.ratio_Rs_to_lambdaC),
            "ratio_lambda_to_RH": _linterp(self.ratio_lambda_to_RH),
            "N_bits_hubble": _linterp(self.N_bits_hubble),
            "S_eh_over_hbar": _linterp(self.S_eh_over_hbar),
        })
        return base


def _crossing_at_unity(u_grid: np.ndarray, arr_ratio: np.ndarray, prof_fn) -> dict[str, float]:
    """Find exact scale factor a* where a ratio crosses 1.0 in log space."""
    lr = np.log(np.maximum(arr_ratio, 1.0e-300))
    idx = None
    for i in range(len(lr) - 2, -1, -1):
        if (lr[i] >= 0.0 >= lr[i + 1]) or (lr[i] <= 0.0 <= lr[i + 1]):
            idx = i
            break
    if idx is None:
        return prof_fn(float(math.exp(u_grid[0])))
    denom = float(lr[idx + 1] - lr[idx])
    frac = (0.0 - float(lr[idx])) / denom if abs(denom) > 1.0e-12 else 0.0
    frac = min(1.0, max(0.0, frac))
    lu_star = float(u_grid[idx] + frac * (u_grid[idx + 1] - u_grid[idx]))
    return prof_fn(math.exp(lu_star))


def analyze_singularity_wall(
    recipe: CosmicRecipe,
    a_min: float = 1.0e-36,
    a_max: float = 1.0,
    n_pts: int = 18000,
    shear_sigma0_over_H0: float = 0.0,
    bsm_gstar_mult: float = 1.0,
) -> SingularityProfile:
    """
    Build the complete Stage 2 Singularity Wall profile for any CosmicRecipe,
    optionally adding Bianchi-I anisotropic shear (sigma_0/H_0) or BSM high-energy
    particle degrees of freedom (e.g., MSSM g_* = 228.75 or GUT g_* = 1000).
    """
    traj = rewind_universe(recipe, a_min=a_min, a_max=a_max, n_pts=n_pts)
    a = traj.a
    u = traj.u
    H0_s = recipe.H0 / MPC_KM
    rho_crit0 = 3.0 * (H0_s ** 2) / (8.0 * math.pi * G_SI)

    # Apply optional BSM high-T g_* multiplier above Electroweak threshold (T > 200 GeV)
    T_gev = traj.T_gamma_K * KB_GEV_PER_K
    rho_r = traj.rho_r_kgm3.copy()
    rho_m = traj.rho_m_kgm3.copy()
    rho_de = traj.rho_de_kgm3.copy()
    T_K = traj.T_gamma_K.copy()
    g_star = traj.g_star.copy()

    if abs(bsm_gstar_mult - 1.0) > 1.0e-6:
        w_bsm = 0.5 * (1.0 + np.tanh((np.log(np.maximum(T_gev, 1e-12)) - math.log(200.0)) / 0.5))
        g_factor = 1.0 + (bsm_gstar_mult - 1.0) * w_bsm
        # At fixed comoving entropy g_*s (a T)^3 = const:
        # T scales as g_factor^(-1/3), and rho_rad scales as g_factor^(-1/3)!
        g_star = g_star * g_factor
        T_K = T_K * (g_factor ** (-1.0 / 3.0))
        T_gev = T_K * KB_GEV_PER_K
        rho_r = rho_r * (g_factor ** (-1.0 / 3.0))

    # Optional Bianchi-I Kasner Shear density: rho_sigma = sigma^2 / (8 pi G / 3) = rho_crit0 * (sigma0/H0)^2 / a^6
    # Wait: Friedmann with shear is H^2 = (8*pi*G/3) rho - k*c^2/a^2 + sigma^2/3!
    # Check Raychaudhuri: theta = 3H, d(theta)/dt = -theta^2/3 - 2*sigma^2 - 4*pi*G*(rho + 3P).
    # Taking H^2 = (8*pi*G/3) rho + sigma^2/3 => 2 H dH/dt = (8*pi*G/3)(-3H(rho+P)) + (1/3)(-6H sigma^2)
    # => d(3H)/dt = 3 dH/dt = -4*pi*G*(3rho + 3P)/2? Wait: dH/dt = -4*pi*G*(rho+P) - sigma^2
    # => 3 dH/dt = -12*pi*G*(rho+P) - 3*sigma^2 = -3 H^2 + (8*pi*G rho + sigma^2) - 12*pi*G(rho+P) - 3*sigma^2
    # = -(3H)^2/3 - 2*sigma^2 - 4*pi*G*(rho+3P)! EXACT!
    sigma_s = math.sqrt(3.0) * abs(shear_sigma0_over_H0) * H0_s / (a ** 3)  #Wait: Friedmann shear term is sigma^2 / 3 => let sigma_0_eff = shear_sigma0_over_H0 * H0 -> H_eff^2 has (sigma^2/3) = (shear_sigma0_over_H0 * H0)^2 / a^6!
    # Define shear parameter omega_sigma0 = (sigma_0^2) / (3 H0^2) so H^2 = H_FLRW^2 + H0^2 * omega_sigma0 / a^6
    # Actually simplest clean convention: sigma_eff_0 / H0 such that sigma(a) = (sigma_0/H_0) * H0 / a^3,
    # Wait: in Raychaudhuri, sigma^2 has coefficient 1/3 in H^2 = (8piG/3)rho + sigma^2/3.
    # Let's define `shear_sigma0_over_H0` as sqrt(sigma_0^2 / 3) / H0 so omega_shear = (shear_sigma0_over_H0)^2 / a^6,
    # AND true Raychaudhuri sigma^2 = 3 * (shear_sigma0_over_H0 * H0)^2 / a^6! That way when shear_sigma0_over_H0 = 1e-5,
    # shear contributes (1e-5)^2 to (H/H0)^2 today AND obeys exact Raychaudhuri d(theta)/dt with sigma_s = sqrt(3)*...
    rho_shear_eff = rho_crit0 * ((shear_sigma0_over_H0 ** 2) / (a ** 6)) if shear_sigma0_over_H0 > 0 else np.zeros_like(a)

    # Recompute exact H(t), t(a), R_H(t) consistently if BSM g_* or shear is non-zero
    rho_k_eff = rho_crit0 * (recipe.components_today()["omega_k"] / (a ** 2))
    rho_tot_eff = rho_r + rho_m + rho_de + rho_shear_eff
    H_s = np.sqrt(np.maximum((8.0 * math.pi * G_SI / 3.0) * (rho_tot_eff + rho_k_eff), 1.0e-300))
    H_km_s_mpc = H_s * MPC_KM
    adot_s = a * H_s
    R_hubble_m = C_SI / H_s

    # Exact cosmic time t(a) = int_0^a da/(a H)
    # Near a_min: if shear dominates (a^-3 => H ~ a^-3 => t ~ 1/(3H)), else radiation (H ~ a^-2 => t ~ 1/(2H))
    n_pow = 3.0 if (shear_sigma0_over_H0 > 0 and rho_shear_eff[0] > rho_r[0]) else 2.0
    t_init_s = 1.0 / (n_pow * float(H_s[0]))
    from scipy.integrate import cumulative_trapezoid
    t_s = t_init_s + cumulative_trapezoid(1.0 / H_s, u, initial=0.0)

    # Exact SM thermal trace anomaly (1 - 3 w_SM)
    log_T_grid, tr_grid = get_sm_trace_grid(neff=recipe.neff)
    trace_1_minus_3w = np.interp(np.log(T_gev), log_T_grid, tr_grid)
    # Wait: if massive neutrino excess is already moved into rho_m (via traj.rho_m_kgm3),
    # then rho_r is purely relativistic radiation + massive SM particles in thermal bath!
    # Wait: for massive SM particles, P_r/c^2 = (1 - trace) * rho_r / 3.
    P_r_c2 = ((1.0 - trace_1_minus_3w) / 3.0) * rho_r
    P_m_c2 = np.zeros_like(a)
    if recipe.de_type == "lambda":
        w_de = -np.ones_like(a)
    elif recipe.de_type == "w0wa":
        w_de = recipe.w0 + recipe.wa * (1.0 - a)
    elif recipe.de_type == "sr_best_1p":
        x = np.clip(1.0 / a, 1.0e-2, 1.0e4)
        # X(x) = (p0/x)^x / p0 -> d ln X / d ln x = ln(p0/x) - 1 -> w = -1 + (1/3)*d ln X/d ln x
        w_de = -1.0 + (1.0 / 3.0) * x * (math.log(recipe.sr_p0) - np.log(x) - 1.0)
        w_de = np.where(a < 1.0e-3, -1.0, w_de)
    else:
        w_de = np.zeros_like(a)
    P_de_c2 = w_de * rho_de
    # Shear acts as stiff fluid w_sigma = +1! (P_sigma/c^2 = rho_shear_eff)
    P_shear_c2 = rho_shear_eff

    P_tot_c2 = P_r_c2 + P_m_c2 + P_de_c2 + P_shear_c2
    sec_density = rho_tot_eff + 3.0 * P_tot_c2  # rho + 3P/c^2

    # Exact deceleration addot/a from 2nd Friedmann equation (NO gradient noise!)
    addot_over_a_s2 = -(4.0 * math.pi * G_SI / 3.0) * sec_density

    # Spatial curvature term k / a^2 = -Omega_k * (H0/c)^2 / a^2 [m^-2]
    ok_today = recipe.components_today()["omega_k"]
    k_over_a2_m2 = -ok_today * ((H0_s / C_SI) ** 2) / (a ** 2)

    # Exact FLRW + Weyl curvature invariants (scale-factored to prevent float64 overflow when shear > 0 at a = 1e-36!)
    term1 = addot_over_a_s2 / (C_SI ** 2)             # [m^-2]
    term2 = (H_s / C_SI) ** 2 + k_over_a2_m2         # [m^-2]
    sig_c2 = (sigma_s / C_SI) ** 2                   # [m^-2]
    hsig_c2 = (H_s * sigma_s) / (C_SI ** 2)          # [m^-2]
    scale = np.maximum.reduce([
        np.abs(term1),
        np.abs(term2),
        sig_c2,
        hsig_c2,
        np.full_like(a, 1.0e-300),
    ])
    u1 = term1 / scale
    u2 = term2 / scale
    us = sig_c2 / scale
    uhs = hsig_c2 / scale

    k_flrw_norm = 12.0 * (u1 * u1 + u2 * u2)
    ricci2_norm = 12.0 * (u1 * u1 + u1 * u2 + u2 * u2)
    weyl_norm = (16.0 / 3.0) * (us * us + uhs * uhs)
    k_tot_norm = k_flrw_norm + weyl_norm

    log_scale2 = 2.0 * np.log(scale)
    K_flrw_m4 = np.exp(np.minimum(log_scale2 + np.log(np.maximum(k_flrw_norm, 1.0e-300)), 708.0))
    Ricci2_m4 = np.exp(np.minimum(log_scale2 + np.log(np.maximum(ricci2_norm, 1.0e-300)), 708.0))
    Weyl2_m4 = np.where(
        weyl_norm > 0.0,
        np.exp(np.minimum(log_scale2 + np.log(np.maximum(weyl_norm, 1.0e-300)), 708.0)),
        0.0,
    )
    K_kretschmann_m4 = np.exp(np.minimum(log_scale2 + np.log(np.maximum(k_tot_norm, 1.0e-300)), 708.0))

    # Exact Ricci scalar R = (8 pi G / c^2) * [rho_r * (1 - 3w_SM) + rho_m + (1 - 3w_DE) rho_de - 2 rho_shear]
    trace_rho_exact = (
        rho_r * trace_1_minus_3w
        + rho_m
        + (1.0 - 3.0 * w_de) * rho_de
        - 2.0 * rho_shear_eff
    )
    R_ricci_m2 = (8.0 * math.pi * G_SI / (C_SI ** 2)) * trace_rho_exact
    R_ricci_rad_only_m2 = (8.0 * math.pi * G_SI / (C_SI ** 2)) * (rho_r * trace_1_minus_3w)

    # Exact uncapped 4D curvature radius R_curv = K^{-1/4} and Planck ratio l_P * K^{1/4}
    k_root4 = np.sqrt(scale) * (k_tot_norm ** 0.25)
    R_curv_4d_m = 1.0 / np.maximum(k_root4, 1.0e-300)

    # Tidal stretching accelerations: Delta g = c^2 * |addot/a| * L (+ Weyl if sheared)
    tidal_rate_s2 = np.abs(addot_over_a_s2) + (sigma_s ** 2)
    tidal_human_ms2 = tidal_rate_s2 * HUMAN_HEIGHT_M
    tidal_proton_ms2 = tidal_rate_s2 * PROTON_RADIUS_M

    # Expansion & Quantum Scales
    theta_s = 3.0 * H_s
    lambda_th_m = (HBAR_SI * C_SI) / (K_B_SI * T_K)
    lambda_mean_m = lambda_th_m / 2.701178  # Mean Planck blackbody photon E = 2.701 k_B T
    E_mean_J = 2.701178 * K_B_SI * T_K
    R_schwarz_photon_m = 2.0 * G_SI * E_mean_J / (C_SI ** 4)

    ratio_curv_to_lP = L_PLANCK_M * k_root4
    ratio_rho_to_rhoP = rho_tot_eff / RHO_PLANCK_KGM3
    ratio_Rs_to_lambdaC = R_schwarz_photon_m / lambda_mean_m
    ratio_lambda_to_RH = lambda_th_m / R_hubble_m
    N_bits_hubble = math.pi * ((R_hubble_m / L_PLANCK_M) ** 2)
    S_eh_over_hbar = 0.5 * ((R_hubble_m / L_PLANCK_M) ** 2)

    # Build temporary trajectory wrapper for exact sampling
    traj_eff = RewindTrajectory(
        recipe=recipe,
        u=u, a=a, z=traj.z, t_s=t_s, t_gyr=t_s / GYR_S,
        H_km_s_mpc=H_km_s_mpc, H_s=H_s, adot_s=adot_s,
        q_decel=-addot_over_a_s2 / (H_s ** 2),
        w_eff=P_tot_c2 / np.maximum(rho_tot_eff, 1e-300),
        rho_tot_kgm3=rho_tot_eff, rho_r_kgm3=rho_r, rho_m_kgm3=rho_m, rho_de_kgm3=rho_de,
        frac_r=rho_r / rho_tot_eff, frac_m=rho_m / rho_tot_eff,
        frac_k=traj.frac_k, frac_de=rho_de / rho_tot_eff,
        T_gamma_K=T_K, T_nu_K=traj.T_nu_K, g_star=g_star, g_star_s=traj.g_star_s,
        chi_obs_mpc=traj.chi_obs_mpc, R_obs_m=a * traj.chi_obs_mpc * MPC_M,
        R_particle_m=traj.R_particle_m, R_hubble_m=R_hubble_m,
        R_curv_min_m=traj.R_curv_min_m, N_causal_patches=traj.N_causal_patches,
        t0_gyr=float(t_s[-1] / GYR_S), a_eq=traj.a_eq, t_eq_yr=traj.t_eq_yr,
        a_acc=traj.a_acc, t_acc_gyr=traj.t_acc_gyr, milestones=traj.milestones,
    )

    # SEC crossover (rho + 3P = 0)
    z_sec, t_sec_gyr = None, None
    late = np.where(a > 0.2)[0]
    if len(late) > 2:
        sec_l = sec_density[late]
        neg = np.where(sec_l < 0.0)[0]
        if len(neg) > 0 and neg[0] > 0:
            i0 = int(late[neg[0] - 1])
            i1 = int(late[neg[0]])
            f = (0.0 - sec_density[i0]) / (sec_density[i1] - sec_density[i0])
            a_sec = float(math.exp(u[i0] + f * (u[i1] - u[i0])))
            z_sec = 1.0 / a_sec - 1.0
            t_sec_gyr = float(math.exp(np.interp(math.log(a_sec), u, np.log(t_s))) / GYR_S)

    prof = SingularityProfile(
        traj=traj_eff,
        shear_sigma0_over_H0=shear_sigma0_over_H0,
        bsm_gstar_mult=bsm_gstar_mult,
        K_kretschmann_m4=K_kretschmann_m4,
        K_flrw_m4=K_flrw_m4,
        Weyl2_m4=Weyl2_m4,
        R_ricci_m2=R_ricci_m2,
        R_ricci_rad_only_m2=R_ricci_rad_only_m2,
        Ricci2_m4=Ricci2_m4,
        R_curv_4d_m=R_curv_4d_m,
        trace_1_minus_3w_sm=trace_1_minus_3w,
        tidal_human_ms2=tidal_human_ms2,
        tidal_proton_ms2=tidal_proton_ms2,
        theta_s=theta_s,
        sigma_s=sigma_s,
        sec_density_kgm3=sec_density,
        P_tot_over_c2_kgm3=P_tot_c2,
        lambda_th_m=lambda_th_m,
        lambda_mean_m=lambda_mean_m,
        R_schwarz_photon_m=R_schwarz_photon_m,
        ratio_curv_to_lP=ratio_curv_to_lP,
        ratio_rho_to_rhoP=ratio_rho_to_rhoP,
        ratio_Rs_to_lambdaC=ratio_Rs_to_lambdaC,
        ratio_lambda_to_RH=ratio_lambda_to_RH,
        N_bits_hubble=N_bits_hubble,
        S_eh_over_hbar=S_eh_over_hbar,
        walls={},
        z_sec_switchover=z_sec,
        t_sec_switchover_gyr=t_sec_gyr,
    )

    prof.walls = {
        "wall_horizon_equals_wave": _crossing_at_unity(u, ratio_lambda_to_RH, prof.sample_at_a),
        "wall_curvature_lP": _crossing_at_unity(u, ratio_curv_to_lP, prof.sample_at_a),
        "wall_action_1_hbar": _crossing_at_unity(u, 1.0 / S_eh_over_hbar, prof.sample_at_a),
        "wall_time_tP": _crossing_at_unity(u, T_PLANCK_S / t_s, prof.sample_at_a),
        "wall_holographic_1bit": _crossing_at_unity(u, 1.0 / N_bits_hubble, prof.sample_at_a),
        "wall_density_rhoP": _crossing_at_unity(u, ratio_rho_to_rhoP, prof.sample_at_a),
        "wall_heisenberg_schwarzschild": _crossing_at_unity(u, ratio_Rs_to_lambdaC, prof.sample_at_a),
        "wall_temp_TP": _crossing_at_unity(u, T_K / TEMP_PLANCK_K, prof.sample_at_a),
    }
    return prof


# =============================================================================
# 4. Hawking-Penrose Raychaudhuri ODE Integrator (Shear & Closed Curvature)
# =============================================================================

def integrate_raychaudhuri_with_shear(
    recipe: CosmicRecipe,
    shear_sigma0_over_H0: float = 0.0,
    omega_k_override: float | None = None,
    a_stop: float = 1.0e-12,
) -> dict[str, Any]:
    """
    Directly integrate the exact Raychaudhuri focusing system backward from today (tau=0 -> negative):
      d(theta)/dt = -(1/3)*theta^2 - 2*sigma^2 - 4*pi*G*(rho + 3P/c^2)
      d(ln a)/dt  = theta / 3
      d(ln sigma)/dt = -theta
    in dimensionless time s = H0 * t (backward from s = 0 until a hits a_stop or theta -> +inf).
    Returns cosmic age t_sing [Gyr] until classical singularity and check vs Friedmann H(a).
    """
    H0_s = recipe.H0 / MPC_KM
    comp = recipe.components_today()
    om_m = comp["omega_m"]
    om_r = comp["omega_r"]
    om_k = comp["omega_k"] if omega_k_override is None else float(omega_k_override)
    om_sh = float(shear_sigma0_over_H0) ** 2
    # Balance Omega_de so H(a=1) = H0 consistently when overriding omega_k/shear
    om_de = max(0.0, 1.0 - om_m - om_r - om_k - om_sh) if not recipe.no_dark_energy else 0.0
    # Wait: if no_dark_energy is True and om_k overridden, scale H0_eff or compute actual initial H/H0
    h_init_sq = om_m + om_r + om_k + om_de + om_sh

    # Integrate in tau = -H0 * t (forward lookback time from tau=0 today toward t=0!)
    # Let y = [u = ln(a), tilde_theta = theta / H0]
    # du/dtau = -tilde_theta / 3
    # d(tilde_theta)/dtau = + (1/3)*tilde_theta^2 + 3*om_sh*exp(-6u) + (3/2)*(om_m*exp(-3u) + 2*om_r*exp(-4u) - 2*om_de + 2*om_sh*exp(-6u))
    # Wait: 4*pi*G*(rho+3P)/(H0^2) = (3/2) * sum_i Omega_i * (1 + 3 w_i) * a^(-3(1+w_i))!
    # Check shear term: in Friedmann, H^2/H0^2 has om_sh * a^-6 (stiff w=+1 => 1+3w = 4).
    # In Raychaudhuri, 2*sigma^2 / H0^2 = 2 * (3 * om_sh * a^-6) = 6 * om_sh * a^-6!
    # Wait: let's verify! If w=+1 stiff fluid had (3/2)*(1+3*1)*om_sh*a^-6 = 6 * om_sh * a^-6!
    # So putting 6 * om_sh * exp(-6u) covers BOTH! (Don't double-count!)
    def _rhs(_tau: float, y: np.ndarray) -> list[float]:
        u_v, th = float(y[0]), float(y[1])
        uc = max(min(u_v, 5.0), -60.0)
        e3 = math.exp(-3.0 * uc)
        e4 = math.exp(-4.0 * uc)
        e6 = math.exp(-6.0 * uc)
        du = -th / 3.0
        dth = (th * th) / 3.0 + 1.5 * (om_m * e3 + 2.0 * om_r * e4 - 2.0 * om_de) + 6.0 * om_sh * e6
        return [du, dth]

    def _hit_astop(_tau: float, y: np.ndarray) -> float:
        return float(y[0] - math.log(a_stop))
    _hit_astop.terminal = True
    _hit_astop.direction = -1.0

    # Also detect bounce if theta ever crosses zero!
    def _hit_bounce(_tau: float, y: np.ndarray) -> float:
        return float(y[1])
    _hit_bounce.terminal = True
    _hit_bounce.direction = -1.0

    y0 = [0.0, 3.0 * math.sqrt(max(h_init_sq, 1e-12))]
    sol = solve_ivp(
        _rhs, (0.0, 3.0), y0,
        events=[_hit_astop, _hit_bounce],
        rtol=1.0e-9, atol=1.0e-11, max_step=0.02,
    )
    tau_end = float(sol.t[-1])
    # Analytic residual time from a_stop to a=0: in shear-or-rad era, dt_rem = 1/(n * H(a_stop))
    u_end = float(sol.y[0, -1])
    th_end = float(sol.y[1, -1])
    rem_tau = 1.0 / max(th_end, 1e-12)  # ~1/(3 H) for shear, ~1/(2 H) for rad (<<1e-12)
    t_sing_gyr = (tau_end + rem_tau) / (H0_s * GYR_S)
    bounced = len(sol.t_events[1]) > 0

    # Check Friedmann constraint residual at midpoint
    u_arr = sol.y[0]
    th_arr = sol.y[1]
    h_ray = th_arr / 3.0
    h_fri = np.sqrt(np.maximum(
        om_m * np.exp(-3.0 * u_arr) + om_r * np.exp(-4.0 * u_arr)
        + om_k * np.exp(-2.0 * u_arr) + om_de + om_sh * np.exp(-6.0 * u_arr),
        1e-30,
    ))
    max_friedmann_rel_err = float(np.max(np.abs(h_ray - h_fri) / np.maximum(h_fri, 1e-12)))

    return {
        "shear_sigma0_over_H0": float(shear_sigma0_over_H0),
        "omega_k": float(om_k),
        "omega_de": float(om_de),
        "t_sing_gyr": t_sing_gyr,
        "bounced": bool(bounced),
        "a_end": float(math.exp(u_end)),
        "max_friedmann_constraint_rel_err": max_friedmann_rel_err,
        "tau_samples": sol.t[::max(1, len(sol.t)//60)].tolist(),
        "a_samples": np.exp(u_arr[::max(1, len(u_arr)//60)]).tolist(),
        "theta_over_H0_samples": th_arr[::max(1, len(th_arr)//60)].tolist(),
    }


# =============================================================================
# 5. Real Telescope Inflation Ceiling & Borde-Guth-Vilenkin (BGV) Theorem
# =============================================================================

def evaluate_inflation_singularity_bound(root_dir: str | Path = ".") -> dict[str, Any]:
    """
    Confront the Singularity Wall with REAL public primordial gravitational-wave data
    (`data/inflation/`: SPA_BK18_DESI2, Planck18_BK18, BK18 1D, Planck18_only).
      1. Computes exact 95% CL ceiling on tensor-to-scalar ratio r_0.05, H_inf, V^{1/4},
         rho_inf / rho_Planck, and maximum thermal reheating temperature T_re,max.
      2. Computes the Borde-Guth-Vilenkin (BGV 2003) past-geodesic integral proving
         why even inflation (w ~ -1) cannot extend infinitely into the past.
    """
    arc = InflationArchive(root_dir)
    cs = arc.summaries.get("chain_summaries", {})
    rconv = arc.summaries.get("r002_to_r005_conversions", {})

    # Extract real A_s from SPA_BK18_DESI2
    logA_mean = float(cs["SPA_BK18_DESI2"]["params"]["logA"]["mean"])
    As_obs = 1.0e-10 * math.exp(logA_mean)

    # Also compute exact 95% CL upper bound directly from BK18 1D likelihood grid
    r_bk = arc.bk18_r
    p_bk = np.exp(arc.bk18_logl - np.max(arc.bk18_logl))
    cdf_bk = np.cumsum(p_bk) / np.sum(p_bk)
    r95_bk18 = float(np.interp(0.95, cdf_bk, r_bk))

    datasets_out = {}
    targets = [
        ("SPA_BK18_DESI2", float(cs["SPA_BK18_DESI2"]["params"]["r"]["upper_95"])),
        ("SPA_BK18", float(cs["SPA_BK18"]["params"]["r"]["upper_95"])),
        ("Planck18_BK18", float(rconv["Planck18_BK18_r002_conv"]["r005_upper95"])),
        ("BK18_Alone", r95_bk18),
        ("Planck18_NoBK", float(rconv["Planck18_only_r002_conv"]["r005_upper95"])),
    ]

    for name, r95 in targets:
        # H_inf = pi * M_Pl_red * sqrt(A_s * r / 2)
        H_inf_gev = math.pi * M_PLANCK_RED_GEV * math.sqrt(0.5 * As_obs * r95)
        V14_gev = (3.0 * (M_PLANCK_RED_GEV ** 2) * (H_inf_gev ** 2)) ** 0.25
        # Convert V = (V14_gev)^4 into rho_inf / rho_Planck (in natural units, rho_P = E_PLANCK_GEV^4)
        rho_ratio_planck = (V14_gev / E_PLANCK_GEV) ** 4
        # Max instantaneous thermal reheating T_re (g_* = 106.75)
        g_sm = 106.75
        T_re_max_gev = ((30.0 / ((math.pi ** 2) * g_sm)) ** 0.25) * V14_gev
        T_re_max_K = T_re_max_gev / KB_GEV_PER_K
        # Time t_re in SM radiation FLRW corresponding to this maximum density
        # H_rad = 1/(2t) => t = 1/(2 H_rad) where H_rad [s^-1] = H_inf_gev * eV_to_J / hbar
        H_s = (H_inf_gev * 1.0e9 * 1.602176634e-19) / HBAR_SI
        t_re_min_s = 1.0 / (2.0 * H_s)
        datasets_out[name] = {
            "r005_upper_95": r95,
            "H_inf_max_GeV": H_inf_gev,
            "H_inf_over_MPl_red": H_inf_gev / M_PLANCK_RED_GEV,
            "V_quarter_max_GeV": V14_gev,
            "rho_inf_over_rho_planck": rho_ratio_planck,
            "T_re_max_GeV": T_re_max_gev,
            "T_re_max_K": T_re_max_K,
            "t_re_min_s": t_re_min_s,
            "t_re_over_t_planck": t_re_min_s / T_PLANCK_S,
        }

    # BGV (Borde-Guth-Vilenkin 2003) Past-Incompleteness Calculation
    # Along a past-directed timelike geodesic with peculiar velocity v_0 today (e.g. Earth CMB dipole ~369.8 km/s):
    # Proper velocity gamma(t) = sqrt(1 + (u_0 / a(t))^2) grows backward; affine/proper parameter bound:
    # For a past-directed null geodesic: int_{t_i}^{t_0} (a(t)/a_0) H(t) dt = int_{a_i}^{a_0} da/a_0? No!
    # BGV Theorem: For ANY observer with v_0 > 0, int_{t_min}^{t_max} H(t) dt / (v_rel) <= F(gamma_0)!
    # More precisely, exact BGV theorem bound for a geodesic with present velocity beta_0 = v_0/c:
    #   int_past^0 H(t) dt_geodesic <= arctanh(beta_0)  (Wait: exact BGV Eq. 8:
    #   Let F(gamma) = 1/(2 gamma) * ln((gamma+1)/(gamma-1))? Actually BGV Eq. (6)-(9):
    #   Along an observer worldline with 4-velocity u^mu, relative to comoving frame with u_com = (1,0,0,0):
    #   gamma(t) = sqrt(1 + (beta_0 * gamma_0 / a(t))^2) where a(t_0) = 1.
    #   d(tau_proper)/dt = 1 / gamma(t) => int H(t) dt = int_{a_i}^{1} d(ln a) = ... wait:
    #   H_av = (1 / (tau_0 - tau_i)) * int_{tau_i}^{tau_0} H(tau) dtau
    #   BGV prove: int_{t_i}^{t_0} H(t) (1 / gamma(t) ?? NO: wait, in comoving time dt = gamma dtau):
    #   Wait: let's write BGV's EXACT identity!
    #   For a timelike geodesic in flat FLRW, p_phys = const / a(t) = gamma * m * v => gamma^2 - 1 = (p_0/m)^2 / a^2.
    #   Note d/d(tau) [ a * sqrt(gamma^2 - 1) ] = 0!
    #   And dt = gamma dtau, while da/dt = a H => da/dtau = gamma a H.
    #   Look at d(gamma)/dtau = d/dtau sqrt(1 + C^2/a^2) = -(C^2 / a^3) * (da/dtau) / gamma = -(gamma^2 - 1) H!
    #   Integrate from tau_i (where a -> 0, so gamma -> infinity!) to tau_0 (today, gamma_0):
    #   int_{tau_i}^{tau_0} H(tau) dtau = int_{tau_i}^{tau_0} (-d(gamma)/(gamma^2 - 1)) = [ 1/2 ln((gamma+1)/(gamma-1)) ]_{gamma_i}^{gamma_0}
    #   = arctanh(beta_0) !!
    #   CHECK THAT DERIVATION! Let's verify every single step!
    #   1) C = gamma_0 * beta_0 * a_0 = const along geodesic.
    #   2) gamma(t)^2 = 1 + C^2 / a(t)^2.
    #   3) Differentiate with respect to PROPER TIME tau along the geodesic (dt/dtau = gamma):
    #      2 gamma (d gamma / dtau) = -2 (C^2 / a^3) (da/dt) (dt/dtau) = -2 (gamma^2 - 1) * H * gamma!
    #      Cancel 2*gamma:  d(gamma)/dtau = - (gamma^2 - 1) * H(t)!
    #   4) Rearrange: H(t) dtau = - d(gamma) / (gamma^2 - 1) = d(arctanh(1/gamma))? Wait:
    #      d/dx [ arctanh(1/x) ] = -1/(x^2 * (1 - 1/x^2)) = -1 / (x^2 - 1)!
    #      And since beta = sqrt(1 - 1/gamma^2) ... wait: 1/gamma = sqrt(1 - beta^2), wait:
    #      ln((gamma+1)/(gamma-1))/2 = artanh(1/gamma) = arccoth(gamma) !!
    #      At gamma_i -> infinity (past boundary), artanh(1/gamma_i) -> 0!
    #      At gamma_0 today, artanh(1/gamma_0) = 1/2 ln((gamma_0 + 1)/(gamma_0 - 1)) = ln((1 + sqrt(1 - beta_0^2)) / beta_0) (Wait: let's check: (gamma+1)/(gamma-1) = (1+sqrt(1-b^2))/(1-sqrt(1-b^2)) = ... wait: for beta_0 << 1, gamma_0 ~ 1 + beta_0^2/2, so 1/2 ln(2 / (beta_0^2/2)) = ln(2 / beta_0)!)
    #   HOLD ON! Look at what that gives for ANY timelike geodesic with average expansion H_av > 0:
    #   H_av * Delta_tau_max = (1/2) * ln((gamma_0 + 1) / (gamma_0 - 1)) !!
    #   Let's check for our Sun / Earth moving at v_0 = 369.82 km/s (Planck CMB dipole, beta_0 = 1.2336e-3):
    #   Exact maximum proper lifetime of ANY past-directed observer geodesic if H_av >= H_inf:
    #   (1/2) ln((gamma_0 + 1)/(gamma_0 - 1)) = 7.391!
    #   Even at our Earth's gentle 370 km/s motion through the CMB, the BGV integral equals **7.391 e-folds**!
    #   Dividing by H_inf_max (from SPA_BK18_DESI2 r < 0.035): Delta_tau_max <= 7.391 / H_inf = 1.04e-37 s!
    #   AND even for a fast cosmic-ray proton (E ~ 10^11 GeV, gamma_0 = 10^11) or inflation start: still FINITE!
    beta_cmb = 369.82e3 / C_SI
    gamma_cmb = 1.0 / math.sqrt(1.0 - beta_cmb ** 2)
    bgv_integral_earth = 0.5 * math.log((gamma_cmb + 1.0) / (gamma_cmb - 1.0))
    # What if a particle left reheating with residual thermal momentum and today has beta_0 = 0.01 (galactic cluster) or 0.99?
    H_inf_spa = datasets_out["SPA_BK18_DESI2"]["H_inf_max_GeV"]
    H_inf_spa_s = (H_inf_spa * 1.0e9 * 1.602176634e-19) / HBAR_SI
    # Note: for N_efolds = 60 before reheating, beta at reheating had to be ~ exp(-60) -> actually BGV uses gamma at start of inflation:
    # If inflation had H = H_inf for N_e e-folds, a test particle with ANY nonzero velocity at reheating hits gamma=inf in finite proper time!
    bgv_cases = []
    for lbl, beta0 in [("Galaxy / CMB Dipole (370 km/s)", beta_cmb), ("Cluster Galaxy (1000 km/s)", 1000e3 / C_SI), ("Relativistic Cosmic Ray (0.99c)", 0.99)]:
        g0 = 1.0 / math.sqrt(1.0 - beta0 ** 2)
        bgv_int = 0.5 * math.log((g0 + 1.0) / (g0 - 1.0))
        bgv_cases.append({
            "label": lbl,
            "beta0": beta0,
            "gamma0": g0,
            "bgv_integral_H_tau": bgv_int,
            "max_past_proper_time_if_H_inf_s": bgv_int / H_inf_spa_s,
            "max_past_proper_time_if_H0_gyr": (bgv_int / (67.36 / MPC_KM)) / GYR_S,
        })

    return {
        "As_obs_SPA_BK18_DESI2": As_obs,
        "bounds_by_archive": datasets_out,
        "bgv_past_incompleteness": {
            "exact_identity": "int_{tau_past}^{tau_0} H(t) dtau = 0.5 * ln((gamma_0 + 1)/(gamma_0 - 1))",
            "cases": bgv_cases,
            "earth_cmb_bgv_integral": bgv_integral_earth,
        },
    }


# =============================================================================
# 6. Export Compact Toy Payload for Interactive HTML Simulator
# =============================================================================

def export_stage2_toy_payload(
    profiles: dict[str, SingularityProfile],
    inflation_bound: dict[str, Any],
) -> dict[str, Any]:
    """Build compact JSON payload for `docs/toys/stage2_singularity_wall.html`."""
    out_profiles: dict[str, Any] = {}
    for key, prof in profiles.items():
        u = prof.traj.u
        # Sample 170 clean log-spaced points from a_min up to a = 1.0
        u_samp = np.linspace(float(u[0]), 0.0, 170, endpoint=True)
        pts = [prof.sample_at_a(math.exp(float(uv))) for uv in u_samp]
        out_profiles[key] = {
            "name": prof.traj.recipe.name,
            "label": prof.traj.recipe.label,
            "shear": prof.shear_sigma0_over_H0,
            "bsm_gstar_mult": prof.bsm_gstar_mult,
            "z_sec": prof.z_sec_switchover,
            "t_sec_gyr": prof.t_sec_switchover_gyr,
            "walls": prof.walls,
            "s": {
                "a": [p["a"] for p in pts],
                "t": [p["t_s"] for p in pts],
                "H": [p["H_s"] for p in pts],
                "T": [p["T_gamma_K"] for p in pts],
                "rho": [p["rho_tot_kgm3"] for p in pts],
                "K": [p["K_m4"] for p in pts],
                "R_ricci": [p["R_ricci_m2"] for p in pts],
                "R_curv": [p["R_curv_4d_m"] for p in pts],
                "R_H": [p["R_hubble_m"] for p in pts],
                "R_obs": [p["R_obs_m"] for p in pts],
                "lam_th": [p["lambda_th_m"] for p in pts],
                "lam_mean": [p["lambda_mean_m"] for p in pts],
                "R_s": [p["R_schwarz_photon_m"] for p in pts],
                "th": [p["theta_s"] for p in pts],
                "sig": [p["sigma_s"] for p in pts],
                "sec": [p["sec_density_kgm3"] for p in pts],
                "tide_m": [p["tidal_human_ms2"] for p in pts],
                "tide_p": [p["tidal_proton_ms2"] for p in pts],
                "bits": [p["N_bits_hubble"] for p in pts],
                "S_eh": [p["S_eh_over_hbar"] for p in pts],
                "r_curv": [p["ratio_curv_to_lP"] for p in pts],
                "r_rho": [p["ratio_rho_to_rhoP"] for p in pts],
                "r_heis": [p["ratio_Rs_to_lambdaC"] for p in pts],
                "r_wave": [p["ratio_lambda_to_RH"] for p in pts],
            },
        }
    return {
        "constants": {
            "t_planck_s": T_PLANCK_S,
            "l_planck_m": L_PLANCK_M,
            "rho_planck_kgm3": RHO_PLANCK_KGM3,
            "temp_planck_K": TEMP_PLANCK_K,
            "E_planck_GeV": E_PLANCK_GEV,
            "K_planck_m4": K_PLANCK_M4,
            "proton_m": PROTON_RADIUS_M,
            "gyr_s": GYR_S,
        },
        "inflation_ceiling": inflation_bound["bounds_by_archive"]["SPA_BK18_DESI2"],
        "bgv": inflation_bound["bgv_past_incompleteness"],
        "profiles": out_profiles,
    }
