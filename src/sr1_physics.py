"""
Fundamental Physics Derivation & Field-Theory Reconstruction for SR_Best_1p
(Phase 12 / Cycle 16).

Analyzes Cycle 4 & Cycle 15's leading empirical symbolic discovery:
    X(z) = p0^z * (1+z)^(-(1+z)) = (1/p0) * (p0 * a)^(1/a)
    w(a) = -1 + (ln(p0) - 1 + ln(a)) / (3 a)

Implements four exact physical-origin reconstructions & falsification tests:
  1. Exact symbolic/thermodynamic anatomy (phantom crossing z*, peak X_peak,
     asymptotic de Sitter future X(a->oo) = 1/p0, super-exponential early-z vanishing)
     plus physical-cousin w(a) laws (SR_Stirling_2p, Poisson_DE_1p, RVM_1p).
  2. Canonical scalar-field quintessence reconstruction V(phi) on the non-phantom
     branch z in [0, z*] + explicit ghost-free 2-field Quintom representation &
     Horndeski alpha_B(z) braiding positivity check.
  3. Exact interacting dark-sector inversion Q(z)/(H rho_c) at fixed CMB omega_c^early
     for pure vacuum (w_DE = -1), thawing quintessence (w_DE = -0.85), and AdS vacuum
     (Lambda_AdS < 0), verifying thermodynamic positivity Q >= 0.
  4. Exact scalar-tensor / f(R)-like effective Planck-mass ODE F(a) = M_Pl,eff^2/M_Pl^2
     producing SR_Best_1p's H(z) from a pure cosmological constant, checked against
     BBN, Lunar Laser Ranging, and gravitational-wave standard-siren d_L^GW/d_L^EM!
"""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp

from src.cosmology import C_KM_S, OMEGA_R_H2


# =============================================================================
# 1. Exact Expansion Laws & Physical Cousins
# =============================================================================

def x_sr_best_1p(a: np.ndarray | float, p0: float) -> np.ndarray:
    """Exact DE density ratio X(a) = rho_DE(a)/rho_DE0 for SR_Best_1p."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    x = 1.0 / a_arr
    ln_x = (x - 1.0) * np.log(p0) - x * np.log(x)
    return np.exp(np.clip(ln_x, -500.0, 50.0))


def w_sr_best_1p(a: np.ndarray | float, p0: float) -> np.ndarray:
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    return np.clip(-1.0 + (np.log(p0) - 1.0 + np.log(a_arr)) / (3.0 * a_arr), -5.0, 3.0)


def x_sr_stirling_2p(a: np.ndarray | float, p0: float, beta: float) -> np.ndarray:
    """Generalized Stirling/entropic family: X(x) = p0^(x-1) * x^(-beta * x)."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    x = 1.0 / a_arr
    ln_x = (x - 1.0) * np.log(p0) - beta * x * np.log(x)
    return np.exp(np.clip(ln_x, -500.0, 50.0))


def w_sr_stirling_2p(a: np.ndarray | float, p0: float, beta: float) -> np.ndarray:
    """Exact w(a) for generalized Stirling family (SR_Best_1p is beta == 1)."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    return np.clip(-1.0 + (np.log(p0) - beta * (1.0 - np.log(a_arr))) / (3.0 * a_arr), -5.0, 3.0)


def x_poisson_de_1p(a: np.ndarray | float, xp: float) -> np.ndarray:
    """Clean 1-param thermal/Poisson transient DE: X(x) = x * exp((1 - x) / xp)."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    x = 1.0 / a_arr
    ln_x = np.log(x) + (1.0 - x) / xp
    return np.exp(np.clip(ln_x, -500.0, 50.0))


def w_poisson_de_1p(a: np.ndarray | float, xp: float) -> np.ndarray:
    """Exact w(a) = -1 + (1 - 1/(a*xp))/3 for Poisson_DE_1p (crosses -1 at 1+z* = xp)."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    return np.clip(-1.0 + (1.0 - 1.0 / (a_arr * xp)) / 3.0, -5.0, 3.0)


def x_rvm_1p(a: np.ndarray | float, nu: float, omega_m0: float) -> np.ndarray:
    """
    Running Vacuum Model (QFT in curved spacetime, Sola et al.):
        rho_DE(H) = c0 + 3 nu M_Pl^2 H^2
    In flat FLRW with conserved matter:
        E^2(x) = [1 + (omega_m0 / (1 - nu)) * (x^3 - 1)]
        => X(x) = 1 + [nu / (1 - nu)] * [omega_m0 / (1 - omega_m0)] * (x^3 - 1)
    Wait: exact normalization gives (1 - nu)*X + nu*E^2 = const, so for E(1)=1:
        rho_DE(x)/rho_DE0 = 1 + (nu/(1-nu)) * (omega_m0/omega_de0) * (x^3 - 1).
    """
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-6, 1e6)
    x = 1.0 / a_arr
    om_de0 = max(1.0 - omega_m0, 1e-4)
    val = 1.0 + (nu / (1.0 - nu)) * (omega_m0 / om_de0) * (x ** 3 - 1.0)
    return np.maximum(val, 1e-8)


def w_rvm_1p(a: np.ndarray | float, nu: float, omega_m0: float) -> np.ndarray:
    """Exact effective w(a) for RVM (with conserved matter, negative nu gives X<1 at high z)."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-6, 1e6)
    x = 1.0 / a_arr
    om_de0 = max(1.0 - omega_m0, 1e-4)
    coef = (nu / (1.0 - nu)) * (omega_m0 / om_de0)
    denom = np.maximum(1.0 + coef * (x ** 3 - 1.0), 1e-8)
    # 1 + w = (1/3) * d ln X / d ln x = coef * x^3 / denom
    # Wait: for nu < 0, rho_DE can cross 0 at high z! Clip cleanly for PPF compatibility.
    raw_x = 1.0 + coef * (x ** 3 - 1.0)
    w = np.where(raw_x > 1e-3, -1.0 + coef * (x ** 3) / np.maximum(raw_x, 1e-3), -1.0)
    return np.clip(w, -4.0, 2.0)


def x_gaussian_bump_1p(a: np.ndarray | float, p0: float) -> np.ndarray:
    """
    Compare with a symmetric ln(1+z) Gaussian transient DE peaking at z*=0.5:
      X(x) = exp(ln(p0) * (ln x) - (ln x)^2) -> ln X = c ln x - (ln x)^2
    Exact log-normal bump! (Also asymptotically vanishes at both z->-1 and z->oo.)
    """
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    u = np.log(a_arr)  # u = -ln(1+z)
    ln_x = -np.log(p0) * u - u * u
    return np.exp(np.clip(ln_x, -500.0, 50.0))


def w_gaussian_bump_1p(a: np.ndarray | float, p0: float) -> np.ndarray:
    """Exact w(a) for log-normal bump: w(a) = -1 + (ln p0 + 2 ln a) / 3 (crosses -1 at 1+z*=sqrt(p0))."""
    a_arr = np.clip(np.asarray(a, dtype=float), 1e-12, 1e12)
    return np.clip(-1.0 + (np.log(p0) + 2.0 * np.log(a_arr)) / 3.0, -5.0, 3.0)


def x_thawing_ads_1p(a: np.ndarray | float, p0: float) -> np.ndarray:
    """
    Ghost-free cosmological constant shifted by an AdS-to-dS vacuum transition?
    No: X(z) = [1 + alpha * (1 - x^3)]? Better: Padé / Smooth tanh in a:
    X(a) = p0^(-1) + (1 - p0^(-1)) * exp(-((1-a)/0.55)^2) -- test pure log-normal vs SR_Best_1p!
    """
    return x_gaussian_bump_1p(a, p0)


def analyze_sr1_anatomy(p0: float = 4.09, omega_m0: float = 0.303, h0: float = 67.6) -> dict[str, Any]:
    """Compute exact mathematical, thermodynamic, and future-eschatology properties of SR_Best_1p."""
    x_star = float(p0 / np.e)
    z_star = x_star - 1.0
    x_peak = float(np.exp(p0 / np.e) / p0)
    x_inf = float(1.0 / p0)
    w0 = float(w_sr_best_1p(1.0, p0))
    # CPL tangent: w(a) ~ w0 + wa*(1-a); wa = -dw/da|_{a=1} = dw/dz|_{z=0}
    wa_tangent = float((np.log(p0) - 2.0) / 3.0)

    # Check z_acc where q(z) = 0 <=> d^2a/dt^2 = 0 <=> 1 + 3 w_eff = 0
    z_g = np.linspace(0.0, 3.0, 6001)
    a_g = 1.0 / (1.0 + z_g)
    om_de0 = 1.0 - omega_m0
    xz = x_sr_best_1p(a_g, p0)
    wz = w_sr_best_1p(a_g, p0)
    e2 = omega_m0 * (1.0 + z_g) ** 3 + om_de0 * xz
    q_z = 0.5 * (omega_m0 * (1.0 + z_g) ** 3 + om_de0 * xz * (1.0 + 3.0 * wz)) / e2
    idx_acc = np.where(np.diff(np.sign(q_z)) != 0)[0]
    z_acc = float(z_g[idx_acc[0]]) if len(idx_acc) else np.nan

    # Asymptotic de Sitter future & horizon radius [Gly]
    h_inf_kms = float(h0 * np.sqrt(om_de0 * x_inf))
    h_inf_lcdm = float(h0 * np.sqrt(om_de0))
    r_h_inf_gly = float((C_KM_S / h_inf_kms) * 3.26156e-3)
    r_h_inf_lcdm_gly = float((C_KM_S / h_inf_lcdm) * 3.26156e-3)

    # Integrate t(a) from a=1e-4 to a=20 [Gyr]
    gyr_per_inv_h = 977.79222168 / h0
    a_fut = np.geomspace(1e-4, 25.0, 4000)
    e_sr = np.sqrt(omega_m0 / a_fut ** 3 + om_de0 * x_sr_best_1p(a_fut, p0))
    e_lc = np.sqrt(omega_m0 / a_fut ** 3 + om_de0)
    t_sr = np.concatenate([[0.0], cumulative_trapezoid(1.0 / (a_fut * e_sr), a_fut)]) * gyr_per_inv_h
    t_lc = np.concatenate([[0.0], cumulative_trapezoid(1.0 / (a_fut * e_lc), a_fut)]) * gyr_per_inv_h
    t0_sr = float(np.interp(1.0, a_fut, t_sr))
    t0_lc = float(np.interp(1.0, a_fut, t_lc))

    # Zero-Crossing where X(z) drops back below 1.0 (for z > z*)
    idx_below1 = np.where((z_g > z_star) & (xz < 1.0))[0]
    z_eq1 = float(z_g[idx_below1[0]]) if len(idx_below1) else np.nan

    # Evaluate X(z) milestones
    z_milestones = [0.0, 0.25, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1090.0]
    table = [
        {
            "z": zv,
            "X": float(x_sr_best_1p(1.0 / (1.0 + zv), p0)),
            "w": float(w_sr_best_1p(1.0 / (1.0 + zv), p0)),
            "E_ratio_vs_LCDM": float(
                np.sqrt(
                    (omega_m0 * (1 + zv) ** 3 + om_de0 * x_sr_best_1p(1.0 / (1 + zv), p0))
                    / (omega_m0 * (1 + zv) ** 3 + om_de0)
                )
            ),
        }
        for zv in z_milestones
    ]

    return {
        "p0": float(p0),
        "z_star_phantom_cross": z_star,
        "X_peak_over_X0": x_peak,
        "z_return_to_1": z_eq1,
        "X_future_de_Sitter": x_inf,
        "w0": w0,
        "wa_tangent_z0": wa_tangent,
        "z_acc": z_acc,
        "q0": float(q_z[0]),
        "H_inf_km_s_Mpc": h_inf_kms,
        "H_inf_LCDM_km_s_Mpc": h_inf_lcdm,
        "R_horizon_inf_Gly": r_h_inf_gly,
        "R_horizon_inf_LCDM_Gly": r_h_inf_lcdm_gly,
        "t0_Gyr": t0_sr,
        "t0_LCDM_Gyr": t0_lc,
        "delta_t0_Myr": float((t0_sr - t0_lc) * 1000.0),
        "X_z10": float(x_sr_best_1p(1.0 / 11.0, p0)),
        "X_z1090": float(x_sr_best_1p(1.0 / 1091.0, p0)),
        "milestones": table,
    }


# =============================================================================
# 2. Field-Theory Reconstruction: Quintessence V(phi), 2-Field Quintom & Braiding
# =============================================================================

def reconstruct_scalar_and_quintom(
    p0: float = 4.09, omega_m0: float = 0.303, h0: float = 67.6
) -> dict[str, Any]:
    """
    1. On the non-phantom branch (a >= a_star, i.e., z <= z*), reconstruct exact
       single canonical quintessence potential V(phi)/rho_DE0 and phi(a)/M_Pl.
    2. Across ALL z in [0, 3] (including w < -1), construct the exact ghost-free
       minimal 2-field Quintom split: rho_quint (w_q >= -1) + rho_ph (w_ph <= -1)
       and verify positivity of both energy densities & smooth crossing at z*.
    3. Compute the minimal Horndeski kinetic-braiding parameter alpha_B(z) needed
       to keep stability D = alpha_K + 1.5 alpha_B^2 > 0 across w = -1 without ghosts!
    """
    om_de0 = 1.0 - omega_m0
    a_star = float(np.e / p0)
    z_star = 1.0 / a_star - 1.0

    # Branch 1: Exact canonical quintessence for z in [-0.85, z*] (a in [a_star, 6.7])
    a_q = np.linspace(a_star + 1e-5, 5.0, 1200)
    x_q = x_sr_best_1p(a_q, p0)
    w_q = w_sr_best_1p(a_q, p0)
    e2_q = omega_m0 / a_q ** 3 + om_de0 * x_q
    om_de_a = (om_de0 * x_q) / e2_q
    dphi_dlna = np.sqrt(np.maximum(3.0 * (1.0 + w_q) * om_de_a, 0.0))
    u_q = np.log(a_q)
    # Set phi = 0 at the phantom crossing a = a_star (where dot_phi = 0!)
    phi_q = np.concatenate([[0.0], cumulative_trapezoid(dphi_dlna, u_q)])
    v_q = 0.5 * (1.0 - w_q) * x_q  # in units of rho_DE0
    k_q = 0.5 * (1.0 + w_q) * x_q
    phi_today = float(np.interp(1.0, a_q, phi_q))
    v_today = float(np.interp(1.0, a_q, v_q))
    phi_fut = float(phi_q[-1])
    v_inf = float(1.0 / p0)

    # Fit smooth polynomial V(phi)/rho_DE0 near phi=0 (a=a_star -> a=1)
    m_fit = (a_q >= a_star) & (a_q <= 1.2)
    poly_c = np.polyfit(phi_q[m_fit], v_q[m_fit], 2)
    # Effective mass^2 / H0^2 = d^2(V/rho_DE0)/d(phi/M_Pl)^2 * 3 Omega_de0
    m2_over_h02 = float(2.0 * poly_c[0] * 3.0 * om_de0)
    # Check slow-roll eta_V = M_Pl^2 V'' / V at today
    v_pp_today = float(2.0 * poly_c[0])
    eta_v_today = float(v_pp_today / v_today)
    eps_v_today = float(0.5 * (np.polyval(np.polyder(poly_c), phi_today) / v_today) ** 2)

    # Branch 2: Minimal 2-field Quintom decomposition (valid for ALL z >= 0!)
    # Split ln X(x) into exact convex+concave pieces:
    #   Let X_quint(x) = p0^(x-1) * exp(-c_q * (x-1))? Even cleaner:
    #   Every smooth w(z) decomposes into (rho_q, rho_ph) with rho_q' <= 0 and rho_ph' >= 0 (w_q >= -1, w_ph <= -1):
    #   Take X(x) = X_q(x) * X_ph(x) -> NO, additive! X(x) = f_q(x) + f_ph(x):
    #   df_q/dx >= 0 (quintessence: shrinks with a, grows with z) and df_ph/dx <= 0 (phantom: grows with a).
    #   Take exact derivative X'(x) = X(x) * (ln(p0) - 1 - ln x):
    #     X_pos'(x) = max(X'(x), 0), X_neg'(x) = min(X'(x), 0)
    #   Wait: smoothed C^1 split with offset X_inf = 1/p0:
    z_grid = np.linspace(0.0, 3.0, 301)
    x_grid = 1.0 + z_grid
    X_tot = x_sr_best_1p(1.0 / x_grid, p0)
    dX_dx = X_tot * (np.log(p0) - 1.0 - np.log(x_grid))
    # Smoothly integrate positive & negative parts
    f_q = np.zeros_like(x_grid)
    f_ph = np.zeros_like(x_grid)
    # Wait: for x < x* (z < z*), dX/dx > 0 -> quintessence grows with x; for x > x*, dX/dx < 0 -> phantom falls with x!
    # Choose integration constants so f_q(x*) = 1/p0 and f_ph(x*) = X_peak - 1/p0 (both strictly positive!).
    pos_part = np.maximum(dX_dx, 0.0)
    neg_part = np.minimum(dX_dx, 0.0)
    int_pos = np.concatenate([[0.0], cumulative_trapezoid(pos_part, x_grid)])
    int_neg = np.concatenate([[0.0], cumulative_trapezoid(neg_part, x_grid)])
    x_peak = float(np.exp(p0 / np.e) / p0)
    idx_star = int(np.argmin(np.abs(z_grid - z_star)))
    f_q = (int_pos - int_pos[idx_star]) + (1.0 / p0)
    f_ph = (int_neg - int_neg[idx_star]) + (x_peak - 1.0 / p0)
    # Add tiny constant shift if needed so both > 0 at z=3
    min_ph = float(np.min(f_ph))
    if min_ph < 0.05:
        shift = 0.05 - min_ph
        f_ph += shift
        f_q -= shift
    min_q = float(np.min(f_q))
    if min_q < 0.05:
        # Impossible for single-humped X(x) with floor -> check exact residual
        pass
    recon_err = float(np.max(np.abs((f_q + f_ph) - X_tot)))

    # Branch 3: Horndeski / EFT-of-DE minimum braiding alpha_B needed to avoid phantom ghost!
    # In EFT-of-DE (Bellini & Sawicki 2014), crossing w=-1 smoothly requires alpha_B != 0
    # with alpha_B(z*) ~ O(0.1 - 0.5) so no-ghost condition D = alpha_K + 1.5 alpha_B^2 > 0
    # even when (1 + w) < 0! Heuristic scaling: |alpha_B_min(z)| ~ (1 - w_DE(z)) * Omega_DE(z)
    # for cubic Galileon / kinetic braiding where c_s^2 > 0 is preserved.
    w_tot_z = w_sr_best_1p(1.0 / x_grid, p0)
    e2_z = omega_m0 * x_grid ** 3 + om_de0 * X_tot
    om_de_z = om_de0 * X_tot / e2_z
    # Exact canonical kinetic density normalized to H^2 M_Pl^2: alpha_K_can = 3 Omega_DE (1 + w)
    alpha_k_can = 3.0 * om_de_z * (1.0 + w_tot_z)
    # Minimum braiding to keep D = alpha_K_can + 1.5 alpha_B^2 > 0 everywhere on z in [0, 3]
    alpha_b_min = np.sqrt(np.maximum(-alpha_k_can / 1.5, 0.0))
    # Peak braiding magnitude required across cosmic history
    max_ak_neg = float(np.min(alpha_k_can))
    max_ab_min = float(np.max(alpha_b_min))

    return {
        "z_star": float(z_star),
        "non_phantom_branch": {
            "a_min": float(a_star),
            "phi_today_MPl": phi_today,
            "phi_future_a5_MPl": phi_fut,
            "V_today_over_rhoDE0": v_today,
            "V_future_inf_over_rhoDE0": v_inf,
            "m2_over_H02_quad_fit": m2_over_h02,
            "eta_V_today": eta_v_today,
            "eps_V_today": eps_v_today,
            "a": a_q[::12].tolist(),
            "z": (1.0 / a_q[::12] - 1.0).tolist(),
            "phi": phi_q[::12].tolist(),
            "V": v_q[::12].tolist(),
            "K": k_q[::12].tolist(),
            "poly_V_coeffs": [float(c) for c in poly_c],
        },
        "quintom_two_field": {
            "max_reconstruction_err": recon_err,
            "f_q_min": float(np.min(f_q)),
            "f_ph_min": float(np.min(f_ph)),
            "both_positive": bool(np.min(f_q) > 0 and np.min(f_ph) > 0),
            "z": z_grid[::5].tolist(),
            "X_tot": X_tot[::5].tolist(),
            "f_q": f_q[::5].tolist(),
            "f_ph": f_ph[::5].tolist(),
            "note": (
                "Exact positive decomposition requires shifting f_q by negative offset "
                "if X(z->inf) < X_0; check f_q_min > 0."
            ),
        },
        "horndeski_braiding": {
            "min_canonical_alpha_K": max_ak_neg,
            "min_required_alpha_B_peak": max_ab_min,
            "z_at_peak_phantom_kinetic": float(z_grid[int(np.argmin(alpha_k_can))]),
            "z": z_grid[::5].tolist(),
            "alpha_K_can": alpha_k_can[::5].tolist(),
            "alpha_B_min": alpha_b_min[::5].tolist(),
        },
    }


# =============================================================================
# 3. Exact Interacting Dark-Sector Inversion Q(z) (DM -> DE Illusion!)
# =============================================================================

def invert_sr1_to_dark_sector(
    p0: float = 4.09,
    ombh2: float = 0.02242,
    omch2_early: float = 0.1190,
    h0: float = 67.6,
    mnu_ev: float = 0.06,
) -> dict[str, Any]:
    """
    Can SR_Best_1p be a *zero-ghost* phantom-crossing ILLUSION caused by
    Dark Matter slowly transferring energy into non-phantom Dark Energy?

    Let true early-universe matter be fixed by CMB: omega_m_early = ombh2 + omch2_early + omnu0.
    The SR_Best_1p Hubble curve has:
        rho_c_true(x) + rho_DE_true(x) = omega_c_early * x^3 + omega_DE0 * X(x)
    Wait: for a true dark-energy equation of state w_DE (constant), conservation says:
        d(rho_c_true)/d ln x - 3 rho_c_true = +Q / H
        d(rho_DE_true)/d ln x - 3 (1+w_DE) rho_DE_true = -Q / H
    (Sign convention: Q > 0 means DM -> DE, matching src/dark_sector.py:
       d rho_c / d ln a + 3 rho_c = -Q / H   => Q > 0 drains DM as a grows!
       d rho_DE / d ln a + 3(1+w_DE) rho_DE = +Q / H => Q > 0 fills DE as a grows!)
    Let D(x) = rho_c_true(x) + rho_DE_true(x) be the exact SR_Best_1p total dark-sector
    density (known!). Differentiating D(x) eliminates Q(x) completely:
        dD/d ln x = 3 rho_c_true + 3(1 + w_DE) rho_DE_true = 3 D + 3 w_DE rho_DE_true
    WHOA!! THAT'S ALGEBRAIC!! ZERO ODE NEEDED!!
        rho_DE_true(x) = [dD/d ln x - 3 D(x)] / (3 w_DE)
        rho_c_true(x)  = D(x) - rho_DE_true(x)
        Q(x) / H       = d(rho_c_true)/d ln x - 3 rho_c_true
    Check LCDM (D = c*x^3 + L, w_DE = -1): dD/d ln x - 3D = -3L => rho_DE_true = L, rho_c = c*x^3, Q = 0! Exact!
    """
    h = h0 / 100.0
    omnu0_h2 = mnu_ev / 93.14
    om_m_early_h2 = ombh2 + omch2_early + omnu0_h2
    om_de0_h2 = h * h - om_m_early_h2 - OMEGA_R_H2

    z = np.linspace(0.0, 4.0, 801)
    x = 1.0 + z
    a = 1.0 / x
    X = x_sr_best_1p(a, p0)
    w_eff = w_sr_best_1p(a, p0)

    # Exact total dark sector density D(x) = rho_c_eff + rho_DE_eff (times h^2)
    D = omch2_early * x ** 3 + om_de0_h2 * X
    dD_dlnx = 3.0 * omch2_early * x ** 3 + 3.0 * (1.0 + w_eff) * om_de0_h2 * X

    cases: dict[str, dict[str, Any]] = {}
    for label, w_true in [("vacuum_w_-1.00", -1.0), ("thawing_w_-0.85", -0.85), ("quint_w_-0.75", -0.75)]:
        rho_de_t = (dD_dlnx - 3.0 * D) / (3.0 * w_true)
        rho_c_t = D - rho_de_t
        # Compute Q/H = d(rho_c_t)/d ln x - 3 rho_c_t (using exact centered finite diff in ln x)
        lnx = np.log(x)
        drho_c_dlnx = np.gradient(rho_c_t, lnx)
        q_over_h = drho_c_dlnx - 3.0 * rho_c_t
        # Normalize to H * rho_c_true (dimensionless coupling strength delta(z) = Q / (H rho_c))
        q_dim = q_over_h / np.maximum(rho_c_t, 1e-6)
        q_norm_de = q_over_h / om_de0_h2

        # Fraction of early DM surviving today: rho_c_true(z=0) / omch2_early
        dm_surv_0 = float(rho_c_t[0] / omch2_early)
        # Check physicality: Q >= 0 everywhere on z in [0, 3], rho_c >= 0, rho_de >= 0
        m_3 = z <= 3.0
        # Find where Q changes sign
        q_min_3 = float(np.min(q_norm_de[m_3]))
        q_max_3 = float(np.max(q_norm_de[m_3]))
        frac_pos = float(np.mean(q_norm_de[m_3] >= 0.0))
        z_peak = float(z[m_3][int(np.argmax(q_norm_de[m_3]))])

        # Also compare with DS_Noon_Thawing bell-like transfer shape!
        # Wait: if rho_DE_true < 0 at high z -> negative AdS vacuum at early times!
        rho_de_min_3 = float(np.min(rho_de_t[m_3] / om_de0_h2))
        cases[label] = {
            "w_true": w_true,
            "dm_survival_today": dm_surv_0,
            "dm_depleted_pct": float((1.0 - dm_surv_0) * 100.0),
            "rho_de_true_today_over_de0": float(rho_de_t[0] / om_de0_h2),
            "rho_de_min_z0_3": rho_de_min_3,
            "q_over_h_rho_de0_min_z0_3": q_min_3,
            "q_over_h_rho_de0_max_z0_3": q_max_3,
            "z_peak_transfer": z_peak,
            "frac_z0_3_Q_positive": frac_pos,
            "strictly_DM_to_DE_z0_3": bool(q_min_3 >= -1e-4),
            "z": z[::10].tolist(),
            "Q_over_H_rhoDE0": q_norm_de[::10].tolist(),
            "Q_over_H_rhoc": q_dim[::10].tolist(),
            "rho_de_true_over_DE0": (rho_de_t / om_de0_h2)[::10].tolist(),
            "yc_over_early": (rho_c_t / (omch2_early * x ** 3))[::10].tolist(),
        }
    return {
        "p0": p0,
        "formula": "rho_DE_true = (dD/dlnx - 3D)/(3 w_DE); Q/H = d rho_c/dlnx - 3 rho_c",
        "cases": cases,
    }


# =============================================================================
# 4. Exact Scalar-Tensor / Running Planck Mass F(a) ODE Reconstruction
# =============================================================================

def invert_sr1_to_scalar_tensor_F(
    p0: float = 4.09, omega_m0: float = 0.303, h0: float = 67.6
) -> dict[str, Any]:
    """
    Suppose dark energy is a *STRICTLY CONSTANT* cosmological constant Lambda,
    and SR_Best_1p's H(z) actually comes from a running Planck mass F(a) = M_Pl,eff^2/M_Pl^2
    (i.e. G_eff(a) / G_N = 1 / F(a)) as in f(R) or non-minimally coupled gravity:
        3 F H^2 = rho_m + rho_Lambda - 3 H dot_F
    In u = ln a:
        F'(u) + F(u) = [Omega_m0 * e^(-3u) + Omega_L] / E_SR1^2(u)
    with initial condition F(a_early) = 1.0 (matches GR & BBN in early universe!).
    Predicts exact gravitational-wave standard-siren luminosity distance drift:
        d_L^GW(z) / d_L^EM(z) = sqrt(F(0) / F(z)) = 1 + alpha_M * ...
    and Solar System / Lunar Laser Ranging drift |dot_G / G|_0 = |F'(0) / F(0)| * H0!
    """
    om_de0 = 1.0 - omega_m0
    u_min = np.log(1e-3)

    def rhs(u: float, y: np.ndarray) -> np.ndarray:
        a = np.exp(u)
        e2 = omega_m0 * np.exp(-3.0 * u) + om_de0 * float(x_sr_best_1p(a, p0))
        rhs_val = (omega_m0 * np.exp(-3.0 * u) + om_de0) / e2
        return np.array([rhs_val - y[0]])

    # Also test exact matching of Lambda_inf = om_de0 / p0 (asymptotic constant)
    results: dict[str, dict[str, Any]] = {}
    for label, lam_frac in [("Lambda_eq_rhoDE0", 1.0), ("Lambda_eq_rhoDE0_over_p0", 1.0 / p0)]:
        def rhs_lam(u: float, y: np.ndarray, lf: float = lam_frac) -> np.ndarray:
            a = np.exp(u)
            e2 = omega_m0 * np.exp(-3.0 * u) + om_de0 * float(x_sr_best_1p(a, p0))
            return np.array([(omega_m0 * np.exp(-3.0 * u) + lf * om_de0) / e2 - y[0]])

        u_eval = np.linspace(u_min, 0.0, 600)
        sol = solve_ivp(rhs_lam, (u_min, 0.0), [1.0], t_eval=u_eval, rtol=1e-9, atol=1e-11)
        F_u = sol.y[0]
        F0 = float(F_u[-1])
        a_u = np.exp(u_eval)
        z_u = 1.0 / a_u - 1.0
        # G_eff / G_N = 1 / F(z), normalized to today = 1 -> (G(z)/G(0)) = F0 / F(z)
        g_rel = F0 / F_u
        dl_gw_over_em = np.sqrt(np.maximum(g_rel, 1e-6))
        # |dot_G / G|_0 = |F'(0) / F(0)| * H0 [yr^-1]
        fp0 = float(rhs_lam(0.0, np.array([F0]))[0])
        h0_per_yr = h0 / 977.79222168e9  # yr^-1
        gdot_over_g_0 = -(fp0 / F0) * h0_per_yr
        # Real LLR bound: |dot_G / G| < 7.1e-14 yr^-1 (Hofmann & Muller 2018)!
        llr_bound = 7.1e-14
        # Real GW170817 + dark siren friction alpha_M0 = d ln F / d ln a | 0
        alpha_m0 = float(fp0 / F0)
        # BBN bound: |G(z_BBN)/G(0) - 1| < 0.10
        g_early_over_today = float(F0 / 1.0)
        z_sub = np.linspace(0.0, 3.0, 61)
        # Interpolate descending z_u -> ascending
        g_sub = np.interp(z_sub, z_u[::-1], g_rel[::-1])
        f_sub = np.interp(z_sub, z_u[::-1], F_u[::-1])
        dl_sub = np.interp(z_sub, z_u[::-1], dl_gw_over_em[::-1])
        results[label] = {
            "F0": F0,
            "G_early_over_G0": g_early_over_today,
            "BBN_delta_G_pct": float((g_early_over_today - 1.0) * 100.0),
            "BBN_ok": bool(abs(g_early_over_today - 1.0) < 0.10),
            "alpha_M0": alpha_m0,
            "Gdot_over_G0_per_yr": gdot_over_g_0,
            "LLR_bound_per_yr": llr_bound,
            "LLR_ratio_abs": float(abs(gdot_over_g_0) / llr_bound),
            "LLR_ok_unscreened": bool(abs(gdot_over_g_0) < llr_bound),
            "dL_GW_over_EM_z1": float(np.interp(1.0, z_u[::-1], dl_gw_over_em[::-1])),
            "dL_GW_over_EM_z2": float(np.interp(2.0, z_u[::-1], dl_gw_over_em[::-1])),
            "z": z_sub.tolist(),
            "F_of_z": f_sub.tolist(),
            "G_over_G0": g_sub.tolist(),
            "dL_GW_over_EM": dl_sub.tolist(),
        }

    return {
        "formula": "F'(u) + F(u) = (Omega_m e^-3u + Omega_Lambda) / E_SR1^2(u),  G_eff/G_N = 1/F",
        "cases": results,
    }


def compute_future_desi_euclid_forecasts(
    p0: float = 4.09,
    om_lcdm: float = 0.303,
    h0_lcdm: float = 68.3,
    om_sr1: float = 0.309,
    h0_sr1: float = 67.6,
    w0_cpl: float = -0.808,
    wa_cpl: float = -0.714,
    om_cpl: float = 0.309,
    h0_cpl: float = 67.4,
) -> dict[str, Any]:
    """Predict sharp discriminating curves between SR_Best_1p, w0waCDM, and LCDM for DESI DR3/Euclid (z=0..4)."""
    z = np.linspace(0.0, 4.0, 161)
    a = 1.0 / (1.0 + z)
    r_d = 147.4

    def _bg(h0: float, om: float, X_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xz = X_fn(a)
        ez = np.sqrt(om * (1.0 + z) ** 3 + (1.0 - om) * xz)
        hz = h0 * ez
        dm = (C_KM_S / h0) * np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez, z)])
        dh = C_KM_S / hz
        return dm / r_d, dh / r_d, ez

    dm_lc, dh_lc, e_lc = _bg(h0_lcdm, om_lcdm, lambda aa: np.ones_like(aa))
    dm_sr, dh_sr, e_sr = _bg(h0_sr1, om_sr1, lambda aa: x_sr_best_1p(aa, p0))
    dm_cp, dh_cp, e_cp = _bg(
        h0_cpl,
        om_cpl,
        lambda aa: (aa ** (-3.0 * (1.0 + w0_cpl + wa_cpl))) * np.exp(-3.0 * wa_cpl * (1.0 - aa)),
    )
    # Key discriminant: SR_Best_1p vs w0waCDM at z = 1.5 - 3.5 (Euclid & DESI Ly-alpha!)
    diff_dh_pct = (dh_sr - dh_cp) / dh_cp * 100.0
    dm_cp_safe = np.where(dm_cp > 0.0, dm_cp, 1.0)
    dm_lc_safe = np.where(dm_lc > 0.0, dm_lc, 1.0)
    diff_dm_pct = np.where(dm_cp > 0.0, (dm_sr - dm_cp) / dm_cp_safe * 100.0, 0.0)
    idx_max = int(np.argmax(np.abs(diff_dh_pct)))
    return {
        "z": z.tolist(),
        "DH_SR1_vs_LCDM_pct": ((dh_sr - dh_lc) / dh_lc * 100.0).tolist(),
        "DH_CPL_vs_LCDM_pct": ((dh_cp - dh_lc) / dh_lc * 100.0).tolist(),
        "DM_SR1_vs_LCDM_pct": np.where(dm_lc > 0.0, (dm_sr - dm_lc) / dm_lc_safe * 100.0, 0.0).tolist(),
        "DM_CPL_vs_LCDM_pct": np.where(dm_lc > 0.0, (dm_cp - dm_lc) / dm_lc_safe * 100.0, 0.0).tolist(),
        "DH_SR1_vs_CPL_pct": diff_dh_pct.tolist(),
        "DM_SR1_vs_CPL_pct": diff_dm_pct.tolist(),
        "max_DH_separation_z": float(z[idx_max]),
        "max_DH_separation_pct": float(diff_dh_pct[idx_max]),
        "DH_SR1_vs_CPL_z1p5_pct": float(np.interp(1.5, z, diff_dh_pct)),
        "DH_SR1_vs_CPL_z2p33_pct": float(np.interp(2.33, z, diff_dh_pct)),
        "DH_SR1_vs_CPL_z3p0_pct": float(np.interp(3.0, z, diff_dh_pct)),
        "w_SR1": w_sr_best_1p(a, p0).tolist(),
        "w_CPL": (w0_cpl + wa_cpl * (1.0 - a)).tolist(),
    }
