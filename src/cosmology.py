"""
Core cosmological expansion models for Cosmic Engine (Cycle 2 — General w(a), Thawing & GP-Spline Physics).

Supports:
  - Flat Lambda-CDM (w0 = -1, wa = 0)
  - Flat wCDM       (wa = 0)
  - Flat w0waCDM    (CPL evolving dark energy: w(a) = w0 + wa * (1 - a))
  - Arbitrary general dark-energy history w(a) -> exact rho_DE(a) integration -> E(z), chi(z), mu(z),
    BAO distances (DM/rd, DH/rd, DV/rd), and Planck CMB shift parameters (R, l_A, omega_b_h2)
  - Physical non-phantom Thawing Quintessence: w(a) = -1 + (1 + w0) * a^alpha  (w >= -1 everywhere)
  - Model-free GP-prior cubic spline w(a) across scale-factor knots
  - Diagnostic Om(z) = (E(z)^2 - 1) / ((1+z)^3 - 1) null test
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

C_KM_S = 299792.458  # Speed of light in km/s
T_CMB = 2.7255       # CMB temperature in K (Fixsen 2009)
N_EFF = 3.046        # Effective number of neutrino species
OMEGA_GAMMA_H2 = 2.469e-5 * (T_CMB / 2.7255) ** 4
OMEGA_R_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.22710731766 * N_EFF)

# Precomputed grids for fast, exact general-w(a) Friedmann integration
# Late-time dense grid in u = ln(a) from -1.55 (z ~ 3.7) to 0.0 (z = 0), plus early-time grid to -7.2 (z ~ 1338)
_U_EARLY = np.linspace(-7.2, -1.55, 160, endpoint=False)
_U_LATE = np.linspace(-1.55, 0.0, 220)
_U_GRID = np.concatenate([_U_EARLY, _U_LATE])  # ascending, ends at u=0 (a=1)
_A_GRID = np.exp(_U_GRID)

# Precomputed Gauss-Legendre nodes for sound horizon and CMB distance integrals
_GL48_U, _GL48_W = np.polynomial.legendre.leggauss(48)
_GL64_U, _GL64_W = np.polynomial.legendre.leggauss(64)

# Standard GP-Spline knot locations in scale factor a (descending in z: z=[3.0, 1.38, 0.70, 0.30, 0.0])
GP_KNOTS_A_ASC = np.array([0.25, 0.42, 0.59, 0.77, 1.00], dtype=float)
GP_KNOTS_Z_DESC = 1.0 / GP_KNOTS_A_ASC - 1.0

# Precompute linear natural cubic spline basis matrix on _A_GRID (exact to 1e-15)
def _build_spline_basis(a_knots: np.ndarray, a_eval: np.ndarray) -> np.ndarray:
    a_min = float(a_knots[0])
    a_clip = np.clip(a_eval, a_min, 1.0)
    basis = np.empty((len(a_knots), len(a_eval)), dtype=float)
    for j in range(len(a_knots)):
        e_j = np.zeros(len(a_knots), dtype=float)
        e_j[j] = 1.0
        cs = CubicSpline(a_knots, e_j, bc_type="natural")
        vals = cs(a_clip)
        basis[j] = np.where(a_eval < a_min, e_j[0], vals)
    return basis

_GP_SPLINE_BASIS = _build_spline_basis(GP_KNOTS_A_ASC, _A_GRID)


@dataclass
class DarkEnergyHistory:
    """Tabulated f_DE(u) = rho_DE(a) / rho_DE0 as a function of u = ln(a), plus helper evaluation."""

    u_grid: np.ndarray
    ln_fde_grid: np.ndarray
    w_of_a_fn: callable | None = None

    def f_de_of_a(self, a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        u = np.log(np.clip(a_arr, 1e-6, 1.0))
        ln_f = np.interp(u, self.u_grid, self.ln_fde_grid)
        return np.exp(np.clip(ln_f, -700.0, 700.0))

    def f_de_of_z(self, z: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return self.f_de_of_a(1.0 / (1.0 + z_arr))


def build_dark_energy_history_from_w_grid(w_vals: np.ndarray, w_of_a_fn: callable | None = None) -> DarkEnergyHistory:
    """Fast DarkEnergyHistory builder given pre-evaluated w(a) on _A_GRID."""
    integrand = 3.0 * (1.0 + w_vals)
    cum_from_min = np.concatenate([[0.0], cumulative_trapezoid(integrand, _U_GRID)])
    ln_fde = cum_from_min[-1] - cum_from_min
    return DarkEnergyHistory(u_grid=_U_GRID, ln_fde_grid=ln_fde, w_of_a_fn=w_of_a_fn)


def build_dark_energy_history(w_of_a_fn: callable) -> DarkEnergyHistory:
    """
    Integrate d ln(rho_DE) / d(ln a) = -3 (1 + w(a)) from u=0 (a=1) down to u=-7.2
    using high-accuracy trapezoid rule on 380 non-uniform ln(a) points.
    """
    w_vals = np.asarray(w_of_a_fn(_A_GRID), dtype=float)
    if np.any(~np.isfinite(w_vals)):
        raise ValueError("Non-finite w(a) encountered")
    return build_dark_energy_history_from_w_grid(w_vals, w_of_a_fn=w_of_a_fn)


def build_gp_spline_history(w_knots_asc: np.ndarray) -> DarkEnergyHistory:
    """Ultra-fast exact natural cubic spline DarkEnergyHistory via precomputed basis matrix."""
    w_vals = np.asarray(w_knots_asc, dtype=float) @ _GP_SPLINE_BASIS
    return build_dark_energy_history_from_w_grid(w_vals, w_of_a_fn=None)


def make_gp_spline_w_fn(w_knots_asc: np.ndarray, a_knots_asc: np.ndarray = GP_KNOTS_A_ASC) -> callable:
    """
    Construct a smooth C^2 natural cubic spline w(a) on [a_min, 1.0],
    clamped smoothly to w(a_min) for a < a_min (z > 3.0 where DE is < 2% of total density).
    """
    cs = CubicSpline(a_knots_asc, w_knots_asc, bc_type="natural")
    a_min = float(a_knots_asc[0])
    w_min = float(w_knots_asc[0])

    def w_fn(a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        a_clip = np.clip(a_arr, a_min, 1.0)
        out = cs(a_clip)
        return np.where(a_arr < a_min, w_min, out)

    return w_fn


def make_thawing_powerlaw_w_fn(w0: float, alpha: float) -> callable:
    """
    Physical non-phantom thawing quintessence:
        w(a) = -1 + (1 + w0) * a^alpha
    Always satisfies w(a) >= -1 for w0 >= -1 and alpha > 0, freezing toward -1 at early times.
    """
    def w_fn(a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        return -1.0 + (1.0 + w0) * np.power(np.clip(a_arr, 1e-8, 1.0), alpha)

    return w_fn


def matern32_kernel(a_pts: np.ndarray, sigma_w: float = 0.45, ell_a: float = 0.35, jitter: float = 1e-5) -> np.ndarray:
    """Matérn-3/2 Gaussian Process covariance matrix over scale factor knots."""
    d = np.abs(a_pts[:, None] - a_pts[None, :])
    r = np.sqrt(3.0) * d / ell_a
    K = (sigma_w ** 2) * (1.0 + r) * np.exp(-r) + np.eye(len(a_pts)) * jitter
    return K


def E_flat_w0wa(
    z: float | np.ndarray,
    omega_m: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
) -> np.ndarray:
    """
    Dimensionless expansion rate E(z) = H(z) / H0 for a flat universe with
    radiation omega_r, matter omega_m, and dark energy w(a) = w0 + wa*(1 - a).
    """
    z_arr = np.asarray(z, dtype=float)
    omega_de = 1.0 - omega_m - omega_r
    zp1 = 1.0 + z_arr
    exponent = 3.0 * (1.0 + w0 + wa) * np.log(zp1) - 3.0 * wa * (z_arr / zp1)
    exponent = np.clip(exponent, -700.0, 700.0)
    de_evolution = np.exp(exponent)
    e2 = omega_r * np.power(zp1, 4.0) + omega_m * np.power(zp1, 3.0) + omega_de * de_evolution
    if np.any(e2 <= 0.0) or np.any(~np.isfinite(e2)):
        return np.full_like(z_arr, np.nan, dtype=float)
    return np.sqrt(e2)


def E_flat_general(
    z: float | np.ndarray,
    omega_m: float,
    de_hist: DarkEnergyHistory | None = None,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
) -> np.ndarray:
    """Dimensionless expansion rate E(z) for either analytic CPL or arbitrary DarkEnergyHistory."""
    if de_hist is None:
        return E_flat_w0wa(z, omega_m, w0, wa, omega_r)
    z_arr = np.asarray(z, dtype=float)
    omega_de = 1.0 - omega_m - omega_r
    zp1 = 1.0 + z_arr
    f_de = de_hist.f_de_of_a(1.0 / zp1)
    e2 = omega_r * np.power(zp1, 4.0) + omega_m * np.power(zp1, 3.0) + omega_de * f_de
    if np.any(e2 <= 0.0) or np.any(~np.isfinite(e2)):
        return np.full_like(z_arr, np.nan, dtype=float)
    return np.sqrt(e2)


def comoving_distance_grid(
    z_targets: np.ndarray,
    omega_m: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
    n_grid: int = 500,
    de_hist: DarkEnergyHistory | None = None,
) -> np.ndarray:
    """
    Fast vectorized dimensionless comoving distance chi(z) = integral_0^z dz'/E(z')
    evaluated at arbitrary sorted or unsorted z_targets.
    """
    z_max = float(np.max(z_targets)) * 1.001
    z_grid = np.linspace(0.0, z_max, n_grid)
    ez = E_flat_general(z_grid, omega_m, de_hist=de_hist, w0=w0, wa=wa, omega_r=omega_r)
    if np.any(~np.isfinite(ez)):
        return np.full_like(z_targets, np.nan, dtype=float)
    inv_e = 1.0 / ez
    chi_grid = np.concatenate([[0.0], cumulative_trapezoid(inv_e, z_grid)])
    return np.interp(z_targets, z_grid, chi_grid)


def distance_modulus_sn(
    z_cmb: np.ndarray,
    z_hel: np.ndarray,
    omega_m: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> np.ndarray:
    """
    Theoretical distance modulus mu(z) up to an additive constant (since H0 and M_B
    are analytically marginalized in the supernova likelihood):
        mu(z) = 5 * log10((1 + z_hel) * chi(z_cmb))
    """
    chi = comoving_distance_grid(z_cmb, omega_m, w0, wa, omega_r, de_hist=de_hist)
    if np.any(~np.isfinite(chi)) or np.any(chi <= 0.0):
        return np.full_like(z_cmb, np.nan, dtype=float)
    dl_dimless = (1.0 + z_hel) * chi
    return 5.0 * np.log10(dl_dimless)


def z_star_hu_sugiyama(omega_m_h2: float, omega_b_h2: float) -> float:
    """Hu & Sugiyama (1996) fitting formula for photon decoupling redshift z_*."""
    g1 = 0.0783 * (omega_b_h2 ** -0.238) / (1.0 + 39.5 * (omega_b_h2 ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (omega_b_h2 ** 1.81))
    return 1048.0 * (1.0 + 0.00124 * (omega_b_h2 ** -0.738)) * (1.0 + g1 * (omega_m_h2 ** g2))


def z_drag_eisenstein_hu(omega_m_h2: float, omega_b_h2: float) -> float:
    """Eisenstein & Hu (1998) fitting formula for baryon drag epoch redshift z_d."""
    b1 = 0.313 * (omega_m_h2 ** -0.419) * (1.0 + 0.607 * (omega_m_h2 ** 0.674))
    b2 = 0.238 * (omega_m_h2 ** 0.223)
    return 1291.0 * (omega_m_h2 ** 0.251) / (1.0 + 0.659 * (omega_m_h2 ** 0.828)) * (1.0 + b1 * (omega_b_h2 ** b2))


def sound_horizon_mpc(
    z_epoch: float,
    omega_m: float,
    h: float,
    omega_b_h2: float,
    w0: float = -1.0,
    wa: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> float:
    """
    Physical comoving sound horizon r_s(z_epoch) in Mpc:
        r_s(z) = (c / H0) * integral_0^{a_epoch} da / (a^2 * E(a) * sqrt(3 * (1 + R_b(a))))
    """
    h0 = 100.0 * h
    omega_r = OMEGA_R_H2 / (h * h)
    a_max = 1.0 / (1.0 + z_epoch)
    rb_pref = 3.0 * omega_b_h2 / (4.0 * OMEGA_GAMMA_H2)

    a = 0.5 * a_max * (_GL48_U + 1.0)
    z = 1.0 / a - 1.0
    ez = E_flat_general(z, omega_m, de_hist=de_hist, w0=w0, wa=wa, omega_r=omega_r)
    if np.any(~np.isfinite(ez)):
        return np.nan
    cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a))
    integrand = 1.0 / (a * a * ez * cs_inv)
    integral = 0.5 * a_max * float(np.dot(_GL48_W, integrand))
    return (C_KM_S / h0) * integral


def comoving_distance_to_zstar(
    z_star: float,
    omega_m: float,
    h: float,
    w0: float = -1.0,
    wa: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> float:
    """Comoving distance D_M(z_*) in Mpc via high-accuracy change of variable a = x^2."""
    h0 = 100.0 * h
    omega_r = OMEGA_R_H2 / (h * h)
    a_min = 1.0 / (1.0 + z_star)
    x_min, x_max = np.sqrt(a_min), 1.0
    x = 0.5 * (x_max - x_min) * _GL64_U + 0.5 * (x_max + x_min)
    a = x * x
    z = 1.0 / a - 1.0
    ez = E_flat_general(z, omega_m, de_hist=de_hist, w0=w0, wa=wa, omega_r=omega_r)
    if np.any(~np.isfinite(ez)):
        return np.nan
    integrand = 2.0 / (x * x * x * ez)
    integral = 0.5 * (x_max - x_min) * float(np.dot(_GL64_W, integrand))
    return (C_KM_S / h0) * integral


def cmb_compressed_predictions(
    omega_m: float,
    h: float,
    omega_b_h2: float,
    w0: float = -1.0,
    wa: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> tuple[float, float, float, float]:
    """
    Compute Planck compressed CMB observables (R, l_A, omega_b_h2) AND physical r_d [Mpc],
    calibrated against Planck 2018 CAMB with minimal neutrino mass sum(m_nu) = 0.06 eV (omega_nu = 0.000644).
    """
    omega_nu_h2 = 0.000644
    omega_m_h2 = omega_m * h * h
    omega_cb_h2 = omega_m_h2 - omega_nu_h2
    if omega_cb_h2 <= 0.01:
        return np.nan, np.nan, omega_b_h2, np.nan
    omega_cb = omega_cb_h2 / (h * h)

    z_star = z_star_hu_sugiyama(omega_m_h2, omega_b_h2) - 2.0

    dm_star = comoving_distance_to_zstar(z_star, omega_m, h, w0, wa, de_hist=de_hist)
    rs_star = sound_horizon_mpc(z_star, omega_cb, h, omega_b_h2, w0, wa, de_hist=de_hist)
    r_d = 55.154 * np.exp(-72.3 * (omega_nu_h2 + 0.0006) ** 2) / (
        (omega_cb_h2 ** 0.25351) * (omega_b_h2 ** 0.12807)
    )

    if not (np.isfinite(dm_star) and np.isfinite(rs_star) and np.isfinite(r_d)):
        return np.nan, np.nan, omega_b_h2, np.nan

    h0 = 100.0 * h
    R = np.sqrt(omega_m) * (h0 / C_KM_S) * dm_star
    l_A = np.pi * dm_star / rs_star
    return float(R), float(l_A), float(omega_b_h2), float(r_d)


# Exact Phase 6 Stefan-Boltzmann + N_eff=3.044 + 1 massive 0.06 eV Fermi-Dirac neutrino helpers
_OMEGA_GAMMA_EXACT_H2 = 2.47298e-5 * ((T_CMB / 2.7255) ** 4)
_NEFF_EXACT = 3.044
_OMEGA_NU1_EXACT_H2 = _OMEGA_GAMMA_EXACT_H2 * 0.22710731766 * (_NEFF_EXACT / 3.0)
_OMEGA_RAD_MASSLESS2_EXACT_H2 = _OMEGA_GAMMA_EXACT_H2 + 2.0 * _OMEGA_NU1_EXACT_H2
_FD_I0_C = 7.0 * (np.pi ** 4) / 120.0
_FD_Z3_C = 1.2020569031595942
_FD_U_C = 0.5 * (_GL48_U + 1.0)
_FD_DU_C = 0.5 * _GL48_W
_FD_Q_C = 4.0 * _FD_U_C / (1.0 - _FD_U_C)
_FD_DQ_C = 4.0 / ((1.0 - _FD_U_C) ** 2)
with np.errstate(over="ignore"):
    _FD_W_C = (_FD_Q_C ** 2) / (np.exp(_FD_Q_C) + 1.0) * _FD_DQ_C * _FD_DU_C / _FD_I0_C
_FD_W_C = _FD_W_C / np.sum(_FD_W_C * _FD_Q_C)
_FD_Q2_C = _FD_Q_C ** 2
_T_NU1_EXACT_EV = _OMEGA_NU1_EXACT_H2 * (1.5 * _FD_Z3_C / _FD_I0_C) * 93.14


def _rho_rad_exact_h2(a: np.ndarray, sum_mnu_ev: float = 0.06) -> np.ndarray:
    if sum_mnu_ev <= 0.0:
        return (_OMEGA_GAMMA_EXACT_H2 + 3.0 * _OMEGA_NU1_EXACT_H2) / (a ** 4)
    y = (sum_mnu_ev / _T_NU1_EXACT_EV) * a
    ratio = np.sqrt(_FD_Q2_C[None, :] + (y[:, None] ** 2)) @ _FD_W_C
    return (_OMEGA_RAD_MASSLESS2_EXACT_H2 + _OMEGA_NU1_EXACT_H2 * ratio) / (a ** 4)


def cmb_early_observables_exact(
    omega_b_h2: float,
    omega_c_h2: float,
    h: float,
    de_hist: DarkEnergyHistory | None = None,
    w0: float = -1.0,
    wa: float = 0.0,
    sum_mnu: float = 0.06,
    code: str = "camb",
) -> tuple[float, float, float, float]:
    """
    High-precision CMB acoustic observables calibrated against CAMB ('camb': z_* = z_HS - 2.0,
    matches `thetastar` to ~2e-6) and CLASS ('class': z_rec = z_HS - 3.1, matches `theta_s_1e2`
    to ~1e-5) using exact Stefan-Boltzmann photons, N_eff=3.044, and 1 massive 0.06 eV FD neutrino.
    Returns (theta_100, r_d_mpc, R, l_A).
    """
    omega_nu0_h2 = sum_mnu / 93.14 if sum_mnu > 0.0 else 0.0
    omega_cb_h2 = float(omega_b_h2) + float(omega_c_h2)
    omega_m_h2 = omega_cb_h2 + omega_nu0_h2
    if omega_cb_h2 <= 0.01 or omega_b_h2 <= 0.002 or h <= 0.2:
        return np.nan, np.nan, np.nan, np.nan
    h2 = h * h
    omega_de0_h2 = h2 - omega_cb_h2 - float(np.squeeze(_rho_rad_exact_h2(np.array([1.0]), sum_mnu)))
    if omega_de0_h2 <= 0.01 * h2:
        return np.nan, np.nan, np.nan, np.nan

    def _htilde_sq(a_arr: np.ndarray) -> np.ndarray:
        if de_hist is not None:
            fde = de_hist.f_de_of_a(a_arr)
        elif w0 == -1.0 and wa == 0.0:
            fde = np.ones_like(a_arr)
        else:
            z_a = 1.0 / a_arr - 1.0
            expnt = np.clip(3.0 * (1.0 + w0 + wa) * np.log1p(z_a) - 3.0 * wa * (z_a / (1.0 + z_a)), -700.0, 700.0)
            fde = np.exp(expnt)
        return omega_cb_h2 / (a_arr ** 3) + _rho_rad_exact_h2(a_arr, sum_mnu) + omega_de0_h2 * fde

    z_hs = z_star_hu_sugiyama(omega_m_h2, omega_b_h2)
    z_star = z_hs - (3.1 if code.lower() == "class" else 2.0)

    # Sound horizon r_s(z_star) in Mpc
    a_star = 1.0 / (1.0 + z_star)
    a_rs = 0.5 * a_star * (_GL48_U + 1.0)
    ht2_rs = _htilde_sq(a_rs)
    if np.any(ht2_rs <= 0.0) or np.any(~np.isfinite(ht2_rs)):
        return np.nan, np.nan, np.nan, np.nan
    rb_pref = 3.0 * omega_b_h2 / (4.0 * _OMEGA_GAMMA_EXACT_H2)
    cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_rs))
    rs_star = (C_KM_S / 100.0) * 0.5 * a_star * float(np.dot(_GL48_W, 1.0 / (a_rs * a_rs * np.sqrt(ht2_rs) * cs_inv)))

    # Comoving distance D_M(z_star) in Mpc via a = x^2
    x_min, x_max = np.sqrt(a_star), 1.0
    x = 0.5 * (x_max - x_min) * _GL64_U + 0.5 * (x_max + x_min)
    a_dm = x * x
    ht2_dm = _htilde_sq(a_dm)
    if np.any(ht2_dm <= 0.0) or np.any(~np.isfinite(ht2_dm)):
        return np.nan, np.nan, np.nan, np.nan
    dm_star = (C_KM_S / 100.0) * 0.5 * (x_max - x_min) * float(np.dot(_GL64_W, 2.0 / (x * x * x * np.sqrt(ht2_dm))))

    # Sound horizon at drag epoch r_d [Mpc]
    r_d = 55.154 * np.exp(-72.3 * (omega_nu0_h2 + 0.0006) ** 2) / (
        (omega_cb_h2 ** 0.25351) * (omega_b_h2 ** 0.12807)
    )
    theta_100 = 100.0 * rs_star / dm_star
    l_A = np.pi * dm_star / rs_star
    R = np.sqrt(omega_m_h2 / h2) * (100.0 * h / C_KM_S) * dm_star
    return float(theta_100), float(r_d), float(R), float(l_A)


def bao_predictions(
    z_list: np.ndarray,
    quantities: list[str],
    omega_m: float,
    hrd: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> np.ndarray:
    """
    Predict DESI BAO observables (DM/r_d, DH/r_d, DV/r_d) vectorized.
    `hrd` is H0 * r_d in km/s.
    """
    scale = C_KM_S / hrd
    ez = E_flat_general(z_list, omega_m, de_hist=de_hist, w0=w0, wa=wa, omega_r=omega_r)
    if np.any(~np.isfinite(ez)) or np.any(ez <= 0.0):
        return np.full(len(z_list), np.nan)
    chi = comoving_distance_grid(z_list, omega_m, w0, wa, omega_r, de_hist=de_hist)
    if np.any(~np.isfinite(chi)):
        return np.full(len(z_list), np.nan)

    dh_over_rd = scale / ez
    dm_over_rd = scale * chi

    preds = np.empty(len(z_list), dtype=float)
    for i, q in enumerate(quantities):
        if q == "DH_over_rs":
            preds[i] = dh_over_rd[i]
        elif q == "DM_over_rs":
            preds[i] = dm_over_rd[i]
        elif q == "DV_over_rs":
            preds[i] = np.cbrt(z_list[i] * dm_over_rd[i] ** 2 * dh_over_rd[i])
        else:
            raise ValueError(f"Unknown BAO quantity: {q}")
    return preds


def hubble_predictions(
    z_list: np.ndarray,
    omega_m: float,
    h: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
) -> np.ndarray:
    """Predict physical Hubble expansion rate H(z) [km/s/Mpc] for Cosmic Chronometers."""
    ez = E_flat_general(z_list, omega_m, de_hist=de_hist, w0=w0, wa=wa, omega_r=omega_r)
    return (100.0 * h) * ez


def om_diagnostic(z: np.ndarray, ez: np.ndarray) -> np.ndarray:
    """
    Sahni et al. (2008) model-independent null test for flat Lambda-CDM:
        Om(z) = (E(z)^2 - 1) / ((1 + z)^3 - 1)
    Equals constant Omega_m everywhere in a flat Lambda-CDM universe.
    """
    z_arr = np.asarray(z, dtype=float)
    denom = np.power(1.0 + z_arr, 3.0) - 1.0
    return (np.asarray(ez, dtype=float) ** 2 - 1.0) / denom
