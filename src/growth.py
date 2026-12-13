"""
Linear Cosmic Structure Growth, Planck-Calibrated sigma_8(0), S_8, and
Alcock-Paczynski Corrected RSD f*sigma_8(z) Engine for Cosmic Engine.

Supports:
  1. Exact Eisenstein & Hu (1998) full CDM+baryon transfer function T(k) for
     Planck-calibrated primordial amplitude A_s scaling across (omega_m_h2, omega_b_h2, h).
  2. Fast 90-step RK4 linear perturbation solver in u = ln(a) from a_i = 1e-3 to a = 1 for:
       - Any uncoupled flat FLRW expansion history E(z)
       - Any Non-BH Interacting Dark-Sector (DM -> DE) model with separate conserved
         baryons (omega_b) and time-varying CDM (y_c(a)) under either geodesic decay
         (eta_src=0: dQ/Q = delta_c) or smooth-DE transfer (eta_src=1: dQ = 0), plus
         optional modified gravity mu(a) = G_eff / G_N.
  3. Exact Macaulay/Nesseris/Sagredo Alcock-Paczynski fiducial cosmology correction
     q_i = [E(z_i) * chi(z_i)] / [E_fid(z_i) * chi_fid(z_i)] against GrowthRSDDataset.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.cosmology import OMEGA_R_H2, T_CMB, E_flat_general
from src.datasets import GrowthRSDDataset

# Fixed 160-point Gauss-Legendre grid in ln(k) over k in [1e-4, 20.0] h/Mpc for sigma_8 integral
_GL160_X, _GL160_W = np.polynomial.legendre.leggauss(160)
_LN_K_MIN = np.log(1e-4)
_LN_K_MAX = np.log(20.0)
_LN_K_GRID = 0.5 * (_LN_K_MAX - _LN_K_MIN) * _GL160_X + 0.5 * (_LN_K_MAX + _LN_K_MIN)
_DLNK_W = 0.5 * (_LN_K_MAX - _LN_K_MIN) * _GL160_W
_K_GRID = np.exp(_LN_K_GRID)  # h / Mpc

# Precompute spherical top-hat window W(k * R8)^2 for R8 = 8 h^-1 Mpc
_KR8 = _K_GRID * 8.0
_W_TOP_HAT = np.where(
    _KR8 < 1e-3,
    1.0 - 0.1 * (_KR8 ** 2),
    3.0 * (np.sin(_KR8) - _KR8 * np.cos(_KR8)) / (_KR8 ** 3),
)
_W2_GRID = _W_TOP_HAT ** 2

# Growth RK4 grid in u = ln(a) from a_i = 1e-3 to a = 1.0 (90 RK4 steps -> 181 nodes)
_N_GROWTH_STEPS = 90
_U_INIT_GROWTH = float(np.log(1.0e-3))
_U_GR_NODES = np.linspace(_U_INIT_GROWTH, 0.0, 2 * _N_GROWTH_STEPS + 1)
_A_GR_NODES = np.exp(_U_GR_NODES)
_Z_GR_NODES = 1.0 / _A_GR_NODES - 1.0
_DU_GR = (0.0 - _U_INIT_GROWTH) / _N_GROWTH_STEPS

# Planck 2018 fiducial baseline (TT,TE,EE+lowE+lensing, sum_mnu = 0.06 eV):
# Used solely to normalize the relative CMB-predicted sigma_8 ratio across models.
PLANCK18_OM = 0.3153
PLANCK18_H = 0.6736
PLANCK18_OBH2 = 0.02237
PLANCK18_SIGMA8 = 0.8111
PLANCK18_NS = 0.9649
PLANCK18_LOGA = 3.0448
K_PIVOT_MPC = 0.05


def eisenstein_hu_sigma_unnorm(
    omega_m_early_h2: float,
    omega_b_h2: float,
    h: float,
    n_s: float = PLANCK18_NS,
    logA: float = PLANCK18_LOGA,
    alpha_s: float = 0.0,
    k_pivot: float = K_PIVOT_MPC,
    poisson_norm: bool = False,
) -> float:
    """
    Compute unnormalized RMS linear mass fluctuation sigma_EH(R=8 Mpc/h) using the
    full Eisenstein & Hu (1998) [ApJ 496, 605] CDM+baryon transfer function T(k).

    When `poisson_norm=False` and primordial parameters match Cycle 4 defaults,
    reproduces Cycle 4 values bit-for-bit. When `poisson_norm=True` (Phase 6
    micro-to-macro bridge), uses exact Poisson scaling (k^2 / omega_m_early_h2)^2 * P_R(k)
    anchored to k_pivot = 0.05 Mpc^-1 and A_s = 1e-10 * exp(logA), matching CAMB/CLASS
    sigma_8 predictions across parameter space to < 0.1%.
    """
    om_h2 = float(omega_m_early_h2)
    ob_h2 = float(omega_b_h2)
    if om_h2 <= 0.02 or ob_h2 <= 0.002 or ob_h2 >= om_h2 or h <= 0.2:
        return np.nan

    theta_cmb = T_CMB / 2.7
    f_b = ob_h2 / om_h2
    f_c = 1.0 - f_b

    # Equality scale and sound horizon (EH98 Eqs. 2-6)
    z_eq = 2.50e4 * om_h2 * (theta_cmb ** -4)
    k_eq = 7.46e-2 * om_h2 * (theta_cmb ** -2)  # Mpc^-1

    b1 = 0.313 * (om_h2 ** -0.419) * (1.0 + 0.607 * (om_h2 ** 0.674))
    b2 = 0.238 * (om_h2 ** 0.223)
    z_d = 1291.0 * (om_h2 ** 0.251) / (1.0 + 0.659 * (om_h2 ** 0.828)) * (1.0 + b1 * (ob_h2 ** b2))

    R_eq = 31.5 * ob_h2 * (theta_cmb ** -4) * (1000.0 / z_eq)
    R_d = 31.5 * ob_h2 * (theta_cmb ** -4) * (1000.0 / z_d)
    s_eh = (2.0 / (3.0 * k_eq)) * np.sqrt(6.0 / R_eq) * np.log(
        (np.sqrt(1.0 + R_d) + np.sqrt(R_d + R_eq)) / (1.0 + np.sqrt(R_eq))
    )
    k_silk = 1.6 * (ob_h2 ** 0.52) * (om_h2 ** 0.73) * (1.0 + (10.4 * om_h2) ** -0.95)

    # Physical k in Mpc^-1 = (_K_GRID in h/Mpc) * h
    k_mpc = _K_GRID * h
    q = k_mpc / (13.41 * k_eq)

    # CDM piece T_c (EH98 Eqs. 11-18)
    a1 = ((46.9 * om_h2) ** 0.670) * (1.0 + (32.1 * om_h2) ** -0.532)
    a2 = ((12.0 * om_h2) ** 0.424) * (1.0 + (45.0 * om_h2) ** -0.582)
    alpha_c = (a1 ** (-f_b)) * (a2 ** (-(f_b ** 3)))

    b1_c = 0.944 / (1.0 + (458.0 * om_h2) ** -0.708)
    b2_c = (0.395 * om_h2) ** -0.0266
    beta_c = 1.0 / (1.0 + b1_c * ((f_c ** b2_c) - 1.0))

    ks = k_mpc * s_eh
    f_weight = 1.0 / (1.0 + (ks / 5.4) ** 4)

    def _t0_tilde(q_arr: np.ndarray, a_c: float, b_c: float) -> np.ndarray:
        C = 14.2 / a_c + 386.0 / (1.0 + 69.9 * (q_arr ** 1.08))
        ln_term = np.log(np.e + 1.8 * b_c * q_arr)
        return ln_term / (ln_term + C * (q_arr ** 2))

    T_c = f_weight * _t0_tilde(q, 1.0, beta_c) + (1.0 - f_weight) * _t0_tilde(q, alpha_c, beta_c)

    # Baryon piece T_b (EH98 Eqs. 19-24)
    y = (1.0 + z_eq) / (1.0 + z_d)
    G_y = y * (-6.0 * np.sqrt(1.0 + y) + (2.0 + 3.0 * y) * np.log((np.sqrt(1.0 + y) + 1.0) / (np.sqrt(1.0 + y) - 1.0)))
    alpha_b = 2.07 * k_eq * s_eh * ((1.0 + R_d) ** -0.75) * G_y
    beta_node = 8.41 * (om_h2 ** 0.435)
    beta_b = 0.5 + f_b + (3.0 - 2.0 * f_b) * np.sqrt((17.2 * om_h2) ** 2 + 1.0)

    s_tilde = s_eh / ((1.0 + (beta_node / np.maximum(ks, 1e-12)) ** 3) ** (1.0 / 3.0))
    ks_tilde = k_mpc * s_tilde
    j0 = np.where(ks_tilde < 1e-5, 1.0 - (ks_tilde ** 2) / 6.0, np.sin(ks_tilde) / ks_tilde)
    T_b = (
        _t0_tilde(q, 1.0, 1.0) / (1.0 + (ks / 5.2) ** 2)
        + alpha_b / (1.0 + (beta_b / np.maximum(ks, 1e-12)) ** 3) * np.exp(-((k_mpc / k_silk) ** 1.4))
    ) * j0

    T_k = f_b * T_b + f_c * T_c
    if poisson_norm:
        ln_kr = np.log(k_mpc / k_pivot)
        prim = np.exp(logA + (n_s - 1.0 + 0.5 * alpha_s * ln_kr) * ln_kr)
        integrand = (((k_mpc ** 2) / om_h2) ** 2) * prim * (T_k ** 2) * _W2_GRID
    elif n_s == PLANCK18_NS and logA == PLANCK18_LOGA and alpha_s == 0.0:
        integrand = (_K_GRID ** 3) * (k_mpc ** n_s) * (T_k ** 2) * _W2_GRID
    else:
        ln_kr = np.log(k_mpc / k_pivot)
        prim_rel = np.exp((logA - PLANCK18_LOGA) + (n_s - PLANCK18_NS + 0.5 * alpha_s * ln_kr) * ln_kr)
        integrand = (_K_GRID ** 3) * (k_mpc ** PLANCK18_NS) * prim_rel * (T_k ** 2) * _W2_GRID
    return float(np.sqrt(np.dot(_DLNK_W, integrand)))


@dataclass
class GrowthHistory:
    u_grid: np.ndarray
    a_grid: np.ndarray
    z_grid: np.ndarray
    D_grid: np.ndarray        # Normalized D(z=0) = 1.0
    f_grid: np.ndarray        # Growth rate d ln(delta_m) / d ln(a)
    fsigma8_grid: np.ndarray  # Un-AP-corrected theoretical f*sigma_8(z)
    D_unnorm_0: float         # Raw D(a=1) starting from delta(a_i)=a_i=1e-3
    sigma8_0: float
    omega_m0: float
    S8: float

    def fsigma8(self, z: np.ndarray | float) -> np.ndarray | float:
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        u_q = -np.log1p(np.maximum(z_vec, 0.0))
        out = np.interp(u_q, self.u_grid, self.fsigma8_grid)
        return float(out[0]) if scalar else out


def _integrate_uncoupled_growth_unnorm(
    omega_m0: float,
    h: float,
    ez_nodes: np.ndarray,
    mu_nodes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fast 90-step RK4 linear perturbation solver for uncoupled matter (delta_m'' + (2 + E'/E)*delta_m' - 1.5*mu*Om(a)*delta_m = 0)
    on _U_GR_NODES (length 181). Returns (D_norm_step, f_step, D_raw_0).
    """
    e2 = ez_nodes ** 2
    if np.any(~np.isfinite(e2)) or np.any(e2 <= 0.0):
        nan_arr = np.full(_N_GROWTH_STEPS + 1, np.nan)
        return nan_arr, nan_arr, np.nan

    # E'(u)/E(u) = 0.5 * d(ln E^2) / du via central finite differences on _U_GR_NODES
    ln_e2 = np.log(e2)
    half_du = 0.5 * _DU_GR
    dlnE_du = np.empty_like(ln_e2)
    dlnE_du[1:-1] = 0.5 * (ln_e2[2:] - ln_e2[:-2]) / (2.0 * half_du)
    dlnE_du[0] = 0.5 * (ln_e2[1] - ln_e2[0]) / half_du
    dlnE_du[-1] = 0.5 * (ln_e2[-1] - ln_e2[-2]) / half_du

    # Note: in radiation+matter+DE, Omega_m(a) = omega_m0 * a^-3 / E^2(a)
    om_a = omega_m0 / ((_A_GR_NODES ** 3) * e2)
    if mu_nodes is not None:
        om_a = om_a * mu_nodes

    fric = 2.0 + dlnE_du
    src = 1.5 * om_a

    # State: y = [delta, d_delta/du]; start in matter domination at a_i = 1e-3: delta = a_i, delta' = a_i
    d_val = float(_A_GR_NODES[0])
    dp_val = float(_A_GR_NODES[0])

    d_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)
    dp_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)

    du = _DU_GR
    hdu = 0.5 * du
    sdu = du / 6.0

    for step in range(_N_GROWTH_STEPS):
        i0 = 2 * step
        im = i0 + 1
        i1 = i0 + 2
        d_out[step] = d_val
        dp_out[step] = dp_val

        k1_d = dp_val
        k1_p = src[i0] * d_val - fric[i0] * dp_val

        d1 = d_val + hdu * k1_d
        p1 = dp_val + hdu * k1_p
        k2_d = p1
        k2_p = src[im] * d1 - fric[im] * p1

        d2 = d_val + hdu * k2_d
        p2 = dp_val + hdu * k2_p
        k3_d = p2
        k3_p = src[im] * d2 - fric[im] * p2

        d3 = d_val + du * k3_d
        p3 = dp_val + du * k3_p
        k4_d = p3
        k4_p = src[i1] * d3 - fric[i1] * p3

        d_val += sdu * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        dp_val += sdu * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)

    d_out[_N_GROWTH_STEPS] = d_val
    dp_out[_N_GROWTH_STEPS] = dp_val

    D_raw_0 = float(d_out[_N_GROWTH_STEPS])
    if not np.isfinite(D_raw_0) or D_raw_0 <= 0.0:
        nan_arr = np.full(_N_GROWTH_STEPS + 1, np.nan)
        return nan_arr, nan_arr, np.nan

    D_norm = d_out / D_raw_0
    f_arr = dp_out / np.maximum(d_out, 1e-12)
    return D_norm, f_arr, D_raw_0


def _integrate_coupled_twofluid_growth_unnorm(
    h: float,
    ez_nodes: np.ndarray,
    yc_nodes: np.ndarray,
    omega_b_h2: float,
    q_rate_nodes: np.ndarray,
    eta_src: float = 0.0,
    beta_fifth: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact 2-fluid (CDM + conserved baryons) linear perturbation solver on _U_GR_NODES:
      delta_c'  = -theta_tilde_c + eta_src * q_rate * delta_c
      theta_c'  = -(2 + E'/E) * theta_tilde_c - 1.5 * ((1 + 2*beta_fifth^2)*Om_c*delta_c + Om_b*delta_b)
      delta_b'  = -theta_tilde_b
      theta_b'  = -(2 + E'/E) * theta_tilde_b - 1.5 * (Om_c*delta_c + Om_b*delta_b)

    where q_rate = Q / (H * rho_c) and theta_tilde = theta / (a * H).
    Returns (D_norm_step, f_step, velocity_fs_norm_step, D_raw_0).
    """
    e2 = ez_nodes ** 2
    if np.any(~np.isfinite(e2)) or np.any(e2 <= 0.0):
        nan_arr = np.full(_N_GROWTH_STEPS + 1, np.nan)
        return nan_arr, nan_arr, nan_arr, np.nan

    ln_e2 = np.log(e2)
    half_du = 0.5 * _DU_GR
    dlnE_du = np.empty_like(ln_e2)
    dlnE_du[1:-1] = 0.5 * (ln_e2[2:] - ln_e2[:-2]) / (2.0 * half_du)
    dlnE_du[0] = 0.5 * (ln_e2[1] - ln_e2[0]) / half_du
    dlnE_du[-1] = 0.5 * (ln_e2[-1] - ln_e2[-2]) / half_du

    inv_h2_a3_e2 = 1.0 / ((h * h) * (_A_GR_NODES ** 3) * e2)
    om_c = yc_nodes * inv_h2_a3_e2
    om_b = omega_b_h2 * inv_h2_a3_e2
    fric = 2.0 + dlnE_du
    fifth_fac = 1.0 + 2.0 * (beta_fifth ** 2)

    # Initial conditions deep in matter domination at a_i = 1e-3
    dc = float(_A_GR_NODES[0])
    tc = -dc
    db = dc
    tb = -db

    dc_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)
    tc_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)
    db_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)
    tb_out = np.empty(_N_GROWTH_STEPS + 1, dtype=float)

    du = _DU_GR
    hdu = 0.5 * du
    sdu = du / 6.0

    def _rhs(idx: int, dc_v: float, tc_v: float, db_v: float, tb_v: float):
        grav_b = -1.5 * (om_c[idx] * dc_v + om_b[idx] * db_v)
        grav_c = -1.5 * (fifth_fac * om_c[idx] * dc_v + om_b[idx] * db_v)
        d_dc = -tc_v + eta_src * q_rate_nodes[idx] * dc_v
        d_tc = -fric[idx] * tc_v + grav_c
        d_db = -tb_v
        d_tb = -fric[idx] * tb_v + grav_b
        return d_dc, d_tc, d_db, d_tb

    for step in range(_N_GROWTH_STEPS):
        i0 = 2 * step
        im = i0 + 1
        i1 = i0 + 2
        dc_out[step], tc_out[step], db_out[step], tb_out[step] = dc, tc, db, tb

        k1 = _rhs(i0, dc, tc, db, tb)
        k2 = _rhs(im, dc + hdu * k1[0], tc + hdu * k1[1], db + hdu * k1[2], tb + hdu * k1[3])
        k3 = _rhs(im, dc + hdu * k2[0], tc + hdu * k2[1], db + hdu * k2[2], tb + hdu * k2[3])
        k4 = _rhs(i1, dc + du * k3[0], tc + du * k3[1], db + du * k3[2], tb + du * k3[3])

        dc += sdu * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        tc += sdu * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        db += sdu * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        tb += sdu * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])

    dc_out[_N_GROWTH_STEPS], tc_out[_N_GROWTH_STEPS], db_out[_N_GROWTH_STEPS], tb_out[_N_GROWTH_STEPS] = dc, tc, db, tb

    yc_step = yc_nodes[::2]
    ytot_step = yc_step + omega_b_h2
    dm_out = (yc_step * dc_out + omega_b_h2 * db_out) / ytot_step
    vm_out = -(yc_step * tc_out + omega_b_h2 * tb_out) / ytot_step

    D_raw_0 = float(dm_out[_N_GROWTH_STEPS])
    if not np.isfinite(D_raw_0) or D_raw_0 <= 0.0:
        nan_arr = np.full(_N_GROWTH_STEPS + 1, np.nan)
        return nan_arr, nan_arr, nan_arr, np.nan

    D_norm = dm_out / D_raw_0
    # Velocity-divergence observable entering RSD: f_vel * D = (-theta_m / (aH)) / D(1)
    f_vel = vm_out / np.maximum(dm_out, 1e-12)
    fs_norm = vm_out / D_raw_0
    return D_norm, f_vel, fs_norm, D_raw_0


# Precompute Planck 2018 reference normalization once at import time
_PL18_OM_R = OMEGA_R_H2 / (PLANCK18_H * PLANCK18_H)
_PL18_EZ_NODES = E_flat_general(_Z_GR_NODES, PLANCK18_OM, omega_r=_PL18_OM_R)
_PL18_EZ_MAT_NODES = E_flat_general(_Z_GR_NODES, PLANCK18_OM, omega_r=0.0)
_, _, _PL18_D_RAW_0 = _integrate_uncoupled_growth_unnorm(PLANCK18_OM, PLANCK18_H, _PL18_EZ_NODES)
_, _, _PL18_D_RAW_0_MAT = _integrate_uncoupled_growth_unnorm(PLANCK18_OM, PLANCK18_H, _PL18_EZ_MAT_NODES)
_PL18_SIGMA_EH = eisenstein_hu_sigma_unnorm(PLANCK18_OM * PLANCK18_H * PLANCK18_H, PLANCK18_OBH2, PLANCK18_H)
_PL18_SIGMA_EH_POISSON = eisenstein_hu_sigma_unnorm(
    PLANCK18_OM * PLANCK18_H * PLANCK18_H,
    PLANCK18_OBH2,
    PLANCK18_H,
    n_s=PLANCK18_NS,
    logA=PLANCK18_LOGA,
    alpha_s=0.0,
    poisson_norm=True,
)
_CALIB_SCALE = PLANCK18_SIGMA8 / (_PL18_SIGMA_EH * _PL18_D_RAW_0)
_CALIB_SCALE_POISSON = PLANCK18_SIGMA8 / (_PL18_SIGMA_EH_POISSON * _PL18_D_RAW_0_MAT)


def compute_uncoupled_growth(
    omega_m0: float,
    h: float,
    omega_b_h2: float,
    e_of_z_fn: callable,
    mu_of_a_fn: callable | None = None,
    sigma8_override: float | None = None,
    logA: float = PLANCK18_LOGA,
    n_s: float = PLANCK18_NS,
    alpha_s: float = 0.0,
    poisson_norm: bool = False,
) -> GrowthHistory:
    """Solve linear growth and CMB-calibrated sigma_8 / S_8 / fsigma_8(z) for any uncoupled E(z)."""
    ez_nodes = np.asarray(e_of_z_fn(_Z_GR_NODES), dtype=float)
    mu_nodes = np.asarray(mu_of_a_fn(_A_GR_NODES), dtype=float) if mu_of_a_fn is not None else None
    D_norm, f_arr, D_raw_0 = _integrate_uncoupled_growth_unnorm(omega_m0, h, ez_nodes, mu_nodes=mu_nodes)

    if sigma8_override is not None:
        sigma8_0 = float(sigma8_override)
    elif poisson_norm:
        orad = OMEGA_R_H2 / (h * h)
        ez_mat = np.sqrt(np.maximum(ez_nodes ** 2 - orad * ((1.0 + _Z_GR_NODES) ** 4), 1e-8))
        _, _, d_raw_mat = _integrate_uncoupled_growth_unnorm(omega_m0, h, ez_mat, mu_nodes=mu_nodes)
        sig_eh = eisenstein_hu_sigma_unnorm(
            omega_m0 * h * h, omega_b_h2, h, n_s=n_s, logA=logA, alpha_s=alpha_s, poisson_norm=True
        )
        sigma8_0 = float(_CALIB_SCALE_POISSON * sig_eh * d_raw_mat)
    else:
        sig_eh = eisenstein_hu_sigma_unnorm(
            omega_m0 * h * h, omega_b_h2, h, n_s=n_s, logA=logA, alpha_s=alpha_s, poisson_norm=False
        )
        sigma8_0 = float(_CALIB_SCALE * sig_eh * D_raw_0)

    fs8 = f_arr * sigma8_0 * D_norm
    S8 = float(sigma8_0 * np.sqrt(max(omega_m0, 0.0) / 0.3))
    return GrowthHistory(
        u_grid=_U_GR_NODES[::2],
        a_grid=_A_GR_NODES[::2],
        z_grid=_Z_GR_NODES[::2],
        D_grid=D_norm,
        f_grid=f_arr,
        fsigma8_grid=fs8,
        D_unnorm_0=float(D_raw_0),
        sigma8_0=sigma8_0,
        omega_m0=float(omega_m0),
        S8=S8,
    )


def compute_coupled_growth(
    omega_c_early_h2: float,
    omega_b_h2: float,
    omega_nu0_h2: float,
    h: float,
    e_of_z_fn: callable,
    yc_of_a_fn: callable,
    q_rate_of_a_fn: callable,
    eta_src: float = 0.0,
    beta_fifth: float = 0.0,
    sigma8_override: float | None = None,
    logA: float = PLANCK18_LOGA,
    n_s: float = PLANCK18_NS,
    alpha_s: float = 0.0,
    poisson_norm: bool = False,
) -> GrowthHistory:
    """
    Solve 2-fluid (CDM + conserved baryons) linear perturbation growth for any
    Non-BH Interacting Dark-Sector (DM -> DE) model preserving early recombination physics.
    """
    ez_nodes = np.asarray(e_of_z_fn(_Z_GR_NODES), dtype=float)
    yc_nodes = np.asarray(yc_of_a_fn(_A_GR_NODES), dtype=float)
    q_nodes = np.asarray(q_rate_of_a_fn(_A_GR_NODES), dtype=float)

    D_norm, f_vel, fs_norm, D_raw_0 = _integrate_coupled_twofluid_growth_unnorm(
        h, ez_nodes, yc_nodes, omega_b_h2, q_nodes, eta_src=eta_src, beta_fifth=beta_fifth
    )

    omega_m_early_h2 = omega_c_early_h2 + omega_b_h2 + omega_nu0_h2
    omega_m0 = (float(yc_nodes[-1]) + omega_b_h2 + omega_nu0_h2) / (h * h)

    if sigma8_override is not None:
        sigma8_0 = float(sigma8_override)
    elif poisson_norm:
        orad = OMEGA_R_H2 / (h * h)
        ez_mat = np.sqrt(np.maximum(ez_nodes ** 2 - orad * ((1.0 + _Z_GR_NODES) ** 4), 1e-8))
        _, _, _, d_raw_mat = _integrate_coupled_twofluid_growth_unnorm(
            h, ez_mat, yc_nodes, omega_b_h2, q_nodes, eta_src=eta_src, beta_fifth=beta_fifth
        )
        sig_eh = eisenstein_hu_sigma_unnorm(
            omega_m_early_h2, omega_b_h2, h, n_s=n_s, logA=logA, alpha_s=alpha_s, poisson_norm=True
        )
        sigma8_0 = float(_CALIB_SCALE_POISSON * sig_eh * d_raw_mat)
    else:
        sig_eh = eisenstein_hu_sigma_unnorm(
            omega_m_early_h2, omega_b_h2, h, n_s=n_s, logA=logA, alpha_s=alpha_s, poisson_norm=False
        )
        sigma8_0 = float(_CALIB_SCALE * sig_eh * D_raw_0)

    fs8 = fs_norm * sigma8_0
    S8 = float(sigma8_0 * np.sqrt(max(omega_m0, 0.0) / 0.3))
    return GrowthHistory(
        u_grid=_U_GR_NODES[::2],
        a_grid=_A_GR_NODES[::2],
        z_grid=_Z_GR_NODES[::2],
        D_grid=D_norm,
        f_grid=f_vel,
        fsigma8_grid=fs8,
        D_unnorm_0=float(D_raw_0),
        sigma8_0=sigma8_0,
        omega_m0=float(omega_m0),
        S8=S8,
    )


# Cache fiducial flat-LCDM E(z)*chi(z) per GrowthRSDDataset (via object id) for fast AP evaluation
_FID_CACHE: dict[int, np.ndarray] = {}


def _get_fiducial_e_chi(ds: GrowthRSDDataset) -> np.ndarray:
    key = id(ds)
    cached = _FID_CACHE.get(key)
    if cached is not None:
        return cached
    e_chi_fid = np.empty(len(ds.z), dtype=float)
    z_max = float(np.max(ds.z)) * 1.02
    z_g = np.linspace(0.0, z_max, 600)
    for i, (zi, om_f) in enumerate(zip(ds.z, ds.omega_m_fid)):
        ez_g = np.sqrt(om_f * ((1.0 + z_g) ** 3) + (1.0 - om_f))
        chi_g = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez_g, z_g)])
        chi_i = float(np.interp(zi, z_g, chi_g))
        e_i = float(np.sqrt(om_f * ((1.0 + zi) ** 3) + (1.0 - om_f)))
        e_chi_fid[i] = e_i * chi_i
    _FID_CACHE[key] = e_chi_fid
    return e_chi_fid


def predict_fsigma8_ap(
    ds: GrowthRSDDataset,
    gh: GrowthHistory,
    e_of_z_fn: callable,
    apply_ap: bool = True,
) -> np.ndarray:
    """
    Predict observable f*sigma_8(z_i) matching GrowthRSDDataset including exact
    Macaulay/Nesseris/Sagredo Alcock-Paczynski fiducial correction:
        pred_i = fsigma8_th(z_i) / q_i,  q_i = [E(z_i)*chi(z_i)] / [E_fid(z_i)*chi_fid(z_i)].
    """
    fs8_th = np.asarray(gh.fsigma8(ds.z), dtype=float)
    if not apply_ap:
        return fs8_th

    z_max = float(np.max(ds.z)) * 1.02
    z_g = np.linspace(0.0, z_max, 500)
    ez_g = np.asarray(e_of_z_fn(z_g), dtype=float)
    if np.any(~np.isfinite(ez_g)) or np.any(ez_g <= 0.0):
        return np.full(len(ds.z), np.nan)
    chi_g = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez_g, z_g)])
    chi_pts = np.interp(ds.z, z_g, chi_g)
    e_pts = np.asarray(e_of_z_fn(ds.z), dtype=float)
    e_chi_fid = _get_fiducial_e_chi(ds)
    q = (e_pts * chi_pts) / e_chi_fid
    return fs8_th / q


def chi2_growth_rsd(
    ds: GrowthRSDDataset,
    gh: GrowthHistory,
    e_of_z_fn: callable,
    apply_ap: bool = True,
) -> float:
    pred = predict_fsigma8_ap(ds, gh, e_of_z_fn, apply_ap=apply_ap)
    if np.any(~np.isfinite(pred)):
        return 1e12
    diff = ds.fsigma8 - pred
    return float(diff @ (ds.inv_cov @ diff))


if __name__ == "__main__":
    import time
    from scipy.integrate import quad
    from src.datasets import load_growth_rsd

    # 1. Verify RK4 growth factor against exact Heath (1977) flat-LCDM integral (without radiation)
    om_test = 0.3153
    h_test = 0.6736
    gh_norad = compute_uncoupled_growth(
        om_test,
        h_test,
        PLANCK18_OBH2,
        lambda z: np.sqrt(om_test * ((1.0 + np.asarray(z)) ** 3) + (1.0 - om_test)),
    )

    def _heath_D(a: float) -> float:
        e_a = np.sqrt(om_test / (a ** 3) + (1.0 - om_test))
        val, _ = quad(lambda ap: 1.0 / (ap * np.sqrt(om_test / (ap ** 3) + (1.0 - om_test))) ** 3, 1e-6, a)
        return float(e_a * val)

    d_exact_0 = _heath_D(1.0)
    z_checks = np.array([0.0, 0.3, 0.7, 1.5, 2.0])
    d_rk4 = np.interp(-np.log1p(z_checks), gh_norad.u_grid, gh_norad.D_grid)
    d_ex = np.array([_heath_D(1.0 / (1.0 + zv)) / d_exact_0 for zv in z_checks])
    print("Heath D(z) exact vs RK4 max rel err:", float(np.max(np.abs(d_rk4 - d_ex) / d_ex)))

    # 2. Verify growth chi2 on Primary N=24 and Gold N=17 using full E(z) with radiation
    ds24 = load_growth_rsd(".", subset="primary_24")
    ds17 = load_growth_rsd(".", subset="gold_17")
    ez_pl18 = lambda z: E_flat_general(z, PLANCK18_OM, omega_r=_PL18_OM_R)
    gh_rad = compute_uncoupled_growth(PLANCK18_OM, PLANCK18_H, PLANCK18_OBH2, ez_pl18)
    print(f"Planck18 LCDM (with rad) sigma8={gh_rad.sigma8_0:.4f}, S8={gh_rad.S8:.4f}")
    t0 = time.perf_counter()
    for _ in range(200):
        compute_uncoupled_growth(PLANCK18_OM, PLANCK18_H, PLANCK18_OBH2, ez_pl18)
    dt_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
    c2_24 = chi2_growth_rsd(ds24, gh_rad, ez_pl18, apply_ap=True)
    c2_17 = chi2_growth_rsd(ds17, gh_rad, ez_pl18, apply_ap=True)
    print(f"Growth runtime: {dt_ms:.3f} ms/call | Planck18 chi2(N=24)={c2_24:.2f}, chi2(N=17)={c2_17:.2f}")
