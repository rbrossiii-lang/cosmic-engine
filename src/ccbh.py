"""
Cosmologically Coupled Black Hole (CCBH) background engine and exact massive-neutrino
thermodynamics for Cosmic Engine.

Implements self-consistent flat FLRW integration of baryon conversion into black holes
with mass-to-scale-factor coupling M_bh proportional to a^k (k = -3 w_phys):
  - For a < a_i (z > z_onset = 20): no stellar/BH conversion, comoving baryon density
    equals primordial omega_b_proj and dark energy density is zero.
  - For a >= a_i in u = ln(a):
        dy_b  / du = -Xi * K_SFRD * psi(z) / h_tilde(u)
        dy_de / du = +Xi * K_SFRD * psi(z) / (h_tilde(u) * a^k)
    where y_b(u) = a^3 * rho_b / rho_c100, y_de(u) = a^(3-k) * rho_de / rho_c100,
    and h_tilde(u) = sqrt((omega_c + y_b(u))/a^3 + rho_rad_h2(a) + y_de(u)/a^(3-k)).

Supports fixed k=3 (vacuum-like CCBH with 3 free cosmological parameters, matching LCDM)
and thawing k <= 3, multiple Cosmic Star Formation Rate Density (SFRD) brackets
(MadauFragos17, MadauDickinson14, Trinca24, Matthews21_MF17), and exact 48-point
Gauss-Legendre Fermi-Dirac massive neutrino density thermodynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.cosmology import (
    C_KM_S,
    OMEGA_GAMMA_H2,
    OMEGA_R_H2,
    z_star_hu_sugiyama,
)

# Physical unit conversion constants verified against astropy IAU/CODATA:
# H100 = 100 km/s/Mpc in Julian yr^-1; rho_c100 = 3 H100^2 / (8 pi G) in Msun / Mpc^3.
H100_PER_YR = 1.022712165045695e-10
RHO_C100_MSUN_MPC3 = 2.77536627245708e11
K_SFRD = 1.0 / (H100_PER_YR * RHO_C100_MSUN_MPC3)  # ~0.03523111 yr * Mpc^3 / Msun
AGE_UNIT_GYR = 1.0e-9 / H100_PER_YR  # ~9.777922 Gyr

# Neutrino physics consistent with OMEGA_R_H2 in src/cosmology.py:
# OMEGA_NU_MASSLESS_H2 = OMEGA_R_H2 - OMEGA_GAMMA_H2 = 1.707977e-5 (N_eff = 3.046).
OMEGA_NU_MASSLESS_H2 = OMEGA_R_H2 - OMEGA_GAMMA_H2
# Effective single-species temperature in eV calibrated so 3 degenerate neutrinos
# approach sum_mnu / 93.14 in the non-relativistic limit (y -> inf).
# Check: (I(y)/I(0)) * OMEGA_NU_MASSLESS_H2 * a^-4 -> (sum_mnu / 93.14) * a^-3.
_FD_ZETA3 = 1.2020569031595942
_FD_I0 = 7.0 * (np.pi ** 4) / 120.0
_FD_RATIO_NR = 1.5 * _FD_ZETA3 / _FD_I0
# 93.14 eV factor gives exact Planck sum_mnu / 93.14 late-time omega_nu.
_T_NU_EFF_EV = (OMEGA_NU_MASSLESS_H2 * _FD_RATIO_NR * 93.14) / 3.0  # ~1.678e-4 eV

# Precompute 48-pt Gauss-Legendre quadrature mapped to q in [0, inf) via q = 4u/(1-u)
_GL48_X, _GL48_W_UNIT = np.polynomial.legendre.leggauss(48)
_GL48_U = 0.5 * (_GL48_X + 1.0)
_GL48_DU = 0.5 * _GL48_W_UNIT
_GL48_Q = 4.0 * _GL48_U / (1.0 - _GL48_U)
_GL48_DQ = 4.0 / ((1.0 - _GL48_U) ** 2)
# Weight includes FD kernel q^2 / (e^q + 1) and normalization 1 / I(0)
with np.errstate(over="ignore"):
    _FD_EXP = np.exp(_GL48_Q)
_GL48_FD_W = (_GL48_Q ** 2) / (_FD_EXP + 1.0) * _GL48_DQ * _GL48_DU / _FD_I0
_GL48_Q2 = _GL48_Q ** 2

# Rescale tiny <1e-13 quadrature residual so the massless y=0 moment sum(_GL48_FD_W * _GL48_Q) == 1.0 exactly.
_GL48_FD_W = _GL48_FD_W / np.sum(_GL48_FD_W * _GL48_Q)

# Standard 48-pt Gauss-Legendre on [-1, 1] for distance / sound horizon integrals
_DIST_X, _DIST_W = np.polynomial.legendre.leggauss(48)

# Pre-star-formation onset redshift and scale factor
Z_ONSET = 20.0
A_ONSET = 1.0 / (1.0 + Z_ONSET)
U_ONSET = float(np.log(A_ONSET))

# High-z JWST + CAT SFRD knot table digitized from Trinca et al. (2024) Fig. 3 (total Pop II+III)
_TRINCA24_Z = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0], dtype=float)
_TRINCA24_LOG10_PSI = np.array([-1.05, -0.95, -0.98, -1.12, -1.32, -1.60, -2.05, -2.85], dtype=float)

# Lower-bound UV-only high-z SFRD (Harikane+24 style steep drop without dust/Pop III boost),
# joined continuously to MF17 at z=4 without the 2.29x radio boost.
_UV_ONLY_Z = np.array([4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0], dtype=float)
_UV_ONLY_LOG10_PSI = np.array([-1.4103, -1.55, -1.72, -2.10, -2.55, -3.05, -3.75, -4.70], dtype=float)


def rho_nu_h2(a: np.ndarray | float, sum_mnu_ev: float = 0.06) -> np.ndarray | float:
    """
    Exact Fermi-Dirac energy density omega_nu(a) = rho_nu(a) / rho_c100 (multiplied by a^0,
    i.e., actual physical density divided by rho_c100, NOT comoving!).
    Matches OMEGA_NU_MASSLESS_H2 / a^4 as a -> 0 and (sum_mnu_ev / 93.14) / a^3 as a -> 1
    when m_nu >> T_nu.
    """
    a_arr = np.asarray(a, dtype=float)
    scalar = a_arr.ndim == 0
    if scalar:
        a_arr = a_arr.reshape(1)

    if sum_mnu_ev <= 0.0:
        out = OMEGA_NU_MASSLESS_H2 / (a_arr ** 4)
        return float(out[0]) if scalar else out

    m_nu = sum_mnu_ev / 3.0
    y = (m_nu / _T_NU_EFF_EV) * a_arr  # shape (N,)
    # Integral int q^2 sqrt(q^2 + y^2) / (e^q + 1) dq / I(0)
    ratio = np.sqrt(_GL48_Q2[None, :] + (y[:, None] ** 2)) @ _GL48_FD_W
    out = OMEGA_NU_MASSLESS_H2 * ratio / (a_arr ** 4)
    return float(out[0]) if scalar else out


def rho_rad_tot_h2(a: np.ndarray | float, sum_mnu_ev: float = 0.06) -> np.ndarray | float:
    """Total photon + massive neutrino density normalized by rho_c100."""
    a_arr = np.asarray(a, dtype=float)
    return OMEGA_GAMMA_H2 / (a_arr ** 4) + rho_nu_h2(a_arr, sum_mnu_ev)


def sfrd_psi(z: np.ndarray | float, model: str = "Trinca24") -> np.ndarray | float:
    """
    Cosmic Star Formation Rate Density psi(z) in Msun / yr / Mpc^3.
    Models:
      - 'MadauFragos17': 0.01 * (1+z)^2.6 / (1 + ((1+z)/3.2)^6.2)
      - 'MadauDickinson14': 0.015 * (1+z)^2.7 / (1 + ((1+z)/2.9)^5.6)
      - 'Trinca24': MF17 scaled at z<=4 for continuity (~2.29x, matching Matthews+21 radio),
                    and JWST/CAT high-z plateau at z>4 up to z=20.
      - 'Matthews21_MF17': same ~2.29x radio scaling applied to full MF17 at all z (ablation).
    """
    z_arr = np.asarray(z, dtype=float)
    scalar = z_arr.ndim == 0
    z_vec = np.atleast_1d(z_arr)
    opz = 1.0 + z_vec

    def _mf17(zp1: np.ndarray) -> np.ndarray:
        return 0.01 * (zp1 ** 2.6) / (1.0 + (zpz := zp1 / 3.2) ** 6.2)  # noqa: F841

    if model == "MadauFragos17":
        out = 0.01 * (opz ** 2.6) / (1.0 + (opz / 3.2) ** 6.2)
    elif model == "MadauDickinson14":
        out = 0.015 * (opz ** 2.7) / (1.0 + (opz / 2.9) ** 5.6)
    elif model == "Matthews21_MF17":
        mf17_z4 = 0.01 * (5.0 ** 2.6) / (1.0 + (5.0 / 3.2) ** 6.2)
        scale = (10.0 ** _TRINCA24_LOG10_PSI[0]) / mf17_z4
        out = scale * 0.01 * (opz ** 2.6) / (1.0 + (opz / 3.2) ** 6.2)
    elif model == "Trinca24":
        mf17_z4 = 0.01 * (5.0 ** 2.6) / (1.0 + (5.0 / 3.2) ** 6.2)
        scale = (10.0 ** _TRINCA24_LOG10_PSI[0]) / mf17_z4
        out = np.empty_like(z_vec)
        low = z_vec <= 4.0
        out[low] = scale * 0.01 * (opz[low] ** 2.6) / (1.0 + (opz[low] / 3.2) ** 6.2)
        high = ~low
        if np.any(high):
            log10_p = np.interp(
                z_vec[high],
                _TRINCA24_Z,
                _TRINCA24_LOG10_PSI,
                left=_TRINCA24_LOG10_PSI[0],
                right=-30.0,
            )
            out[high] = np.where(z_vec[high] <= Z_ONSET, 10.0 ** log10_p, 0.0)
    elif model == "Harikane24_UV":
        out = np.empty_like(z_vec)
        low = z_vec <= 4.0
        out[low] = 0.01 * (opz[low] ** 2.6) / (1.0 + (opz[low] / 3.2) ** 6.2)
        high = ~low
        if np.any(high):
            log10_p = np.interp(
                z_vec[high],
                _UV_ONLY_Z,
                _UV_ONLY_LOG10_PSI,
                left=_UV_ONLY_LOG10_PSI[0],
                right=-30.0,
            )
            out[high] = np.where(z_vec[high] <= Z_ONSET, 10.0 ** log10_p, 0.0)
    else:
        raise ValueError(f"Unknown SFRD model: {model}")

    out = np.where(z_vec > Z_ONSET, 0.0, np.maximum(out, 0.0))
    return float(out[0]) if scalar else out


# Precomputed ODE grid cache per SFRD model (80 RK4 steps -> 161 u nodes)
_N_RK4_STEPS = 80
_U_NODES = np.linspace(U_ONSET, 0.0, 2 * _N_RK4_STEPS + 1)  # indices 0, 2, ..., 160 are steps; odd are midpoints
_A_NODES = np.exp(_U_NODES)
_Z_NODES = 1.0 / _A_NODES - 1.0
_INV_A3_NODES = 1.0 / (_A_NODES ** 3)
_DU_RK4 = (0.0 - U_ONSET) / _N_RK4_STEPS

# Precompute photon & fiducial sum_mnu=0.06 neutrino densities on ODE grid
_RHO_GAMMA_NODES = OMEGA_GAMMA_H2 / (_A_NODES ** 4)
_RHO_RAD_MNU006_NODES = _RHO_GAMMA_NODES + rho_nu_h2(_A_NODES, 0.06)
_RHO_RAD_MNU000_NODES = _RHO_GAMMA_NODES + rho_nu_h2(_A_NODES, 0.0)

# Precompute recombination-era GL48 nodes for sound horizon (fixed z <= 1e5 -> a <= 1/1090)
_SFRD_CACHE: dict[str, np.ndarray] = {}


def _get_sfrd_nodes(sfrd_model: str) -> np.ndarray:
    arr = _SFRD_CACHE.get(sfrd_model)
    if arr is None:
        arr = K_SFRD * np.asarray(sfrd_psi(_Z_NODES, model=sfrd_model), dtype=float)
        _SFRD_CACHE[sfrd_model] = arr
    return arr


@dataclass
class CCBHHistory:
    sfrd_model: str
    omega_c_h2: float
    omega_b_proj: float
    Xi: float
    k: float
    sum_mnu: float
    is_valid: bool

    # Scalar derived parameters (zero-safed when invalid)
    h0: float = np.nan
    h: float = np.nan
    omega_b0: float = np.nan
    omega_nu0: float = np.nan
    omega_m0_h2: float = np.nan
    omega_m0: float = np.nan
    omega_de0_h2: float = np.nan
    omega_de0: float = np.nan
    omega_m_early_h2: float = np.nan
    omega_cb_early_h2: float = np.nan
    baryon_survival_frac: float = np.nan

    # Grid values on u in [U_ONSET, 0.0] (length 81)
    u_grid: np.ndarray | None = None
    a_grid: np.ndarray | None = None
    z_grid: np.ndarray | None = None
    h_tilde_grid: np.ndarray | None = None
    yb_grid: np.ndarray | None = None
    yde_grid: np.ndarray | None = None
    rho_de_h2_grid: np.ndarray | None = None

    def E(self, z: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless Hubble parameter E(z) = H(z) / H0 for any z >= 0."""
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        out = np.empty_like(z_vec)

        late = z_vec <= Z_ONSET
        if np.any(late):
            u_q = -np.log1p(z_vec[late])
            ht_q = np.interp(u_q, self.u_grid, self.h_tilde_grid)
            out[late] = ht_q / self.h
        high = ~late
        if np.any(high):
            a_h = 1.0 / (1.0 + z_vec[high])
            rad_h = rho_rad_tot_h2(a_h, self.sum_mnu)
            ht_h = np.sqrt((self.omega_c_h2 + self.omega_b_proj) / (a_h ** 3) + rad_h)
            out[high] = ht_h / self.h

        return float(out[0]) if scalar else out

    def H(self, z: np.ndarray | float) -> np.ndarray | float:
        """Hubble parameter H(z) in km / s / Mpc."""
        return self.h0 * self.E(z)

    def de_density_ratio(self, z: np.ndarray | float) -> np.ndarray | float:
        """Physical CCBH dark energy density rho_de(z) / rho_de(0)."""
        if self.omega_de0_h2 <= 0.0:
            return np.nan
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        out = np.zeros_like(z_vec)
        late = z_vec <= Z_ONSET
        if np.any(late):
            u_q = -np.log1p(z_vec[late])
            out[late] = np.interp(u_q, self.u_grid, self.rho_de_h2_grid) / self.omega_de0_h2
        return float(out[0]) if scalar else out

    def apparent_de_ratio(self, z: np.ndarray | float) -> np.ndarray | float:
        """
        Apparent dark energy ratio f_DE_eff(z) inferred when assuming constant today's
        matter density omega_m0 = omega_c + omega_b(0) + omega_nu0:
            rho_de_eff(z) / rho_de0 = [rho_de(z) + (omega_b(z) - omega_b(0))*(1+z)^3] / rho_de0
        (plus minor neutrino relativistic correction at high z).
        """
        if self.omega_de0_h2 <= 0.0:
            return np.nan
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        u_q = -np.log1p(np.minimum(z_vec, Z_ONSET))
        yb_q = np.where(z_vec <= Z_ONSET, np.interp(u_q, self.u_grid, self.yb_grid), self.omega_b_proj)
        rho_de_q = np.where(z_vec <= Z_ONSET, np.interp(u_q, self.u_grid, self.rho_de_h2_grid), 0.0)
        eff = rho_de_q + (yb_q - self.omega_b0) * ((1.0 + z_vec) ** 3)
        out = eff / self.omega_de0_h2
        return float(out[0]) if scalar else out

    def apparent_w_eff(self, z: np.ndarray | float) -> np.ndarray | float:
        """Effective equation-of-state w_eff(z) = -1 + (1/3) d ln rho_de_eff / d ln(1+z)."""
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        eps = 1.0e-3 * (1.0 + z_vec)
        zp = z_vec + eps
        zm = np.maximum(0.0, z_vec - eps)
        fp = np.maximum(np.asarray(self.apparent_de_ratio(zp)), 1e-12)
        fm = np.maximum(np.asarray(self.apparent_de_ratio(zm)), 1e-12)
        dlna = np.log1p(zp) - np.log1p(zm)
        out = -1.0 + (1.0 / 3.0) * (np.log(fp) - np.log(fm)) / dlna
        return float(out[0]) if scalar else out

    def comoving_distance_grid(self, z_targets: np.ndarray, n_grid: int = 500) -> np.ndarray:
        """Fast vectorized comoving distance D_M(z) [Mpc] using cumulative_trapezoid."""
        z_arr = np.asarray(z_targets, dtype=float)
        z_max = max(float(np.max(z_arr)) * 1.001, 1.0e-4)
        z_g = np.linspace(0.0, z_max, n_grid)
        ez = self.E(z_g)
        if np.any(~np.isfinite(ez)) or np.any(ez <= 0.0):
            return np.full_like(z_arr, np.nan, dtype=float)
        inv_e = 1.0 / ez
        chi_g = np.concatenate([[0.0], cumulative_trapezoid(inv_e, z_g)])
        return (C_KM_S / self.h0) * np.interp(z_arr, z_g, chi_g)

    def comoving_distance(self, z: np.ndarray | float) -> np.ndarray | float:
        """Line-of-sight comoving distance D_M(z) in Mpc for flat universe."""
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        if not scalar and len(z_vec) > 32 and float(np.max(z_vec)) <= Z_ONSET:
            return self.comoving_distance_grid(z_vec)

        out = np.empty_like(z_vec)
        pref = C_KM_S / self.h0
        for i, zi in enumerate(z_vec):
            if zi <= 0.0:
                out[i] = 0.0
                continue
            if zi <= 12.0:
                zp = 0.5 * zi * (_DIST_X + 1.0)
                ez = self.E(zp)
                out[i] = pref * 0.5 * zi * float(np.dot(_DIST_W, 1.0 / ez))
            else:
                # Split at Z_ONSET and integrate high-z smoothly in a = 1/(1+z)
                a_min = 1.0 / (1.0 + zi)
                a_split = A_ONSET
                # [0, Z_ONSET] in z
                z_lo = 0.5 * Z_ONSET * (_DIST_X + 1.0)
                i_lo = 0.5 * Z_ONSET * float(np.dot(_DIST_W, 1.0 / self.E(z_lo)))
                # [a_min, a_split] in a: integral dz / E(z) = integral da / (a^2 E(a))
                a_hi = 0.5 * (a_split - a_min) * _DIST_X + 0.5 * (a_split + a_min)
                z_hi = 1.0 / a_hi - 1.0
                e_hi = self.E(z_hi)
                i_hi = 0.5 * (a_split - a_min) * float(np.dot(_DIST_W, 1.0 / (a_hi * a_hi * e_hi)))
                out[i] = pref * (i_lo + i_hi)
        return float(out[0]) if scalar else out

    def distance_modulus_sn(self, z_cmb: np.ndarray, z_hel: np.ndarray) -> np.ndarray:
        """Fast vectorized supernova distance modulus mu = 5 log10((1+z_hel) * D_M(z_cmb)) + 25."""
        dm = self.comoving_distance_grid(z_cmb)
        if np.any(~np.isfinite(dm)) or np.any(dm <= 0.0):
            return np.full_like(z_cmb, np.nan, dtype=float)
        return 5.0 * np.log10((1.0 + z_hel) * dm) + 25.0

    def luminosity_distance(self, z: np.ndarray | float) -> np.ndarray | float:
        """Luminosity distance d_L(z) in Mpc."""
        z_arr = np.asarray(z, dtype=float)
        return (1.0 + z_arr) * np.asarray(self.comoving_distance(z_arr))

    def distance_modulus(self, z: np.ndarray | float) -> np.ndarray | float:
        """Distance modulus mu(z) = 5 log10(d_L / 10 pc) = 5 log10(d_L / Mpc) + 25."""
        dl = np.asarray(self.luminosity_distance(z))
        return 5.0 * np.log10(np.maximum(dl, 1.0e-30)) + 25.0

    def hubble_distance(self, z: np.ndarray | float) -> np.ndarray | float:
        """Hubble distance D_H(z) = c / H(z) in Mpc."""
        return C_KM_S / np.asarray(self.H(z))

    def volume_distance(self, z: np.ndarray | float) -> np.ndarray | float:
        """Angle-averaged BAO distance D_V(z) = [z D_M(z)^2 D_H(z)]^(1/3) in Mpc."""
        z_arr = np.asarray(z, dtype=float)
        dm = np.asarray(self.comoving_distance(z_arr))
        dh = np.asarray(self.hubble_distance(z_arr))
        return (z_arr * dm * dm * dh) ** (1.0 / 3.0)

    def age_gyr(self, z: np.ndarray | float) -> np.ndarray | float:
        """
        Age of the Universe at redshift z in Gyr:
            t(z) = (AGE_UNIT_GYR) * integral_{0}^{a(z)} da / (a * h_tilde(a)).
        Integrated in y = sqrt(a) from 0 to sqrt(1/(1+z)) using 48-pt GL so radiation era
        is smoothly captured without an integrable singularity at a=0.
        """
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        out = np.empty_like(z_vec)
        for i, zi in enumerate(z_vec):
            a_max = 1.0 / (1.0 + zi)
            y_max = np.sqrt(a_max)
            # da / (a * h_tilde) = 2 dy / (y * h_tilde) = 2 dy / sqrt((omega_c+yb)/y^4 + rad*y^2 + ...)
            y_pts = 0.5 * y_max * (_DIST_X + 1.0)
            a_pts = y_pts * y_pts
            z_pts = 1.0 / a_pts - 1.0
            # h_tilde(a) = h * E(z)
            ht_pts = self.h * np.asarray(self.E(z_pts))
            integrand = 2.0 / (y_pts * ht_pts)
            out[i] = AGE_UNIT_GYR * 0.5 * y_max * float(np.dot(_DIST_W, integrand))
        return float(out[0]) if scalar else out

    def sound_horizon_star(self, z_star: float) -> float:
        """
        Physical comoving sound horizon r_s(z_star) in Mpc using early-universe
        primordial densities (omega_b_proj, omega_c, and massive neutrino thermodynamics).
        """
        a_max = 1.0 / (1.0 + z_star)
        rb_pref = 3.0 * self.omega_b_proj / (4.0 * OMEGA_GAMMA_H2)
        a_pts = 0.5 * a_max * (_DIST_X + 1.0)
        rad_pts = rho_rad_tot_h2(a_pts, self.sum_mnu)
        ht_pts = np.sqrt(self.omega_cb_early_h2 / (a_pts ** 3) + rad_pts)
        cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_pts))
        integral = 0.5 * a_max * float(np.dot(_DIST_W, 1.0 / (a_pts * a_pts * ht_pts * cs_inv)))
        return (C_KM_S / 100.0) * integral

    def cmb_compressed_and_rd(self) -> tuple[float, float, float, float]:
        """
        Return Planck compressed CMB observables (R, l_A, omega_b_h2) and BAO drag scale r_d [Mpc].
        Early-universe quantities (z_star, r_s(z_star), r_d, omega_b_h2, sqrt(omega_m_proj))
        strictly use primordial pre-star-formation densities (omega_b_proj, omega_c_h2), while
        D_M(z_star) integrates across the full coupled late-time expansion H(z).
        """
        if not self.is_valid or not np.isfinite(self.h):
            return np.nan, np.nan, np.nan, np.nan
        if self.omega_cb_early_h2 <= 0.01 or self.omega_b_proj <= 0.001:
            return np.nan, np.nan, np.nan, np.nan

        # Early-time peak driving & z_star see pre-recombination non-relativistic matter
        # (CDM + primordial baryons; neutrinos are still relativistic at z_star=1090 for sum_mnu < 0.5 eV).
        # Anchoring to +0.000644 ensures exact identity with Planck's sum_mnu=0.06 calibration of R
        # while preventing late-time neutrino mass from mimicking early CDM.
        omega_m_cmb_eff_h2 = self.omega_cb_early_h2 + 0.000644
        z_star = z_star_hu_sugiyama(omega_m_cmb_eff_h2, self.omega_b_proj) - 2.0
        dm_star = float(self.comoving_distance(z_star))
        rs_star = float(self.sound_horizon_star(z_star))
        r_d = 55.154 * np.exp(-72.3 * ((self.omega_nu0 + 0.0006) ** 2)) / (
            (self.omega_cb_early_h2 ** 0.25351) * (self.omega_b_proj ** 0.12807)
        )
        if not (np.isfinite(dm_star) and np.isfinite(rs_star) and np.isfinite(r_d) and rs_star > 0):
            return np.nan, np.nan, np.nan, np.nan

        R = float(np.sqrt(omega_m_cmb_eff_h2) * (100.0 / C_KM_S) * dm_star)
        l_A = float(np.pi * dm_star / rs_star)
        return R, l_A, float(self.omega_b_proj), float(r_d)

    def bao_predictions(self, z_eff: np.ndarray, quantities: list[str], r_d: float) -> np.ndarray:
        """Predict exact BAO observables (DM_over_rs, DH_over_rs, DV_over_rs) matching datasets.py."""
        preds = np.empty(len(z_eff), dtype=float)
        for i, (zi, qty) in enumerate(zip(z_eff, quantities)):
            if qty == "DM_over_rs":
                preds[i] = float(self.comoving_distance(zi)) / r_d
            elif qty == "DH_over_rs":
                preds[i] = float(self.hubble_distance(zi)) / r_d
            elif qty == "DV_over_rs":
                preds[i] = float(self.volume_distance(zi)) / r_d
            else:
                raise ValueError(f"Unknown BAO quantity: {qty}")
        return preds


def solve_ccbh_history(
    sfrd_model: str,
    omega_c_h2: float,
    omega_b_proj: float,
    Xi: float,
    k: float = 3.0,
    sum_mnu: float = 0.06,
) -> CCBHHistory:
    """
    Solve the coupled CCBH ODE from z=20 (a_i = 1/21) to z=0 (a=1) via 80-step fixed-grid RK4.
    Fast (~0.3-1.0 ms per call) and returns a CCBHHistory object with validity checks.
    """
    if omega_c_h2 <= 0.01 or omega_b_proj <= 0.005 or Xi < 0.0 or sum_mnu < 0.0:
        return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)

    sfrd_nodes = _get_sfrd_nodes(sfrd_model)
    if abs(sum_mnu - 0.06) < 1.0e-9:
        rad_nodes = _RHO_RAD_MNU006_NODES
    elif sum_mnu == 0.0:
        rad_nodes = _RHO_RAD_MNU000_NODES
    else:
        rad_nodes = _RHO_GAMMA_NODES + rho_nu_h2(_A_NODES, sum_mnu)

    # Precompute a^k and 1/a^(3-k) across the 161 nodes once
    a_pow_k = _A_NODES ** k
    inv_a_3mk = 1.0 / (_A_NODES ** (3.0 - k))
    xi_sfrd = Xi * sfrd_nodes
    inv_a3 = _INV_A3_NODES

    yb_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    yde_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    ht_out = np.empty(_N_RK4_STEPS + 1, dtype=float)

    yb = float(omega_b_proj)
    yde = 0.0
    du = _DU_RK4
    half_du = 0.5 * du
    sixth_du = du / 6.0

    def _ht(y_b: float, y_d: float, idx: int) -> float:
        m_term = (omega_c_h2 + y_b) * inv_a3[idx]
        val = m_term + rad_nodes[idx] + y_d * inv_a_3mk[idx]
        if val <= 0.0 or y_b < 0.0:
            return -1.0
        return float(np.sqrt(val))

    for step in range(_N_RK4_STEPS):
        i0 = 2 * step
        im = i0 + 1
        i1 = i0 + 2

        ht0 = _ht(yb, yde, i0)
        if ht0 <= 0.0:
            return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)

        yb_out[step] = yb
        yde_out[step] = yde
        ht_out[step] = ht0

        s0 = xi_sfrd[i0] / ht0
        k1_b = -s0
        k1_d = s0 / a_pow_k[i0]

        yb_1 = yb + half_du * k1_b
        yde_1 = yde + half_du * k1_d
        ht1 = _ht(yb_1, yde_1, im)
        if ht1 <= 0.0:
            return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)
        s1 = xi_sfrd[im] / ht1
        k2_b = -s1
        k2_d = s1 / a_pow_k[im]

        yb_2 = yb + half_du * k2_b
        yde_2 = yde + half_du * k2_d
        ht2 = _ht(yb_2, yde_2, im)
        if ht2 <= 0.0:
            return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)
        s2 = xi_sfrd[im] / ht2
        k3_b = -s2
        k3_d = s2 / a_pow_k[im]

        yb_3 = yb + du * k3_b
        yde_3 = yde + du * k3_d
        ht3 = _ht(yb_3, yde_3, i1)
        if ht3 <= 0.0:
            return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)
        s3 = xi_sfrd[i1] / ht3
        k4_b = -s3
        k4_d = s3 / a_pow_k[i1]

        yb = yb + sixth_du * (k1_b + 2.0 * k2_b + 2.0 * k3_b + k4_b)
        yde = yde + sixth_du * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)

        if yb <= 1.0e-5 or yde < -1.0e-12:
            return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)

    ht_final = _ht(yb, yde, 2 * _N_RK4_STEPS)
    if ht_final <= 0.0 or not np.isfinite(ht_final):
        return CCBHHistory(sfrd_model, omega_c_h2, omega_b_proj, Xi, k, sum_mnu, is_valid=False)

    yb_out[_N_RK4_STEPS] = yb
    yde_out[_N_RK4_STEPS] = max(yde, 0.0)
    ht_out[_N_RK4_STEPS] = ht_final

    h = ht_final
    h0 = 100.0 * h
    omega_nu0 = float(rho_nu_h2(1.0, sum_mnu))
    omega_b0 = float(yb)
    omega_m0_h2 = float(omega_c_h2 + omega_b0 + omega_nu0)
    omega_de0_h2 = float(yde_out[_N_RK4_STEPS])  # at a=1, a^(3-k) == 1
    omega_cb_early_h2 = float(omega_c_h2 + omega_b_proj)
    omega_m_early_h2 = float(omega_cb_early_h2 + omega_nu0)

    a_step = _A_NODES[::2]
    u_step = _U_NODES[::2]
    z_step = _Z_NODES[::2]
    rho_de_h2_grid = yde_out * inv_a_3mk[::2]

    return CCBHHistory(
        sfrd_model=sfrd_model,
        omega_c_h2=float(omega_c_h2),
        omega_b_proj=float(omega_b_proj),
        Xi=float(Xi),
        k=float(k),
        sum_mnu=float(sum_mnu),
        is_valid=True,
        h0=float(h0),
        h=float(h),
        omega_b0=omega_b0,
        omega_nu0=omega_nu0,
        omega_m0_h2=omega_m0_h2,
        omega_m0=float(omega_m0_h2 / (h * h)),
        omega_de0_h2=omega_de0_h2,
        omega_de0=float(omega_de0_h2 / (h * h)),
        omega_m_early_h2=omega_m_early_h2,
        omega_cb_early_h2=omega_cb_early_h2,
        baryon_survival_frac=float(omega_b0 / omega_b_proj),
        u_grid=u_step,
        a_grid=a_step,
        z_grid=z_step,
        h_tilde_grid=ht_out,
        yb_grid=yb_out,
        yde_grid=yde_out,
        rho_de_h2_grid=rho_de_h2_grid,
    )


def solve_lcdm_mnu(omega_m: float, h: float, omega_b_h2: float, sum_mnu: float = 0.06) -> CCBHHistory:
    """
    Construct a CCBHHistory-compatible background for flat LCDM with arbitrary neutrino mass
    sum_mnu >= 0 using exact Fermi-Dirac neutrino thermodynamics on the same ODE grid.
    """
    omega_nu0 = float(rho_nu_h2(1.0, sum_mnu))
    omega_m_h2 = omega_m * h * h
    omega_cb_h2 = omega_m_h2 - omega_nu0
    omega_c_h2 = omega_cb_h2 - omega_b_h2
    if omega_c_h2 <= 0.01 or omega_b_h2 <= 0.005:
        return CCBHHistory("None", omega_c_h2, omega_b_h2, 0.0, 3.0, sum_mnu, is_valid=False)

    rad_0 = float(rho_rad_tot_h2(1.0, sum_mnu))
    omega_de0_h2 = h * h - omega_cb_h2 - rad_0
    if omega_de0_h2 <= 0.0:
        return CCBHHistory("None", omega_c_h2, omega_b_h2, 0.0, 3.0, sum_mnu, is_valid=False)

    a_step = _A_NODES[::2]
    u_step = _U_NODES[::2]
    z_step = _Z_NODES[::2]
    rad_step = _RHO_GAMMA_NODES[::2] + np.asarray(rho_nu_h2(a_step, sum_mnu))
    ht_step = np.sqrt(omega_cb_h2 / (a_step ** 3) + rad_step + omega_de0_h2)

    return CCBHHistory(
        sfrd_model="LCDM",
        omega_c_h2=float(omega_c_h2),
        omega_b_proj=float(omega_b_h2),
        Xi=0.0,
        k=3.0,
        sum_mnu=float(sum_mnu),
        is_valid=True,
        h0=float(100.0 * h),
        h=float(h),
        omega_b0=float(omega_b_h2),
        omega_nu0=omega_nu0,
        omega_m0_h2=float(omega_m_h2),
        omega_m0=float(omega_m),
        omega_de0_h2=float(omega_de0_h2),
        omega_de0=float(omega_de0_h2 / (h * h)),
        omega_m_early_h2=float(omega_m_h2),
        omega_cb_early_h2=float(omega_cb_h2),
        baryon_survival_frac=1.0,
        u_grid=u_step,
        a_grid=a_step,
        z_grid=z_step,
        h_tilde_grid=ht_step,
        yb_grid=np.full_like(a_step, omega_b_h2),
        yde_grid=np.full_like(a_step, omega_de0_h2),
        rho_de_h2_grid=np.full_like(a_step, omega_de0_h2),
    )


if __name__ == "__main__":
    import time
    from src.cosmology import cmb_compressed_predictions, bao_predictions as cosmo_bao
    from src.datasets import load_desi_dr2_bao, load_planck2018_cmb_prior

    # 1. Verify LCDM compatibility with src/cosmology.py
    om, h, obh2 = 0.3153, 0.6736, 0.02237
    lcdm_mnu = solve_lcdm_mnu(om, h, obh2, sum_mnu=0.06)
    cmb_a = cmb_compressed_predictions(om, h, obh2)
    cmb_b = lcdm_mnu.cmb_compressed_and_rd()
    print("Cosmology.py (R, lA, ob, rd):", cmb_a)
    print("CCBH LCDM    (R, lA, ob, rd):", cmb_b)
    rel_err = np.abs(np.array(cmb_b) - np.array(cmb_a)) / np.array(cmb_a)
    print("Relative diff:", rel_err)

    bao = load_desi_dr2_bao(".")
    bao_a = cosmo_bao(bao.z, bao.quantities, om, 100.0 * h * cmb_a[3])
    bao_b = lcdm_mnu.bao_predictions(bao.z, bao.quantities, cmb_b[3])
    print("Max BAO rel diff:", float(np.max(np.abs(bao_b - bao_a) / bao_a)))

    # 2. Verify Ahlen+25 Table 1 targets & timing
    t0 = time.perf_counter()
    for _ in range(200):
        res_mf = solve_ccbh_history("MadauFragos17", 0.1190, 0.02245, 5.75, k=3.0, sum_mnu=0.06)
    dt_ms = 1000.0 * (time.perf_counter() - t0) / 200.0
    res_tr = solve_ccbh_history("Trinca24", 0.1190, 0.02245, 1.25, k=3.0, sum_mnu=0.06)
    print(f"RK4 runtime: {dt_ms:.3f} ms/call")
    print(
        f"MadauFragos17 (Xi=5.75): H0={res_mf.h0:.2f}, Om0={res_mf.omega_m0:.3f}, "
        f"Ode0={res_mf.omega_de0:.3f}, wb/wb_proj={res_mf.baryon_survival_frac:.3f}, "
        f"age0={res_mf.age_gyr(0.0):.2f} Gyr"
    )
    print(
        f"Trinca24      (Xi=1.25): H0={res_tr.h0:.2f}, Om0={res_tr.omega_m0:.3f}, "
        f"Ode0={res_tr.omega_de0:.3f}, wb/wb_proj={res_tr.baryon_survival_frac:.3f}, "
        f"age0={res_tr.age_gyr(0.0):.2f} Gyr"
    )
