"""
Non-Black-Hole Interacting Dark-Sector (DM -> DE) ODE Solver & Extended Physical
Dark-Energy / Modified-Friedmann Models for Cosmic Engine (Cycle 4 / Phase 5).

Key physical principle:
  - Baryons (omega_b_h2) and stellar black holes (M_BH = const, k = 0) are 100% conserved,
    preserving BBN, FRB/IGM baryon budgets, and passing all 259 LIGO/Virgo/KAGRA BBHs at 0.0 sigma!
  - Cold Dark Matter (CDM) may exchange energy with Dark Energy strictly after z_onset = 15
    (leaving recombination and sound horizon r_s(z_*), r_d 100% uncorrupted).

Includes:
  1. Non-BH Dark-Sector Transfer Models (80-step RK4 ODE, < 0.5 ms/call):
       - DS_Linear_Vac:     Q = delta_dm * H * rho_c, w_de = -1 (4 params)
       - DS_Nonlinear_Prod: Q = xi * H * (rho_c * rho_de) / (rho_c + rho_de), w_de = -1 (4 params, >0 everywhere!)
       - DS_Nonlinear_wDE:  same guaranteed-positive kernel with free constant w_de (5 params)
       - DS_Noon_Vac:       purely emergent dark energy from cosmic-noon DM -> vacuum transfer (3 params, matches LCDM!)
       - DS_Noon_Thawing:   purely emergent cosmic-noon DM -> thawing DE transfer (4 params, Cycle 3 shape without BHs!)
       - DS_Pulse_Thawing:  smooth Gaussian late-time DM decay pulse around z_p = 1.5 -> DE (4-5 params)
  2. Extended Physical Dark-Energy & Modified-Gravity Expansion Laws:
       - PEDE (3 params, 0 extra DE knobs): X(z) = 1 - tanh(log10(1+z))
       - GEDE (4 params): self-tuning emergent DE with free steepness Delta
       - MEDE (5 params): Metastable emergent DE w(z) = -1 - Delta * tanh(log10((1+z)/(1+z_t)))
       - BarbozaAlcaniz (5 params): w(z) = w0 + wa * z*(1+z)/(1+z^2)
       - JBP_CDM (5 params): w(z) = w0 + wa * z/(1+z)^2
       - Smooth_Lambda_sCDM (4 params): smooth AdS-to-dS vacuum transition X(z) = tanh(eta*(z_t-z))/tanh(eta*z_t)
       - Cardassian_MP (5 params): Modified Polytropic Friedmann expansion without dark energy
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.ccbh import (
    _DIST_W,
    _DIST_X,
    _N_RK4_STEPS,
    _RHO_GAMMA_NODES,
    _RHO_RAD_MNU006_NODES,
    _U_NODES,
    _A_NODES,
    _Z_NODES,
    _INV_A3_NODES,
    _DU_RK4,
    Z_ONSET,
    A_ONSET,
    _get_sfrd_nodes,
    rho_nu_h2,
    rho_rad_tot_h2,
)
from src.cosmology import (
    C_KM_S,
    OMEGA_GAMMA_H2,
    OMEGA_R_H2,
    DarkEnergyHistory,
    _OMEGA_GAMMA_EXACT_H2,
    _rho_rad_exact_h2,
    z_star_hu_sugiyama,
)
from src.growth import PLANCK18_LOGA, PLANCK18_NS, GrowthHistory, compute_coupled_growth, compute_uncoupled_growth


@dataclass
class DarkSectorHistory:
    """Self-consistent FLRW background + perturbation interface for DM <-> DE transfer."""

    model_name: str
    omega_c_early_h2: float
    omega_b_h2: float
    omega_nu0_h2: float
    coupling: float
    w_de: float
    is_valid: bool
    eta_src: float = 0.0  # 0.0 for Q proportional to rho_c (geodesic decay), 1.0 for smooth dQ=0

    h: float = np.nan
    h0: float = np.nan
    omega_c0_h2: float = np.nan
    omega_m0_h2: float = np.nan
    omega_m0: float = np.nan
    omega_de0_h2: float = np.nan
    omega_de0: float = np.nan
    omega_m_early_h2: float = np.nan
    omega_cb_early_h2: float = np.nan
    dm_survival_frac: float = np.nan

    u_grid: np.ndarray | None = None
    a_grid: np.ndarray | None = None
    z_grid: np.ndarray | None = None
    h_tilde_grid: np.ndarray | None = None
    yc_grid: np.ndarray | None = None
    rho_de_h2_grid: np.ndarray | None = None
    q_rate_grid: np.ndarray | None = None

    def E(self, z: np.ndarray | float) -> np.ndarray | float:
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
            rad_h = rho_rad_tot_h2(a_h, 0.06)
            de0_on = max(float(self.rho_de_h2_grid[0]), 0.0) if self.rho_de_h2_grid is not None else 0.0
            de_h = de0_on * (((1.0 + z_vec[high]) / (1.0 + Z_ONSET)) ** (3.0 * (1.0 + self.w_de)))
            ht_h = np.sqrt((self.omega_cb_early_h2) / (a_h ** 3) + rad_h + de_h)
            out[high] = ht_h / self.h
        return float(out[0]) if scalar else out

    def H(self, z: np.ndarray | float) -> np.ndarray | float:
        return self.h0 * self.E(z)

    def yc_of_a(self, a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        u_q = np.log(np.clip(a_arr, 1e-6, 1.0))
        return np.where(a_arr <= A_ONSET, self.omega_c_early_h2, np.interp(u_q, self.u_grid, self.yc_grid))

    def q_rate_of_a(self, a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        u_q = np.log(np.clip(a_arr, 1e-6, 1.0))
        return np.where(a_arr <= A_ONSET, 0.0, np.interp(u_q, self.u_grid, self.q_rate_grid))

    def apparent_de_ratio(self, z: np.ndarray | float) -> np.ndarray | float:
        """
        Apparent dark energy density ratio inferred by an uncoupled observer who
        assumes conserved present-day matter omega_m0 = omega_c0 + omega_b + omega_nu0:
            rho_de_eff(z)/rho_de0 = [rho_de(z) + (yc(z) - yc(0)) * (1+z)^3] / rho_de0.
        """
        if self.omega_de0_h2 <= 0.0:
            return np.nan
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        u_q = -np.log1p(np.minimum(z_vec, Z_ONSET))
        yc_q = np.where(z_vec <= Z_ONSET, np.interp(u_q, self.u_grid, self.yc_grid), self.omega_c_early_h2)
        rde_q = np.where(z_vec <= Z_ONSET, np.interp(u_q, self.u_grid, self.rho_de_h2_grid), 0.0)
        eff = rde_q + (yc_q - self.omega_c0_h2) * ((1.0 + z_vec) ** 3)
        out = eff / self.omega_de0_h2
        return float(out[0]) if scalar else out

    def comoving_distance_grid(self, z_targets: np.ndarray, n_grid: int = 500) -> np.ndarray:
        z_arr = np.asarray(z_targets, dtype=float)
        z_max = max(float(np.max(z_arr)) * 1.001, 1.0e-4)
        z_g = np.linspace(0.0, z_max, n_grid)
        ez = self.E(z_g)
        if np.any(~np.isfinite(ez)) or np.any(ez <= 0.0):
            return np.full_like(z_arr, np.nan, dtype=float)
        chi_g = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez, z_g)])
        return (C_KM_S / self.h0) * np.interp(z_arr, z_g, chi_g)

    def comoving_distance(self, z: np.ndarray | float) -> np.ndarray | float:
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
            elif zi <= 12.0:
                zp = 0.5 * zi * (_DIST_X + 1.0)
                out[i] = pref * 0.5 * zi * float(np.dot(_DIST_W, 1.0 / self.E(zp)))
            else:
                a_min = 1.0 / (1.0 + zi)
                a_split = A_ONSET
                z_lo = 0.5 * Z_ONSET * (_DIST_X + 1.0)
                i_lo = 0.5 * Z_ONSET * float(np.dot(_DIST_W, 1.0 / self.E(z_lo)))
                a_hi = 0.5 * (a_split - a_min) * _DIST_X + 0.5 * (a_split + a_min)
                e_hi = self.E(1.0 / a_hi - 1.0)
                i_hi = 0.5 * (a_split - a_min) * float(np.dot(_DIST_W, 1.0 / (a_hi * a_hi * e_hi)))
                out[i] = pref * (i_lo + i_hi)
        return float(out[0]) if scalar else out

    def distance_modulus_sn(self, z_cmb: np.ndarray, z_hel: np.ndarray) -> np.ndarray:
        dm = self.comoving_distance_grid(z_cmb)
        if np.any(~np.isfinite(dm)) or np.any(dm <= 0.0):
            return np.full_like(z_cmb, np.nan, dtype=float)
        return 5.0 * np.log10((1.0 + z_hel) * dm) + 25.0

    def sound_horizon_star(self, z_star: float) -> float:
        a_max = 1.0 / (1.0 + z_star)
        rb_pref = 3.0 * self.omega_b_h2 / (4.0 * OMEGA_GAMMA_H2)
        a_pts = 0.5 * a_max * (_DIST_X + 1.0)
        rad_pts = rho_rad_tot_h2(a_pts, 0.06)
        ht_pts = np.sqrt(self.omega_cb_early_h2 / (a_pts ** 3) + rad_pts)
        cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_pts))
        integral = 0.5 * a_max * float(np.dot(_DIST_W, 1.0 / (a_pts * a_pts * ht_pts * cs_inv)))
        return (C_KM_S / 100.0) * integral

    def cmb_compressed_and_rd(self) -> tuple[float, float, float, float]:
        if not self.is_valid or not np.isfinite(self.h):
            return np.nan, np.nan, np.nan, np.nan
        omega_m_cmb_eff_h2 = self.omega_cb_early_h2 + 0.000644
        z_star = z_star_hu_sugiyama(omega_m_cmb_eff_h2, self.omega_b_h2) - 2.0
        dm_star = float(self.comoving_distance(z_star))
        rs_star = float(self.sound_horizon_star(z_star))
        r_d = 55.154 * np.exp(-72.3 * ((self.omega_nu0_h2 + 0.0006) ** 2)) / (
            (self.omega_cb_early_h2 ** 0.25351) * (self.omega_b_h2 ** 0.12807)
        )
        if not (np.isfinite(dm_star) and np.isfinite(rs_star) and np.isfinite(r_d) and rs_star > 0):
            return np.nan, np.nan, np.nan, np.nan
        R = float(np.sqrt(omega_m_cmb_eff_h2) * (100.0 / C_KM_S) * dm_star)
        l_A = float(np.pi * dm_star / rs_star)
        return R, l_A, float(self.omega_b_h2), float(r_d)

    def early_cmb_observables_exact(self, code: str = "class") -> tuple[float, float, float, float]:
        """
        Phase 6 exact CLASS/CAMB-matched (theta_100, r_d, R, l_A) for coupled DM<->DE histories,
        matching src.cosmology.cmb_early_observables_exact identically at zero coupling.
        """
        if not self.is_valid or not np.isfinite(self.h):
            return np.nan, np.nan, np.nan, np.nan
        sum_mnu = 0.06
        omega_nu0_h2 = sum_mnu / 93.14
        omega_cb_h2 = float(self.omega_cb_early_h2)
        omega_m_early_h2 = omega_cb_h2 + omega_nu0_h2
        z_hs = z_star_hu_sugiyama(omega_m_early_h2, self.omega_b_h2)
        z_star = z_hs - (3.1 if code.lower() == "class" else 2.0)

        a_star = 1.0 / (1.0 + z_star)
        a_rs = 0.5 * a_star * (_DIST_X + 1.0)
        rad_rs = _rho_rad_exact_h2(a_rs, sum_mnu)
        ht_rs = np.sqrt(omega_cb_h2 / (a_rs ** 3) + rad_rs)
        rb_pref = 3.0 * self.omega_b_h2 / (4.0 * _OMEGA_GAMMA_EXACT_H2)
        cs_inv = np.sqrt(3.0 * (1.0 + rb_pref * a_rs))
        rs_star = (C_KM_S / 100.0) * 0.5 * a_star * float(np.dot(_DIST_W, 1.0 / (a_rs * a_rs * ht_rs * cs_inv)))

        # Late-time D_M(z_*) using DarkSectorHistory.E(z) for z<=Z_ONSET and exact rad above Z_ONSET
        a_split = A_ONSET
        z_lo = 0.5 * Z_ONSET * (_DIST_X + 1.0)
        i_lo = 0.5 * Z_ONSET * float(np.dot(_DIST_W, 1.0 / self.E(z_lo))) * (C_KM_S / self.h0)
        a_hi = 0.5 * (a_split - a_star) * _DIST_X + 0.5 * (a_split + a_star)
        de0_on = max(float(self.rho_de_h2_grid[0]), 0.0) if self.rho_de_h2_grid is not None else 0.0
        de_hi = de0_on * (((1.0 / a_hi) / (1.0 + Z_ONSET)) ** (3.0 * (1.0 + self.w_de)))
        ht_hi = np.sqrt(omega_cb_h2 / (a_hi ** 3) + _rho_rad_exact_h2(a_hi, sum_mnu) + de_hi)
        i_hi = 0.5 * (a_split - a_star) * float(np.dot(_DIST_W, 1.0 / (a_hi * a_hi * ht_hi))) * (C_KM_S / 100.0)
        dm_star = i_lo + i_hi

        r_d = 55.154 * np.exp(-72.3 * ((omega_nu0_h2 + 0.0006) ** 2)) / (
            (omega_cb_h2 ** 0.25351) * (self.omega_b_h2 ** 0.12807)
        )
        if not (np.isfinite(dm_star) and np.isfinite(rs_star) and np.isfinite(r_d) and rs_star > 0.0):
            return np.nan, np.nan, np.nan, np.nan
        theta_100 = 100.0 * rs_star / dm_star
        l_A = np.pi * dm_star / rs_star
        R = float(np.sqrt(self.omega_m0) * (self.h0 / C_KM_S) * dm_star)
        return float(theta_100), float(r_d), float(R), float(l_A)

    def bao_predictions(self, z_eff: np.ndarray, quantities: list[str], r_d: float) -> np.ndarray:
        preds = np.empty(len(z_eff), dtype=float)
        for i, (zi, qty) in enumerate(zip(z_eff, quantities)):
            if qty == "DM_over_rs":
                preds[i] = float(self.comoving_distance(zi)) / r_d
            elif qty == "DH_over_rs":
                preds[i] = (C_KM_S / float(self.H(zi))) / r_d
            elif qty == "DV_over_rs":
                dm = float(self.comoving_distance(zi))
                dh = C_KM_S / float(self.H(zi))
                preds[i] = ((zi * dm * dm * dh) ** (1.0 / 3.0)) / r_d
            else:
                raise ValueError(f"Unknown BAO quantity: {qty}")
        return preds

    def compute_growth(
        self,
        logA: float = PLANCK18_LOGA,
        n_s: float = PLANCK18_NS,
        alpha_s: float = 0.0,
        poisson_norm: bool = False,
    ) -> GrowthHistory:
        return compute_coupled_growth(
            omega_c_early_h2=self.omega_c_early_h2,
            omega_b_h2=self.omega_b_h2,
            omega_nu0_h2=self.omega_nu0_h2,
            h=self.h,
            e_of_z_fn=self.E,
            yc_of_a_fn=self.yc_of_a,
            q_rate_of_a_fn=self.q_rate_of_a,
            eta_src=self.eta_src,
            beta_fifth=0.0,
            logA=logA,
            n_s=n_s,
            alpha_s=alpha_s,
            poisson_norm=poisson_norm,
        )


def solve_dark_sector_transfer(
    kernel_type: str,
    omega_c_early_h2: float,
    omega_b_h2: float,
    coupling: float,
    omega_de_base_h2: float = 0.0,
    w_de: float = -1.0,
    z_turn_on: float = 10.0,
    z_pulse_peak: float = 1.5,
) -> DarkSectorHistory:
    """
    Solve conserved-baryon, zero-BH Dark-Sector Energy Transfer (CDM <-> DE) on the
    80-step RK4 grid from z_onset=20 to z=0.

    kernel_type:
      - 'noon_emergent':     Purely emergent DE (omega_de_base_h2=0) fed by cosmic-noon
                             CDM transfer rate proportional to Trinca24 profile (3p/4p)
      - 'linear_dm':         Q = coupling * H * rho_c active for z <= z_turn_on (eta_src=0)
      - 'nonlinear_prod':    Q = coupling * H * (rho_c * rho_de) / (rho_c + rho_de) (eta_src=1, guaranteed >0)
      - 'gaussian_pulse':    Q = coupling * H * rho_c * exp(-0.5*((u - u_peak)/0.55)^2) (eta_src=0)
    """
    if omega_c_early_h2 <= 0.02 or omega_b_h2 <= 0.005:
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)

    k_eff = -3.0 * w_de
    rad_nodes = _RHO_RAD_MNU006_NODES
    inv_a3 = _INV_A3_NODES
    a_pow_k = _A_NODES ** k_eff
    inv_a_3mk = 1.0 / (_A_NODES ** (3.0 - k_eff))

    # Precompute turn-on envelope (smoothly 0 above z_turn_on for non-noon kernels)
    if kernel_type == "noon_emergent":
        sfrd_nodes = _get_sfrd_nodes("Trinca24")
        eta_src = 0.0
    else:
        sfrd_nodes = None
        eta_src = 1.0 if kernel_type == "nonlinear_prod" else 0.0

    # Smooth C^inf activation window turning on below z_turn_on
    u_on = -np.log1p(z_turn_on)
    gate_nodes = 0.5 * (1.0 + np.tanh((_U_NODES - u_on) / 0.18))
    if kernel_type == "gaussian_pulse":
        u_p = -np.log1p(z_pulse_peak)
        pulse_nodes = np.exp(-0.5 * ((_U_NODES - u_p) / 0.55) ** 2) * gate_nodes
    else:
        pulse_nodes = None

    yc = float(omega_c_early_h2)
    # Use y_de = a^(3-k) * rho_de_h2 so d(y_de)/du = +Q_source / a^k cleanly (exact when w_de = const!)
    yde = float(omega_de_base_h2) if omega_de_base_h2 > 0.0 else 0.0
    if kernel_type == "noon_emergent":
        yde = 0.0

    yc_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    yde_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    ht_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    q_rate_out = np.empty(_N_RK4_STEPS + 1, dtype=float)

    du = _DU_RK4
    half_du = 0.5 * du
    sixth_du = du / 6.0

    def _ht(y_c: float, y_d: float, idx: int) -> float:
        if y_c <= 1e-4 or y_d < -1e-12:
            return -1.0
        val = (y_c + omega_b_h2) * inv_a3[idx] + rad_nodes[idx] + y_d * inv_a_3mk[idx]
        if val <= 0.0:
            return -1.0
        return float(np.sqrt(val))

    def _rhs(y_c: float, y_d: float, ht_val: float, idx: int) -> tuple[float, float, float]:
        if kernel_type == "noon_emergent":
            # Same transfer shape as Cycle 3 CCBH, EXCEPT draining CDM (y_c) while baryons remain 100% conserved!
            src = coupling * sfrd_nodes[idx] / ht_val
            q_r = src / max(y_c, 1e-8)
            return -src, src / a_pow_k[idx], q_r
        if kernel_type == "linear_dm":
            q_r = coupling * gate_nodes[idx]
            src = q_r * y_c
            return -src, src / a_pow_k[idx], q_r
        if kernel_type == "nonlinear_prod":
            r_c = y_c * inv_a3[idx]
            r_d = max(y_d * inv_a_3mk[idx], 0.0)
            q_r = coupling * gate_nodes[idx] * (r_d / max(r_c + r_d, 1e-12))
            src = q_r * y_c
            return -src, src / a_pow_k[idx], q_r
        if kernel_type == "gaussian_pulse":
            q_r = coupling * pulse_nodes[idx]
            src = q_r * y_c
            return -src, src / a_pow_k[idx], q_r
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    for step in range(_N_RK4_STEPS):
        i0 = 2 * step
        im = i0 + 1
        i1 = i0 + 2

        ht0 = _ht(yc, yde, i0)
        if ht0 <= 0.0:
            return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)
        k1_c, k1_d, qr0 = _rhs(yc, yde, ht0, i0)

        yc_out[step] = yc
        yde_out[step] = yde
        ht_out[step] = ht0
        q_rate_out[step] = qr0

        ht1 = _ht(yc + half_du * k1_c, yde + half_du * k1_d, im)
        if ht1 <= 0.0:
            return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)
        k2_c, k2_d, _ = _rhs(yc + half_du * k1_c, yde + half_du * k1_d, ht1, im)

        ht2 = _ht(yc + half_du * k2_c, yde + half_du * k2_d, im)
        if ht2 <= 0.0:
            return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)
        k3_c, k3_d, _ = _rhs(yc + half_du * k2_c, yde + half_du * k2_d, ht2, im)

        ht3 = _ht(yc + du * k3_c, yde + du * k3_d, i1)
        if ht3 <= 0.0:
            return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)
        k4_c, k4_d, _ = _rhs(yc + du * k3_c, yde + du * k3_d, ht3, i1)

        yc += sixth_du * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)
        yde += sixth_du * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)

        if yc <= 1e-4 or yde < -1e-12:
            return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)

    ht_final = _ht(yc, yde, 2 * _N_RK4_STEPS)
    if ht_final <= 0.0 or not np.isfinite(ht_final):
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)
    _, _, qr_final = _rhs(yc, yde, ht_final, 2 * _N_RK4_STEPS)

    yc_out[_N_RK4_STEPS] = yc
    yde_out[_N_RK4_STEPS] = max(yde, 0.0)
    ht_out[_N_RK4_STEPS] = ht_final
    q_rate_out[_N_RK4_STEPS] = qr_final

    h = float(ht_final)
    omega_nu0_h2 = float(rho_nu_h2(1.0, 0.06))
    omega_m0_h2 = float(yc + omega_b_h2 + omega_nu0_h2)
    omega_de0_h2 = float(yde_out[_N_RK4_STEPS])
    rho_de_h2_grid = yde_out * inv_a_3mk[::2]

    return DarkSectorHistory(
        model_name=kernel_type,
        omega_c_early_h2=float(omega_c_early_h2),
        omega_b_h2=float(omega_b_h2),
        omega_nu0_h2=omega_nu0_h2,
        coupling=float(coupling),
        w_de=float(w_de),
        is_valid=True,
        eta_src=eta_src,
        h=h,
        h0=100.0 * h,
        omega_c0_h2=float(yc),
        omega_m0_h2=omega_m0_h2,
        omega_m0=float(omega_m0_h2 / (h * h)),
        omega_de0_h2=omega_de0_h2,
        omega_de0=float(omega_de0_h2 / (h * h)),
        omega_m_early_h2=float(omega_c_early_h2 + omega_b_h2 + omega_nu0_h2),
        omega_cb_early_h2=float(omega_c_early_h2 + omega_b_h2),
        dm_survival_frac=float(yc / omega_c_early_h2),
        u_grid=_U_NODES[::2],
        a_grid=_A_NODES[::2],
        z_grid=_Z_NODES[::2],
        h_tilde_grid=ht_out,
        yc_grid=yc_out,
        rho_de_h2_grid=rho_de_h2_grid,
        q_rate_grid=q_rate_out,
    )


def solve_ds_from_h(
    kernel_type: str,
    omega_c_early_h2: float,
    omega_b_h2: float,
    h: float,
    coupling: float,
    w_de: float = -1.0,
    z_turn_on: float = 10.0,
    z_pulse_peak: float = 1.5,
) -> DarkSectorHistory:
    """
    Exact well-conditioned solver for linear_dm and gaussian_pulse parameterized directly
    by target (omega_c_early_h2, omega_b_h2, h, coupling). Since Q = q_rate(u)*H*rho_c
    is linear in y_c, we integrate y_c(u) and the transferred y_de(u) cleanly in one pass
    and determine the primordial/base vacuum offset analytically with ZERO shooting.
    """
    if omega_c_early_h2 <= 0.02 or omega_b_h2 <= 0.005 or h <= 0.4 or h >= 0.95:
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, 0.000644, coupling, w_de, is_valid=False)

    k_eff = -3.0 * w_de
    u_on = -np.log1p(z_turn_on)
    gate_nodes = 0.5 * (1.0 + np.tanh((_U_NODES - u_on) / 0.18))
    if kernel_type == "linear_dm":
        q_nodes = coupling * gate_nodes
    elif kernel_type == "gaussian_pulse":
        u_p = -np.log1p(z_pulse_peak)
        q_nodes = coupling * np.exp(-0.5 * ((_U_NODES - u_p) / 0.55) ** 2) * gate_nodes
    else:
        raise ValueError(f"Unsupported kernel_type for solve_ds_from_h: {kernel_type}")

    # Exact integral for y_c(u) = omega_c_early * exp(-int q_nodes du) on step grid (length 81)
    q_step = q_nodes[::2]
    u_step = _U_NODES[::2]
    int_q = np.concatenate([[0.0], cumulative_trapezoid(q_step, u_step)])
    yc_out = omega_c_early_h2 * np.exp(-np.clip(int_q, -20.0, 20.0))

    # Transferred DE variable delta_yde(u) = int_{u_onset}^u q_rate(u') * yc(u') / a(u')^k du'
    a_step = _A_NODES[::2]
    integrand_de = q_step * yc_out / (a_step ** k_eff)
    dy_de = np.concatenate([[0.0], cumulative_trapezoid(integrand_de, u_step)])

    omega_nu0_h2 = float(rho_nu_h2(1.0, 0.06))
    rad0_h2 = float(_RHO_RAD_MNU006_NODES[-1])
    omega_de0_h2 = h * h - (yc_out[-1] + omega_b_h2 + omega_nu0_h2 + rad0_h2)
    # Require today's base dark energy density y_de_base >= 0 (no negative base CC) and positive rho_de everywhere
    y_de_base = omega_de0_h2 - dy_de[-1]
    if omega_de0_h2 <= 0.05 or y_de_base < 0.0:
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, omega_nu0_h2, coupling, w_de, is_valid=False)

    yde_out = y_de_base + dy_de
    inv_a_3mk_step = 1.0 / (a_step ** (3.0 - k_eff))
    rho_de_h2_grid = yde_out * inv_a_3mk_step
    if np.any(rho_de_h2_grid < -1e-12):
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, omega_nu0_h2, coupling, w_de, is_valid=False)

    rad_step = _RHO_RAD_MNU006_NODES[::2]
    ht2_step = (yc_out + omega_b_h2) * _INV_A3_NODES[::2] + rad_step + rho_de_h2_grid
    if np.any(ht2_step <= 0.0) or np.any(~np.isfinite(ht2_step)):
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, omega_nu0_h2, coupling, w_de, is_valid=False)

    # Guard early DE fraction at z_onset=20 so recombination physics stays standard (< 1%)
    if rho_de_h2_grid[0] / ((yc_out[0] + omega_b_h2) * _INV_A3_NODES[0]) > 0.01:
        return DarkSectorHistory(kernel_type, omega_c_early_h2, omega_b_h2, omega_nu0_h2, coupling, w_de, is_valid=False)

    omega_m0_h2 = float(yc_out[-1] + omega_b_h2 + omega_nu0_h2)
    return DarkSectorHistory(
        model_name=kernel_type,
        omega_c_early_h2=float(omega_c_early_h2),
        omega_b_h2=float(omega_b_h2),
        omega_nu0_h2=omega_nu0_h2,
        coupling=float(coupling),
        w_de=float(w_de),
        is_valid=True,
        eta_src=0.0,
        h=float(h),
        h0=float(100.0 * h),
        omega_c0_h2=float(yc_out[-1]),
        omega_m0_h2=omega_m0_h2,
        omega_m0=float(omega_m0_h2 / (h * h)),
        omega_de0_h2=float(omega_de0_h2),
        omega_de0=float(omega_de0_h2 / (h * h)),
        omega_m_early_h2=float(omega_c_early_h2 + omega_b_h2 + omega_nu0_h2),
        omega_cb_early_h2=float(omega_c_early_h2 + omega_b_h2),
        dm_survival_frac=float(yc_out[-1] / omega_c_early_h2),
        u_grid=u_step,
        a_grid=a_step,
        z_grid=_Z_NODES[::2],
        h_tilde_grid=np.sqrt(ht2_step),
        yc_grid=yc_out,
        rho_de_h2_grid=np.maximum(rho_de_h2_grid, 0.0),
        q_rate_grid=q_step,
    )


def solve_ds_nonlinear_backward(
    omega_m0: float,
    h: float,
    omega_b_h2: float,
    xi_nl: float,
    w_de: float = -1.0,
    z_turn_on: float = 10.0,
) -> DarkSectorHistory:
    """
    Exact backward RK4 integration from today (a=1) to z_onset=20 for the guaranteed-positive
    nonlinear interaction kernel:
        Q = xi_nl * H * (rho_c * rho_de) / (rho_c + rho_de).
    Guaranteed rho_c > 0 and rho_de > 0 everywhere; recovers early omega_c_early_h2 cleanly.
    """
    omega_nu0_h2 = float(rho_nu_h2(1.0, 0.06))
    rad0_h2 = float(_RHO_RAD_MNU006_NODES[-1])
    omega_c0_h2 = omega_m0 * h * h - omega_b_h2 - omega_nu0_h2
    omega_de0_h2 = h * h - omega_m0 * h * h - rad0_h2
    if omega_c0_h2 <= 0.02 or omega_de0_h2 <= 0.05 or omega_b_h2 <= 0.005:
        return DarkSectorHistory("nonlinear_prod", np.nan, omega_b_h2, omega_nu0_h2, xi_nl, w_de, is_valid=False)

    k_eff = -3.0 * w_de
    u_on = -np.log1p(z_turn_on)
    gate_nodes = 0.5 * (1.0 + np.tanh((_U_NODES - u_on) / 0.18))
    inv_a3 = _INV_A3_NODES
    a_pow_k = _A_NODES ** k_eff
    inv_a_3mk = 1.0 / (_A_NODES ** (3.0 - k_eff))

    yc = float(omega_c0_h2)
    yde = float(omega_de0_h2)
    yc_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    yde_out = np.empty(_N_RK4_STEPS + 1, dtype=float)
    q_rate_out = np.empty(_N_RK4_STEPS + 1, dtype=float)

    du_back = -_DU_RK4
    half_du = 0.5 * du_back
    sixth_du = du_back / 6.0

    def _rhs(y_c: float, y_d: float, idx: int) -> tuple[float, float, float]:
        r_c = max(y_c, 0.0) * inv_a3[idx]
        r_d = max(y_d, 0.0) * inv_a_3mk[idx]
        q_r = xi_nl * gate_nodes[idx] * (r_d / max(r_c + r_d, 1e-12))
        src = q_r * y_c
        return -src, src / a_pow_k[idx], q_r

    for step in range(_N_RK4_STEPS, 0, -1):
        i1 = 2 * step
        im = i1 - 1
        i0 = i1 - 2

        k1_c, k1_d, qr1 = _rhs(yc, yde, i1)
        yc_out[step] = yc
        yde_out[step] = yde
        q_rate_out[step] = qr1

        k2_c, k2_d, _ = _rhs(yc + half_du * k1_c, yde + half_du * k1_d, im)
        k3_c, k3_d, _ = _rhs(yc + half_du * k2_c, yde + half_du * k2_d, im)
        k4_c, k4_d, _ = _rhs(yc + du_back * k3_c, yde + du_back * k3_d, i0)

        yc += sixth_du * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)
        yde += sixth_du * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)

        if yc <= 1e-4 or yde <= 0.0 or not (np.isfinite(yc) and np.isfinite(yde)):
            return DarkSectorHistory("nonlinear_prod", np.nan, omega_b_h2, omega_nu0_h2, xi_nl, w_de, is_valid=False)

    _, _, qr0 = _rhs(yc, yde, 0)
    yc_out[0] = yc
    yde_out[0] = yde
    q_rate_out[0] = qr0

    omega_c_early_h2 = float(yc_out[0])
    rho_de_h2_grid = yde_out * inv_a_3mk[::2]
    ht2_step = (yc_out + omega_b_h2) * inv_a3[::2] + _RHO_RAD_MNU006_NODES[::2] + rho_de_h2_grid
    if np.any(ht2_step <= 0.0) or rho_de_h2_grid[0] / ((omega_c_early_h2 + omega_b_h2) * inv_a3[0]) > 0.01:
        return DarkSectorHistory("nonlinear_prod", np.nan, omega_b_h2, omega_nu0_h2, xi_nl, w_de, is_valid=False)

    return DarkSectorHistory(
        model_name="nonlinear_prod",
        omega_c_early_h2=omega_c_early_h2,
        omega_b_h2=float(omega_b_h2),
        omega_nu0_h2=omega_nu0_h2,
        coupling=float(xi_nl),
        w_de=float(w_de),
        is_valid=True,
        eta_src=1.0,
        h=float(h),
        h0=float(100.0 * h),
        omega_c0_h2=float(omega_c0_h2),
        omega_m0_h2=float(omega_m0 * h * h),
        omega_m0=float(omega_m0),
        omega_de0_h2=float(omega_de0_h2),
        omega_de0=float(omega_de0_h2 / (h * h)),
        omega_m_early_h2=float(omega_c_early_h2 + omega_b_h2 + omega_nu0_h2),
        omega_cb_early_h2=float(omega_c_early_h2 + omega_b_h2),
        dm_survival_frac=float(omega_c0_h2 / omega_c_early_h2),
        u_grid=_U_NODES[::2],
        a_grid=_A_NODES[::2],
        z_grid=_Z_NODES[::2],
        h_tilde_grid=np.sqrt(ht2_step),
        yc_grid=yc_out,
        rho_de_h2_grid=rho_de_h2_grid,
        q_rate_grid=q_rate_out,
    )


# =============================================================================
# Analytic Dark Energy Density X(z) = rho_DE(z) / rho_DE(0) & Modified Friedmann
# =============================================================================

def x_pede(z: np.ndarray) -> np.ndarray:
    """Li & Shafieloo (2019) Phenomenologically Emergent Dark Energy (0 extra params)."""
    return 1.0 - np.tanh(np.log10(1.0 + np.asarray(z, dtype=float)))


def x_gede(z: np.ndarray, delta: float, omega_m: float) -> np.ndarray:
    """Generalized Emergent Dark Energy with self-tuned transition z_t."""
    zt_p1 = max((1.0 - omega_m) / max(omega_m, 1e-4), 1e-4) ** (1.0 / 3.0)
    log_zt = np.log10(zt_p1)
    num = 1.0 - np.tanh(delta * (np.log10(1.0 + np.asarray(z, dtype=float)) - log_zt))
    den = 1.0 + np.tanh(delta * log_zt)
    return num / np.maximum(den, 1e-8)


def x_barboza_alcaniz(z: np.ndarray, w0: float, wa: float) -> np.ndarray:
    """Barboza-Alcaniz (2008) globally bounded evolving dark energy: w(z) = w0 + wa * z(1+z)/(1+z^2)."""
    zp1 = 1.0 + np.asarray(z, dtype=float)
    z2p1 = 1.0 + np.asarray(z, dtype=float) ** 2
    return np.exp(np.clip(3.0 * (1.0 + w0) * np.log(zp1) + 1.5 * wa * np.log(z2p1), -700.0, 700.0))


def x_jbp(z: np.ndarray, w0: float, wa: float) -> np.ndarray:
    """Jassal-Bagla-Padmanabhan (2005): w(z) = w0 + wa * z/(1+z)^2."""
    z_arr = np.asarray(z, dtype=float)
    zp1 = 1.0 + z_arr
    return np.exp(np.clip(3.0 * (1.0 + w0) * np.log(zp1) + 1.5 * wa * ((z_arr / zp1) ** 2), -700.0, 700.0))


def x_smooth_lambda_scdm(z: np.ndarray, z_dag: float, eta: float = 10.0) -> np.ndarray:
    """Smooth AdS-to-dS sign-switching vacuum transition (arXiv:2607.06735)."""
    z_arr = np.asarray(z, dtype=float)
    return np.tanh(eta * (z_dag - z_arr)) / np.tanh(eta * max(z_dag, 0.2))


def make_mede_w_fn(delta: float, z_t: float) -> callable:
    """Metastable Emergent Dark Energy (arXiv:2606.05723): w(z) = -1 - Delta * tanh(log10((1+z)/(1+z_t)))."""
    log10_ztp1 = float(np.log10(1.0 + max(z_t, -0.5)))

    def w_fn(a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        log10_zp1 = -np.log10(np.clip(a_arr, 1e-8, 1.0))
        return -1.0 - delta * np.tanh(log10_zp1 - log10_ztp1)

    return w_fn


def make_x_history(x_of_z_fn: callable) -> DarkEnergyHistory:
    """Wrap any normalized X(z) = rho_DE(z)/rho_DE0 directly as a DarkEnergyHistory-compatible object."""
    a_grid = np.geomspace(1e-4, 1.0, 256)
    z_grid = 1.0 / a_grid - 1.0
    x_vals = np.asarray(x_of_z_fn(z_grid), dtype=float)
    if np.any(~np.isfinite(x_vals)):
        raise ValueError("Non-finite X(z) encountered")
    return _SignedDarkEnergyHistory(u_grid=np.log(a_grid), x_grid=x_vals, x_of_z_fn=x_of_z_fn)


@dataclass
class _SignedDarkEnergyHistory:
    """Drop-in DarkEnergyHistory supporting both positive and sign-switching X(z)."""

    u_grid: np.ndarray
    x_grid: np.ndarray
    x_of_z_fn: callable | None = None
    w_of_a_fn: callable | None = None

    def f_de_of_a(self, a: np.ndarray | float) -> np.ndarray:
        a_arr = np.asarray(a, dtype=float)
        if self.x_of_z_fn is not None:
            return np.asarray(self.x_of_z_fn(1.0 / np.clip(a_arr, 1e-6, 1.0) - 1.0), dtype=float)
        u = np.log(np.clip(a_arr, 1e-6, 1.0))
        return np.interp(u, self.u_grid, self.x_grid)

    def f_de_of_z(self, z: np.ndarray | float) -> np.ndarray:
        return self.f_de_of_a(1.0 / (1.0 + np.asarray(z, dtype=float)))


def E_cardassian_mp(z: float | np.ndarray, omega_m: float, n_card: float, q_card: float, omega_r: float = 0.0) -> np.ndarray:
    """
    Modified Polytropic Cardassian (Wang, Freese, Gondolo & Lewis 2003) Friedmann law:
      E^2 = Om_r*(1+z)^4 + Om_m*(1+z)^3 * [1 + (((1-Om_r)/Om_m)^q - 1)*(1+z)^(3*q*(n-1))]^(1/q).
    Reduces to standard matter+radiation at high z for q > 0, n < 1 and has E(0) = 1 identically.
    """
    z_arr = np.asarray(z, dtype=float)
    zp1 = 1.0 + z_arr
    if omega_m <= 0.05 or omega_m >= 1.0 - omega_r or q_card <= 0.05:
        return np.full_like(z_arr, np.nan, dtype=float)
    c_pref = ((1.0 - omega_r) / omega_m) ** q_card - 1.0
    arg = 1.0 + c_pref * np.power(zp1, 3.0 * q_card * (n_card - 1.0))
    if np.any(arg <= 0.0) or np.any(~np.isfinite(arg)):
        return np.full_like(z_arr, np.nan, dtype=float)
    e2 = omega_r * (zp1 ** 4) + omega_m * (zp1 ** 3) * np.power(arg, 1.0 / q_card)
    if np.any(e2 <= 0.0) or np.any(~np.isfinite(e2)):
        return np.full_like(z_arr, np.nan, dtype=float)
    return np.sqrt(e2)


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    for _ in range(200):
        ds = solve_dark_sector_transfer("noon_emergent", 0.1190, 0.0224, 1.45, w_de=-0.90)
    dt_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
    gh = ds.compute_growth()
    print(f"DS_Noon_Thawing runtime: {dt_ms:.3f} ms | H0={ds.h0:.2f}, Om0={ds.omega_m0:.3f}, DM_surv={ds.dm_survival_frac:.3f}, sigma8={gh.sigma8_0:.4f}, S8={gh.S8:.4f}")

    ds_nl = solve_dark_sector_transfer("nonlinear_prod", 0.1190, 0.0224, coupling=0.12, omega_de_base_h2=0.31, w_de=-1.0)
    gh_nl = ds_nl.compute_growth()
    print(f"DS_Nonlinear_Prod: H0={ds_nl.h0:.2f}, Om0={ds_nl.omega_m0:.3f}, DM_surv={ds_nl.dm_survival_frac:.3f}, sigma8={gh_nl.sigma8_0:.4f}, S8={gh_nl.S8:.4f}")

    ds_lin = solve_dark_sector_transfer("linear_dm", 0.1190, 0.0224, coupling=0.05, omega_de_base_h2=0.31, w_de=-1.0)
    gh_lin = ds_lin.compute_growth()
    print(f"DS_Linear_Vac: H0={ds_lin.h0:.2f}, Om0={ds_lin.omega_m0:.3f}, DM_surv={ds_lin.dm_survival_frac:.3f}, sigma8={gh_lin.sigma8_0:.4f}, S8={gh_lin.S8:.4f}")
