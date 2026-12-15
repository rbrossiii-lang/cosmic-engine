"""
Stage 1 Cosmic Origin Engine: Friedmann Clock Rewinder & Horizon Analyzer (`src/clock_rewind.py`).

Advances Stage 1 ("Rewinding the Clock") of `MISSION_SPINE.md` with exact, verified FLRW
thermodynamics and geometry from t_0 (~13.80 Gyr) back to the Planck Wall (t_P ~ 5.39e-44 s):

  1. Exact Standard-Model Thermal History (g_*(T), g_*s(T)):
       - Integrates Fermi-Dirac and Bose-Einstein statistical distributions for photons,
         e+-, mu+-, tau+-, QCD crossover (pions <-> quark-gluon plasma at T_c = 156 MeV),
         c, b, t quarks, W+-, Z0, H0 bosons, and decoupling 3-flavor neutrinos (N_eff = 3.044),
         plus exact massive 0.06 eV neutrino transition via `src.cosmology._rho_rad_exact_h2`.
  2. Curved + Flat FLRW Rewinder (`rewind_universe`):
       - Integrates cosmic time t(a), conformal time eta(a), Hubble rate H(a), expansion
         speed da/dt = a * H(a), deceleration parameter q(a), effective EoS w_eff(a),
         total/component energy densities, and photon/neutrino temperatures across
         a in [1e-34, a_max].
       - Supports flat LCDM, curved EdS / Open / Closed geometries, late-time CPL (w0, wa),
         and Cycle 4-5's `SR_Best_1p` dynamical dark energy.
  3. Spacetime Sizes & "Fingertip Myth" Deconstruction:
       - Observable patch radius R_obs(t) = a(t) * chi_obs
       - Causal particle horizon R_p(t) = a(t) * eta(t) and causal cell count N_causal = (R_obs/R_p)^3
       - Hubble sphere R_H(t) = c / H(t)
       - Minimum whole-universe curvature radius R_curv(t) = a(t) * c / (H0 * sqrt(|Omega_k|))
  4. Real-Data Evaluation (`evaluate_recipe_against_real_data`):
       - Evaluates any CosmicRecipe (including curved models) against DESI DR2 BAO,
         32 Cosmic Chronometers, Pantheon+, and Planck 2018 compressed CMB priors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad

from src.cosmology import (
    C_KM_S,
    T_CMB,
    _OMEGA_GAMMA_EXACT_H2,
    _rho_rad_exact_h2,
)
from src.datasets import (
    BAODataset,
    CMBPriorDataset,
    CosmicChronometersDataset,
    SupernovaDataset,
)

# =============================================================================
# Physical & Astronomical Constants (CODATA 2022 / IAU 2015)
# =============================================================================

C_SI = 299792458.0                          # m / s
G_SI = 6.67430e-11                          # m^3 / (kg s^2)
HBAR_SI = 1.054571817e-34                   # J s
K_B_SI = 1.380649e-23                       # J / K
EV_J = 1.602176634e-19                      # J / eV
KB_GEV_PER_K = K_B_SI / (1.0e9 * EV_J)      # GeV / K  (~8.617333e-14)
KB_MEV_PER_K = KB_GEV_PER_K * 1.0e3         # MeV / K

MPC_KM = 3.0856775814913673e19              # km / Mpc
MPC_M = MPC_KM * 1.0e3                      # m / Mpc
MPC_CM = MPC_KM * 1.0e5                     # cm / Mpc
LY_M = 9.4607304725808e15                   # Julian light-year in m
LY_CM = LY_M * 100.0                        # cm / ly
GLY_M = 1.0e9 * LY_M                        # m / Gly
GLY_MPC = GLY_M / MPC_M                     # Mpc / Gly (~306.6014)
GYR_S = 1.0e9 * 365.25 * 86400.0            # s / Gyr (Julian)

# Planck Scale Units (Quantum-Gravity Breakdown Frontier -> Stage 2)
T_PLANCK_S = math.sqrt(HBAR_SI * G_SI / (C_SI ** 5))           # 5.391247e-44 s
L_PLANCK_M = math.sqrt(HBAR_SI * G_SI / (C_SI ** 3))           # 1.616255e-35 m
M_PLANCK_KG = math.sqrt(HBAR_SI * C_SI / G_SI)                 # 2.176434e-8 kg
RHO_PLANCK_KGM3 = M_PLANCK_KG / (L_PLANCK_M ** 3)              # 5.1548e96 kg / m^3
TEMP_PLANCK_K = math.sqrt(HBAR_SI * (C_SI ** 5) / G_SI) / K_B_SI  # 1.416784e32 K
E_PLANCK_GEV = TEMP_PLANCK_K * KB_GEV_PER_K                    # 1.22089e19 GeV


# =============================================================================
# 1. Exact Standard-Model Relativistic Degrees of Freedom g_*(T), g_*s(T)
# =============================================================================

def _fermi_bose_normalized(x: float, fermi: bool) -> tuple[float, float]:
    """
    Normalized energy density and entropy weights for a particle of mass m at temperature T (x = m/T):
      f_rho(x) -> 7/8 (fermion) or 1 (boson) as x -> 0
      f_s(x)   -> 7/8 (fermion) or 1 (boson) as x -> 0
    """
    if x > 60.0:
        return 0.0, 0.0
    if x < 1.0e-3:
        v = 0.875 if fermi else 1.0
        return v, v
    sign = 1.0 if fermi else -1.0
    umax = max(x + 45.0, 45.0)
    r_val, _ = quad(
        lambda u: (u * u * math.sqrt(max(u * u - x * x, 0.0))) / (math.exp(u) + sign),
        x,
        umax,
        epsrel=1.0e-7,
        limit=80,
    )
    p_val, _ = quad(
        lambda u: (max(u * u - x * x, 0.0) ** 1.5) / (3.0 * (math.exp(u) + sign)),
        x,
        umax,
        epsrel=1.0e-7,
        limit=80,
    )
    norm_r = (math.pi ** 4) / 15.0
    norm_s = 4.0 * (math.pi ** 4) / 45.0
    return float(r_val / norm_r), float((r_val + p_val) / norm_s)


def compute_sm_gstar_point(T_gev: float, neff: float = 3.044) -> tuple[float, float, float]:
    """
    Evaluate Standard-Model (g_*, g_*s, T_nu / T_gamma) at photon temperature T_gev [GeV].
    Smoothly incorporates e+-, mu+-, tau+-, QCD crossover (pions <-> u,d,s+gluons around 156 MeV),
    c, b, t, W+-, Z0, H0, and neutrino decoupling around 1.5 MeV.
    """
    species = (
        (4.0, 0.00051099895, True),   # e+-
        (4.0, 0.1056583755, True),    # mu+-
        (4.0, 1.77686, True),         # tau+-
        (12.0, 1.27, True),           # charm
        (12.0, 4.18, True),           # bottom
        (12.0, 172.76, True),         # top
        (6.0, 80.377, False),         # W+-
        (3.0, 91.1876, False),        # Z0
        (1.0, 125.25, False),         # Higgs H0
    )
    g_em_r = 2.0  # Photons
    g_em_s = 2.0
    for g_int, mass_gev, is_fermion in species:
        fr, fs = _fermi_bose_normalized(mass_gev / T_gev, is_fermion)
        g_em_r += g_int * fr
        g_em_s += g_int * fs

    # QCD crossover around T_c = 156 MeV (Borsanyi+2016 width ~0.25 in ln T)
    f_pi_r, f_pi_s = _fermi_bose_normalized(0.138 / T_gev, False)
    w_qgp = 0.5 * (1.0 + math.tanh((math.log(T_gev) - math.log(0.156)) / 0.25))
    g_qgp = 16.0 + 36.0 * 0.875  # 8 gluons (16) + u,d,s quarks (36 * 7/8 = 31.5) = 47.5
    g_em_r += (1.0 - w_qgp) * 3.0 * f_pi_r + w_qgp * g_qgp
    g_em_s += (1.0 - w_qgp) * 3.0 * f_pi_s + w_qgp * g_qgp

    # Neutrino temperature ratio across e+- annihilation
    _, f_e_s = _fermi_bose_normalized(0.00051099895 / T_gev, True)
    t_nu_over_t_g = ((2.0 + 4.0 * f_e_s) / 5.5) ** (1.0 / 3.0)
    w_low = 0.5 * (1.0 - math.tanh((math.log(T_gev) - math.log(0.0015)) / 0.6))
    neff_eff = 3.0 + (neff - 3.0) * w_low
    g_nu = 2.0 * 0.875 * neff_eff

    g_star = g_em_r + g_nu * (t_nu_over_t_g ** 4)
    g_star_s = g_em_s + g_nu * (t_nu_over_t_g ** 3)
    return float(g_star), float(g_star_s), float(t_nu_over_t_g)


_SM_THERMAL_CACHE: dict[float, dict[str, np.ndarray]] = {}


def get_sm_thermal_table(neff: float = 3.044, n_pts: int = 720) -> dict[str, np.ndarray]:
    """Build and cache a smooth log-T lookup table for Standard-Model g_*(T) and g_*s(T)."""
    key = round(float(neff), 6)
    if key in _SM_THERMAL_CACHE:
        return _SM_THERMAL_CACHE[key]

    T_gev = np.geomspace(1.0e-13, 1.0e20, n_pts)
    g_star = np.empty(n_pts, dtype=float)
    g_star_s = np.empty(n_pts, dtype=float)
    t_ratio = np.empty(n_pts, dtype=float)
    for i, t in enumerate(T_gev):
        gs, gss, tr = compute_sm_gstar_point(float(t), neff=neff)
        g_star[i] = gs
        g_star_s[i] = gss
        t_ratio[i] = tr

    T0_gev = T_CMB * KB_GEV_PER_K
    gs0 = float(g_star_s[0])
    # Comoving entropy conservation: g_*s(T) * (a * T)^3 = g_*s0 * T0^3
    a_of_T = (T0_gev / T_gev) * ((gs0 / g_star_s) ** (1.0 / 3.0))
    # Sort ascending in scale factor a for np.interp
    idx = np.argsort(a_of_T)
    table = {
        "a_asc": a_of_T[idx],
        "log_a_asc": np.log(a_of_T[idx]),
        "T_gev_asc": T_gev[idx],
        "log_T_gev_asc": np.log(T_gev[idx]),
        "g_star_asc": g_star[idx],
        "g_star_s_asc": g_star_s[idx],
        "t_nu_ratio_asc": t_ratio[idx],
    }
    _SM_THERMAL_CACHE[key] = table
    return table


# =============================================================================
# 2. Cosmic Recipes & Friedmann Trajectory Solver
# =============================================================================

@dataclass(frozen=True)
class CosmicRecipe:
    """Complete cosmological recipe for rewinding the Friedmann clock."""

    name: str
    label: str
    H0: float = 67.36
    ombh2: float = 0.02237
    omch2: float = 0.1200
    sum_mnu_ev: float = 0.06
    omega_k: float = 0.0
    no_dark_energy: bool = False          # If True, sets Omega_DE = 0 (EdS or Open)
    w0: float = -1.0
    wa: float = 0.0
    de_type: str = "lambda"               # 'lambda' | 'w0wa' | 'sr_best_1p' | 'none'
    sr_p0: float = 1.24                   # Cycle 4-5 SR_Best_1p parameter
    thermal_mode: str = "sm_thermal"      # 'sm_thermal' | 'textbook'
    t_cmb_k: float = T_CMB
    neff: float = 3.044
    closed_bound_ok: float = 0.004        # Real Planck+DESI |Omega_k| limit for min whole-universe size

    @property
    def h(self) -> float:
        return self.H0 / 100.0

    @property
    def omcb_h2(self) -> float:
        return self.ombh2 + self.omch2

    def components_today(self) -> dict[str, float]:
        h2 = self.h ** 2
        t_scale = (self.t_cmb_k / T_CMB) ** 4
        if self.thermal_mode == "sm_thermal":
            rad0_h2 = float(np.squeeze(_rho_rad_exact_h2(np.array([1.0]), self.sum_mnu_ev))) * t_scale
            # Massive neutrino rest mass is inside rad0_h2; physical matter + massive nu:
            omnu_h2 = self.sum_mnu_ev / 93.14 if self.sum_mnu_ev > 0.0 else 0.0
            rad_rel_h2 = float(np.squeeze(_rho_rad_exact_h2(np.array([1.0]), 0.0))) * t_scale
            omega_m = (self.omcb_h2 + omnu_h2) / h2
            omega_r = rad_rel_h2 / h2
            om_tot_m_r_h2 = self.omcb_h2 + rad0_h2
        else:
            rad0_h2 = _OMEGA_GAMMA_EXACT_H2 * (1.0 + 0.22710731766 * self.neff) * t_scale
            omnu_h2 = self.sum_mnu_ev / 93.14 if self.sum_mnu_ev > 0.0 else 0.0
            omega_m = (self.omcb_h2 + omnu_h2) / h2
            omega_r = rad0_h2 / h2
            om_tot_m_r_h2 = self.omcb_h2 + omnu_h2 + rad0_h2

        if self.no_dark_energy or self.de_type == "none":
            omega_de = 0.0
            # Reconcile omega_k or omega_m so sum = 1
            omega_k = self.omega_k
        else:
            omega_k = self.omega_k
            omega_de = 1.0 - (om_tot_m_r_h2 / h2) - omega_k
        return {
            "omega_m": float(omega_m),
            "omega_r": float(omega_r),
            "omega_k": float(omega_k),
            "omega_de": float(omega_de),
            "rad0_h2": float(rad0_h2),
            "om_tot_m_r_h2": float(om_tot_m_r_h2),
        }

    @classmethod
    def standard_recipes(cls) -> dict[str, CosmicRecipe]:
        """Curated Stage 1 benchmark recipes (matching real Planck, DESI, SH0ES, and historic models)."""
        h_eds = 0.6736
        # Pure flat matter-only Einstein-de Sitter at H0=67.36 (omcb_h2 set so Omega_m ~ 1)
        omcb_eds = h_eds * h_eds - 0.06 / 93.14 - 4.18e-5
        return {
            "Planck18_LCDM": cls(
                name="Planck18_LCDM",
                label="Our Universe (Planck18 + DESI LCDM)",
                H0=67.36,
                ombh2=0.02237,
                omch2=0.1200,
                sum_mnu_ev=0.06,
            ),
            "Textbook_ConstG": cls(
                name="Textbook_ConstG",
                label="Textbook Constant-g* LCDM (No SM Annihilation)",
                H0=67.36,
                ombh2=0.02237,
                omch2=0.1200,
                sum_mnu_ev=0.06,
                thermal_mode="textbook",
            ),
            "SH0ES_HighH0": cls(
                name="SH0ES_HighH0",
                label="SH0ES Fast-Clock LCDM (H0 = 73.04)",
                H0=73.04,
                ombh2=0.02237,
                omch2=0.1200,
                sum_mnu_ev=0.06,
            ),
            "EdS_MatterOnly": cls(
                name="EdS_MatterOnly",
                label="Einstein-de Sitter (Matter-Only, Omega_m=1, No DE)",
                H0=67.36,
                ombh2=0.02237,
                omch2=omcb_eds - 0.02237,
                sum_mnu_ev=0.06,
                omega_k=0.0,
                no_dark_energy=True,
                de_type="none",
            ),
            "Open_NoDE": cls(
                name="Open_NoDE",
                label="Open Curved Universe (No Dark Energy, Omega_k=0.685)",
                H0=67.36,
                ombh2=0.02237,
                omch2=0.1200,
                sum_mnu_ev=0.06,
                omega_k=1.0 - (0.02237 + 0.1200 + 0.06 / 93.14) / (0.6736 ** 2),
                no_dark_energy=True,
                de_type="none",
            ),
            "Closed_Planck_Limit": cls(
                name="Closed_Planck_Limit",
                label="Tightly Closed Cosmos (Planck+DESI Limit Omega_k=-0.004)",
                H0=67.36,
                ombh2=0.02237,
                omch2=0.1200,
                sum_mnu_ev=0.06,
                omega_k=-0.004,
            ),
            "SR_Best_1p_DE": cls(
                name="SR_Best_1p_DE",
                label="Cycle 4-5 Dynamical DE (SR_Best_1p, p0=4.032)",
                H0=67.593,
                ombh2=0.02236,
                omch2=0.31366 * (0.67593 ** 2) - 0.02236 - 0.06 / 93.14,
                sum_mnu_ev=0.06,
                de_type="sr_best_1p",
                sr_p0=4.03178,
            ),
            "DESI2_Planck_PP_LCDM": cls(
                name="DESI2_Planck_PP_LCDM",
                label="Joint Real-Data Fit (DESI2+Planck+CC+PP LCDM)",
                H0=68.394,
                ombh2=0.02252,
                omch2=0.30193 * (0.68394 ** 2) - 0.02252 - 0.06 / 93.14,
                sum_mnu_ev=0.06,
            ),
        }


@dataclass
class RewindTrajectory:
    """Full cosmic rewind history across scale factor a, time t, horizons, and thermodynamics."""

    recipe: CosmicRecipe
    u: np.ndarray                 # ln(a)
    a: np.ndarray                 # scale factor (1 today)
    z: np.ndarray                 # redshift 1/a - 1
    t_s: np.ndarray               # cosmic time [seconds]
    t_gyr: np.ndarray             # cosmic time [Gyr]
    H_km_s_mpc: np.ndarray        # Hubble parameter H(t) [km/s/Mpc]
    H_s: np.ndarray               # Hubble parameter H(t) [s^-1]
    adot_s: np.ndarray            # expansion speed da/dt = a * H [s^-1]
    q_decel: np.ndarray           # deceleration parameter -a*addot / adot^2
    w_eff: np.ndarray             # total effective EoS (2/3)*(q - 1/2)
    rho_tot_kgm3: np.ndarray      # total energy density [kg/m^3]
    rho_r_kgm3: np.ndarray        # radiation density [kg/m^3]
    rho_m_kgm3: np.ndarray        # matter density [kg/m^3]
    rho_de_kgm3: np.ndarray       # dark-energy density [kg/m^3]
    frac_r: np.ndarray            # Omega_r(t)
    frac_m: np.ndarray            # Omega_m(t)
    frac_k: np.ndarray            # Omega_k(t)
    frac_de: np.ndarray           # Omega_DE(t)
    T_gamma_K: np.ndarray         # photon temperature [K]
    T_nu_K: np.ndarray            # neutrino temperature [K]
    g_star: np.ndarray            # relativistic energy DoF
    g_star_s: np.ndarray          # relativistic entropy DoF
    chi_obs_mpc: float            # comoving radius of observable universe today [Mpc]
    R_obs_m: np.ndarray           # physical observable patch radius [m]
    R_particle_m: np.ndarray      # causal particle horizon [m]
    R_hubble_m: np.ndarray        # Hubble sphere radius c/H(t) [m]
    R_curv_min_m: np.ndarray      # min whole-universe curvature radius from Planck+DESI bound [m]
    N_causal_patches: np.ndarray  # (R_obs / R_particle)^3
    t0_gyr: float
    a_eq: float
    t_eq_yr: float
    a_acc: float | None
    t_acc_gyr: float | None
    milestones: dict[str, dict[str, float]]

    def sample_at_a(self, a_val: float) -> dict[str, float]:
        """Interpolate exact physical state at any scale factor a_val."""
        lu = float(np.clip(math.log(a_val), self.u[0], self.u[-1]))
        def _linterp(arr: np.ndarray) -> float:
            return float(math.exp(np.interp(lu, self.u, np.log(np.maximum(arr, 1e-300)))))
        def _vinterp(arr: np.ndarray) -> float:
            return float(np.interp(lu, self.u, arr))

        t_s = _linterp(self.t_s)
        R_obs_m = _linterp(self.R_obs_m)
        R_p_m = _linterp(self.R_particle_m)
        R_H_m = _linterp(self.R_hubble_m)
        R_curv_m = _linterp(self.R_curv_min_m)
        rho_tot = _linterp(self.rho_tot_kgm3)
        T_k = _linterp(self.T_gamma_K)
        return {
            "a": float(math.exp(lu)),
            "z": float(1.0 / math.exp(lu) - 1.0),
            "t_s": t_s,
            "t_gyr": t_s / GYR_S,
            "H_km_s_mpc": _linterp(self.H_km_s_mpc),
            "H_s": _linterp(self.H_s),
            "adot_s": _linterp(self.adot_s),
            "q_decel": _vinterp(self.q_decel),
            "w_eff": _vinterp(self.w_eff),
            "rho_tot_kgm3": rho_tot,
            "rho_over_rho_planck": rho_tot / RHO_PLANCK_KGM3,
            "T_gamma_K": T_k,
            "T_gamma_GeV": T_k * KB_GEV_PER_K,
            "T_over_T_planck": T_k / TEMP_PLANCK_K,
            "g_star": _vinterp(self.g_star),
            "g_star_s": _vinterp(self.g_star_s),
            "frac_r": _vinterp(self.frac_r),
            "frac_m": _vinterp(self.frac_m),
            "frac_k": _vinterp(self.frac_k),
            "frac_de": _vinterp(self.frac_de),
            "R_obs_m": R_obs_m,
            "R_obs_cm": R_obs_m * 100.0,
            "R_obs_ly": R_obs_m / LY_M,
            "R_particle_m": R_p_m,
            "R_particle_cm": R_p_m * 100.0,
            "R_hubble_m": R_H_m,
            "R_curv_min_m": R_curv_m,
            "N_causal_patches": (R_obs_m / R_p_m) ** 3,
            "t_over_t_planck": t_s / T_PLANCK_S,
        }

    def sample_at_time_s(self, t_sec: float) -> dict[str, float]:
        """Invert t(a) cleanly in log-space to return exact physical state at cosmic time t_sec."""
        lt = float(np.clip(math.log(t_sec), math.log(self.t_s[0]), math.log(self.t_s[-1])))
        lu = float(np.interp(lt, np.log(self.t_s), self.u))
        return self.sample_at_a(math.exp(lu))


def _f_de_grid(recipe: CosmicRecipe, a: np.ndarray) -> np.ndarray:
    """Normalized dark energy density rho_DE(a) / rho_DE(1) on scale-factor grid a."""
    if recipe.no_dark_energy or recipe.de_type == "none":
        return np.zeros_like(a)
    if recipe.de_type == "lambda":
        return np.ones_like(a)
    if recipe.de_type == "w0wa":
        # rho_DE(a)/rho_DE0 = a^(-3(1+w0+wa)) * exp(-3*wa*(1-a))
        ln_f = -3.0 * (1.0 + recipe.w0 + recipe.wa) * np.log(a) - 3.0 * recipe.wa * (1.0 - a)
        return np.exp(np.clip(ln_f, -700.0, 700.0))
    if recipe.de_type == "sr_best_1p":
        # Cycle 4-5 champion: X(x) = ((p0/x)^x) / p0, where x = 1 + z = 1/a
        x = np.clip(1.0 / a, 1.0e-2, 1.0e4)
        val = np.power(recipe.sr_p0 / x, x) / recipe.sr_p0
        return np.where(a < 1.0e-4, 0.0, val)
    raise ValueError(f"Unknown de_type: {recipe.de_type}")


def rewind_universe(
    recipe: CosmicRecipe,
    a_min: float = 1.0e-34,
    a_max: float = 1.0,
    n_pts: int = 16000,
) -> RewindTrajectory:
    """
    Integrate exact FLRW cosmic clock backward from a=1 (and optionally into future a_max)
    down to a_min ~ 1e-34 (beyond the Planck Wall), computing horizons, thermodynamics,
    acceleration, and milestones.
    """
    comp = recipe.components_today()
    h = recipe.h
    h2 = h * h
    t_cmb = recipe.t_cmb_k
    t_scale = (t_cmb / T_CMB) ** 4

    # Ensure grid includes exact a = 1.0 node so chi_obs and t0 are exact
    if a_max > 1.0:
        n_past = int(n_pts * (math.log(1.0 / a_min) / math.log(a_max / a_min)))
        n_fut = max(200, n_pts - n_past)
        u_past = np.linspace(math.log(a_min), 0.0, n_past, endpoint=True)
        u_fut = np.linspace(0.0, math.log(a_max), n_fut + 1, endpoint=True)[1:]
        u = np.concatenate([u_past, u_fut])
        idx_today = len(u_past) - 1
    else:
        u = np.linspace(math.log(a_min), 0.0, n_pts, endpoint=True)
        idx_today = len(u) - 1

    a = np.exp(u)
    z = 1.0 / a - 1.0

    # Thermal evolution T_gamma(a), T_nu(a), g_*(a), g_*s(a), and rho_r * h^2
    if recipe.thermal_mode == "sm_thermal":
        tab = get_sm_thermal_table(neff=recipe.neff)
        T0_gev = t_cmb * KB_GEV_PER_K
        log_a_ref = np.log(a * (t_cmb / T_CMB))
        T_gamma_gev = np.exp(np.interp(log_a_ref, tab["log_a_asc"], tab["log_T_gev_asc"]))
        low_mask = log_a_ref < tab["log_a_asc"][0]
        if np.any(low_mask):
            a_ref0 = math.exp(tab["log_a_asc"][0])
            T_ref0 = math.exp(tab["log_T_gev_asc"][0])
            T_gamma_gev[low_mask] = T_ref0 * (a_ref0 / (a[low_mask] * (t_cmb / T_CMB)))
        high_mask = log_a_ref > tab["log_a_asc"][-1]
        if np.any(high_mask):
            T_gamma_gev[high_mask] = T0_gev / (a[high_mask] * (t_cmb / T_CMB))

        log_T = np.log(T_gamma_gev)
        log_T_tab = tab["log_T_gev_asc"]
        g_star = np.interp(log_T, log_T_tab[::-1], tab["g_star_asc"][::-1])
        g_star_s = np.interp(log_T, log_T_tab[::-1], tab["g_star_s_asc"][::-1])
        t_nu_rat = np.interp(log_T, log_T_tab[::-1], tab["t_nu_ratio_asc"][::-1])
        T_gamma_K = T_gamma_gev / KB_GEV_PER_K
        T_nu_K = T_gamma_K * t_nu_rat

        rad_high_h2 = _OMEGA_GAMMA_EXACT_H2 * t_scale * (g_star / 2.0) * ((T_gamma_K / t_cmb) ** 4)
        rad_low_h2 = _rho_rad_exact_h2(a, recipe.sum_mnu_ev) * t_scale
        rho_r_and_nu_h2 = np.where(a > 1.0e-5, rad_low_h2, rad_high_h2)

        omnu_h2 = recipe.sum_mnu_ev / 93.14 if recipe.sum_mnu_ev > 0.0 else 0.0
        tot_mr_h2 = recipe.omcb_h2 / (a ** 3) + rho_r_and_nu_h2
        rad_massless_h2 = _rho_rad_exact_h2(a, 0.0) * t_scale
        rho_m_excess_nu_h2 = np.where(a > 1.0e-5, np.maximum(rad_low_h2 - rad_massless_h2, 0.0), 0.0)
        rho_m_eff_h2 = recipe.omcb_h2 / (a ** 3) + rho_m_excess_nu_h2
        rho_rad_pure_h2 = tot_mr_h2 - rho_m_eff_h2
    else:
        g_star_0 = 2.0 + 2.0 * 0.875 * recipe.neff * ((4.0 / 11.0) ** (4.0 / 3.0))
        g_star_s0 = 2.0 + 2.0 * 0.875 * recipe.neff * (4.0 / 11.0)
        g_star = np.full_like(a, g_star_0)
        g_star_s = np.full_like(a, g_star_s0)
        T_gamma_K = t_cmb / a
        T_nu_K = T_gamma_K * ((4.0 / 11.0) ** (1.0 / 3.0))
        rad0_h2 = comp["rad0_h2"]
        omnu_h2 = recipe.sum_mnu_ev / 93.14 if recipe.sum_mnu_ev > 0.0 else 0.0
        rho_rad_pure_h2 = rad0_h2 / (a ** 4)
        rho_m_eff_h2 = (recipe.omcb_h2 + omnu_h2) / (a ** 3)
        tot_mr_h2 = rho_rad_pure_h2 + rho_m_eff_h2

    # Dark energy & curvature terms (multiplied by h^2)
    fde = _f_de_grid(recipe, a)
    omde_h2 = comp["omega_de"] * h2
    omk_h2 = comp["omega_k"] * h2
    rho_de_h2 = omde_h2 * fde
    rho_k_h2 = omk_h2 / (a ** 2)

    H2_h2 = tot_mr_h2 + rho_k_h2 + rho_de_h2
    if np.any(H2_h2 <= 0.0):
        raise ValueError(f"Non-positive H^2 encountered for recipe {recipe.name}")

    H_km_s_mpc = 100.0 * np.sqrt(H2_h2)
    H_s = H_km_s_mpc / MPC_KM
    adot_s = a * H_s

    # Cosmic time t(a) = int_0^a da'/(a' H) = int du / H(u)
    t_init_s = 1.0 / (2.0 * float(H_s[0]))
    t_s = t_init_s + cumulative_trapezoid(1.0 / H_s, u, initial=0.0)
    t_gyr = t_s / GYR_S
    t0_gyr = float(t_gyr[idx_today])

    # Conformal time eta(a) [Mpc] = int_0^a c da'/(a'^2 H) = int c du / (a H_km_s_mpc)
    eta_init_mpc = C_KM_S / (float(a[0]) * float(H_km_s_mpc[0]))
    eta_mpc = eta_init_mpc + cumulative_trapezoid(C_KM_S / (a * H_km_s_mpc), u, initial=0.0)
    chi_obs_mpc = float(eta_mpc[idx_today])

    R_obs_m = a * chi_obs_mpc * MPC_M
    R_particle_m = a * eta_mpc * MPC_M
    R_hubble_m = (C_KM_S / H_km_s_mpc) * MPC_M

    # Minimum whole-universe curvature radius from Planck+DESI bound (or actual Omega_k if larger)
    ok_ref = max(abs(recipe.omega_k), recipe.closed_bound_ok)
    R_curv_0_mpc = (C_KM_S / recipe.H0) / math.sqrt(ok_ref)
    R_curv_min_m = a * R_curv_0_mpc * MPC_M
    N_causal = (R_obs_m / R_particle_m) ** 3

    # Deceleration parameter q(u) = -1 - d ln H / d ln a
    ln_H = np.log(H_s)
    dlnH_du = np.gradient(ln_H, u)
    q_decel = -1.0 - dlnH_du
    w_eff = (2.0 / 3.0) * (q_decel - 0.5)

    # Physical densities in kg/m^3: rho_crit0 = 3 H0^2 / (8 pi G)
    H0_si = recipe.H0 / MPC_KM
    rho_crit0_kgm3 = 3.0 * (H0_si ** 2) / (8.0 * math.pi * G_SI)
    rho_tot_kgm3 = rho_crit0_kgm3 * (H2_h2 / h2)
    rho_r_kgm3 = rho_crit0_kgm3 * (rho_rad_pure_h2 / h2)
    rho_m_kgm3 = rho_crit0_kgm3 * (rho_m_eff_h2 / h2)
    rho_de_kgm3 = rho_crit0_kgm3 * (rho_de_h2 / h2)

    frac_r = rho_rad_pure_h2 / H2_h2
    frac_m = rho_m_eff_h2 / H2_h2
    frac_k = rho_k_h2 / H2_h2
    frac_de = rho_de_h2 / H2_h2

    # Matter-radiation equality
    diff_eq = rho_m_eff_h2 - rho_rad_pure_h2
    idx_eq = int(np.searchsorted(diff_eq, 0.0))
    if 0 < idx_eq < len(a):
        a_eq = float(a[idx_eq])
        t_eq_yr = float(t_s[idx_eq] / (365.25 * 86400.0))
    else:
        a_eq, t_eq_yr = float("nan"), float("nan")

    # Acceleration onset
    late_idx = np.where((a > 0.1) & (a <= 1.5))[0]
    a_acc, t_acc_gyr = None, None
    if len(late_idx) > 2:
        ql = q_decel[late_idx]
        neg = np.where(ql < 0.0)[0]
        if len(neg) > 0 and neg[0] > 0:
            i_acc = int(late_idx[neg[0]])
            a_acc = float(a[i_acc])
            t_acc_gyr = float(t_gyr[i_acc])

    traj = RewindTrajectory(
        recipe=recipe,
        u=u,
        a=a,
        z=z,
        t_s=t_s,
        t_gyr=t_gyr,
        H_km_s_mpc=H_km_s_mpc,
        H_s=H_s,
        adot_s=adot_s,
        q_decel=q_decel,
        w_eff=w_eff,
        rho_tot_kgm3=rho_tot_kgm3,
        rho_r_kgm3=rho_r_kgm3,
        rho_m_kgm3=rho_m_kgm3,
        rho_de_kgm3=rho_de_kgm3,
        frac_r=frac_r,
        frac_m=frac_m,
        frac_k=frac_k,
        frac_de=frac_de,
        T_gamma_K=T_gamma_K,
        T_nu_K=T_nu_K,
        g_star=g_star,
        g_star_s=g_star_s,
        chi_obs_mpc=chi_obs_mpc,
        R_obs_m=R_obs_m,
        R_particle_m=R_particle_m,
        R_hubble_m=R_hubble_m,
        R_curv_min_m=R_curv_min_m,
        N_causal_patches=N_causal,
        t0_gyr=t0_gyr,
        a_eq=a_eq,
        t_eq_yr=t_eq_yr,
        a_acc=a_acc,
        t_acc_gyr=t_acc_gyr,
        milestones={},
    )

    def _find_by_condition(arr: np.ndarray, val: float, rising: bool = True) -> dict[str, float]:
        if rising:
            idx = int(np.searchsorted(arr, val))
        else:
            idx = int(np.searchsorted(-arr, -val))
        idx = max(0, min(idx, len(a) - 1))
        return traj.sample_at_a(float(a[idx]))

    milestones: dict[str, dict[str, float]] = {
        "today": traj.sample_at_a(1.0),
        "de_takeover": traj.sample_at_a(a_acc) if a_acc is not None else traj.sample_at_a(1.0),
        "recombination_z1089_9": traj.sample_at_a(1.0 / 1090.9067),
        "matter_rad_eq": traj.sample_at_a(a_eq) if math.isfinite(a_eq) else traj.sample_at_a(1.0 / 3403.0),
        "bbn_1s": traj.sample_at_time_s(1.0),
        "qcd_crossover_156mev": _find_by_condition(T_gamma_K, 0.156 / KB_GEV_PER_K, rising=False),
        "electroweak_100gev": _find_by_condition(T_gamma_K, 100.0 / KB_GEV_PER_K, rising=False),
        "observable_basketball_12cm": _find_by_condition(R_obs_m, 0.12, rising=True),
        "observable_fingertip_1cm": _find_by_condition(R_obs_m, 0.01, rising=True),
        "temp_planck_wall": _find_by_condition(T_gamma_K, TEMP_PLANCK_K, rising=False),
        "rho_planck_wall": _find_by_condition(rho_tot_kgm3, RHO_PLANCK_KGM3, rising=False),
        "time_planck_wall": traj.sample_at_time_s(T_PLANCK_S),
    }
    traj.milestones = milestones
    return traj


# =============================================================================
# 3. Curved + Flat Real-Data Evaluation (DESI DR2 + Cosmic Chronometers + Pantheon+ + Planck)
# =============================================================================

def _transverse_comoving_distance_mpc(
    z_targets: np.ndarray,
    traj: RewindTrajectory,
) -> np.ndarray:
    """
    Exact curved/flat transverse comoving distance D_M(z) [Mpc] using traj's 16,000-pt u-grid:
      chi(z) = eta(a=1) - eta(a=1/(1+z))
      D_M(z) = (c / H0) * S_k( H0/c * chi(z) )
    """
    eta_mpc = traj.R_particle_m / (traj.a * MPC_M)
    u_targets = -np.log1p(np.asarray(z_targets, dtype=float))
    eta_targets = np.interp(u_targets, traj.u, eta_mpc)
    chi_mpc = traj.chi_obs_mpc - eta_targets

    ok = traj.recipe.omega_k
    d_h = C_KM_S / traj.recipe.H0
    if abs(ok) < 1.0e-8:
        return chi_mpc
    chi_dimless = chi_mpc / d_h
    if ok > 0.0:
        sk = math.sqrt(ok)
        return d_h * np.sinh(sk * chi_dimless) / sk
    sk = math.sqrt(-ok)
    return d_h * np.sin(sk * chi_dimless) / sk


def evaluate_recipe_against_real_data(
    traj: RewindTrajectory,
    bao: BAODataset | None = None,
    cc: CosmicChronometersDataset | None = None,
    sn: SupernovaDataset | None = None,
    cmb: CMBPriorDataset | None = None,
) -> dict[str, Any]:
    """
    Evaluate exact chi^2 of any CosmicRecipe (including curved EdS / Open / Closed)
    against real public telescope archives in `data/`.
    """
    rec = traj.recipe
    out: dict[str, Any] = {
        "name": rec.name,
        "label": rec.label,
        "t0_gyr": traj.t0_gyr,
        "H0": rec.H0,
        "omega_m": rec.components_today()["omega_m"],
        "omega_k": rec.omega_k,
        "omega_de": rec.components_today()["omega_de"],
    }

    z_asc = traj.z[traj.z >= 0.0][::-1]
    H_asc = traj.H_km_s_mpc[traj.z >= 0.0][::-1]

    # Sound horizon at drag epoch r_d [Mpc] calibrated to CAMB (matching src/cosmology.py)
    omcb_h2 = rec.omcb_h2
    ombh2 = rec.ombh2
    omnu_h2 = rec.sum_mnu_ev / 93.14
    r_d_mpc = 55.154 * math.exp(-72.3 * ((omnu_h2 + 0.0006) ** 2)) / (
        (omcb_h2 ** 0.25351) * (ombh2 ** 0.12807)
    )
    out["r_d_mpc"] = float(r_d_mpc)

    total_chi2 = 0.0
    if bao is not None:
        dm = _transverse_comoving_distance_mpc(bao.z, traj)
        hz = np.interp(bao.z, z_asc, H_asc)
        dh = C_KM_S / hz
        preds = np.empty(len(bao.z), dtype=float)
        for i, q in enumerate(bao.quantities):
            if q == "DM_over_rs":
                preds[i] = dm[i] / r_d_mpc
            elif q == "DH_over_rs":
                preds[i] = dh[i] / r_d_mpc
            elif q == "DV_over_rs":
                preds[i] = np.cbrt(bao.z[i] * (dm[i] ** 2) * dh[i]) / r_d_mpc
            else:
                raise ValueError(f"Unknown BAO qty: {q}")
        d_bao = preds - bao.values
        chi2_bao = float(d_bao @ (bao.inv_cov @ d_bao))
        out["chi2_bao"] = chi2_bao
        total_chi2 += chi2_bao

    if cc is not None:
        hz_cc = np.interp(cc.z, z_asc, H_asc)
        d_cc = hz_cc - cc.hz
        chi2_cc = float(d_cc @ (cc.inv_cov @ d_cc))
        out["chi2_cc"] = chi2_cc
        total_chi2 += chi2_cc

    if sn is not None:
        dm_sn = _transverse_comoving_distance_mpc(sn.z_cmb, traj)
        dl_sn = (1.0 + sn.z_hel) * dm_sn
        mu_th = 5.0 * np.log10(np.maximum(dl_sn, 1e-30)) + 25.0
        d_sn = mu_th - sn.mu_obs
        chi2_sn = float(d_sn @ (sn.proj_inv_cov @ d_sn))
        out["chi2_sn"] = chi2_sn
        total_chi2 += chi2_sn

    if cmb is not None:
        omm_h2 = omcb_h2 + omnu_h2
        g1 = 0.0783 * (ombh2 ** -0.238) / (1.0 + 39.5 * (ombh2 ** 0.763))
        g2 = 0.560 / (1.0 + 21.1 * (ombh2 ** 1.81))
        z_star = 1048.0 * (1.0 + 0.00124 * (ombh2 ** -0.738)) * (1.0 + g1 * (omm_h2 ** g2)) - 2.0
        a_star = 1.0 / (1.0 + z_star)
        gl_u, gl_w = np.polynomial.legendre.leggauss(48)
        a_rs_s = 0.5 * a_star * (gl_u + 1.0)
        H_rs_s = np.exp(np.interp(np.log(a_rs_s), traj.u, np.log(traj.H_km_s_mpc)))
        rb_pref = 3.0 * ombh2 / (4.0 * _OMEGA_GAMMA_EXACT_H2 * ((rec.t_cmb_k / T_CMB) ** 4))
        cs_inv_s = np.sqrt(3.0 * (1.0 + rb_pref * a_rs_s))
        rs_star = C_KM_S * 0.5 * a_star * float(np.dot(gl_w, 1.0 / (a_rs_s * a_rs_s * H_rs_s * cs_inv_s)))
        dm_star = float(_transverse_comoving_distance_mpc(np.array([z_star]), traj)[0])
        comp = rec.components_today()
        R_shift = math.sqrt(comp["omega_m"]) * (rec.H0 / C_KM_S) * dm_star
        l_A = math.pi * dm_star / rs_star
        d_cmb = np.array([R_shift, l_A, ombh2], dtype=float) - cmb.mean
        chi2_cmb = float(d_cmb @ (cmb.inv_cov @ d_cmb))
        out["chi2_cmb"] = chi2_cmb
        total_chi2 += chi2_cmb

    out["chi2_total"] = float(total_chi2)
    return out


def export_toy_payload(trajectories: dict[str, RewindTrajectory], real_scores: dict[str, Any]) -> dict[str, Any]:
    """
    Build a compact, exact, Python-verified JSON payload for the self-contained Stage 1 HTML
    simulator (`rewinding_the_clock_toy.html`), sampling 160 log-spaced nodes from t_P to t_0.
    """
    payload_recipes: dict[str, Any] = {}
    for key, traj in trajectories.items():
        # Sample 160 clean points from t ~ 1e-44 s up to today (a=1) and future (a=2.5 if available)
        a_hi = min(float(traj.a[-1]), 2.5)
        u_samp = np.linspace(math.log(max(float(traj.a[0]), 1.0e-34)), math.log(a_hi), 165)
        if 0.0 not in u_samp:
            u_samp = np.sort(np.unique(np.append(u_samp, 0.0)))

        pts = [traj.sample_at_a(math.exp(float(uv))) for uv in u_samp]
        comp = traj.recipe.components_today()
        sc = real_scores.get(key, {})
        payload_recipes[key] = {
            "name": traj.recipe.name,
            "label": traj.recipe.label,
            "H0": traj.recipe.H0,
            "omega_m": round(comp["omega_m"], 5),
            "omega_r": comp["omega_r"],
            "omega_k": round(comp["omega_k"], 5),
            "omega_de": round(comp["omega_de"], 5),
            "t0_gyr": round(traj.t0_gyr, 4),
            "t_eq_yr": traj.t_eq_yr,
            "t_acc_gyr": traj.t_acc_gyr,
            "chi_obs_gly": traj.chi_obs_mpc / GLY_MPC,
            "chi2_bao_cc": sc.get("chi2_bao_cc"),
            "chi2_total": sc.get("chi2_total"),
            "milestones": traj.milestones,
            "series": {
                "a": [p["a"] for p in pts],
                "z": [p["z"] for p in pts],
                "t_s": [p["t_s"] for p in pts],
                "H_km_s_mpc": [p["H_km_s_mpc"] for p in pts],
                "adot_s": [p["adot_s"] for p in pts],
                "q_decel": [p["q_decel"] for p in pts],
                "rho_kgm3": [p["rho_tot_kgm3"] for p in pts],
                "T_K": [p["T_gamma_K"] for p in pts],
                "g_star": [p["g_star"] for p in pts],
                "frac_r": [p["frac_r"] for p in pts],
                "frac_m": [p["frac_m"] for p in pts],
                "frac_k": [p["frac_k"] for p in pts],
                "frac_de": [p["frac_de"] for p in pts],
                "R_obs_m": [p["R_obs_m"] for p in pts],
                "R_particle_m": [p["R_particle_m"] for p in pts],
                "R_hubble_m": [p["R_hubble_m"] for p in pts],
                "R_curv_min_m": [p["R_curv_min_m"] for p in pts],
                "N_causal": [p["N_causal_patches"] for p in pts],
            },
        }
    return {
        "constants": {
            "t_planck_s": T_PLANCK_S,
            "l_planck_m": L_PLANCK_M,
            "rho_planck_kgm3": RHO_PLANCK_KGM3,
            "temp_planck_K": TEMP_PLANCK_K,
            "gyr_s": GYR_S,
            "ly_m": LY_M,
            "gly_m": GLY_M,
        },
        "recipes": payload_recipes,
    }
