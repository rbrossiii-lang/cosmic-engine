"""
Stage 2 Cosmic Origin Engine: Hitting the Singularity Wall (`src/singularity_wall.py`).

Advances Stage 2 ("Hitting the Singularity Wall") of `MISSION_SPINE.md` by compounding
directly onto Stage 1's thermal FLRW clock-rewinder (`src/clock_rewind.py`) and Phase 6's
real CMB/B-mode inflation archives (`src/inflation_arena.py`):

  1. Coordinate-Independent Curvature Invariants & Tidal Destruction:
       - Exact FLRW Ricci Scalar R, Ricci Squared R_{mu nu} R^{mu nu}, Kretschmann Scalar
         K = R_{abcd} R^{abcd}, Weyl Scalar C^2, and Spacetime Curvature Radius R_curv = K^{-1/4}.
       - Geodesic deviation tidal acceleration across 1 m (human), 1 Angstrom (chemical bond),
         1 fm (proton strong-force scale), and Planck length l_Pl.
  2. Quantum-Gravity Breakdown Diagnostics:
       - Heisenberg Microscope vs. Schwarzschild Black-Hole Horizon collision
         (Delta x_min = 2 l_Pl at E_* = E_Pl / 2; Compton=Schwarzschild at r = sqrt(2) l_Pl).
       - Causal Hubble-patch energy uncertainty ratio Delta E_Heis / E_H = (16 pi / 3) (rho / rho_Pl).
       - Thermal granularity: relativistic particles per Hubble patch N_part,H(t) -> O(1) at Planck Wall.
  3. Raychaudhuri Focusing, Anisotropic Bianchi-I Shear, Empty Milne Gauge & Real-Data Bounds:
       - Raychaudhuri expansion scalar theta = 3H, focusing rate d(theta)/dt, and SEC bounds.
       - Bianchi-I anisotropic shear (Omega_sigma / a^6) proving lumpiness accelerates collapse.
       - Empty Milne universe (a -> 0 with K === 0) proving coordinate vs. true physical singularities.
       - Real BICEP/Keck BK18 + Planck + DESI DR2 ceiling on smooth radiation rewind (V_inf^{1/4})
         and real BBN + LHC corridor on where GR corrections can live.
  4. Verified Interactive JSON Toy Exporter (`export_stage2_toy_payload`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    GLY_M,
    GLY_MPC,
    G_SI,
    GYR_S,
    HBAR_SI,
    KB_GEV_PER_K,
    K_B_SI,
    L_PLANCK_M,
    LY_M,
    MPC_KM,
    MPC_M,
    M_PLANCK_KG,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
    RewindTrajectory,
    get_sm_thermal_table,
    rewind_universe,
)
from src.cosmology import C_KM_S, T_CMB, _OMEGA_GAMMA_EXACT_H2, _rho_rad_exact_h2
from src.inflation_arena import InflationArchive

# Additional quantum & nuclear benchmark constants
M_PLANCK_RED_GEV = E_PLANCK_GEV / math.sqrt(8.0 * math.pi)  # ~2.43532e18 GeV
H_PLANCK_S = 1.0 / T_PLANCK_S                                # ~1.85486e43 s^-1
F_PLANCK_N = (C_SI ** 4) / G_SI                              # ~1.21027e44 N
R_PROTON_M = 0.841e-15                                       # Charge radius of proton [m]
M_PROTON_KG = 1.67262192369e-27                              # Proton mass [kg]
A_BOHR_M = 5.29177210903e-11                                 # Bohr radius [m]
ZETA_3 = 1.2020569031595942                                  # Riemann zeta(3)

# Characteristic binding / rupture tidal accelerations: a_bind ~ F_bind / (m_test)
# 1) Chemical bond (~5 eV over 1 Angstrom) pulling one H atom (1.67e-27 kg): ~4.8e18 m/s^2
A_TIDAL_CHEM_MS2 = (5.0 * 1.602176634e-19 / 1.0e-10) / M_PROTON_KG
# 2) Nuclear strong force (~10 MeV over 1 fm) pulling a nucleon: ~9.6e29 m/s^2
A_TIDAL_NUCLEAR_MS2 = (10.0e6 * 1.602176634e-19 / 1.0e-15) / M_PROTON_KG
# 3) Human scale rupture (~100 m/s^2 across 1 m)
A_TIDAL_HUMAN_MS2 = 100.0


@dataclass
class SingularityWallProfile:
    """Complete curvature, tidal, Raychaudhuri, and quantum-gravity profile across cosmic time."""

    name: str
    label: str
    kind: str  # 'flrw_sm' | 'inflation_capped' | 'bianchi_shear' | 'milne_empty' | 'mssm_thermal'
    a: np.ndarray
    z: np.ndarray
    t_s: np.ndarray
    H_s: np.ndarray
    H_km_s_mpc: np.ndarray
    adot_s: np.ndarray
    q_decel: np.ndarray
    w_eff: np.ndarray
    rho_tot_kgm3: np.ndarray
    rho_over_rho_pl: np.ndarray
    T_gamma_K: np.ndarray
    T_over_T_pl: np.ndarray
    g_star: np.ndarray
    # Curvature invariants (in m^-2 / m^-4 and dimensionless Planck units)
    ricci_scalar_m2: np.ndarray
    ricci_sq_m4: np.ndarray
    kretschmann_m4: np.ndarray
    kretschmann_pl4: np.ndarray
    weyl_sq_m4: np.ndarray
    R_curv_st_m: np.ndarray
    R_curv_over_lpl: np.ndarray
    # Tidal accelerations across physical rulers [m/s^2]
    tidal_1m_ms2: np.ndarray
    tidal_atom_ms2: np.ndarray
    tidal_proton_ms2: np.ndarray
    # Raychaudhuri focusing variables
    theta_s: np.ndarray           # 3 H [s^-1]
    dtheta_dt_s2: np.ndarray      # Raychaudhuri d(theta)/dt [s^-2]
    # Quantum breakdown diagnostics
    delta_E_over_E_H: np.ndarray  # Horizon Heisenberg energy uncertainty fraction
    n_part_hubble: np.ndarray     # Relativistic thermal quanta inside 1 Hubble volume
    lambda_th_over_RH: np.ndarray # Thermal photon wavelength / Hubble radius
    R_obs_m: np.ndarray
    R_hubble_m: np.ndarray
    R_particle_m: np.ndarray
    frac_r: np.ndarray
    frac_m: np.ndarray
    frac_de: np.ndarray
    frac_k: np.ndarray
    frac_shear: np.ndarray
    t0_gyr: float
    wall_crossings: dict[str, dict[str, float]]

    def sample_at_time_s(self, t_sec: float) -> dict[str, float]:
        """Log-interpolate exact physical state at any cosmic time t_sec."""
        lt_arr = np.log(np.maximum(self.t_s, 1.0e-300))
        lt = float(np.clip(math.log(max(t_sec, 1.0e-300)), lt_arr[0], lt_arr[-1]))

        def _linterp(arr: np.ndarray) -> float:
            return float(math.exp(np.interp(lt, lt_arr, np.log(np.maximum(arr, 1.0e-300)))))

        def _vinterp(arr: np.ndarray) -> float:
            return float(np.interp(lt, lt_arr, arr))

        t_val = math.exp(lt)
        H_val = _linterp(self.H_s)
        rho_val = _linterp(self.rho_tot_kgm3)
        k_pl4 = _linterp(self.kretschmann_pl4) if np.any(self.kretschmann_pl4 > 0) else 0.0
        rc_m = _linterp(self.R_curv_st_m) if np.any(self.kretschmann_pl4 > 0) else float("inf")
        T_val = _linterp(self.T_gamma_K) if np.any(self.T_gamma_K > 0) else 0.0
        return {
            "t_s": t_val,
            "t_over_t_pl": t_val / T_PLANCK_S,
            "a": _linterp(self.a),
            "H_s": H_val,
            "H_km_s_mpc": _linterp(self.H_km_s_mpc),
            "adot_s": _linterp(self.adot_s),
            "q_decel": _vinterp(self.q_decel),
            "w_eff": _vinterp(self.w_eff),
            "rho_kgm3": rho_val,
            "rho_over_rho_pl": rho_val / RHO_PLANCK_KGM3,
            "T_K": T_val,
            "T_GeV": T_val * KB_GEV_PER_K,
            "T_over_T_pl": T_val / TEMP_PLANCK_K,
            "g_star": _vinterp(self.g_star),
            "ricci_scalar_m2": _vinterp(self.ricci_scalar_m2),
            "kretschmann_m4": _linterp(self.kretschmann_m4) if k_pl4 > 0 else 0.0,
            "kretschmann_pl4": k_pl4,
            "R_curv_st_m": rc_m,
            "R_curv_over_lpl": rc_m / L_PLANCK_M if math.isfinite(rc_m) else float("inf"),
            "tidal_1m_ms2": _linterp(self.tidal_1m_ms2) if np.any(self.tidal_1m_ms2 > 0) else 0.0,
            "tidal_atom_ms2": _linterp(self.tidal_atom_ms2) if np.any(self.tidal_atom_ms2 > 0) else 0.0,
            "tidal_proton_ms2": _linterp(self.tidal_proton_ms2) if np.any(self.tidal_proton_ms2 > 0) else 0.0,
            "theta_s": 3.0 * H_val,
            "dtheta_dt_s2": _vinterp(self.dtheta_dt_s2),
            "delta_E_over_E_H": _linterp(self.delta_E_over_E_H) if np.any(self.delta_E_over_E_H > 0) else 0.0,
            "n_part_hubble": _linterp(self.n_part_hubble) if np.any(self.n_part_hubble > 0) else 0.0,
            "lambda_th_over_RH": _linterp(self.lambda_th_over_RH) if np.any(self.lambda_th_over_RH > 0) else 0.0,
            "R_obs_m": _linterp(self.R_obs_m),
            "R_hubble_m": _linterp(self.R_hubble_m),
            "R_particle_m": _linterp(self.R_particle_m),
            "frac_r": _vinterp(self.frac_r),
            "frac_m": _vinterp(self.frac_m),
            "frac_de": _vinterp(self.frac_de),
            "frac_k": _vinterp(self.frac_k),
            "frac_shear": _vinterp(self.frac_shear),
        }


# =============================================================================
# 1. Exact FLRW Curvature Invariants & Quantum-Wall Profile Builder
# =============================================================================

def compute_flrw_curvature_arrays(
    a: np.ndarray,
    H_s: np.ndarray,
    q_decel: np.ndarray,
    H0_s: float,
    omega_k: float,
) -> dict[str, np.ndarray]:
    """
    Compute exact coordinate-independent 4D FLRW curvature invariants verified by SymPy:
      k_phys = -omega_k * (H0 / c)^2
      H_len = H / c
      R_scalar = 6 * [ H_len^2 (1 - q) + k_phys / a^2 ]
      R_ab R^ab = 12 * [ H_len^4 (q^2 - q + 1) + H_len^2 (k_phys/a^2)(2 - q) + (k_phys/a^2)^2 ]
      Kretschmann K = 12 * [ (q H_len^2)^2 + (H_len^2 + k_phys/a^2)^2 ]
      Weyl^2 = K - 2 R_ab R^ab + R^2 / 3  (=== 0 for isotropic FLRW!)
    """
    H_len = H_s / C_SI
    H_len2 = H_len * H_len
    H_len4 = H_len2 * H_len2
    k_term = (-omega_k * ((H0_s / C_SI) ** 2)) / (a * a)

    ricci_scalar = 6.0 * (H_len2 * (1.0 - q_decel) + k_term)
    ricci_sq = 12.0 * (
        H_len4 * (q_decel * q_decel - q_decel + 1.0)
        + H_len2 * k_term * (2.0 - q_decel)
        + k_term * k_term
    )
    kretschmann = 12.0 * ((q_decel * H_len2) ** 2 + ((H_len2 + k_term) ** 2))
    weyl_sq = kretschmann - 2.0 * ricci_sq + (ricci_scalar ** 2) / 3.0
    kretschmann_clean = np.maximum(kretschmann, 0.0)
    k_pl4 = kretschmann_clean * (L_PLANCK_M ** 4)
    with np.errstate(divide="ignore", invalid="ignore"):
        R_curv_st = np.where(kretschmann_clean > 1.0e-300, kretschmann_clean ** (-0.25), np.inf)
    return {
        "ricci_scalar_m2": ricci_scalar,
        "ricci_sq_m4": np.maximum(ricci_sq, 0.0),
        "kretschmann_m4": kretschmann_clean,
        "kretschmann_pl4": k_pl4,
        "weyl_sq_m4": weyl_sq,
        "R_curv_st_m": R_curv_st,
        "R_curv_over_lpl": R_curv_st / L_PLANCK_M,
    }


def _find_wall_crossings(
    t_s: np.ndarray,
    a: np.ndarray,
    rho_over_pl: np.ndarray,
    T_over_pl: np.ndarray,
    R_curv_over_lpl: np.ndarray,
    k_pl4: np.ndarray,
    dE_over_EH: np.ndarray,
    n_part_hubble: np.ndarray,
    R_obs_m: np.ndarray,
    tidal_proton_ms2: np.ndarray,
    tidal_atom_ms2: np.ndarray,
    tidal_1m_ms2: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Locate exact crossing times and scales for each independent Planck/tidal wall."""
    lt = np.log(np.maximum(t_s, 1.0e-300))

    def _cross_falling(arr: np.ndarray, target: float) -> dict[str, float] | None:
        # arr goes from large at early times to small at late times
        mask = np.isfinite(arr) & (arr > 0)
        if not np.any(mask):
            return None
        idx_valid = np.where(mask)[0]
        sub = arr[idx_valid]
        if sub[0] < target or sub[-1] > target:
            return None
        # Find last index >= target
        hit = np.where(sub >= target)[0][-1]
        i0 = idx_valid[hit]
        i1 = min(i0 + 1, len(arr) - 1)
        if i1 == i0 or not math.isfinite(arr[i1]) or arr[i1] <= 0:
            w = 0.0
        else:
            l0, l1 = math.log(arr[i0]), math.log(arr[i1])
            w = (math.log(target) - l0) / (l1 - l0) if abs(l1 - l0) > 1e-12 else 0.0
            w = max(0.0, min(1.0, w))
        t_c = math.exp(lt[i0] + w * (lt[i1] - lt[i0]))
        a_c = math.exp(math.log(a[i0]) + w * (math.log(a[i1]) - math.log(a[i0])))
        r_obs_c = math.exp(math.log(R_obs_m[i0]) + w * (math.log(R_obs_m[i1]) - math.log(R_obs_m[i0])))
        return {
            "t_s": float(t_c),
            "t_over_t_pl": float(t_c / T_PLANCK_S),
            "a": float(a_c),
            "R_obs_m": float(r_obs_c),
            "R_obs_um": float(r_obs_c * 1.0e6),
            "R_obs_over_lpl": float(r_obs_c / L_PLANCK_M),
        }

    def _cross_rising(arr: np.ndarray, target: float) -> dict[str, float] | None:
        mask = np.isfinite(arr) & (arr > 0)
        if not np.any(mask):
            return None
        idx_valid = np.where(mask)[0]
        sub = arr[idx_valid]
        if sub[0] > target or sub[-1] < target:
            return None
        hit = np.where(sub <= target)[0][-1]
        i0 = idx_valid[hit]
        i1 = min(i0 + 1, len(arr) - 1)
        l0, l1 = math.log(arr[i0]), math.log(arr[i1])
        w = (math.log(target) - l0) / (l1 - l0) if abs(l1 - l0) > 1e-12 else 0.0
        w = max(0.0, min(1.0, w))
        t_c = math.exp(lt[i0] + w * (lt[i1] - lt[i0]))
        a_c = math.exp(math.log(a[i0]) + w * (math.log(a[i1]) - math.log(a[i0])))
        r_obs_c = math.exp(math.log(R_obs_m[i0]) + w * (math.log(R_obs_m[i1]) - math.log(R_obs_m[i0])))
        return {
            "t_s": float(t_c),
            "t_over_t_pl": float(t_c / T_PLANCK_S),
            "a": float(a_c),
            "R_obs_m": float(r_obs_c),
            "R_obs_um": float(r_obs_c * 1.0e6),
            "R_obs_over_lpl": float(r_obs_c / L_PLANCK_M),
        }

    out: dict[str, dict[str, float]] = {}
    candidates = {
        "temp_equals_T_planck": _cross_falling(T_over_pl, 1.0),
        "density_equals_rho_planck": _cross_falling(rho_over_pl, 1.0),
        "horizon_quantum_foam_100pct": _cross_falling(dE_over_EH, 1.0),
        "kretschmann_equals_lpl_neg4": _cross_falling(k_pl4, 1.0),
        "time_equals_t_planck": _cross_rising(t_s, T_PLANCK_S),
        "curv_radius_equals_l_planck": _cross_rising(R_curv_over_lpl, 1.0),
        "curv_radius_equals_proton_1fm": _cross_rising(R_curv_over_lpl, R_PROTON_M / L_PLANCK_M),
        "one_photon_per_hubble_patch": _cross_rising(n_part_hubble, 1.0),
        "tidal_rips_proton": _cross_falling(tidal_proton_ms2, A_TIDAL_NUCLEAR_MS2),
        "tidal_rips_chemical_bond": _cross_falling(tidal_atom_ms2, A_TIDAL_CHEM_MS2),
        "tidal_rips_human_1m": _cross_falling(tidal_1m_ms2, A_TIDAL_HUMAN_MS2),
    }
    for k, v in candidates.items():
        if v is not None:
            out[k] = v
    return out


def _thermal_particle_diagnostics(T_gamma_K: np.ndarray, g_star: np.ndarray, H_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute relativistic quanta count per Hubble volume N_part,H and thermal wavelength ratio
    lambda_th / R_H = (h c / (k_B T)) / (c / H).
    Boson weight 1, fermion weight 3/4 -> g_*n ~ 0.90 * g_*.
    """
    R_H = C_SI / np.maximum(H_s, 1.0e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        kT_over_hbar_c = (K_B_SI * T_gamma_K) / (HBAR_SI * C_SI)
        g_n = 0.90 * g_star
        n_density = (ZETA_3 / (math.pi ** 2)) * g_n * (kT_over_hbar_c ** 3)
        n_part_h = (4.0 / 3.0) * math.pi * (R_H ** 3) * n_density
        lambda_th = np.where(T_gamma_K > 0.0, (2.0 * math.pi * HBAR_SI * C_SI) / (K_B_SI * T_gamma_K), np.inf)
        lam_over_RH = lambda_th / R_H
    return n_part_h, lam_over_RH


def build_profile_from_rewind(
    traj: RewindTrajectory,
    kind: str = "flrw_sm",
) -> SingularityWallProfile:
    """Upgrade a Stage 1 `RewindTrajectory` into a full Stage 2 curvature + quantum profile."""
    rec = traj.recipe
    H0_s = rec.H0 / MPC_KM
    # Compute smooth q(u) directly; avoid edge spike at u[0] by enforcing exact asymptotic radiation slope
    ln_H = np.log(traj.H_s)
    dlnH_du = np.gradient(ln_H, traj.u, edge_order=2)
    q_decel = -1.0 - dlnH_du
    w_eff = (2.0 / 3.0) * (q_decel - 0.5)

    curv = compute_flrw_curvature_arrays(traj.a, traj.H_s, q_decel, H0_s=H0_s, omega_k=rec.omega_k)
    rho_over_pl = traj.rho_tot_kgm3 / RHO_PLANCK_KGM3
    T_over_pl = traj.T_gamma_K / TEMP_PLANCK_K

    # Geodesic deviation tidal accelerations: |ddot(x)| = |q| * H^2 * L
    q_abs_H2 = np.abs(q_decel) * (traj.H_s ** 2)
    tidal_1m = q_abs_H2 * 1.0
    tidal_atom = q_abs_H2 * A_BOHR_M
    tidal_proton = q_abs_H2 * R_PROTON_M

    # Raychaudhuri focusing: theta = 3H, d(theta)/dt = 3 dH/dt = -3 (1 + q) H^2
    theta_s = 3.0 * traj.H_s
    dtheta_dt = -3.0 * (1.0 + q_decel) * (traj.H_s ** 2)

    # Horizon quantum-fluctuation fraction: Delta E_Heis / E_H = (16 pi / 3) (rho / rho_Pl)
    # Wait: E_H = c^5 / (2 G H) applies when curvature is small; use exact 2 hbar G H^2 / c^5
    dE_over_EH = 2.0 * HBAR_SI * G_SI * (traj.H_s ** 2) / (C_SI ** 5)
    n_part_h, lam_over_RH = _thermal_particle_diagnostics(traj.T_gamma_K, traj.g_star, traj.H_s)

    wall_crossings = _find_wall_crossings(
        t_s=traj.t_s,
        a=traj.a,
        rho_over_pl=rho_over_pl,
        T_over_pl=T_over_pl,
        R_curv_over_lpl=curv["R_curv_over_lpl"],
        k_pl4=curv["kretschmann_pl4"],
        dE_over_EH=dE_over_EH,
        n_part_hubble=n_part_h,
        R_obs_m=traj.R_obs_m,
        tidal_proton_ms2=tidal_proton,
        tidal_atom_ms2=tidal_atom,
        tidal_1m_ms2=tidal_1m,
    )

    return SingularityWallProfile(
        name=rec.name,
        label=rec.label,
        kind=kind,
        a=traj.a,
        z=traj.z,
        t_s=traj.t_s,
        H_s=traj.H_s,
        H_km_s_mpc=traj.H_km_s_mpc,
        adot_s=traj.adot_s,
        q_decel=q_decel,
        w_eff=w_eff,
        rho_tot_kgm3=traj.rho_tot_kgm3,
        rho_over_rho_pl=rho_over_pl,
        T_gamma_K=traj.T_gamma_K,
        T_over_T_pl=T_over_pl,
        g_star=traj.g_star,
        ricci_scalar_m2=curv["ricci_scalar_m2"],
        ricci_sq_m4=curv["ricci_sq_m4"],
        kretschmann_m4=curv["kretschmann_m4"],
        kretschmann_pl4=curv["kretschmann_pl4"],
        weyl_sq_m4=curv["weyl_sq_m4"],
        R_curv_st_m=curv["R_curv_st_m"],
        R_curv_over_lpl=curv["R_curv_over_lpl"],
        tidal_1m_ms2=tidal_1m,
        tidal_atom_ms2=tidal_atom,
        tidal_proton_ms2=tidal_proton,
        theta_s=theta_s,
        dtheta_dt_s2=dtheta_dt,
        delta_E_over_E_H=dE_over_EH,
        n_part_hubble=n_part_h,
        lambda_th_over_RH=lam_over_RH,
        R_obs_m=traj.R_obs_m,
        R_hubble_m=traj.R_hubble_m,
        R_particle_m=traj.R_particle_m,
        frac_r=traj.frac_r,
        frac_m=traj.frac_m,
        frac_de=traj.frac_de,
        frac_k=traj.frac_k,
        frac_shear=np.zeros_like(traj.a),
        t0_gyr=traj.t0_gyr,
        wall_crossings=wall_crossings,
    )


# =============================================================================
# 2. Specialized Regimes: Milne Coordinate Trick, Bianchi-I Shear, Inflation Cap, MSSM
# =============================================================================

def simulate_milne_empty_universe(H0: float = 67.36, a_min: float = 1.0e-34, n_pts: int = 8000) -> SingularityWallProfile:
    """
    Red-Team D1 Benchmark: Empty Milne Universe (rho = 0, Omega_k = +1, k = -1).
    Exact analytic FLRW solution: a(t) = H0 * t, H(t) = 1/t, q(t) = 0.
    Although a -> 0 at t = 0, EVERY curvature scalar (R, R_ab R^ab, Kretschmann K) vanishes identically!
    """
    u = np.linspace(math.log(a_min), 0.0, n_pts)
    a = np.exp(u)
    z = 1.0 / a - 1.0
    H0_s = H0 / MPC_KM
    t_s = a / H0_s
    H_s = 1.0 / t_s
    H_km = H_s * MPC_KM
    adot_s = np.full_like(a, H0_s)
    q_decel = np.zeros_like(a)
    w_eff = np.full_like(a, -1.0 / 3.0)

    curv = compute_flrw_curvature_arrays(a, H_s, q_decel, H0_s=H0_s, omega_k=1.0)
    # Exact numerical zero checks (may have ~1e-30 float noise from subtracting H^2 - 1/t^2)
    curv["kretschmann_m4"] = np.where(np.abs(curv["kretschmann_m4"]) < 1e-20 * (H_s / C_SI) ** 4, 0.0, curv["kretschmann_m4"])
    curv["kretschmann_pl4"] = curv["kretschmann_m4"] * (L_PLANCK_M ** 4)
    curv["ricci_scalar_m2"] = np.where(np.abs(curv["ricci_scalar_m2"]) < 1e-12 * (H_s / C_SI) ** 2, 0.0, curv["ricci_scalar_m2"])
    curv["ricci_sq_m4"] = np.where(np.abs(curv["ricci_sq_m4"]) < 1e-20 * (H_s / C_SI) ** 4, 0.0, curv["ricci_sq_m4"])
    curv["R_curv_st_m"] = np.full_like(a, np.inf)
    curv["R_curv_over_lpl"] = np.full_like(a, np.inf)

    R_hubble = C_SI / H_s
    R_obs = a * (C_SI / H0_s) * 2.0  # Nominal horizon scale
    R_part = a * (C_SI / H0_s) * np.log(np.maximum(a / a[0], 1.0 + 1e-12))

    return SingularityWallProfile(
        name="Milne_Empty",
        label="Milne Empty Cosmos (rho=0, Omega_k=1 — Fake Coordinate Singularity!)",
        kind="milne_empty",
        a=a,
        z=z,
        t_s=t_s,
        H_s=H_s,
        H_km_s_mpc=H_km,
        adot_s=adot_s,
        q_decel=q_decel,
        w_eff=w_eff,
        rho_tot_kgm3=np.zeros_like(a),
        rho_over_rho_pl=np.zeros_like(a),
        T_gamma_K=np.zeros_like(a),
        T_over_T_pl=np.zeros_like(a),
        g_star=np.zeros_like(a),
        ricci_scalar_m2=curv["ricci_scalar_m2"],
        ricci_sq_m4=curv["ricci_sq_m4"],
        kretschmann_m4=curv["kretschmann_m4"],
        kretschmann_pl4=curv["kretschmann_pl4"],
        weyl_sq_m4=np.zeros_like(a),
        R_curv_st_m=curv["R_curv_st_m"],
        R_curv_over_lpl=curv["R_curv_over_lpl"],
        tidal_1m_ms2=np.zeros_like(a),
        tidal_atom_ms2=np.zeros_like(a),
        tidal_proton_ms2=np.zeros_like(a),
        theta_s=3.0 * H_s,
        dtheta_dt_s2=np.zeros_like(a),
        delta_E_over_E_H=np.zeros_like(a),
        n_part_hubble=np.zeros_like(a),
        lambda_th_over_RH=np.zeros_like(a),
        R_obs_m=R_obs,
        R_hubble_m=R_hubble,
        R_particle_m=np.maximum(R_part, 1e-300),
        frac_r=np.zeros_like(a),
        frac_m=np.zeros_like(a),
        frac_de=np.zeros_like(a),
        frac_k=np.ones_like(a),
        frac_shear=np.zeros_like(a),
        t0_gyr=float(t_s[-1] / GYR_S),
        wall_crossings={},
    )


def simulate_bianchi_shear_universe(
    recipe: CosmicRecipe,
    omega_shear_0: float = 1.0e-18,
    a_min: float = 1.0e-34,
    n_pts: int = 12000,
) -> SingularityWallProfile:
    """
    Red-Team D2 & Lab Model: Anisotropic Bianchi-I (Kasner) Shear Universe.
    Adds cosmic anisotropy energy Omega_sigma / a^6 to the SM thermal Friedmann equation:
      H^2 = H0^2 [ rad(a) + Om/a^3 + Ok/a^2 + Ode + Omega_shear_0 / a^6 ]
    Wait: for Bianchi-I with zero 3-curvature, Weyl scalar C^2 != 0 and
      sigma^2 = 3 * H0^2 * Omega_shear_0 / a^6  (shear scalar sigma_{ab} sigma^{ab} = 2 * sigma^2 = 6 H_shear^2).
    Because shear grows as a^-6 (faster than radiation a^-4!), it overtakes radiation at
    a_sh ~ sqrt(Omega_shear_0 / Omega_r_eff) and forces a ~ t^(1/3), accelerating the singularity!
    Exact Kretschmann for axisymmetric Bianchi-I Kasner asymptote (with a^3 = V, Kasner p_i = (-1/3, 2/3, 2/3)):
      K_Kasner = 16 / (27 c^4 t^4) * (16? wait: let's compute exact Bianchi-I K from shear H_i = H + s_i!)
    Actually, for general Bianchi-I ds^2 = -c^2 dt^2 + sum_i a_i(t)^2 dx_i^2 with a = (a1 a2 a3)^(1/3):
      We compute exact K_BianchiI = 4 sum_i (ddot(a_i)/(a_i c^2))^2 + 4 sum_{i<j} (H_i H_j / c^2)^2!
    Let's integrate exact axisymmetric Kasner-FRW evolution where sigma_1 = -2 sigma_0, sigma_2 = sigma_3 = +sigma_0!
    """
    base_traj = rewind_universe(recipe, a_min=a_min, a_max=1.0, n_pts=n_pts)
    a = base_traj.a
    u = base_traj.u
    z = base_traj.z
    h = recipe.h
    H0_s = recipe.H0 / MPC_KM

    # Standard isotropic H^2/H0^2
    E2_iso = (base_traj.H_km_s_mpc / recipe.H0) ** 2
    E2_shear = omega_shear_0 / (a ** 6)
    E2_tot = E2_iso + E2_shear
    H_km = recipe.H0 * np.sqrt(E2_tot)
    H_s = H_km / MPC_KM
    adot_s = a * H_s

    # Correct asymptotic initial condition: a ~ t^{1/3} if shear-dominated at a_min, else t^{1/2}
    p_asymp = 3.0 if E2_shear[0] > E2_iso[0] else 2.0
    t_init_s = 1.0 / (p_asymp * float(H_s[0]))
    t_s = t_init_s + cumulative_trapezoid(1.0 / H_s, u, initial=0.0)

    # Effective q(u) = -1 - d(ln H)/du
    ln_H = np.log(H_s)
    dlnH_du = np.gradient(ln_H, u, edge_order=2)
    q_decel = -1.0 - dlnH_du
    w_eff = (2.0 / 3.0) * (q_decel - 0.5)

    # Axisymmetric Bianchi-I directional Hubble rates:
    # sum_i s_i = 0, and (1/6) sum_i s_i^2 = H0^2 * omega_shear_0 / a^6 = H_sh^2
    # Choose s_1 = -2 s, s_2 = s_3 = +s  => sum s_i^2 = 6 s^2 => s = sqrt(H_sh^2) = H0 * sqrt(omega_shear_0) / a^3
    # Wait: check Friedmann: 3 H^2 = 8piG rho + (1/2) sigma_ab sigma^ab = 8piG rho + (1/2)*(6 s^2) = 8piG rho + 3 s^2
    # => H^2 = (8piG/3) rho + s^2 !! YES! s = H_sh = H0_s * sqrt(omega_shear_0) / a^3!
    s_dir = H0_s * math.sqrt(max(omega_shear_0, 0.0)) / (a ** 3)
    H1 = H_s - 2.0 * s_dir
    H2 = H_s + s_dir
    H3 = H_s + s_dir

    # ds_dir / dt = -3 * H * s_dir
    dH_dt = -(1.0 + q_decel) * (H_s ** 2)
    ds_dt = -3.0 * H_s * s_dir
    dH1_dt = dH_dt - 2.0 * ds_dt
    dH2_dt = dH_dt + ds_dt
    dH3_dt = dH_dt + ds_dt

    # In orthogonal diagonal Bianchi-I:
    # R_{0i0i} (orthonormal frame) = -(dH_i/dt + H_i^2) / c^2
    # R_{ijij} (i != j, orthonormal frame) = (H_i H_j) / c^2
    # Kretschmann K = 4 * sum_i R_{0i0i}^2 + 4 * sum_{i<j} R_{ijij}^2
    # Wait: let's check isotropic limit H1=H2=H3=H, dH_i/dt + H_i^2 = addot/a = -q H^2:
    # 4 * 3 * (q H^2/c^2)^2 + 4 * 3 * (H^2/c^2)^2 = 12 (q^2 + 1) H^4/c^4! EXACT MATCH!
    # Check pure vacuum Kasner (p1=-1/3, p2=p3=2/3): H1 = -1/(3t), H2=H3=2/(3t), dH_i/dt = -H_i/t:
    # dH1/dt + H1^2 = 1/(3t^2) + 1/(9t^2) = 4/(9t^2); dH2/dt + H2^2 = -2/(3t^2) + 4/(9t^2) = -2/(9t^2)
    # H1 H2 = -2/(9t^2), H2 H3 = 4/(9t^2)
    # K = (4/c^4 t^4) * [ (16/81 + 4/81 + 4/81) + (4/81 + 4/81 + 16/81) ] = 4 * 48 / (81 c^4 t^4) = 64 / (27 c^4 t^4)!
    r01 = (dH1_dt + H1 * H1) / (C_SI ** 2)
    r02 = (dH2_dt + H2 * H2) / (C_SI ** 2)
    r03 = (dH3_dt + H3 * H3) / (C_SI ** 2)
    r12 = (H1 * H2) / (C_SI ** 2)
    r13 = (H1 * H3) / (C_SI ** 2)
    r23 = (H2 * H3) / (C_SI ** 2)
    kretschmann = 4.0 * (r01**2 + r02**2 + r03**2 + r12**2 + r13**2 + r23**2)
    k_pl4 = kretschmann * (L_PLANCK_M ** 4)
    R_curv_st = np.where(kretschmann > 1.0e-300, kretschmann ** (-0.25), np.inf)

    # Weyl tensor squared for Bianchi-I (since Ricci_scalar = 2*(sum (dH_i/dt + H_i^2) + H1 H2 + H1 H3 + H2 H3)/c^2):
    ricci_scalar = 2.0 * (r01 + r02 + r03 + r12 + r13 + r23)
    # R_00/c^2 = -(r01 + r02 + r03), R_ii/c^2 = r0i + sum_{j!=i} rij
    R_00 = -(r01 + r02 + r03)
    R_11 = r01 + r12 + r13
    R_22 = r02 + r12 + r23
    R_33 = r03 + r13 + r23
    ricci_sq = R_00**2 + R_11**2 + R_22**2 + R_33**2
    weyl_sq = np.maximum(kretschmann - 2.0 * ricci_sq + (ricci_scalar ** 2) / 3.0, 0.0)

    # Total physical matter+rad+DE density (shear is geometric Weyl anisotropy, not fluid density,
    # though effective Friedmann density equivalent is 3 H^2 / (8 pi G))
    rho_crit0 = 3.0 * (H0_s ** 2) / (8.0 * math.pi * G_SI)
    rho_eff_kgm3 = rho_crit0 * E2_tot
    rho_over_pl = rho_eff_kgm3 / RHO_PLANCK_KGM3
    T_over_pl = base_traj.T_gamma_K / TEMP_PLANCK_K

    # Horizons
    eta_init_mpc = C_KM_S / (float(a[0]) * float(H_km[0]))
    eta_mpc = eta_init_mpc + cumulative_trapezoid(C_KM_S / (a * H_km), u, initial=0.0)
    chi_obs_mpc = float(eta_mpc[-1])
    R_obs_m = a * chi_obs_mpc * MPC_M
    R_particle_m = a * eta_mpc * MPC_M
    R_hubble_m = (C_SI / H_s)

    # Directional max tidal stretch along Kasner stretching axis |R_{0101}| * c^2 * L
    max_r0i_s2 = np.maximum(np.abs(r01), np.maximum(np.abs(r02), np.abs(r03))) * (C_SI ** 2)
    tidal_1m = max_r0i_s2 * 1.0
    tidal_atom = max_r0i_s2 * A_BOHR_M
    tidal_proton = max_r0i_s2 * R_PROTON_M

    # Raychaudhuri: theta = 3H, dtheta/dt = -theta^2/3 - sigma_ab sigma^ab - 4piG(rho + 3P) = 3 dH/dt
    theta_s = 3.0 * H_s
    dtheta_dt = 3.0 * dH_dt
    dE_over_EH = 2.0 * HBAR_SI * G_SI * (H_s ** 2) / (C_SI ** 5)
    n_part_h, lam_over_RH = _thermal_particle_diagnostics(base_traj.T_gamma_K, base_traj.g_star, H_s)

    # Component fractions including shear
    shear_frac = E2_shear / E2_tot
    iso_scale = 1.0 - shear_frac

    wall_crossings = _find_wall_crossings(
        t_s=t_s,
        a=a,
        rho_over_pl=rho_over_pl,
        T_over_pl=T_over_pl,
        R_curv_over_lpl=R_curv_st / L_PLANCK_M,
        k_pl4=k_pl4,
        dE_over_EH=dE_over_EH,
        n_part_hubble=n_part_h,
        R_obs_m=R_obs_m,
        tidal_proton_ms2=tidal_proton,
        tidal_atom_ms2=tidal_atom,
        tidal_1m_ms2=tidal_1m,
    )

    return SingularityWallProfile(
        name=f"Bianchi_Shear_{omega_shear_0:.0e}",
        label=f"Lumpy / Anisotropic Bianchi-I Shear (Omega_sigma0 = {omega_shear_0:.0e})",
        kind="bianchi_shear",
        a=a,
        z=z,
        t_s=t_s,
        H_s=H_s,
        H_km_s_mpc=H_km,
        adot_s=adot_s,
        q_decel=q_decel,
        w_eff=w_eff,
        rho_tot_kgm3=rho_eff_kgm3,
        rho_over_rho_pl=rho_over_pl,
        T_gamma_K=base_traj.T_gamma_K,
        T_over_T_pl=T_over_pl,
        g_star=base_traj.g_star,
        ricci_scalar_m2=ricci_scalar,
        ricci_sq_m4=ricci_sq,
        kretschmann_m4=kretschmann,
        kretschmann_pl4=k_pl4,
        weyl_sq_m4=weyl_sq,
        R_curv_st_m=R_curv_st,
        R_curv_over_lpl=R_curv_st / L_PLANCK_M,
        tidal_1m_ms2=tidal_1m,
        tidal_atom_ms2=tidal_atom,
        tidal_proton_ms2=tidal_proton,
        theta_s=theta_s,
        dtheta_dt_s2=dtheta_dt,
        delta_E_over_E_H=dE_over_EH,
        n_part_hubble=n_part_h,
        lambda_th_over_RH=lam_over_RH,
        R_obs_m=R_obs_m,
        R_hubble_m=R_hubble_m,
        R_particle_m=R_particle_m,
        frac_r=base_traj.frac_r * iso_scale,
        frac_m=base_traj.frac_m * iso_scale,
        frac_de=base_traj.frac_de * iso_scale,
        frac_k=base_traj.frac_k * iso_scale,
        frac_shear=shear_frac,
        t0_gyr=float(t_s[-1] / GYR_S),
        wall_crossings=wall_crossings,
    )


def simulate_inflation_capped_universe(
    recipe: CosmicRecipe,
    H_inf_gev: float = 4.65e13,
    n_pts: int = 12000,
) -> SingularityWallProfile:
    """
    Real-Data Inflationary Ceiling Trajectory:
    As we rewind radiation backward (rho ~ a^-4), once rho hits the slow-roll inflationary
    energy scale V_inf = 3 M_Pl_red^2 H_inf^2 (constrained by real BICEP/Keck BK18 + Planck
    r_005 < 0.036!), cosmic expansion stops rising as a^-2 and freezes onto a quasi-de Sitter
    plateau:
      H^2 = (H_rad_m_de^2 * H_inf^2) / (H_rad_m_de^2 + H_inf^2)  [at high z, transitions to H_inf!]
    Specifically, let rho_cap_kgm3 = 3 H_inf_s^2 / (8 pi G). Smoothly blending
      rho_tot = rho_m_de + rho_rad / (1 + rho_rad / rho_cap)
    preserves exact post-reheating physics while capping the radiation era at V_inf —
    demonstrating that REAL inflation stays ~10^12x below Planck density (yet still faces the
    Borde-Guth-Vilenkin (BGV) past geodesic incompleteness theorem!).
    """
    base_traj = rewind_universe(recipe, a_min=1.0e-34, a_max=1.0, n_pts=n_pts)
    a = base_traj.a
    u = base_traj.u

    # Convert H_inf [GeV] -> s^-1 via H [s^-1] = H [GeV] * GeV / hbar
    H_inf_s = H_inf_gev * (1.0e9 * 1.602176634e-19) / HBAR_SI
    rho_cap_kgm3 = 3.0 * (H_inf_s ** 2) / (8.0 * math.pi * G_SI)

    # Smooth plateau transition when radiation density hits rho_cap
    rho_r = base_traj.rho_r_kgm3
    rho_m_de = base_traj.rho_m_kgm3 + base_traj.rho_de_kgm3
    rho_tot = rho_m_de + (rho_r * rho_cap_kgm3) / (rho_r + rho_cap_kgm3)

    H_s = np.sqrt((8.0 * math.pi * G_SI / 3.0) * rho_tot)
    H_km = H_s * MPC_KM
    adot_s = a * H_s

    # Time in de Sitter asymptote: t_s increases cleanly from arbitrary reference;
    # set t_s relative to reheating time, noting t can run negative in eternal de Sitter,
    # so anchor post-reheating time at today t0_gyr and integrate backward cleanly (keeping t>0 for log plots or tracking proper dt)
    # Wait: in a flat de Sitter patch (H = const), proper time to reach a_min is ln(a_re/a_min)/H_inf_s!
    dt_from_today = cumulative_trapezoid(1.0 / H_s, u, initial=0.0)
    t_total_span = float(dt_from_today[-1])
    # In pure de Sitter backward from a_reheat, delta t = ln(a_re/a_min)/H_inf_s is finite (~10^-37 s for ~60 e-folds)
    # Shift so earliest point starts at t_min = 1 / H_inf_s * 1e-4 to keep log-time positive while showing the flat ceiling!
    t_s = (1.0 / H_inf_s) * 0.01 + dt_from_today

    ln_H = np.log(H_s)
    dlnH_du = np.gradient(ln_H, u, edge_order=2)
    q_decel = -1.0 - dlnH_du
    w_eff = (2.0 / 3.0) * (q_decel - 0.5)

    H0_s = recipe.H0 / MPC_KM
    curv = compute_flrw_curvature_arrays(a, H_s, q_decel, H0_s=H0_s, omega_k=recipe.omega_k)
    rho_over_pl = rho_tot / RHO_PLANCK_KGM3
    # During reheating plateau, T does not exceed T_reheat (Stefan-Boltzmann u = (pi^2/30) g_* (kT)^4 / (hbar c)^3)
    u_cap = rho_cap_kgm3 * (C_SI ** 2)
    T_reheat_K = (((30.0 * u_cap) / ((math.pi ** 2) * 106.75)) ** 0.25) * ((HBAR_SI * C_SI) ** 0.75) / K_B_SI
    T_gamma_K = np.minimum(base_traj.T_gamma_K, T_reheat_K)
    T_over_pl = T_gamma_K / TEMP_PLANCK_K

    q_abs_H2 = np.abs(q_decel) * (H_s ** 2)
    tidal_1m = q_abs_H2 * 1.0
    tidal_atom = q_abs_H2 * A_BOHR_M
    tidal_proton = q_abs_H2 * R_PROTON_M

    eta_mpc = cumulative_trapezoid(C_KM_S / (a * H_km), u, initial=0.0)
    eta_init = C_KM_S / (float(a[0]) * float(H_km[0]))
    eta_mpc = eta_init + eta_mpc
    R_obs_m = a * float(eta_mpc[-1]) * MPC_M
    R_particle_m = a * eta_mpc * MPC_M
    R_hubble_m = C_SI / H_s

    dE_over_EH = 2.0 * HBAR_SI * G_SI * (H_s ** 2) / (C_SI ** 5)
    n_part_h, lam_over_RH = _thermal_particle_diagnostics(T_gamma_K, base_traj.g_star, H_s)

    return SingularityWallProfile(
        name="Inflation_BK18_Cap",
        label="Real-Data Inflation Ceiling (BICEP/Keck BK18 + Planck: r < 0.036)",
        kind="inflation_capped",
        a=a,
        z=base_traj.z,
        t_s=t_s,
        H_s=H_s,
        H_km_s_mpc=H_km,
        adot_s=adot_s,
        q_decel=q_decel,
        w_eff=w_eff,
        rho_tot_kgm3=rho_tot,
        rho_over_rho_pl=rho_over_pl,
        T_gamma_K=T_gamma_K,
        T_over_T_pl=T_over_pl,
        g_star=base_traj.g_star,
        ricci_scalar_m2=curv["ricci_scalar_m2"],
        ricci_sq_m4=curv["ricci_sq_m4"],
        kretschmann_m4=curv["kretschmann_m4"],
        kretschmann_pl4=curv["kretschmann_pl4"],
        weyl_sq_m4=curv["weyl_sq_m4"],
        R_curv_st_m=curv["R_curv_st_m"],
        R_curv_over_lpl=curv["R_curv_over_lpl"],
        tidal_1m_ms2=tidal_1m,
        tidal_atom_ms2=tidal_atom,
        tidal_proton_ms2=tidal_proton,
        theta_s=3.0 * H_s,
        dtheta_dt_s2=-3.0 * (1.0 + q_decel) * (H_s ** 2),
        delta_E_over_E_H=dE_over_EH,
        n_part_hubble=n_part_h,
        lambda_th_over_RH=lam_over_RH,
        R_obs_m=R_obs_m,
        R_hubble_m=R_hubble_m,
        R_particle_m=R_particle_m,
        frac_r=np.where(rho_r < rho_cap_kgm3, base_traj.frac_r, 0.0),
        frac_m=base_traj.frac_m * (base_traj.rho_tot_kgm3 / rho_tot),
        frac_de=np.where(rho_r >= rho_cap_kgm3, 1.0, base_traj.frac_de),
        frac_k=np.zeros_like(a),
        frac_shear=np.zeros_like(a),
        t0_gyr=t_total_span / GYR_S,
        wall_crossings={},
    )


def simulate_mssm_high_gstar_universe(
    recipe: CosmicRecipe,
    g_high: float = 228.75,
    t_susy_gev: float = 1000.0,
    a_min: float = 1.0e-34,
    n_pts: int = 12000,
) -> SingularityWallProfile:
    """
    Red-Team D4 Test: Adding extra heavy particle species (e.g. MSSM g_* = 228.75 at T > 1 TeV)
    cools T(a) and T(t) at fixed density, yet leaves rho(t) ~ 3/(32 pi G t^2) unchanged!
    """
    traj = rewind_universe(recipe, a_min=a_min, a_max=1.0, n_pts=n_pts)
    # Apply exact entropy conservation boost above T_susy: g_*s -> g_*s + (g_high - 106.75)*step
    w_susy = 0.5 * (1.0 + np.tanh((np.log(traj.T_gamma_K * KB_GEV_PER_K) - math.log(t_susy_gev)) / 0.3))
    dg = max(g_high - 106.75, 0.0) * w_susy
    g_star_new = traj.g_star + dg
    g_star_s_new = traj.g_star_s + dg
    # Entropy conservation: g_*s(T_new) T_new^3 = g_*s(T_old) T_old^3
    T_new_K = traj.T_gamma_K * ((traj.g_star_s / g_star_s_new) ** (1.0 / 3.0))
    # Radiation density at fixed a scales as g_* T^4 ~ (g_* / g_*s^(4/3)) => increases slightly at transition,
    # then at fixed cosmic time t, Friedmann STILL gives rho(t) = 3/(32 pi G t^2)!
    scale_rho = (g_star_new / traj.g_star) * ((T_new_K / traj.T_gamma_K) ** 4)
    rho_r_new_kgm3 = traj.rho_r_kgm3 * scale_rho
    rho_tot_new = rho_r_new_kgm3 + traj.rho_m_kgm3 + traj.rho_de_kgm3

    H_s = np.sqrt((8.0 * math.pi * G_SI / 3.0) * rho_tot_new)
    H_km = H_s * MPC_KM
    t_init_s = 1.0 / (2.0 * float(H_s[0]))
    t_s = t_init_s + cumulative_trapezoid(1.0 / H_s, traj.u, initial=0.0)

    # Create modified RewindTrajectory copy
    traj_mod = RewindTrajectory(
        recipe=CosmicRecipe(name="MSSM_229_Species", label=f"Extra Particle Species (g_*={g_high:.1f} above {t_susy_gev:.0f} GeV)",
                            H0=recipe.H0, ombh2=recipe.ombh2, omch2=recipe.omch2),
        u=traj.u,
        a=traj.a,
        z=traj.z,
        t_s=t_s,
        t_gyr=t_s / GYR_S,
        H_km_s_mpc=H_km,
        H_s=H_s,
        adot_s=traj.a * H_s,
        q_decel=traj.q_decel,
        w_eff=traj.w_eff,
        rho_tot_kgm3=rho_tot_new,
        rho_r_kgm3=rho_r_new_kgm3,
        rho_m_kgm3=traj.rho_m_kgm3,
        rho_de_kgm3=traj.rho_de_kgm3,
        frac_r=rho_r_new_kgm3 / rho_tot_new,
        frac_m=traj.rho_m_kgm3 / rho_tot_new,
        frac_k=np.zeros_like(traj.a),
        frac_de=traj.rho_de_kgm3 / rho_tot_new,
        T_gamma_K=T_new_K,
        T_nu_K=traj.T_nu_K * (T_new_K / traj.T_gamma_K),
        g_star=g_star_new,
        g_star_s=g_star_s_new,
        chi_obs_mpc=traj.chi_obs_mpc,
        R_obs_m=traj.R_obs_m,
        R_particle_m=traj.R_particle_m,
        R_hubble_m=C_SI / H_s,
        R_curv_min_m=traj.R_curv_min_m,
        N_causal_patches=traj.N_causal_patches,
        t0_gyr=float(t_s[-1] / GYR_S),
        a_eq=traj.a_eq,
        t_eq_yr=traj.t_eq_yr,
        a_acc=traj.a_acc,
        t_acc_gyr=traj.t_acc_gyr,
        milestones={},
    )
    return build_profile_from_rewind(traj_mod, kind="mssm_thermal")


# =============================================================================
# 3. Heisenberg Microscope vs. Black-Hole Collision & Real-Data Wall Bounds
# =============================================================================

def compute_heisenberg_schwarzschild_collision(
    n_pts: int = 240,
    e_min_gev: float = 1.0e-3,
    e_max_gev: float = 1.0e23,
) -> dict[str, Any]:
    """
    Compute the exact fundamental clash between Quantum Mechanics and General Relativity
    when trying to zoom into shorter and shorter distances:
      - Quantum Uncertainty (Heisenberg): dx_QM(E) = hbar * c / (2 * E)  [half reduced Compton]
        (and full reduced Compton lambda_C = hbar * c / E)
      - General Relativity Black-Hole Radius: R_s(E) = 2 * G * E / c^4
      - Total Resolvable Scale (GUP-style sum): dx_tot(E) = hbar*c/(2*E) + 2*G*E/c^4
        Minimum occurs at E_* = E_Pl / 2 (~6.104e18 GeV), dx_min = 2 * l_Pl (~3.23e-35 m)!
      - Direct crossing lambda_C(E) = R_s(E) occurs at E_cross = E_Pl / sqrt(2) (~8.633e18 GeV),
        r_cross = sqrt(2) * l_Pl (~2.286e-35 m)!
    """
    E_gev = np.geomspace(e_min_gev, e_max_gev, n_pts)
    E_j = E_gev * 1.0e9 * 1.602176634e-19
    dx_heis_m = (HBAR_SI * C_SI) / (2.0 * E_j)
    lambda_c_m = (HBAR_SI * C_SI) / E_j
    r_schwarz_m = (2.0 * G_SI * E_j) / (C_SI ** 4)
    dx_gup_m = dx_heis_m + r_schwarz_m
    dx_min_m = float(np.min(dx_gup_m))
    idx_min = int(np.argmin(dx_gup_m))

    # Exact analytic minima & crossings
    E_star_gev = 0.5 * E_PLANCK_GEV
    dx_min_exact_m = 2.0 * L_PLANCK_M
    E_cross_gev = E_PLANCK_GEV / math.sqrt(2.0)
    r_cross_m = math.sqrt(2.0) * L_PLANCK_M

    # Benchmarks: Proton scale, LHC 14 TeV, BK18 Inflation, Planck
    benchmarks = []
    for name, e_g in [
        ("Optical Photon (2 eV)", 2.0e-9),
        ("Electron Mass (511 keV)", 5.11e-4),
        ("Proton Mass (0.938 GeV)", 0.938272),
        ("LHC Collider (14 TeV)", 1.4e4),
        ("BK18 Inflation Ceiling (1.42e16 GeV)", 1.415e16),
        ("GUP Min Length (E_Pl / 2)", E_star_gev),
        ("Compton = BH Cross (E_Pl / sqrt(2))", E_cross_gev),
        ("100 x Planck Energy", 100.0 * E_PLANCK_GEV),
    ]:
        ej = e_g * 1.0e9 * 1.602176634e-19
        dq = (HBAR_SI * C_SI) / (2.0 * ej)
        lc = (HBAR_SI * C_SI) / ej
        rs = (2.0 * G_SI * ej) / (C_SI ** 4)
        benchmarks.append(
            {
                "name": name,
                "E_gev": float(e_g),
                "dx_heis_m": float(dq),
                "lambda_compton_m": float(lc),
                "r_schwarzschild_m": float(rs),
                "dx_total_m": float(dq + rs),
                "dx_total_over_lpl": float((dq + rs) / L_PLANCK_M),
                "bh_dominates": bool(rs > dq),
            }
        )

    return {
        "E_gev": E_gev,
        "dx_heis_m": dx_heis_m,
        "lambda_compton_m": lambda_c_m,
        "r_schwarzschild_m": r_schwarz_m,
        "dx_gup_m": dx_gup_m,
        "E_star_gev": float(E_star_gev),
        "dx_min_exact_m": float(dx_min_exact_m),
        "dx_min_grid_m": dx_min_m,
        "E_grid_at_min_gev": float(E_gev[idx_min]),
        "E_cross_gev": float(E_cross_gev),
        "r_cross_m": float(r_cross_m),
        "benchmarks": benchmarks,
    }


def extract_real_data_wall_bounds(root_dir: str | Path) -> dict[str, Any]:
    """
    Query actual public telescope likelihoods stored in `data/inflation/` (BICEP/Keck BK18,
    Planck 2018, SPT-3G, ACT DR6, DESI DR2) plus our Cycle 6 BBN bound and Cycle 9 FLRW posterior
    to measure the real empirical energy ceiling & Raychaudhuri focusing bounds.
    """
    root = Path(root_dir)
    arch = InflationArchive(root)

    # 1. Exact BK18 1D r_0.05 95% upper limit from public logL(r)
    r_grid = arch.bk18_r
    logl_r = arch.bk18_logl
    p_r = np.exp(logl_r - np.max(logl_r))
    # Integrate cumulative posterior probability from r=0 upward
    cdf_r = np.zeros_like(r_grid)
    cdf_r[1:] = cumulative_trapezoid(p_r, r_grid)
    cdf_r /= cdf_r[-1]
    r_95_bk18 = float(np.interp(0.95, cdf_r, r_grid))
    r_68_bk18 = float(np.interp(0.68, cdf_r, r_grid))

    # Also compute exact 2D marginalized 95% upper limit on r from SPA_BK18 and SPA_BK18_DESI2
    def _marginal_r95(dataset_key: str) -> float:
        ns_g = arch.ns_grid_r
        rg = arch.r_grid
        ll_2d = np.asarray(arch.npz[f"logL_{dataset_key}"], dtype=float)
        p_2d = np.exp(ll_2d - np.max(ll_2d))
        p_1d = np.trapezoid(p_2d, ns_g, axis=0)
        cdf = np.zeros_like(rg)
        cdf[1:] = cumulative_trapezoid(p_1d, rg)
        cdf /= cdf[-1]
        return float(np.interp(0.95, cdf, rg))

    r95_planck_bk18 = _marginal_r95("Planck18_BK18_r002_conv")
    r95_spa_bk18 = _marginal_r95("SPA_BK18")
    r95_spa_bk18_desi2 = _marginal_r95("SPA_BK18_DESI2")

    # Convert r_95 (with A_s = 2.10e-9) into exact physical Inflation Wall ceiling
    A_s = 2.10e-9
    def _r_to_scales(r_val: float) -> dict[str, float]:
        # P_t = r * A_s = 2 * H_inf^2 / (pi^2 M_Pl_red^2) => H_inf = pi M_Pl_red sqrt(A_s r / 2)
        H_inf_gev = math.pi * M_PLANCK_RED_GEV * math.sqrt(0.5 * A_s * r_val)
        # V_inf = 3 M_Pl_red^2 H_inf^2  [GeV^4]
        V_quarter_gev = (3.0 * (M_PLANCK_RED_GEV ** 2) * (H_inf_gev ** 2)) ** 0.25
        gev_j = 1.0e9 * 1.602176634e-19
        H_inf_s = H_inf_gev * gev_j / HBAR_SI
        rho_inf_kgm3 = 3.0 * (H_inf_s ** 2) / (8.0 * math.pi * G_SI)
        K_inf_pl4 = 24.0 * ((H_inf_s / C_SI) ** 4) * (L_PLANCK_M ** 4)
        return {
            "r_95": float(r_val),
            "H_inf_gev": float(H_inf_gev),
            "H_inf_s": float(H_inf_s),
            "V_inf_quarter_gev": float(V_quarter_gev),
            "rho_inf_kgm3": float(rho_inf_kgm3),
            "rho_inf_over_rho_pl": float(rho_inf_kgm3 / RHO_PLANCK_KGM3),
            "kretschmann_inf_pl4": float(K_inf_pl4),
        }

    # 2. Cycle 6 BBN + Planck18 floor on where GR can break (via Delta N_eff bound at T = 1 MeV)
    # Exact SM energy density at T = 1 MeV (g_* ~ 10.75):
    gev_j = 1.0e9 * 1.602176634e-19
    t_1mev_j = 1.0e-3 * gev_j
    rho_bbn_1mev_kgm3 = ((math.pi ** 2 / 30.0) * 10.75 * (t_1mev_j ** 4) / ((HBAR_SI * C_SI) ** 3)) / (C_SI ** 2)
    # Cycle 6 95% CL upper bound |Delta N_eff| < 0.27 => |Delta H^2 / H^2| < 0.037 => rho_c > 27 * rho_bbn
    rho_lhc_kgm3 = ((1.4e4 * gev_j) ** 4) / (((HBAR_SI * C_SI) ** 3) * (C_SI ** 2))

    # 3. Cycle 9 FLRW posterior Raychaudhuri focusing summary
    exp10_path = root / "results" / "exp10_rewinding_the_clock" / "scorecard.json"
    t0_obs_gyr = 13.751
    H0_obs = 68.394
    z_acc_obs = 0.663
    if exp10_path.is_file():
        d10 = json.loads(exp10_path.read_text(encoding="utf-8"))
        lp = d10.get("part_b_real_data_age_crisis", {}).get("lcdm_posterior", {})
        t0_obs_gyr = float(lp.get("t0_gyr_median", t0_obs_gyr))
        z_acc_obs = float(lp.get("z_acc_median", z_acc_obs))
        H0_obs = float(lp.get("best_fit", {}).get("H0", H0_obs))

    # Raychaudhuri SEC ceiling: once SEC holds (z > z_acc), dt <= 1 / H(z_acc)
    # Even at today without DE, t_SEC_max = 1 / H0_obs
    t_hubble_today_gyr = (MPC_KM / H0_obs) / GYR_S

    return {
        "bk18_1d": _r_to_scales(r_95_bk18),
        "bk18_1d_r68": float(r_68_bk18),
        "planck18_bk18": _r_to_scales(r95_planck_bk18),
        "spa_bk18": _r_to_scales(r95_spa_bk18),
        "spa_bk18_desi2": _r_to_scales(r95_spa_bk18_desi2),
        "bbn_min_wall_rho_kgm3": float(27.0 * rho_bbn_1mev_kgm3),
        "lhc_14tev_rho_kgm3": float(rho_lhc_kgm3),
        "raychaudhuri_anchor": {
            "t0_obs_gyr": t0_obs_gyr,
            "H0_obs": H0_obs,
            "z_acc_obs": z_acc_obs,
            "t_hubble_today_gyr": float(t_hubble_today_gyr),
            "de_delay_ratio_t0_over_1_over_H0": float(t0_obs_gyr / t_hubble_today_gyr),
        },
    }


# =============================================================================
# 4. Toy Payload Exporter (For Stage 2 Interactive "Where the Math Breaks" HTML)
# =============================================================================

def export_stage2_toy_payload(
    profiles: dict[str, SingularityWallProfile],
    hs_collision: dict[str, Any],
    real_bounds: dict[str, Any],
) -> dict[str, Any]:
    """
    Build compact, verified JSON payload for `stage2_singularity_wall.html`,
    sampling ~72 clean log-time points across 62 decades from t < t_Pl to Today.
    """
    out_profiles: dict[str, Any] = {}
    for key, p in profiles.items():
        lt0 = math.log10(max(float(p.t_s[0]), 1.0e-48))
        lt1 = math.log10(float(p.t_s[-1]))
        lt_wall = math.log10(T_PLANCK_S)
        g1 = np.linspace(max(lt0, -46.5), min(lt1, -39.0), 22, endpoint=False)
        g2 = np.linspace(min(lt1, -39.0), lt1, 50, endpoint=True)
        lt_grid = np.unique(np.concatenate([g1, g2, [lt_wall]]))
        lt_grid = lt_grid[(lt_grid >= lt0) & (lt_grid <= lt1)]
        pts = [p.sample_at_time_s(10.0 ** float(lt)) for lt in lt_grid]

        def _round_list(arr_key: str, sig: int = 4) -> list[float]:
            res = []
            for pt in pts:
                v = float(pt[arr_key])
                if not math.isfinite(v):
                    res.append(1.0e300)
                elif v == 0.0:
                    res.append(0.0)
                else:
                    res.append(float(f"{v:.{sig}g}"))
            return res

        out_profiles[key] = {
            "name": p.name,
            "label": p.label,
            "kind": p.kind,
            "t0_gyr": round(p.t0_gyr, 4),
            "wall_crossings": p.wall_crossings,
            "s": {
                "t": _round_list("t_s"),
                "a": _round_list("a"),
                "H": _round_list("H_s"),
                "q": _round_list("q_decel", 3),
                "rho": _round_list("rho_kgm3"),
                "rho_pl": _round_list("rho_over_rho_pl"),
                "T": _round_list("T_K"),
                "T_pl": _round_list("T_over_T_pl"),
                "g": _round_list("g_star", 3),
                "K_pl4": _round_list("kretschmann_pl4"),
                "R_curv": _round_list("R_curv_st_m"),
                "tidal_1m": _round_list("tidal_1m_ms2"),
                "tidal_atom": _round_list("tidal_atom_ms2"),
                "tidal_proton": _round_list("tidal_proton_ms2"),
                "dE_EH": _round_list("delta_E_over_E_H"),
                "n_H": _round_list("n_part_hubble"),
                "lam_RH": _round_list("lambda_th_over_RH"),
                "R_obs": _round_list("R_obs_m"),
                "R_H": _round_list("R_hubble_m"),
                "fr": _round_list("frac_r", 3),
                "fm": _round_list("frac_m", 3),
                "fde": _round_list("frac_de", 3),
                "fsh": _round_list("frac_shear", 3),
            },
        }

    return {
        "constants": {
            "t_planck_s": float(f"{T_PLANCK_S:.5g}"),
            "l_planck_m": float(f"{L_PLANCK_M:.5g}"),
            "rho_planck_kgm3": float(f"{RHO_PLANCK_KGM3:.5g}"),
            "temp_planck_K": float(f"{TEMP_PLANCK_K:.5g}"),
            "E_planck_GeV": float(f"{E_PLANCK_GEV:.5g}"),
            "gyr_s": float(f"{GYR_S:.5g}"),
            "a_tidal_chem": float(f"{A_TIDAL_CHEM_MS2:.4g}"),
            "a_tidal_nuclear": float(f"{A_TIDAL_NUCLEAR_MS2:.4g}"),
            "r_proton_m": R_PROTON_M,
            "a_bohr_m": A_BOHR_M,
        },
        "real_bounds": {
            "r95_bk18": round(real_bounds["bk18_1d"]["r_95"], 4),
            "H_inf_gev": float(f"{real_bounds['bk18_1d']['H_inf_gev']:.4g}"),
            "V_inf_quarter_gev": float(f"{real_bounds['bk18_1d']['V_inf_quarter_gev']:.4g}"),
            "rho_inf_over_pl": float(f"{real_bounds['bk18_1d']['rho_inf_over_rho_pl']:.4g}"),
            "bbn_min_wall_rho_kgm3": float(f"{real_bounds['bbn_min_wall_rho_kgm3']:.4g}"),
            "lhc_14tev_rho_kgm3": float(f"{real_bounds['lhc_14tev_rho_kgm3']:.4g}"),
        },
        "heisenberg_collision": {
            "E_star_gev": float(f"{hs_collision['E_star_gev']:.4g}"),
            "dx_min_m": float(f"{hs_collision['dx_min_exact_m']:.4g}"),
            "E_cross_gev": float(f"{hs_collision['E_cross_gev']:.4g}"),
            "r_cross_m": float(f"{hs_collision['r_cross_m']:.4g}"),
        },
        "profiles": out_profiles,
    }
