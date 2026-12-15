"""
Stage 2 Cosmic Origin Engine: Singularity Wall, Spacetime Curvature & Quantum Breakdown (`src/singularity_wall.py`).

Advances Stage 2 ("Hitting the Singularity Wall") of `MISSION_SPINE.md` with first-principles
General Relativity, differential geometry, quantum mechanics, and real public CMB+BAO+BICEP/Keck
observational limits:

  1. Exact FLRW Curvature Invariants & Geodesic Focusing:
       - Kretschmann curvature scalar K = R_{abcd} R^{abcd} = 12 (H/c)^4 [q^2 + (1 - Omega_k)^2]
       - Ricci tensor squared R_{ab} R^{ab}, Ricci trace scalar R (showing exact radiation
         trace-cancellation except for Standard-Model mass-threshold trace-anomaly bumps!),
         and exact Weyl curvature invariant C^2 = K - 2 R_{ab}R^{ab} + (1/3) R^2 == 0.
       - Symbolic verification via `sympy` of all FLRW metric, Christoffel, Riemann, Ricci,
         and Kretschmann tensor identities from scratch.
       - Raychaudhuri focusing theorem & Strong/Null Energy Conditions (rho + 3P/c^2, rho + P/c^2)
         proving Hawking's (1967) geodesic incompleteness unless GR fails or SEC is violated.
       - Tidal acceleration gradient |addot/a| = |q| H^2 and physical object shredding ladder
         (human/spacecraft, atom, proton, spacetime Planck cell) vs thermal meltdown epochs.

  2. Quantum Mechanics Breakdown Walls (Why Zero Volume Cannot Happen):
       - Wall 1 (Heisenberg-Horizon Collision): Hubble sphere R_H = c/H vs Compton wavelength
         lambda_C(M_H) = hbar/(M_H c) = 2 l_P^2 / R_H, plus single-photon Compton-vs-Schwarzschild
         black-hole collapse at T ~ T_P.
       - Wall 2 (Holographic Information Ceiling & Metric Foam): Bekenstein-Hawking horizon bits
         N_bits = pi * (R_H / l_P)^2 / ln(2) -> O(1) bit, and Wheeler foam delta_g/g ~ l_P / R_H.
       - Wall 3 (Dvali N-Species Perturbative Cutoff): l_sp = sqrt(g_*) * l_P, T_sp = T_P / sqrt(g_*),
         lowering quantum-gravity onset by ~10.3x in energy across 106.75 SM fields.
       - Wall 4 (Real Telescope Inflation Shield): Computes exact H_inf_max, V_*^(1/4), rho_inf_max,
         and K_inf_max directly from real `SPA_BK18`, `SPA_BK18_DESI2`, `Planck18_BK18`, and
         `P_ACT_LB_BK18` chains in `data/inflation/`, proving hot radiation GR hits an
         observational ceiling 10^5x in energy BEFORE the Planck Wall!

  3. Quantum Scaling (`hbar_scale`, `g_scale`) & Escape Previews (Stages 3-5):
       - Quantifies exact wall shifts as hbar -> 0 (classical singularity restored) vs hbar > 0,
         and computes clean Stage 3-5 boundary previews (LQC bounce cap, de Sitter cap) +
         classical closed-curvature bounce impossibility under real `DESI2+Planck+CC+PP` bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.clock_rewind import (
    C_SI,
    E_PLANCK_GEV,
    EV_J,
    GLY_M,
    GYR_S,
    G_SI,
    HBAR_SI,
    KB_GEV_PER_K,
    K_B_SI,
    L_PLANCK_M,
    MPC_KM,
    MPC_M,
    M_PLANCK_KG,
    RHO_PLANCK_KGM3,
    TEMP_PLANCK_K,
    T_PLANCK_S,
    CosmicRecipe,
    RewindTrajectory,
    rewind_universe,
)
from src.inflation_arena import InflationArchive

# =============================================================================
# Planck Curvature & Reduced Planck Constants
# =============================================================================

H_PLANCK_S = 1.0 / T_PLANCK_S                                   # 1.854858e43 s^-1
K_PLANCK_M4 = 1.0 / (L_PLANCK_M ** 4)                           # 1.4655e139 m^-4
R_PLANCK_M2 = 1.0 / (L_PLANCK_M ** 2)                           # 3.8281e69 m^-2
A_ACC_PLANCK_MS2 = (C_SI ** 2) / L_PLANCK_M                     # 5.5608e51 m/s^2
M_PL_RED_GEV = E_PLANCK_GEV / math.sqrt(8.0 * math.pi)          # 2.4353e18 GeV
GEV_TO_S = 6.582119569e-25                                      # hbar in GeV*s -> 1 GeV = 1/hbar_GeVs s^-1
GEV_INV_S = 1.0 / GEV_TO_S                                      # 1.519267e24 s^-1 per GeV
GEV4_TO_KGM3 = (1.0e9 * EV_J) ** 4 / (((HBAR_SI * C_SI) ** 3) * (C_SI ** 2))  # ~2.3201e20 kg/m^3 per GeV^4


# =============================================================================
# 1. Symbolic General Relativity Verification (SymPy from-scratch FLRW metric)
# =============================================================================

def verify_flrw_curvature_identities_sympy() -> dict[str, Any]:
    """
    Independently derive the Christoffel symbols, Riemann tensor, Ricci tensor,
    Ricci scalar R, Ricci^2, and Kretschmann scalar K = R_{abcd} R^{abcd} from the
    curved FLRW line element using `sympy`, confirming our analytic formulas match
    to exact symbolic zero.
    """
    import sympy as sp

    t, r, th, ph, k, c = sp.symbols("t r theta phi k c", real=True)
    c_pos = sp.Symbol("c", positive=True)
    a = sp.Function("a")(t)
    adot = sp.diff(a, t)
    addot = sp.diff(adot, t)

    coords = [t, r, th, ph]
    g = sp.diag(
        -(c_pos ** 2),
        (a ** 2) / (1 - k * (r ** 2)),
        (a ** 2) * (r ** 2),
        (a ** 2) * (r ** 2) * (sp.sin(th) ** 2),
    )
    ginv = sp.simplify(g.inv())
    n = 4

    # Christoffel symbols Gamma^lam_{mu nu}
    Gamma = [[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for lam in range(n):
        for mu in range(n):
            for nu in range(n):
                s = sp.Integer(0)
                for sig in range(n):
                    s += sp.Rational(1, 2) * ginv[lam, sig] * (
                        sp.diff(g[sig, nu], coords[mu])
                        + sp.diff(g[mu, sig], coords[nu])
                        - sp.diff(g[mu, nu], coords[sig])
                    )
                Gamma[lam][mu][nu] = sp.simplify(s)

    # Riemann tensor R^rho_{sig mu nu}
    Riem_up = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for rho in range(n):
        for sig in range(n):
            for mu in range(n):
                for nu in range(n):
                    val = sp.diff(Gamma[rho][nu][sig], coords[mu]) - sp.diff(Gamma[rho][mu][sig], coords[nu])
                    for lam in range(n):
                        val += Gamma[rho][mu][lam] * Gamma[lam][nu][sig] - Gamma[rho][nu][lam] * Gamma[lam][mu][sig]
                    Riem_up[rho][sig][mu][nu] = sp.simplify(val)

    # Fully covariant R_{alpha sig mu nu} and contravariant R^{alpha sig mu nu}
    Riem_down = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
    Riem_all_up = [[[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for al in range(n):
        for sig in range(n):
            for mu in range(n):
                for nu in range(n):
                    Riem_down[al][sig][mu][nu] = sp.simplify(g[al, al] * Riem_up[al][sig][mu][nu])
                    Riem_all_up[al][sig][mu][nu] = sp.simplify(
                        ginv[sig, sig] * ginv[mu, mu] * ginv[nu, nu] * Riem_up[al][sig][mu][nu]
                    )

    # Ricci tensor R_{sig nu} = R^rho_{sig rho nu}
    Ric = sp.zeros(n, n)
    for sig in range(n):
        for nu in range(n):
            s = sp.Integer(0)
            for rho in range(n):
                s += Riem_up[rho][sig][rho][nu]
            Ric[sig, nu] = sp.simplify(s)

    R_scalar = sp.simplify(sum(ginv[i, i] * Ric[i, i] for i in range(n)))
    Ric2 = sp.simplify(sum((ginv[i, i] * ginv[j, j]) * (Ric[i, j] ** 2) for i in range(n) for j in range(n)))
    K_scalar = sp.simplify(
        sum(
            Riem_down[al][sig][mu][nu] * Riem_all_up[al][sig][mu][nu]
            for al in range(n)
            for sig in range(n)
            for mu in range(n)
            for nu in range(n)
        )
    )
    Weyl2 = sp.simplify(K_scalar - 2 * Ric2 + sp.Rational(1, 3) * (R_scalar ** 2))

    # Compare against compact (H, q, Omega_k) expressions
    H_expr = adot / a
    q_expr = -addot * a / (adot ** 2)
    omk_expr = -k * (c_pos ** 2) / ((a ** 2) * (H_expr ** 2))

    R_formula = 6 * (H_expr ** 2) / (c_pos ** 2) * (1 - q_expr - omk_expr)
    Ric2_formula = 3 * (H_expr ** 4) / (c_pos ** 4) * (3 * q_expr ** 2 + (2 * (1 - omk_expr) - q_expr) ** 2)
    K_formula = 12 * (H_expr ** 4) / (c_pos ** 4) * (q_expr ** 2 + (1 - omk_expr) ** 2)

    diff_R = sp.simplify(R_scalar - R_formula)
    diff_Ric2 = sp.simplify(Ric2 - Ric2_formula)
    diff_K = sp.simplify(K_scalar - K_formula)

    return {
        "sympy_R_formula_residual": str(diff_R),
        "sympy_Ric2_formula_residual": str(diff_Ric2),
        "sympy_K_formula_residual": str(diff_K),
        "sympy_Weyl2_invariant": str(Weyl2),
        "all_exact_zero": (diff_R == 0 and diff_Ric2 == 0 and diff_K == 0 and Weyl2 == 0),
        "R_symbolic": str(sp.factor(R_scalar)),
        "K_symbolic": str(sp.factor(K_scalar)),
    }


# =============================================================================
# 2. Singularity Wall Trajectory & Quantum Breakdown Analyzer
# =============================================================================

@dataclass
class SingularityWallProfile:
    """Full curvature, Raychaudhuri, tidal, and quantum-breakdown profile of a cosmic rewind."""

    traj: RewindTrajectory
    hbar_scale: float
    g_scale: float
    l_planck_eff_m: float
    t_planck_eff_s: float
    rho_planck_eff_kgm3: float
    temp_planck_eff_K: float
    K_planck_eff_m4: float

    # Geometric curvature invariants
    K_m4: np.ndarray                      # Kretschmann R_{abcd}R^{abcd} [m^-4]
    Ric2_m4: np.ndarray                   # R_{ab}R^{ab} [m^-4]
    R_ricci_m2: np.ndarray                # Ricci scalar R [m^-2]
    Weyl2_m4: np.ndarray                  # C_{abcd}C^{abcd} (= 0 in isotropic FLRW)
    r_curv_m: np.ndarray                  # K^(-1/4) curvature radius [m]
    tidal_grad_s2: np.ndarray             # |addot/a| = |q| H^2 [s^-2]

    # Hawking-Penrose / Raychaudhuri focusing
    theta_s: np.ndarray                   # Volume expansion theta = 3 H [s^-1]
    sec_ratio: np.ndarray                 # (rho + 3P/c^2) / rho = 1 + 3 w_eff (> 0 => gravity attracts!)
    nec_ratio: np.ndarray                 # (rho + P/c^2) / rho = 1 + w_eff
    raychaudhuri_max_rem_s: np.ndarray   # Upper bound remaining time 3/theta = 1/H if SEC >= 0

    # Quantum-mechanics limits
    M_hubble_kg: np.ndarray               # Horizon mass inside R_H [kg]
    lambda_compton_H_m: np.ndarray        # hbar / (M_H c) [m]
    lambda_thermal_m: np.ndarray          # hbar c / (2.701 k_B T) [m]
    r_schwarz_photon_m: np.ndarray        # 2 G (2.701 k_B T / c^2) / c^2 [m]
    foam_dg_over_g: np.ndarray            # Wheeler metric foam l_P / R_H
    horizon_bits: np.ndarray              # Holographic Bekenstein-Hawking bits pi*(R_H/l_P)^2 / ln(2)
    l_species_m: np.ndarray               # Dvali species length sqrt(g_*) * l_P [m]
    T_species_K: np.ndarray               # Dvali species temperature T_P / sqrt(g_*) [K]

    # Exact wall crossings
    walls: dict[str, dict[str, float]]
    tidal_ladder: list[dict[str, Any]]
    thermal_melt_ladder: list[dict[str, Any]]

    def sample_at_time_s(self, t_sec: float) -> dict[str, float]:
        """Log-interpolate exact Stage 2 physical quantities at cosmic time t_sec."""
        tr = self.traj
        lt = float(np.clip(math.log(t_sec), math.log(tr.t_s[0]), math.log(tr.t_s[-1])))
        lt_grid = np.log(tr.t_s)

        def _linterp(arr: np.ndarray) -> float:
            return float(math.exp(np.interp(lt, lt_grid, np.log(np.maximum(arr, 1e-320)))))

        def _vinterp(arr: np.ndarray) -> float:
            return float(np.interp(lt, lt_grid, arr))

        st = tr.sample_at_time_s(math.exp(lt))
        K_val = _linterp(self.K_m4)
        R_H = st["R_hubble_m"]
        lam_c = _linterp(self.lambda_compton_H_m)
        lam_th = _linterp(self.lambda_thermal_m)
        rs_ph = _linterp(self.r_schwarz_photon_m)
        l_sp = _linterp(self.l_species_m)
        T_sp = _linterp(self.T_species_K)
        r_c = _linterp(self.r_curv_m)
        tg = _linterp(self.tidal_grad_s2)
        bits = _linterp(self.horizon_bits)
        foam = _linterp(self.foam_dg_over_g)

        st.update(
            {
                "K_m4": K_val,
                "K_over_K_planck": K_val / self.K_planck_eff_m4,
                "R_ricci_m2": _vinterp(self.R_ricci_m2),
                "r_curv_m": r_c,
                "r_curv_over_l_planck": r_c / self.l_planck_eff_m,
                "tidal_grad_s2": tg,
                "tidal_1m_ms2": tg * 1.0,
                "tidal_proton_ms2": tg * 0.8414e-15,
                "theta_s": 3.0 * st["H_s"],
                "sec_ratio": _vinterp(self.sec_ratio),
                "nec_ratio": _vinterp(self.nec_ratio),
                "raychaudhuri_max_rem_s": 1.0 / st["H_s"],
                "M_hubble_kg": _linterp(self.M_hubble_kg),
                "lambda_compton_H_m": lam_c,
                "lambda_thermal_m": lam_th,
                "r_schwarz_photon_m": rs_ph,
                "foam_dg_over_g": foam,
                "horizon_bits": bits,
                "l_species_m": l_sp,
                "T_species_K": T_sp,
                "rho_over_rho_planck_eff": st["rho_tot_kgm3"] / self.rho_planck_eff_kgm3,
                "T_over_T_planck_eff": st["T_gamma_K"] / self.temp_planck_eff_K,
                "H_over_H_planck_eff": st["H_s"] * self.t_planck_eff_s,
            }
        )
        return st


def compute_singularity_wall_profile(
    traj: RewindTrajectory,
    hbar_scale: float = 1.0,
    g_scale: float = 1.0,
) -> SingularityWallProfile:
    """
    Compute full Stage 2 curvature invariants, Raychaudhuri focusing bounds,
    Heisenberg/holographic/Dvali quantum walls, and tidal shredding ladders on `traj`.
    Supports scaling hbar and G to demonstrate why quantum mechanics prevents zero volume!
    """
    hb = HBAR_SI * max(float(hbar_scale), 1e-120)
    gs = G_SI * max(float(g_scale), 1e-30)

    l_p = math.sqrt(hb * gs / (C_SI ** 3))
    t_p = math.sqrt(hb * gs / (C_SI ** 5))
    m_p = math.sqrt(hb * C_SI / gs)
    rho_p = m_p / (l_p ** 3)
    temp_p = math.sqrt(hb * (C_SI ** 5) / gs) / K_B_SI
    K_p = 1.0 / (l_p ** 4)

    H = traj.H_s
    q = traj.q_decel
    omk = traj.frac_k
    H_over_c = H / C_SI

    # Exact FLRW curvature invariants
    K_m4 = 12.0 * (H_over_c ** 4) * ((q ** 2) + ((1.0 - omk) ** 2))
    Ric2_m4 = 3.0 * (H_over_c ** 4) * (3.0 * (q ** 2) + (2.0 * (1.0 - omk) - q) ** 2)
    R_ricci_m2 = 6.0 * (H_over_c ** 2) * (1.0 - q - omk)

    # For T > 3000 GeV, SM particles are ultra-relativistic (g_* = 106.75 constant), so
    # np.gradient on ln H hits ~1e-15 floating-point roundoff around exact q = 1.
    # Replace R_ricci above 3000 GeV with Einstein's exact trace R = 8*pi*G/c^2 * (rho_m + 4*rho_de + (rho_r - 3P_r/c^2)),
    # where exact Fermi-Dirac/Bose-Einstein leading trace is sum_f g_f*(5/(4*pi^2))*(m_f/T)^2 + sum_b g_b*(5/(2*pi^2))*(m_b/T)^2.
    T_gev_arr = traj.T_gamma_K * KB_GEV_PER_K
    high_T_mask = T_gev_arr > 3.0e3
    if np.any(high_T_mask):
        if traj.recipe.thermal_mode == "sm_thermal":
            sm_sum_m2 = (
                4.0 * (0.000511 ** 2) + 4.0 * (0.10566 ** 2) + 4.0 * (1.77686 ** 2)
                + 12.0 * (1.27 ** 2) + 12.0 * (4.18 ** 2) + 12.0 * (172.76 ** 2)
                + 2.0 * (6.0 * (80.377 ** 2) + 3.0 * (91.1876 ** 2) + 1.0 * (125.25 ** 2))
            )
            trace_frac_rad = (5.0 / (4.0 * (math.pi ** 2) * 106.75)) * sm_sum_m2 / (T_gev_arr[high_T_mask] ** 2)
            rho_trace_high = (
                traj.rho_m_kgm3[high_T_mask]
                + 4.0 * traj.rho_de_kgm3[high_T_mask]
                + traj.rho_r_kgm3[high_T_mask] * trace_frac_rad
            )
        else:
            rho_trace_high = traj.rho_m_kgm3[high_T_mask] + 4.0 * traj.rho_de_kgm3[high_T_mask]
        R_ricci_m2 = np.array(R_ricci_m2, copy=True)
        R_ricci_m2[high_T_mask] = (8.0 * math.pi * G_SI / (C_SI ** 2)) * rho_trace_high

    Weyl2_m4 = np.maximum(K_m4 - 2.0 * Ric2_m4 + (R_ricci_m2 ** 2) / 3.0, 0.0)
    r_curv_m = np.power(np.maximum(K_m4, 1e-300), -0.25)
    tidal_grad_s2 = np.abs(q) * (H ** 2)

    # Note: if g_scale != 1 while keeping recipe H(t), rho_eff scales as 1/g_scale in Friedmann
    # For standard g_scale=1.0, rho_tot_kgm3 matches traj.rho_tot_kgm3 exactly.
    theta_s = 3.0 * H
    sec_ratio = 1.0 + 3.0 * traj.w_eff
    nec_ratio = 1.0 + traj.w_eff
    raychaudhuri_max_rem_s = 1.0 / H

    # Quantum breakdown scales
    R_H = traj.R_hubble_m
    M_hubble_kg = (C_SI ** 3) * np.maximum(1.0 - omk, 1e-12) / (2.0 * gs * H)
    lambda_compton_H_m = hb / (M_hubble_kg * C_SI)

    E_th_J = 2.701178 * K_B_SI * traj.T_gamma_K
    lambda_thermal_m = (hb * C_SI) / E_th_J
    r_schwarz_photon_m = 2.0 * gs * E_th_J / (C_SI ** 4)

    foam_dg_over_g = l_p / R_H
    horizon_bits = math.pi * ((R_H / l_p) ** 2) / math.log(2.0)

    sqrt_gstar = np.sqrt(np.maximum(traj.g_star, 1.0))
    l_species_m = sqrt_gstar * l_p
    T_species_K = temp_p / sqrt_gstar

    prof = SingularityWallProfile(
        traj=traj,
        hbar_scale=float(hbar_scale),
        g_scale=float(g_scale),
        l_planck_eff_m=l_p,
        t_planck_eff_s=t_p,
        rho_planck_eff_kgm3=rho_p,
        temp_planck_eff_K=temp_p,
        K_planck_eff_m4=K_p,
        K_m4=K_m4,
        Ric2_m4=Ric2_m4,
        R_ricci_m2=R_ricci_m2,
        Weyl2_m4=Weyl2_m4,
        r_curv_m=r_curv_m,
        tidal_grad_s2=tidal_grad_s2,
        theta_s=theta_s,
        sec_ratio=sec_ratio,
        nec_ratio=nec_ratio,
        raychaudhuri_max_rem_s=raychaudhuri_max_rem_s,
        M_hubble_kg=M_hubble_kg,
        lambda_compton_H_m=lambda_compton_H_m,
        lambda_thermal_m=lambda_thermal_m,
        r_schwarz_photon_m=r_schwarz_photon_m,
        foam_dg_over_g=foam_dg_over_g,
        horizon_bits=horizon_bits,
        l_species_m=l_species_m,
        T_species_K=T_species_K,
        walls={},
        tidal_ladder=[],
        thermal_melt_ladder=[],
    )

    def _find_crossing(log_ratio_arr: np.ndarray) -> dict[str, float]:
        """Find exact cosmic time t where log_ratio_arr crosses 0 (falling in t -> rising backward)."""
        # Arrays are ordered ascending in scale factor a (and time t).
        # Going forward in t, blow-up ratios FALL from >1 (log>0) to <1 (log<0).
        if log_ratio_arr[0] <= 0.0:
            return prof.sample_at_time_s(float(traj.t_s[0]))
        if log_ratio_arr[-1] >= 0.0:
            return prof.sample_at_time_s(float(traj.t_s[-1]))
        # Find last index where ratio >= 0 before falling below 0
        idx = int(np.where(log_ratio_arr >= 0.0)[0][-1])
        idx_next = min(idx + 1, len(traj.t_s) - 1)
        y0, y1 = float(log_ratio_arr[idx]), float(log_ratio_arr[idx_next])
        w = 0.0 if y0 == y1 else y0 / (y0 - y1)
        lt = (1.0 - w) * math.log(float(traj.t_s[idx])) + w * math.log(float(traj.t_s[idx_next]))
        return prof.sample_at_time_s(math.exp(lt))

    walls = {
        "dvali_species_curvature_wall": _find_crossing(np.log(l_species_m / r_curv_m)),
        "dvali_species_temp_wall": _find_crossing(np.log(traj.T_gamma_K / T_species_K)),
        "kretschmann_planck_wall": _find_crossing(np.log(K_m4 / K_p)),
        "heisenberg_horizon_clash": _find_crossing(np.log(lambda_compton_H_m / R_H)),
        "hubble_planck_wall": _find_crossing(np.log(H * t_p)),
        "holographic_1bit_wall": _find_crossing(np.log(1.0 / np.maximum(horizon_bits, 1e-300))),
        "rho_planck_wall": _find_crossing(np.log(traj.rho_tot_kgm3 / rho_p)),
        "photon_black_hole_wall": _find_crossing(np.log(r_schwarz_photon_m / lambda_thermal_m)),
        "temp_planck_wall": _find_crossing(np.log(traj.T_gamma_K / temp_p)),
    }
    prof.walls = walls

    # Physical Tidal Shredding Ladder (pure spacetime geodesic deviation |q|*H^2 * dx)
    # Note: we compare against actual thermal melting epoch to teach Thermal Melt vs Tidal Rip!
    tidal_targets = [
        ("Earth (Gravity Well, 1.27e7 m)", 1.2742e7, 9.81, "Planet Earth tidal breakup (~1 g across diameter)"),
        ("Human / Spacecraft (1.7 m)", 1.7, 98.1, "10g lethal spaghettification stretch head-to-toe"),
        ("Hydrogen Atom (1.06 Angstrom)", 1.06e-10, 8.2e16, "Tidal pull exceeds electric Coulomb binding (~1 eV/A)"),
        ("Proton (0.84 fm)", 0.8414e-15, 6.0e30, "Tidal pull exceeds QCD strong nuclear force (~10 kN)"),
        ("Planck Cell (1.6e-35 m)", l_p, A_ACC_PLANCK_MS2, "Spacetime shreds itself at Planck acceleration c^2/l_P"),
    ]
    tidal_ladder = []
    for name, dx, a_crit, desc in tidal_targets:
        req_grad = a_crit / dx
        st = _find_crossing(np.log(np.maximum(tidal_grad_s2, 1e-300) / req_grad))
        tidal_ladder.append(
            {
                "object": name,
                "size_m": float(dx),
                "critical_accel_ms2": float(a_crit),
                "required_tidal_grad_s2": float(req_grad),
                "t_tidal_rip_s": st["t_s"],
                "T_at_rip_K": st["T_gamma_K"],
                "R_obs_at_rip_m": st["R_obs_m"],
                "note": desc,
            }
        )
    prof.tidal_ladder = tidal_ladder

    melt_targets = [
        ("Atoms Ionize (Plasma Fog)", 3000.0, "Electrons torn off hydrogen/helium at CMB epoch"),
        ("Nuclei Melt (Protons/Neutrons)", 1.0e10, "BBN nuclear furnace breaks apart He-4 / Deuterium"),
        ("Protons Melt (Quark-Gluon Soup)", 156.0e-3 / KB_GEV_PER_K, "QCD transition T_c = 156 MeV dissolves hadrons"),
        ("Quantum Gravity Foam (Planck T)", temp_p, "Individual photons collapse into Planck black holes"),
    ]
    melt_ladder = []
    for name, t_crit, desc in melt_targets:
        st = _find_crossing(np.log(traj.T_gamma_K / t_crit))
        melt_ladder.append(
            {
                "transition": name,
                "T_crit_K": float(t_crit),
                "t_melt_s": st["t_s"],
                "R_obs_m": st["R_obs_m"],
                "note": desc,
            }
        )
    prof.thermal_melt_ladder = melt_ladder

    return prof


# =============================================================================
# 3. Real Public Telescope Inflation Shield (`data/inflation/` BK18+Planck+ACT+SPT+DESI)
# =============================================================================

def compute_real_inflation_shield(
    root_dir: str | Path,
    prof: SingularityWallProfile,
    A_s: float = 2.10e-9,
) -> dict[str, Any]:
    """
    Read real public CMB + B-mode gravitational-wave posteriors (`BK18 + Planck + ACT + SPT + DESI`)
    from `data/inflation/` and translate the observed tensor-to-scalar upper limits r_0.05
    into an EXACT physical ceiling on the pre-radiation Hubble scale H_inf_max, energy density
    rho_inf_max, Kretschmann curvature K_inf_max, and earliest valid classical thermal time!
    """
    arch = InflationArchive(root_dir)
    cs = arch.summaries.get("chain_summaries", {})
    rconv = arch.summaries.get("r002_to_r005_conversions", {})

    # Extract 1D BK18 r upper limit from exact BK18_1d_r & BK18_1d_logL
    r_1d = arch.bk18_r
    post_1d = np.exp(arch.bk18_logl - np.max(arch.bk18_logl))
    cdf_1d = cumulative_trapezoid(post_1d, r_1d, initial=0.0)
    cdf_1d /= cdf_1d[-1]
    bk18_r95 = float(np.interp(0.95, cdf_1d, r_1d))
    bk18_r68 = float(np.interp(0.68, cdf_1d, r_1d))

    datasets = [
        ("BK18_Only_1D", bk18_r68, bk18_r95, "BICEP/Keck 2018 B-modes alone"),
        ("Planck18_BK18", float(rconv["Planck18_BK18_r002_conv"]["r005_upper68"]), float(rconv["Planck18_BK18_r002_conv"]["r005_upper95"]), "Planck 2018 + BICEP/Keck BK18"),
        ("SPA_BK18", float(cs["SPA_BK18"]["params"]["r"]["upper_68"]), float(cs["SPA_BK18"]["params"]["r"]["upper_95"]), "SPT-3G + Planck + ACT + BK18"),
        ("SPA_BK18_DESI2", float(cs["SPA_BK18_DESI2"]["params"]["r"]["upper_68"]), float(cs["SPA_BK18_DESI2"]["params"]["r"]["upper_95"]), "SPT + Planck + ACT + BK18 + DESI DR2"),
        ("P_ACT_LB_BK18", float(cs["P_ACT_LB_BK18"]["params"]["r"]["upper_68"]), float(cs["P_ACT_LB_BK18"]["params"]["r"]["upper_95"]), "Planck + ACT DR6 + Lensing + DESI + BK18"),
    ]

    # Reference Stage-1/Cycle-5 inflation champions (from exp06)
    benchmarks = [
        ("SYM0_Arctan2 (Cycle 5 Best 0p)", 0.01164, "Cycle 5 symbolic winner on SPA+BK18+DESI2"),
        ("Starobinsky_R2 (Cycle 5 Benchmark)", 0.00360, "Starobinsky R^2 plateau (rescued by dynamic DE)"),
    ]

    def _r_to_scales(r_val: float) -> dict[str, float]:
        # H_* = pi * M_Pl_red * sqrt(A_s * r / 2)
        H_gev = math.pi * M_PL_RED_GEV * math.sqrt(0.5 * A_s * r_val)
        H_s = H_gev * GEV_INV_S
        V_quarter_gev = ((1.5 * (math.pi ** 2) * A_s * r_val) ** 0.25) * M_PL_RED_GEV
        rho_gev4 = V_quarter_gev ** 4
        rho_kgm3 = rho_gev4 * GEV4_TO_KGM3
        # Reheat temperature ceiling assuming instant thermalization: rho = (pi^2/30)*g_* * T_max^4
        g_star_inf = 106.75
        T_re_max_gev = (30.0 * rho_gev4 / ((math.pi ** 2) * g_star_inf)) ** 0.25
        T_re_max_K = T_re_max_gev / KB_GEV_PER_K
        # de Sitter Kretschmann curvature K_inf = 24 * (H / c)^4
        K_inf_m4 = 24.0 * ((H_s / C_SI) ** 4)
        # Find where classical radiation rewind hits H(t) = H_s
        lt = float(np.interp(math.log(H_s), np.log(prof.traj.H_s[::-1]), np.log(prof.traj.t_s[::-1])))
        st = prof.sample_at_time_s(math.exp(lt))
        return {
            "r_005": float(r_val),
            "H_inf_gev": float(H_gev),
            "H_inf_s": float(H_s),
            "H_over_H_planck": float(H_s * prof.t_planck_eff_s),
            "V_quarter_gev": float(V_quarter_gev),
            "V_quarter_over_M_planck": float(V_quarter_gev / E_PLANCK_GEV),
            "rho_inf_kgm3": float(rho_kgm3),
            "rho_over_rho_planck": float(rho_kgm3 / prof.rho_planck_eff_kgm3),
            "K_inf_m4": float(K_inf_m4),
            "K_over_K_planck": float(K_inf_m4 / prof.K_planck_eff_m4),
            "T_reheat_max_gev": float(T_re_max_gev),
            "T_reheat_max_K": float(T_re_max_K),
            "t_rad_shield_s": float(st["t_s"]),
            "t_shield_over_t_planck": float(st["t_s"] / prof.t_planck_eff_s),
            "R_obs_at_shield_m": float(st["R_obs_m"]),
            "N_causal_at_shield": float(st["N_causal_patches"]),
        }

    obs_limits = {}
    for key, r68, r95, desc in datasets:
        d95 = _r_to_scales(r95)
        d95["r_upper_68"] = float(r68)
        d95["description"] = desc
        obs_limits[key] = d95

    model_scales = {}
    for key, r_val, desc in benchmarks:
        dm = _r_to_scales(r_val)
        dm["description"] = desc
        model_scales[key] = dm

    return {
        "A_s_ref": A_s,
        "observational_limits_95cl": obs_limits,
        "model_benchmarks": model_scales,
    }


# =============================================================================
# 4. Stage 3-5 Escape Previews & Classical Curvature Bounce No-Go Check
# =============================================================================

def compute_singularity_escape_previews(
    prof: SingularityWallProfile,
    H_inf_cap_s: float | None = None,
) -> dict[str, Any]:
    """
    Compute clean numerical comparison trajectories right at the Singularity Wall
    comparing Classical GR (diverges to infinity) against Stage 4 (LQC Quantum Bounce)
    and Stage 3/5 (Inflation / Smooth de Sitter Cap), using verified physics.
    """
    # LQC critical density: rho_c ~ 0.41 * rho_Planck (Ashtekar-Singh)
    rho_c = 0.41 * prof.rho_planck_eff_kgm3
    # Time grid around Planck wall for Stage 4 LQC analytical bounce in radiation:
    # Exact LQC analytical radiation bounce solution:
    #   a(t) = a_B * (1 + (t / t_B)^2)^(1/4),  where t_B = sqrt(3 / (32 * pi * G * rho_c)) * ... wait:
    # Let's check: rho(t) = rho_c * (a_B / a)^4 = rho_c / (1 + (t/t_B)^2).
    # Wait! Verify Friedmann + LQC: H^2 = (8 pi G / 3) * rho * (1 - rho / rho_c).
    # Plug a(t) = a_B (1 + tau^2)^(1/4) where tau = t / t_B:
    #   H = (da/dt)/a = (1/4) * (2 tau / (1 + tau^2)) / t_B = tau / (2 t_B (1 + tau^2)).
    #   H^2 = tau^2 / (4 t_B^2 (1 + tau^2)^2).
    # Meanwhile, (8 pi G / 3) rho (1 - rho/rho_c) = (8 pi G / 3) * rho_c / (1 + tau^2) * [1 - 1/(1+tau^2)]
    #   = (8 pi G / 3) * rho_c * tau^2 / (1 + tau^2)^2!
    # Matching coefficients: 1 / (4 t_B^2) = (8 pi G / 3) rho_c  =>  t_B = sqrt(3 / (32 pi G rho_c))!
    # Check at |t| >> t_B: a ~ tau^(1/2) => H = 1/(2t), EXACT classical radiation era!
    t_B = math.sqrt(3.0 / (32.0 * math.pi * G_SI * rho_c))
    # Match classical trajectory scale factor far from bounce (e.g., at t_match = 1000 * t_B):
    st_match = prof.sample_at_time_s(1000.0 * t_B)
    a_B = st_match["a"] / ((1.0 + 1000.0 ** 2) ** 0.25)

    # Symmetric bounce grid across t in [-2e-42, +2e-42] s
    tau_pos = np.geomspace(1.0e-3, 1.0e3, 240)
    tau_grid = np.concatenate([-tau_pos[::-1], [0.0], tau_pos])
    t_lqc = tau_grid * t_B
    a_lqc = a_B * np.power(1.0 + tau_grid ** 2, 0.25)
    H_lqc = tau_grid / (2.0 * t_B * (1.0 + tau_grid ** 2))
    rho_lqc = rho_c / (1.0 + tau_grid ** 2)
    # Exact addot/a = dH/dt + H^2 = (1 - tau^2)/(2 t_B^2 (1+tau^2)^2) + tau^2/(4 t_B^2 (1+tau^2)^2)
    # = (2 - tau^2) / (4 t_B^2 (1 + tau^2)^2) -> positive bounce acceleration at |tau| < sqrt(2)!
    addot_a_lqc = (2.0 - tau_grid ** 2) / (4.0 * (t_B ** 2) * ((1.0 + tau_grid ** 2) ** 2))
    K_lqc = 12.0 * ((addot_a_lqc ** 2) + (H_lqc ** 4)) / (C_SI ** 4)

    # Smooth Inflation / No-Boundary de Sitter Cap at H_inf_cap_s (from real BK18 or 1e-3 H_P)
    H_cap = float(H_inf_cap_s) if H_inf_cap_s is not None else (1.0e-5 * prof.traj.H_s[0])
    K_cap = 24.0 * ((H_cap / C_SI) ** 4)

    # Classical closed-curvature bounce check: can Omega_k = -0.0010 ever stop a -> 0?
    # Look at H^2 / H0^2 = Omega_r / a^4 + Omega_m / a^3 + Omega_k / a^2 + Omega_de.
    # For closed universe (Omega_k < 0), bounce requires Omega_k / a^2 to cancel positive terms.
    comp = prof.traj.recipe.components_today()
    ok_95 = -0.0010
    # Min ratio of |curvature| to radiation + matter at a_wall
    a_wall = prof.walls["kretschmann_planck_wall"]["a"]
    curv_term = abs(ok_95) / (a_wall ** 2)
    rad_term = comp["omega_r"] * (106.75 / 3.38) / (a_wall ** 4)
    ratio_curv_to_rad = curv_term / rad_term

    return {
        "lqc_radiation_bounce": {
            "rho_crit_kgm3": float(rho_c),
            "rho_crit_over_rho_planck": 0.41,
            "t_bounce_width_s": float(t_B),
            "a_bounce_min": float(a_B),
            "K_max_over_K_planck": float(np.max(K_lqc) / prof.K_planck_eff_m4),
            "t_s": t_lqc.tolist(),
            "a": a_lqc.tolist(),
            "H_s": H_lqc.tolist(),
            "rho_over_rho_planck": (rho_lqc / prof.rho_planck_eff_kgm3).tolist(),
            "K_over_K_planck": (K_lqc / prof.K_planck_eff_m4).tolist(),
        },
        "inflation_de_sitter_cap": {
            "H_cap_s": float(H_cap),
            "H_cap_over_H_planck": float(H_cap * prof.t_planck_eff_s),
            "K_cap_over_K_planck": float(K_cap / prof.K_planck_eff_m4),
        },
        "classical_curvature_bounce_nogo": {
            "omega_k_95cl_closed": ok_95,
            "a_at_planck_wall": float(a_wall),
            "curv_over_radiation_at_wall": float(ratio_curv_to_rad),
            "shortfall_orders_of_magnitude": float(-math.log10(max(ratio_curv_to_rad, 1e-300))),
        },
    }


# =============================================================================
# 5. Compact Verified Toy Payload Exporter for `stage2_singularity_wall.html`
# =============================================================================

def export_stage2_toy_payload(
    profiles: dict[str, SingularityWallProfile],
    inflation_shield: dict[str, Any],
    escape_previews: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a compact, exact, Python-verified JSON payload (~65 nodes spanning 13.8 Gyr down to
    1e-49 s) for the Stage 2 Interactive Singularity Wall HTML simulator.
    """
    recipes_out: dict[str, Any] = {}
    for key, prof in profiles.items():
        tr = prof.traj
        # Sample denser near Planck Wall + smoothly back to today (a=1e-34 .. 1.0)
        u_hi = np.linspace(math.log(1e-26), 0.0, 34, endpoint=True)
        u_lo = np.linspace(math.log(max(float(tr.a[0]), 1e-34)), math.log(1e-26), 44, endpoint=False)
        u_samp = np.unique(np.concatenate([u_lo, u_hi]))
        pts = [prof.sample_at_time_s(tr.sample_at_a(math.exp(float(uv)))["t_s"]) for uv in u_samp]

        recipes_out[key] = {
            "name": tr.recipe.name,
            "label": tr.recipe.label,
            "H0": tr.recipe.H0,
            "t0_gyr": tr.t0_gyr,
            "walls": prof.walls,
            "tidal_ladder": prof.tidal_ladder,
            "thermal_melt_ladder": prof.thermal_melt_ladder,
            "s": {
                "a": [p["a"] for p in pts],
                "t": [p["t_s"] for p in pts],
                "H": [p["H_s"] for p in pts],
                "q": [p["q_decel"] for p in pts],
                "rho": [p["rho_tot_kgm3"] for p in pts],
                "T": [p["T_gamma_K"] for p in pts],
                "g": [p["g_star"] for p in pts],
                "K": [p["K_m4"] for p in pts],
                "R_ricci": [p["R_ricci_m2"] for p in pts],
                "rc": [p["r_curv_m"] for p in pts],
                "tg": [p["tidal_grad_s2"] for p in pts],
                "RH": [p["R_hubble_m"] for p in pts],
                "lamC": [p["lambda_compton_H_m"] for p in pts],
                "lamTh": [p["lambda_thermal_m"] for p in pts],
                "rsPh": [p["r_schwarz_photon_m"] for p in pts],
                "bits": [p["horizon_bits"] for p in pts],
                "sec": [p["sec_ratio"] for p in pts],
                "Robs": [p["R_obs_m"] for p in pts],
            },
        }

    return {
        "constants": {
            "c_si": C_SI,
            "g_si": G_SI,
            "hbar_si": HBAR_SI,
            "k_b_si": K_B_SI,
            "t_planck_s": T_PLANCK_S,
            "l_planck_m": L_PLANCK_M,
            "m_planck_kg": M_PLANCK_KG,
            "rho_planck_kgm3": RHO_PLANCK_KGM3,
            "temp_planck_K": TEMP_PLANCK_K,
            "K_planck_m4": K_PLANCK_M4,
            "H_planck_s": H_PLANCK_S,
            "a_planck_ms2": A_ACC_PLANCK_MS2,
            "gyr_s": GYR_S,
            "gly_m": GLY_M,
            "e_planck_gev": E_PLANCK_GEV,
        },
        "recipes": recipes_out,
        "inflation_shield": inflation_shield,
        "lqc_preview": {
            "rho_crit_over_rho_planck": escape_previews["lqc_radiation_bounce"]["rho_crit_over_rho_planck"],
            "t_bounce_width_s": escape_previews["lqc_radiation_bounce"]["t_bounce_width_s"],
            "K_max_over_K_planck": escape_previews["lqc_radiation_bounce"]["K_max_over_K_planck"],
        },
    }
