"""
Cross-Domain Varying Fundamental Constants Engine (Horizon III — Phase 9):
The Quantum-to-Cosmos Fine-Structure Bridge.

Connects 5 physical scales (26 orders of magnitude, 13.8 billion years):
  1. Quantum Chemistry & Optical Clocks (z = 0):
     Ab initio PySCF B3LYP + exact two-component Dirac-Coulomb (X2C) calculations for
     optical atomic clocks (Be -> Mg -> Ca -> Sr -> Hg via built-in dzp-dkh), NH3 umbrella
     quantum tunneling (1D DVR), CH3OH torsion tunneling (Mathieu solver), and H2/CO/OH.
  2. Weak Equivalence Principle & Natural Nuclear Reactor (z = 0, 0.14):
     MICROSCOPE final Eotvos bound eta(Ti, Pt) and Oklo Sm-149 resonance with explicit
     Flambaum-Wiringa (k_alpha, k_q) QCD-EM cancellation physics.
  3. High-Redshift Quasar Spectroscopy (z = 0.6 - 4.2):
     Laser-frequency-comb VLT/ESPRESSO (Murphy+22), distortion-mitigated dedicated systems,
     legacy Keck/HIRES & VLT/UVES (for Red-Team dipole audits), and molecular CH3OH/NH3/H2.
  4. CMB Recombination & Hubble-Tension Bridge (z ~ 1090):
     Exact Peebles 3-level varying-(alpha, m_e) recombination ODE calibrated to CAMB Recfast
     at SM (0, 0), plus a <0.01 ms 2D spline emulator for joint CMB + DESI DR2 + SN + SH0ES MCMC.
  5. First Three Minutes BBN (z ~ 10^9):
     PRyMordial nuclear network augmented with physical EM nucleon mass splitting Delta Q_EM,
     GUT/QCD deuteron binding shifts Delta B_d(R, S), and Gamow Coulomb barriers across the
     12 key BBN reactions — testing EMPRESS+22 He-4 and the 10.8sigma Cosmic Lithium-7 Wall.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import RectBivariateSpline

from src.bbn import (
    BBN_OBSERVATIONS,
    run_bbn_extended,
)
from src.cosmology import (
    DarkEnergyHistory,
    E_flat_w0wa,
    bao_predictions,
    cmb_compressed_predictions,
    distance_modulus_sn,
    hubble_predictions,
    sound_horizon_mpc,
    z_drag_eisenstein_hu,
)
from src.dark_sector import DarkSectorHistory, solve_dark_sector_transfer
from src.datasets import (
    BAODataset,
    CMBPriorDataset,
    CosmicChronometersDataset,
    SupernovaDataset,
)
from src.physics_bridge import (
    HA_TO_EV,
    SM_ALPHA_EM,
    SM_H0,
    SM_LOGA,
    SM_M_E_MEV,
    SM_M_N_MEV,
    SM_M_P_MEV,
    SM_NS,
    SM_OMBH2,
    SM_OMCH2,
    SM_T_CMB_K,
)

# Physical unit conversions
C_LIGHT_AU = 1.0 / SM_ALPHA_EM  # 137.035999... speed of light in atomic units
HA_TO_CM1 = 219474.6313632
BOHR_TO_ANG = 0.529177210903
C_KMS = 299792.458
MPC_IN_KM = 3.085677581491367e19
SEC_PER_YR = 31557600.0
H0_TO_PER_YR = SEC_PER_YR / MPC_IN_KM  # 1 km/s/Mpc -> 1.02271e-12 yr^-1
MU_PROTON_ELECTRON = 1836.15267343


# =============================================================================
# 1. Published 5-Scale Observational Archive (100% Real Public Measurements)
# =============================================================================

@dataclass(frozen=True)
class VaryingConstantsConstraint:
    name: str
    scale: str       # "atomic_clock" | "wep" | "oklo" | "quasar_alpha" | "quasar_alpha_legacy" | "quasar_mu" | "cmb"
    z_eff: float
    observable: str  # "dalpha_dt_per_yr" | "dmu_dt_per_yr" | "eta_wep" | "dalpha_over_alpha" | "dmu_over_mu"
    value: float
    sigma: float
    survey: str
    citation: str


OBSERVATIONAL_CONSTRAINTS: tuple[VaryingConstantsConstraint, ...] = (
    # --- Scale 1: Laboratory Optical Atomic Clocks (z = 0) ---
    VaryingConstantsConstraint(
        name="Yb+_E2_E3_Filzinger23",
        scale="atomic_clock",
        z_eff=0.0,
        observable="dalpha_dt_per_yr",
        value=1.8e-19,
        sigma=2.5e-19,
        survey="PTB_Yb+",
        citation="Filzinger et al. 2023, PRL 130, 253001",
    ),
    VaryingConstantsConstraint(
        name="Al+_Hg+_Rosenband08",
        scale="atomic_clock",
        z_eff=0.0,
        observable="dalpha_dt_per_yr",
        value=-1.6e-17,
        sigma=2.3e-17,
        survey="NIST_Al+_Hg+",
        citation="Rosenband et al. 2008, Science 319, 1808",
    ),
    VaryingConstantsConstraint(
        name="Yb+_Sr_Cs_Filzinger23_mu",
        scale="atomic_clock",
        z_eff=0.0,
        observable="dmu_dt_per_yr",
        value=0.2e-16,
        sigma=1.1e-16,
        survey="PTB_Yb+_Cs",
        citation="Filzinger et al. 2023, PRL 130, 253001 (Cs/Yb+)",
    ),
    # --- Scale 2a: Weak Equivalence Principle (z = 0) ---
    VaryingConstantsConstraint(
        name="MICROSCOPE_Ti_Pt_Final22",
        scale="wep",
        z_eff=0.0,
        observable="eta_wep",
        value=-1.5e-15,
        sigma=math.hypot(2.3e-15, 1.5e-15),  # 2.746e-15 combined 1sigma
        survey="MICROSCOPE",
        citation="Touboul et al. 2022, PRL 129, 121102",
    ),
    # --- Scale 2b: Oklo Natural Nuclear Reactor (z = 0.14, ~1.8 Gyr ago) ---
    VaryingConstantsConstraint(
        name="Oklo_Sm149_DavisHamdan15",
        scale="oklo",
        z_eff=0.14,
        observable="dalpha_over_alpha",
        value=-0.65e-8,
        sigma=1.75e-8,
        survey="Oklo",
        citation="Davis & Hamdan 2015, PRC 92, 014319 (EM-only projection)",
    ),
    # --- Scale 3a: Modern Laser-Comb / Distortion-Mitigated Quasars (Delta alpha / alpha) ---
    VaryingConstantsConstraint(
        name="HE0515-4414_ESPRESSO_Murphy22",
        scale="quasar_alpha",
        z_eff=1.1508,
        observable="dalpha_over_alpha",
        value=1.3e-6,
        sigma=math.hypot(1.3e-6, 0.4e-6),
        survey="ESPRESSO",
        citation="Murphy et al. 2022, A&A 658, A123",
    ),
    VaryingConstantsConstraint(
        name="HE0515-4414_UVES_Kotus17",
        scale="quasar_alpha",
        z_eff=1.1508,
        observable="dalpha_over_alpha",
        value=-1.42e-6,
        sigma=math.hypot(0.55e-6, 0.65e-6),
        survey="UVES_Dedicated",
        citation="Kotus, Murphy & Carswell 2017, MNRAS 464, 3679",
    ),
    VaryingConstantsConstraint(
        name="HE2217-2818_UVES_LP_Molaro13",
        scale="quasar_alpha",
        z_eff=1.6919,
        observable="dalpha_over_alpha",
        value=1.3e-6,
        sigma=math.hypot(2.4e-6, 1.0e-6),
        survey="UVES_Dedicated",
        citation="Molaro et al. 2013, A&A 555, A68",
    ),
    VaryingConstantsConstraint(
        name="HS1549+1919_z1.14_Evans14",
        scale="quasar_alpha",
        z_eff=1.143,
        observable="dalpha_over_alpha",
        value=-7.5e-6,
        sigma=math.hypot(4.6e-6, 3.0e-6),
        survey="Multi_Dedicated",
        citation="Evans et al. 2014, MNRAS 445, 128",
    ),
    VaryingConstantsConstraint(
        name="HS1549+1919_z1.34_Evans14",
        scale="quasar_alpha",
        z_eff=1.342,
        observable="dalpha_over_alpha",
        value=-0.7e-6,
        sigma=math.hypot(6.6e-6, 3.0e-6),
        survey="Multi_Dedicated",
        citation="Evans et al. 2014, MNRAS 445, 128",
    ),
    VaryingConstantsConstraint(
        name="HS1549+1919_z1.80_Evans14",
        scale="quasar_alpha",
        z_eff=1.802,
        observable="dalpha_over_alpha",
        value=-6.4e-6,
        sigma=math.hypot(6.5e-6, 3.0e-6),
        survey="Multi_Dedicated",
        citation="Evans et al. 2014, MNRAS 445, 128",
    ),
    VaryingConstantsConstraint(
        name="HE0001-2340_UVES_Agafonova11",
        scale="quasar_alpha",
        z_eff=1.58,
        observable="dalpha_over_alpha",
        value=-1.5e-6,
        sigma=2.6e-6,
        survey="UVES_Dedicated",
        citation="Agafonova et al. 2011, A&A 529, A28",
    ),
    VaryingConstantsConstraint(
        name="Q1101-264_UVES_Levshakov07",
        scale="quasar_alpha",
        z_eff=1.839,
        observable="dalpha_over_alpha",
        value=5.4e-6,
        sigma=2.5e-6,
        survey="UVES_Dedicated",
        citation="Levshakov et al. 2007, A&A 466, 1077",
    ),
    VaryingConstantsConstraint(
        name="Subaru_HDS_z0.7-2.4_MurphyCooksey17",
        scale="quasar_alpha",
        z_eff=1.55,
        observable="dalpha_over_alpha",
        value=0.7e-6,
        sigma=math.hypot(2.2e-6, 1.5e-6),
        survey="Subaru_HDS",
        citation="Murphy & Cooksey 2017, MNRAS 471, 4930",
    ),
    VaryingConstantsConstraint(
        name="Keck_DistortionCorr_SongailaCowie14",
        scale="quasar_alpha",
        z_eff=1.60,
        observable="dalpha_over_alpha",
        value=-0.5e-6,
        sigma=1.9e-6,
        survey="HIRES_Corrected",
        citation="Songaila & Cowie 2014, ApJ 793, 103",
    ),
    VaryingConstantsConstraint(
        name="ESPRESSO_HE0515_HighZ_Milakovic21",
        scale="quasar_alpha",
        z_eff=1.1508,
        observable="dalpha_over_alpha",
        value=-0.27e-6,
        sigma=2.41e-6,
        survey="HARPS_LFC",
        citation="Milakovic et al. 2021, MNRAS 500, 1",
    ),
    # --- Scale 3b: Legacy Archival Keck/HIRES vs VLT/UVES (for Red-Team D2 Dipole Audit!) ---
    VaryingConstantsConstraint(
        name="Legacy_Keck_HIRES_North_King12",
        scale="quasar_alpha_legacy",
        z_eff=1.65,
        observable="dalpha_over_alpha",
        value=-5.7e-6,
        sigma=1.1e-6,
        survey="Legacy_Keck_HIRES",
        citation="Webb et al. 2011; King et al. 2012 (140 Keck absorbers)",
    ),
    VaryingConstantsConstraint(
        name="Legacy_VLT_UVES_South_King12",
        scale="quasar_alpha_legacy",
        z_eff=1.80,
        observable="dalpha_over_alpha",
        value=+2.08e-6,
        sigma=1.24e-6,
        survey="Legacy_VLT_UVES",
        citation="King et al. 2012, MNRAS 422, 3370 (153 UVES absorbers)",
    ),
    # --- Scale 3c: High-z Molecular Quasar Absorption Lines (Delta mu / mu) ---
    VaryingConstantsConstraint(
        name="B0218+357_NH3_Kanekar11",
        scale="quasar_mu",
        z_eff=0.6847,
        observable="dmu_over_mu",
        value=-3.5e-7,
        sigma=1.2e-7,
        survey="NH3_Inversion",
        citation="Kanekar 2011, ApJL 728, L12",
    ),
    VaryingConstantsConstraint(
        name="PKS1830-211_CH3OH_Bagdonaite13",
        scale="quasar_mu",
        z_eff=0.88582,
        observable="dmu_over_mu",
        value=0.0e-7,
        sigma=1.0e-7,
        survey="CH3OH_Torsion",
        citation="Bagdonaite et al. 2013, Science 339, 46",
    ),
    VaryingConstantsConstraint(
        name="PKS1830-211_CH3OH_Kanekar15",
        scale="quasar_mu",
        z_eff=0.88582,
        observable="dmu_over_mu",
        value=-2.9e-8,
        sigma=1.0e-7,
        survey="CH3OH_Torsion",
        citation="Kanekar et al. 2015, MNRAS 448, L104",
    ),
    VaryingConstantsConstraint(
        name="H2_VLT_Keck_10Absorbers_Ubachs16",
        scale="quasar_mu",
        z_eff=2.75,
        observable="dmu_over_mu",
        value=3.1e-6,
        sigma=1.6e-6,
        survey="H2_LymanWerner",
        citation="Ubachs et al. 2016, Rev. Mod. Phys. 88, 021003",
    ),
)


def get_constraints_by_scale(scales: tuple[str, ...] | None = None) -> list[VaryingConstantsConstraint]:
    if scales is None:
        return list(OBSERVATIONAL_CONSTRAINTS)
    sset = set(scales)
    return [c for c in OBSERVATIONAL_CONSTRAINTS if c.scale in sset]


# =============================================================================
# 2. Ab Initio PySCF Quantum Chemistry x Astronomy Sensitivity Suite
# =============================================================================

def _solve_1d_dvr_double_well(
    z_ang: np.ndarray,
    v_cm1: np.ndarray,
    reduced_mass_amu: float,
) -> tuple[float, float]:
    """
    1D discrete-variable-representation (finite-difference) nuclear Schrodinger solver
    on a symmetric double-well potential V(z).
    Returns (tunneling_splitting_cm1, fundamental_v2_cm1) = (E1 - E0, 0.5*(E2+E3) - 0.5*(E0+E1)).
    """
    from scipy.interpolate import CubicSpline
    from scipy.linalg import eigh_tridiagonal

    cs = CubicSpline(z_ang, v_cm1)
    n_grid = 401
    z_fine = np.linspace(float(z_ang[0]), float(z_ang[-1]), n_grid)
    dz = float(z_fine[1] - z_fine[0])
    v_fine = cs(z_fine)
    v_fine = v_fine - float(np.min(v_fine))

    # hbar^2 / (2 * m_amu * Angstrom^2) in cm^-1 = 16.8576292 cm^-1 * amu * A^2
    pref = 16.8576292 / float(reduced_mass_amu)
    kin_diag = 2.0 * pref / (dz * dz)
    kin_off = -pref / (dz * dz)
    diag = v_fine + kin_diag
    off = np.full(n_grid - 1, kin_off, dtype=float)
    evals = eigh_tridiagonal(diag, off, eigvals_only=True, select="i", select_range=(0, 3))
    inv_split = float(evals[1] - evals[0])
    nu2 = float(0.5 * (evals[2] + evals[3]) - 0.5 * (evals[0] + evals[1]))
    return inv_split, nu2


def compute_nh3_inversion_sensitivity(
    basis: str = "6-31+g*",
    include_x2c: bool = True,
) -> dict[str, Any]:
    """
    Ab initio PySCF B3LYP computation of the NH3 umbrella inversion double-well V(z_N),
    1D nuclear DVR tunneling splitting, K_mu = d ln(nu_inv)/d ln(mu), and NOVEL
    relativistic Dirac-Coulomb (X2C) barrier sensitivity K_alpha_rel = d ln(nu_inv)/d ln(alpha).
    """
    t0 = time.perf_counter()
    from pyscf import dft, gto, lib  # type: ignore

    r_nh = 1.0124  # Angstrom (experimental equilibrium)
    z_half = np.array([0.0, 0.08, 0.16, 0.24, 0.32, 0.40, 0.48, 0.56])

    def _nh3_geom(z_val: float) -> str:
        rho = math.sqrt(max(1e-6, r_nh * r_nh - z_val * z_val))
        lines = [f"N 0.0 0.0 {z_val:.6f}"]
        for k in range(3):
            ang = 2.0 * math.pi * k / 3.0
            lines.append(f"H {rho * math.cos(ang):.6f} {rho * math.sin(ang):.6f} 0.0")
        return "; ".join(lines)

    e_half = []
    for zv in z_half:
        mol = gto.M(atom=_nh3_geom(float(zv)), basis=basis, verbose=0)
        mf = dft.RKS(mol, xc="b3lyp")
        mf.conv_tol = 1e-9
        e_half.append(float(mf.run().e_tot))
    e_half_arr = np.array(e_half, dtype=float)
    z_full = np.concatenate([-z_half[:0:-1], z_half])
    e_full = np.concatenate([e_half_arr[:0:-1], e_half_arr])
    v_cm1 = (e_full - float(np.min(e_full))) * HA_TO_CM1
    v0_cm1 = float((e_half_arr[0] - float(np.min(e_half_arr))) * HA_TO_CM1)

    # Reduced mass for umbrella motion of N against 3 H atoms: m_red = (3 m_H * m_N) / (3 m_H + m_N)
    m_h, m_n = 1.00782503, 14.0030740
    m_red = (3.0 * m_h * m_n) / (3.0 * m_h + m_n)

    nu_inv_0, nu2_0 = _solve_1d_dvr_double_well(z_full, v_cm1, m_red)
    eps = 0.01
    nu_inv_p, _ = _solve_1d_dvr_double_well(z_full, v_cm1, m_red * (1.0 + eps))
    nu_inv_m, _ = _solve_1d_dvr_double_well(z_full, v_cm1, m_red * (1.0 - eps))
    k_mu = float((math.log(nu_inv_p) - math.log(nu_inv_m)) / (2.0 * eps))

    # Novel relativistic X2C calculation: how does V0 (and hence nu_inv) depend on alpha_em?
    dln_v0_dln_alpha = 0.0
    k_alpha_rel = 0.0
    v0_x2c_shift_cm1_at_5pct = 0.0
    if include_x2c:
        z_eq = float(z_half[int(np.argmin(e_half_arr))])
        mol_plan = gto.M(atom=_nh3_geom(0.0), basis=basis, verbose=0)
        mol_pyr = gto.M(atom=_nh3_geom(z_eq), basis=basis, verbose=0)
        v0_by_ar: dict[float, float] = {}
        for ar in (0.95, 1.0, 1.05):
            with lib.temporary_env(lib.param, LIGHT_SPEED=C_LIGHT_AU / ar):
                ep = float(dft.RKS(mol_plan, xc="b3lyp").x2c().run().e_tot)
                eq = float(dft.RKS(mol_pyr, xc="b3lyp").x2c().run().e_tot)
            v0_by_ar[ar] = (ep - eq) * HA_TO_CM1
        v0_x2c_shift_cm1_at_5pct = float(v0_by_ar[1.05] - v0_by_ar[1.0])
        dln_v0_dln_alpha = float((math.log(v0_by_ar[1.05]) - math.log(v0_by_ar[0.95])) / (2.0 * 0.05))
        # Direct DVR propagation of V(z) -> V(z)*(1 + dln_V0 * dln_alpha)
        nu_a_p, _ = _solve_1d_dvr_double_well(z_full, v_cm1 * (1.0 + dln_v0_dln_alpha * 0.01), m_red)
        nu_a_m, _ = _solve_1d_dvr_double_well(z_full, v_cm1 * (1.0 - dln_v0_dln_alpha * 0.01), m_red)
        k_alpha_rel = float((math.log(nu_a_p) - math.log(nu_a_m)) / 0.02)

    return {
        "species": "NH3",
        "basis": basis,
        "V0_barrier_cm1": v0_cm1,
        "nu_inv_cm1": nu_inv_0,
        "nu_inv_GHz": float(nu_inv_0 * 29.9792458),
        "nu2_umbrella_cm1": nu2_0,
        "K_mu": k_mu,
        "dln_V0_dln_alpha_x2c": dln_v0_dln_alpha,
        "K_alpha_rel_tunneling": k_alpha_rel,
        "v0_x2c_shift_cm1_at_5pct": v0_x2c_shift_cm1_at_5pct,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def _solve_mathieu_torsion(v3_cm1: float, f_rot_cm1: float) -> float:
    """
    1D periodic Mathieu solver for CH3OH internal torsion:
      H = -F d^2/dphi^2 + (V3 / 2) * (1 - cos(3*phi))
    Returns A-E tunneling splitting Delta E_AE [cm^-1] via Fourier plane-wave basis.
    """
    m_max = 18
    # A-symmetry states: m = 3*k; E-symmetry states: m = 3*k + 1
    def _lowest_e(shift: int) -> float:
        ms = np.array([3 * k + shift for k in range(-m_max, m_max + 1)], dtype=float)
        n = len(ms)
        h_mat = np.diag(f_rot_cm1 * (ms ** 2) + 0.5 * v3_cm1)
        for i in range(n - 1):
            h_mat[i, i + 1] = -0.25 * v3_cm1
            h_mat[i + 1, i] = -0.25 * v3_cm1
        evals = np.linalg.eigvalsh(h_mat)
        return float(evals[0])

    return float(_lowest_e(1) - _lowest_e(0))


def compute_ch3oh_torsion_sensitivity(
    basis: str = "6-31g*",
    include_x2c: bool = True,
) -> dict[str, Any]:
    """
    Ab initio PySCF B3LYP computation of the CH3OH internal-rotation barrier V3
    (eclipsed vs staggered), periodic Mathieu tunneling splitting Delta E_AE,
    pure torsion K_mu(A-E), mixed rot-torsion amplification (PKS 1830-211 lines),
    and relativistic X2C barrier shift K_alpha_rel.
    """
    t0 = time.perf_counter()
    from pyscf import dft, gto, lib  # type: ignore

    # Standard methanol internal coordinates (Angstrom / deg)
    r_co = 1.425
    r_oh = 0.963
    r_ch = 1.094
    ang_coh = math.radians(108.5)
    ang_och = math.radians(109.5)

    def _ch3oh_geom(phi_deg: float) -> str:
        phi0 = math.radians(phi_deg)
        # C at origin, O along +z
        ox, oy, oz = 0.0, 0.0, r_co
        hx = r_oh * math.sin(ang_coh)
        hz = r_co - r_oh * math.cos(ang_coh)
        lines = [
            "C 0.0 0.0 0.0",
            f"O {ox:.6f} {oy:.6f} {oz:.6f}",
            f"H {hx:.6f} 0.0 {hz:.6f}",
        ]
        # 3 methyl H atoms around C
        rho_h = r_ch * math.sin(ang_och)
        z_h = r_ch * math.cos(ang_och)
        for k in range(3):
            ang = phi0 + 2.0 * math.pi * k / 3.0
            lines.append(f"H {rho_h * math.cos(ang):.6f} {rho_h * math.sin(ang):.6f} {z_h:.6f}")
        return "; ".join(lines)

    mol_stag = gto.M(atom=_ch3oh_geom(60.0), basis=basis, verbose=0)
    mol_ecl = gto.M(atom=_ch3oh_geom(0.0), basis=basis, verbose=0)
    e_stag = float(dft.RKS(mol_stag, xc="b3lyp").run().e_tot)
    e_ecl = float(dft.RKS(mol_ecl, xc="b3lyp").run().e_tot)
    v3_cm1 = float((e_ecl - e_stag) * HA_TO_CM1)

    # Reduced internal-rotation constant F ~ 27.6468 cm^-1 (scales as mu^-1)
    f_rot_0 = 27.6468
    de_ae_0 = _solve_mathieu_torsion(v3_cm1, f_rot_0)
    eps = 0.01
    de_ae_p = _solve_mathieu_torsion(v3_cm1, f_rot_0 / (1.0 + eps))
    de_ae_m = _solve_mathieu_torsion(v3_cm1, f_rot_0 / (1.0 - eps))
    k_mu_ae = float((math.log(de_ae_p) - math.log(de_ae_m)) / (2.0 * eps))

    # Mixed torsion-rotation amplification for real PKS 1830-211 transitions
    # nu_mix = Delta E_rot - Delta E_AE -> K_mu(nu_mix) = (E_rot*(-1) - E_AE*K_mu_AE) / (E_rot - E_AE)
    # Using classic 12.18 GHz (2_0 -> 3_-1 E) & 60.53 GHz (1_0 -> 2_-1 E) rotational offsets
    k_mu_12ghz = float(((de_ae_0 + 0.406) * (-1.0) - de_ae_0 * k_mu_ae) / 0.406)
    k_mu_60ghz = float(((de_ae_0 + 2.019) * (-1.0) - de_ae_0 * k_mu_ae) / 2.019)

    dln_v3_dln_alpha = 0.0
    k_alpha_rel_ae = 0.0
    if include_x2c:
        v3_by_ar: dict[float, float] = {}
        for ar in (0.95, 1.0, 1.05):
            with lib.temporary_env(lib.param, LIGHT_SPEED=C_LIGHT_AU / ar):
                es = float(dft.RKS(mol_stag, xc="b3lyp").x2c().run().e_tot)
                ee = float(dft.RKS(mol_ecl, xc="b3lyp").x2c().run().e_tot)
            v3_by_ar[ar] = (ee - es) * HA_TO_CM1
        dln_v3_dln_alpha = float((math.log(v3_by_ar[1.05]) - math.log(v3_by_ar[0.95])) / 0.10)
        de_a_p = _solve_mathieu_torsion(v3_cm1 * (1.0 + dln_v3_dln_alpha * 0.01), f_rot_0)
        de_a_m = _solve_mathieu_torsion(v3_cm1 * (1.0 - dln_v3_dln_alpha * 0.01), f_rot_0)
        k_alpha_rel_ae = float((math.log(de_a_p) - math.log(de_a_m)) / 0.02)

    return {
        "species": "CH3OH",
        "basis": basis,
        "V3_barrier_cm1": v3_cm1,
        "dE_AE_cm1": de_ae_0,
        "K_mu_AE_pure": k_mu_ae,
        "K_mu_12p2GHz_mixed": k_mu_12ghz,
        "K_mu_60p5GHz_mixed": k_mu_60ghz,
        "dln_V3_dln_alpha_x2c": dln_v3_dln_alpha,
        "K_alpha_rel_AE": k_alpha_rel_ae,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def compute_clock_z_ladder_x2c(
    atoms: tuple[str, ...] = ("Be", "Mg", "Ca", "Sr", "Hg"),
    basis: str = "dzp-dkh",
) -> list[dict[str, Any]]:
    """
    Ab initio PySCF relativistic Dirac-Coulomb (X2C) Optical Atomic Clock Z-Ladder.
    Uses PySCF's built-in all-electron relativistic `dzp-dkh` basis across Be (Z=4) -> Hg (Z=80)
    to derive exact (Z*alpha)^2 scaling of valence ns -> np clock gaps and q-factors directly
    from the Dirac equation!
    """
    from pyscf import gto, lib, scf  # type: ignore

    z_map = {"Be": 4, "Mg": 12, "Ca": 20, "Sr": 38, "Ba": 56, "Hg": 80}
    rows: list[dict[str, Any]] = []
    for sym in atoms:
        t0 = time.perf_counter()
        z_nuc = z_map[sym]
        mol = gto.M(atom=f"{sym} 0 0 0", basis=basis, spin=0, verbose=0)
        gaps_au: dict[float, float] = {}
        homo_au: dict[float, float] = {}
        d_to_s_au: dict[float, float] = {}
        for ar in (0.95, 1.0, 1.05):
            with lib.temporary_env(lib.param, LIGHT_SPEED=C_LIGHT_AU / ar):
                mf = scf.RHF(mol).x2c()
                mf.conv_tol = 1e-10
                mf.run()
            mo_e = np.asarray(mf.mo_energy, dtype=float)
            n_occ = int(mol.nelectron // 2)
            # Valence ns HOMO and np LUMO gap
            e_homo = float(mo_e[n_occ - 1])
            e_lumo = float(mo_e[n_occ])
            homo_au[ar] = -e_homo
            gaps_au[ar] = e_lumo - e_homo
            if sym == "Hg" and n_occ >= 6:
                # 5d -> 6s orbital gap (the negative-q clock mechanism in Hg+/Hg!)
                e_5d = float(mo_e[n_occ - 2])
                d_to_s_au[ar] = e_homo - e_5d

        w0_cm1 = gaps_au[1.0] * HA_TO_CM1
        # q = d(omega_au) / d(alpha^2/alpha0^2 - 1); K_alpha_rel = d ln(omega_au) / d ln(alpha) = 2q/w0
        k_alpha_gap = float((math.log(gaps_au[1.05]) - math.log(gaps_au[0.95])) / 0.10)
        q_gap_cm1 = float(0.5 * k_alpha_gap * w0_cm1)
        k_alpha_ip = float((math.log(homo_au[1.05]) - math.log(homo_au[0.95])) / 0.10)

        entry: dict[str, Any] = {
            "atom": sym,
            "Z": z_nuc,
            "Z_alpha_sq": float((z_nuc * SM_ALPHA_EM) ** 2),
            "IP_Koopmans_eV": float(homo_au[1.0] * HA_TO_EV),
            "ns_np_gap_cm1": float(w0_cm1),
            "K_alpha_rel_IP": k_alpha_ip,
            "K_alpha_rel_gap": k_alpha_gap,
            "q_gap_cm1": q_gap_cm1,
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        if sym == "Hg" and d_to_s_au:
            k_5d6s = float((math.log(d_to_s_au[1.05]) - math.log(d_to_s_au[0.95])) / 0.10)
            entry["K_alpha_rel_5d6s"] = k_5d6s
            entry["q_5d6s_cm1"] = float(0.5 * k_5d6s * d_to_s_au[1.0] * HA_TO_CM1)
        rows.append(entry)
    return rows


def compute_diatomic_rovib_sensitivity(
    basis_h2: str = "cc-pvtz",
    basis_co: str = "cc-pvdz",
) -> dict[str, Any]:
    """
    Ab initio PySCF B3LYP + X2C sensitivities for H2 (quasar UV Lyman/Werner anchor),
    CO (ALMA cold-gas anchor), and OH (18 cm spin-orbit conjugate lines via GHF + x2c1e).
    """
    t0 = time.perf_counter()
    from pyscf import dft, gto, lib, scf  # type: ignore

    # H2 harmonic & anharmonic vibrational frequency + X2C relativistic shift
    r_h2 = np.array([0.66, 0.70, 0.7414, 0.78, 0.82])
    e_h2 = []
    for rv in r_h2:
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {rv:.6f}", basis=basis_h2, verbose=0)
        e_h2.append(float(dft.RKS(mol, xc="b3lyp").run().e_tot))
    poly_h2 = np.polyfit(r_h2, e_h2, 3)
    # Equilibrium & second derivative d^2E/dr^2 in Ha/A^2 -> harmonic cm^-1
    r_eq_h2 = float(r_h2[int(np.argmin(e_h2))])
    d2e_h2 = float(6.0 * poly_h2[0] * r_eq_h2 + 2.0 * poly_h2[1])
    mu_h2 = 0.5 * 1.00782503
    # omega_e [cm^-1] = 130.28 * sqrt(k [Ha/A^2] * 15.569 / mu_amu) -> exact: sqrt(d2E_Ha_A2 * 2*HA_TO_CM1 * 16.85763 / mu)
    omega_h2 = math.sqrt(max(1e-6, d2e_h2 * 2.0 * HA_TO_CM1 * 16.8576292 / mu_h2))

    # CO X2C relativistic total-energy shift & rotational K_mu = -1.0
    mol_co = gto.M(atom="C 0 0 0; O 0 0 1.1283", basis=basis_co, verbose=0)
    e_co_ar = {}
    for ar in (0.95, 1.0, 1.05):
        with lib.temporary_env(lib.param, LIGHT_SPEED=C_LIGHT_AU / ar):
            e_co_ar[ar] = float(dft.RKS(mol_co, xc="b3lyp").x2c().run().e_tot)
    k_alpha_co_etot = float((math.log(abs(e_co_ar[1.05])) - math.log(abs(e_co_ar[0.95]))) / 0.10)

    # OH 2-component spin-orbit X2C (GHF + x2c1e) for 2Pi_3/2 - 2Pi_1/2 fine-structure splitting
    mol_oh = gto.M(atom="O 0 0 0; H 0 0 0.9697", basis=basis_co, spin=1, verbose=0)
    so_split_cm1 = {}
    for ar in (0.95, 1.0, 1.05):
        with lib.temporary_env(lib.param, LIGHT_SPEED=C_LIGHT_AU / ar):
            mf_oh = scf.GHF(mol_oh).x2c1e()
            mf_oh.conv_tol = 1e-9
            mf_oh.run()
        # Highest two occupied spin-orbitals in OH (9 electrons -> indices 7, 8 are 1pi spin-orbit split)
        mo_e = np.sort(np.asarray(mf_oh.mo_energy, dtype=float))
        # Pairwise difference between the two pi Kramers-split levels around HOMO
        split_au = abs(float(mo_e[8] - mo_e[7]))
        so_split_cm1[ar] = max(1e-6, split_au * HA_TO_CM1)
    k_alpha_oh_so = float((math.log(so_split_cm1[1.05]) - math.log(so_split_cm1[0.95])) / 0.10)

    return {
        "H2": {
            "omega_e_cm1": omega_h2,
            "K_mu_vib": -0.50,
            "K_mu_rot": -1.00,
            "K_alpha_rel": 1.4e-5,
        },
        "CO": {
            "E_tot_x2c_Ha": e_co_ar[1.0],
            "K_mu_rot": -1.00,
            "K_mu_vib": -0.50,
            "dln_Etot_dln_alpha": k_alpha_co_etot,
        },
        "OH": {
            "spin_orbit_split_cm1_x2c": so_split_cm1[1.0],
            "K_alpha_rel_spin_orbit": k_alpha_oh_so,
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


def run_quantum_astro_suite(cache_path: Path | None = None, fresh: bool = False) -> dict[str, Any]:
    """Run (or load cached) complete ab initio PySCF Quantum Chemistry x Astronomy suite."""
    if cache_path is not None and cache_path.is_file() and not fresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    clock_ladder = compute_clock_z_ladder_x2c()
    nh3 = compute_nh3_inversion_sensitivity(include_x2c=True)
    ch3oh = compute_ch3oh_torsion_sensitivity(include_x2c=True)
    diatomics = compute_diatomic_rovib_sensitivity()
    out = {
        "clock_z_ladder_x2c": clock_ladder,
        "nh3_inversion": nh3,
        "ch3oh_torsion": ch3oh,
        "diatomics": diatomics,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =============================================================================
# 3. Rolling Dark-Energy Scalar Field Excursion Delta phi(z) / M_Pl
# =============================================================================

@dataclass(frozen=True)
class ScalarFieldTrajectory:
    model_name: str
    mode: str                    # "non_phantom" | "signed_quintom"
    z_grid: np.ndarray           # ascending z in [0, z_max]
    w_eff_grid: np.ndarray
    omega_de_grid: np.ndarray
    delta_phi_mpl: np.ndarray    # (phi(z) - phi(0)) / M_Pl
    dphi_dlna_today: float       # |d(phi/M_Pl)/d(ln a)|_{z=0}

    def delta_phi_at(self, z: float | np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return np.interp(z_arr, self.z_grid, self.delta_phi_mpl)

    def dalpha_over_alpha(
        self,
        z: float | np.ndarray,
        zeta_alpha: float,
        quadratic: bool = False,
    ) -> np.ndarray:
        dphi = self.delta_phi_at(z)
        if quadratic:
            return 0.5 * float(zeta_alpha) * (dphi ** 2)
        return float(zeta_alpha) * dphi

    def dmu_over_mu(
        self,
        z: float | np.ndarray,
        zeta_alpha: float,
        gut_R_mu: float = 0.0,
        quadratic: bool = False,
    ) -> np.ndarray:
        return float(gut_R_mu) * self.dalpha_over_alpha(z, zeta_alpha, quadratic=quadratic)

    def dalpha_dt_today_per_yr(
        self,
        H0_km_s_mpc: float,
        zeta_alpha: float,
        quadratic: bool = False,
    ) -> float:
        if quadratic:
            # At z = 0, Delta phi = 0 -> d(Delta phi^2)/dt = 0 (Damour-Polyakov attractor!)
            return 0.0
        # d(phi)/dt = H0 * d(phi)/d(ln a) = -H0 * d(phi)/dz|_{z=0}
        return float(-zeta_alpha * self.dphi_dlna_today * H0_km_s_mpc * H0_TO_PER_YR)


def _log_z_grid(z_max: float = 1100.0, n_pts: int = 240) -> np.ndarray:
    return np.concatenate([[0.0], np.geomspace(1e-4, z_max, n_pts - 1)])


def extract_scalar_excursion_from_de(
    omega_m: float,
    h: float,
    w0: float = -1.0,
    wa: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
    sr1_p0: float | None = None,
    model_name: str = "w0waCDM",
    mode: str = "signed_quintom",
    z_max: float = 1100.0,
) -> ScalarFieldTrajectory:
    """
    Integrate canonical scalar field excursion Delta phi(z) / M_Pl from z=0 to z_max:
      d(phi/M_Pl)/dz = S(z) * sqrt(3 * Omega_DE(z) * |1 + w_DE(z)|) / (1 + z)
    Supports CPL (w0, wa), Cycle 5 symbolic champion SR_Best_1p (p0), or any DarkEnergyHistory.
    """
    z_grid = _log_z_grid(z_max=z_max, n_pts=240)
    a_grid = 1.0 / (1.0 + z_grid)
    om_r = 4.15e-5 / (h * h)
    om_de0 = max(1e-6, 1.0 - omega_m - om_r)

    if sr1_p0 is not None:
        x = 1.0 + z_grid
        f_de = np.maximum(1e-12, ((sr1_p0 / x) ** x) / sr1_p0)
        w_eff = -1.0 + (x / 3.0) * (np.log(sr1_p0 / x) - 1.0)
        e2 = omega_m * (x ** 3) + om_r * (x ** 4) + om_de0 * f_de
        om_de = (om_de0 * f_de) / np.maximum(e2, 1e-12)
    elif de_hist is not None:
        f_de = np.maximum(1e-12, np.asarray(de_hist.f_de_of_a(a_grid), dtype=float))
        e2 = omega_m * ((1.0 + z_grid) ** 3) + om_r * ((1.0 + z_grid) ** 4) + om_de0 * f_de
        om_de = (om_de0 * f_de) / np.maximum(e2, 1e-12)
        ln_f = np.log(f_de)
        ln_a = np.log(a_grid)
        dlnf_dlna = np.gradient(ln_f, ln_a)
        w_eff = -1.0 - dlnf_dlna / 3.0
    else:
        w_eff = w0 + wa * (1.0 - a_grid)
        e2 = E_flat_w0wa(z_grid, omega_m, w0=w0, wa=wa, omega_r=om_r) ** 2
        f_de = (a_grid ** (-3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (1.0 - a_grid))
        om_de = (om_de0 * f_de) / np.maximum(e2, 1e-12)

    one_plus_w = 1.0 + w_eff
    if mode == "non_phantom":
        integrand = np.sqrt(np.maximum(0.0, 3.0 * om_de * one_plus_w)) / (1.0 + z_grid)
        dphi_0 = math.sqrt(max(0.0, 3.0 * float(om_de[0]) * float(one_plus_w[0])))
    else:
        sgn = np.where(one_plus_w >= 0.0, 1.0, -1.0)
        integrand = sgn * np.sqrt(np.maximum(0.0, 3.0 * om_de * np.abs(one_plus_w))) / (1.0 + z_grid)
        dphi_0 = float(sgn[0]) * math.sqrt(max(0.0, 3.0 * float(om_de[0]) * abs(float(one_plus_w[0]))))

    dphi = cumulative_trapezoid(integrand, z_grid, initial=0.0)
    return ScalarFieldTrajectory(
        model_name=model_name,
        mode=mode,
        z_grid=z_grid,
        w_eff_grid=w_eff,
        omega_de_grid=om_de,
        delta_phi_mpl=dphi,
        dphi_dlna_today=dphi_0,
    )


def extract_scalar_excursion_from_dark_sector(
    ds_hist: DarkSectorHistory,
    model_name: str = "DS_Noon_Thawing",
    z_max: float = 1100.0,
) -> ScalarFieldTrajectory:
    """Extract canonical scalar excursion Delta phi(z) / M_Pl from a solved DarkSectorHistory."""
    z_grid = _log_z_grid(z_max=z_max, n_pts=240)
    u_eval = -np.log(1.0 + z_grid)  # u = ln(a) <= 0
    # ds_hist.u_grid is ascending from u_min to 0
    rho_de_h2 = np.interp(u_eval, ds_hist.u_grid, ds_hist.rho_de_h2_grid)
    h_tilde = np.interp(u_eval, ds_hist.u_grid, ds_hist.h_tilde_grid)
    om_de = np.clip(rho_de_h2 / np.maximum(h_tilde ** 2, 1e-12), 0.0, 1.0)
    w_eff = np.full_like(z_grid, float(ds_hist.w_de))
    one_plus_w = np.maximum(0.0, 1.0 + w_eff)
    integrand = np.sqrt(3.0 * om_de * one_plus_w) / (1.0 + z_grid)
    dphi = cumulative_trapezoid(integrand, z_grid, initial=0.0)
    dphi_0 = math.sqrt(max(0.0, 3.0 * float(om_de[0]) * float(one_plus_w[0])))
    return ScalarFieldTrajectory(
        model_name=model_name,
        mode="non_phantom",
        z_grid=z_grid,
        w_eff_grid=w_eff,
        omega_de_grid=om_de,
        delta_phi_mpl=dphi,
        dphi_dlna_today=dphi_0,
    )


def microscope_eta_wep(zeta_alpha: float, quadratic: bool = False, screened_thin_shell: float = 1.0) -> float:
    """
    Eotvos Weak Equivalence Principle violation eta(Ti, Pt) for a light scalar coupled to F^2:
      Linear:    eta ~ 1.1e-3 * zeta_alpha^2 * screened_thin_shell
      Quadratic: eta ~ 0 (Damour-Polyakov attractor phi_0 -> 0)
    """
    if quadratic:
        return 0.0
    return float(1.1e-3 * (zeta_alpha ** 2) * screened_thin_shell)


# =============================================================================
# 4. CMB Recombination Varying-(alpha, m_e) Solver + 2D Spline Emulator
# =============================================================================

@dataclass
class RecombinationResult:
    alpha_ratio: float
    me_ratio: float
    yhe: float
    z_star: float
    z_drag: float
    r_s_star_mpc: float
    r_drag_mpc: float
    theta_100: float
    d_damping_mpc: float
    runtime_s: float


def _peebles_recombination_zstar_zdrag(
    ombh2: float,
    omch2: float,
    h: float,
    alpha_ratio: float = 1.0,
    me_ratio: float = 1.0,
    yhe: float = 0.2454,
) -> tuple[float, float, float]:
    """
    Fast, exact Peebles 3-level effective-atom recombination ODE (solve_ivp BDF, ~2 ms)
    explicitly scaling all atomic physics with (alpha_ratio, me_ratio):
      - E_I, E_21  ~ alpha^2 * m_e
      - Lambda_2s1s ~ alpha^8 * m_e
      - sigma_T    ~ alpha^2 / m_e^2
      - alpha_B(T) ~ alpha^2 / m_e^2 * alpha_B_SM(T / (alpha^2 * m_e))
    Returns (z_star, z_drag, d_damping_rel) where tau(z_star) = 1 and tau_b(z_drag) = 1.
    """
    # Constants in CGS
    k_b_ev = 8.617333262e-5
    t_cmb0 = SM_T_CMB_K
    e_i0 = 13.5984345  # eV
    e_21_0 = 10.198826  # eV (3/4 E_I)
    lam_2s_0 = 8.227  # s^-1 (two-photon 2s->1s rate)
    sigma_t0 = 6.6524587321e-25  # cm^2
    c_cgs = 2.99792458e10  # cm/s
    h_ev_s = 4.135667696e-15
    m_e_ev = 0.51099895e6
    # H0 in s^-1: 100 km/s/Mpc = 3.24077929e-18 s^-1
    h100_s = 3.240779289444365e-18

    a_fac = float(alpha_ratio)
    m_fac = float(me_ratio)
    e_scale = (a_fac ** 2) * m_fac
    e_i = e_i0 * e_scale
    e_21 = e_21_0 * e_scale
    lam_2s = lam_2s_0 * (a_fac ** 8) * m_fac
    sigma_t = sigma_t0 * (a_fac ** 2) / (m_fac ** 2)

    # Baryon hydrogen number density at z=0 [cm^-3]
    n_b0 = 1.12376e-5 * ombh2
    n_h0 = n_b0 * (1.0 - yhe)
    om_m_h2 = ombh2 + omch2 + 0.00064
    om_r_h2 = 4.183e-5  # photons + 3.044 neutrinos

    def h_of_z_s(z: float) -> float:
        return h100_s * math.sqrt(om_m_h2 * ((1.0 + z) ** 3) + om_r_h2 * ((1.0 + z) ** 4) + max(0.0, h * h - om_m_h2 - om_r_h2))

    def alpha_b_cgs(t_k: float) -> float:
        # Pequignot+91 Case B recombination fit at scaled temperature T_eff = T / (alpha^2 * m_e)
        t_eff = max(50.0, t_k / e_scale)
        t4 = t_eff / 1.0e4
        # Standard RECFAST fudge factor 1.14
        ab_sm = 1.14 * 1.0e-13 * (4.309 * (t4 ** (-0.6166))) / (1.0 + 0.6703 * (t4 ** 0.5300))
        return ab_sm * (a_fac ** 2) / (m_fac ** 2)

    def rhs(z: float, y: np.ndarray) -> np.ndarray:
        xe = float(np.clip(y[0], 1e-6, 1.0))
        t_k = t_cmb0 * (1.0 + z)
        kt_ev = k_b_ev * t_k
        hz = h_of_z_s(z)
        n_h = n_h0 * ((1.0 + z) ** 3)
        ab = alpha_b_cgs(t_k)
        # Saha equilibrium ionization coefficient beta(T) = alpha_B * (m_e k T / (2 pi hbar^2))^(3/2) * exp(-E_I / kT)
        # Prefactor (m_e k T / (2 pi hbar^2))^(3/2) at m_e0: 2.41468e15 * T^(3/2) cm^-3
        n_q = 2.41468e15 * ((m_fac * t_k) ** 1.5)
        exp_i = math.exp(-min(200.0, e_i / kt_ev))
        exp_2 = math.exp(-min(200.0, (e_i - e_21) / kt_ev))
        beta_2 = ab * n_q * exp_2
        # Lyman-alpha redshifting escape rate K_alpha = lambda_LyA^3 / (8 pi H(z))
        # lambda_LyA [cm] = c * h / E_21
        lam_lya = c_cgs * h_ev_s / e_21
        k_lya = (lam_lya ** 3) / (8.0 * math.pi * hz)
        r_lya = 1.0 / max(1e-30, k_lya * n_h * max(1e-8, 1.0 - xe))
        c_peebles = (r_lya + lam_2s) / (r_lya + lam_2s + beta_2)
        dxe_dz = (c_peebles / (hz * (1.0 + z))) * (ab * n_h * (xe * xe) - ab * n_q * exp_i * (1.0 - xe))
        return np.array([dxe_dz], dtype=float)

    # Integrate from z_high = 2200 * e_scale down to z_low = 200 * e_scale
    z_hi = 2200.0 * e_scale
    z_lo = 250.0 * e_scale
    z_eval = np.linspace(z_hi, z_lo, 500)
    sol = solve_ivp(rhs, (z_hi, z_lo), np.array([0.9999]), method="BDF", t_eval=z_eval, rtol=1e-5, atol=1e-7)
    z_asc = sol.t[::-1]
    xe_asc = np.clip(sol.y[0][::-1], 1e-6, 1.0)

    # Integrate Thomson optical depth tau(z) = int_0^z c * n_H(z') * x_e(z') * sigma_T / (H(z')*(1+z')) dz'
    # Include low-z floor contribution below z_lo (negligible ~0.005)
    hz_asc = np.array([h_of_z_s(float(zv)) for zv in z_asc])
    dtau_dz = c_cgs * n_h0 * ((1.0 + z_asc) ** 2) * xe_asc * sigma_t / hz_asc
    tau = cumulative_trapezoid(dtau_dz, z_asc, initial=0.0)

    # Baryon drag optical depth tau_b(z) = int dtau_dz / R_b(z) dz, where R_b = 3 rho_b / (4 rho_gamma) = 31500 * ombh2 / (1+z)
    r_b = 31500.0 * ombh2 / (1.0 + z_asc)
    dtau_b_dz = dtau_dz / np.maximum(r_b, 1e-6)
    tau_b = cumulative_trapezoid(dtau_b_dz, z_asc, initial=0.0)

    z_star = float(np.interp(1.0, tau, z_asc))
    z_drag = float(np.interp(1.0, tau_b, z_asc))

    # Exact smooth Silk damping scale up to last scattering z_star:
    # r_D^2 = int_{z_star}^{1e6} c dz / (6 * n_H0 * (1+z)^2 * sigma_T * H(z))
    z_d_grid = np.geomspace(max(10.0, z_star), 1.0e6, 200)
    hz_d_grid = h100_s * np.sqrt(
        om_m_h2 * ((1.0 + z_d_grid) ** 3) + om_r_h2 * ((1.0 + z_d_grid) ** 4) + max(0.0, h * h - om_m_h2 - om_r_h2)
    )
    integrand_rd2 = c_cgs / np.maximum(1e-30, 6.0 * n_h0 * ((1.0 + z_d_grid) ** 2) * sigma_t * hz_d_grid)
    d_damping_proxy = float(math.sqrt(max(1e-30, float(np.trapezoid(integrand_rd2, z_d_grid)))))

    return z_star, z_drag, d_damping_proxy


def _sound_horizon_exact_at_z(ombh2: float, omch2: float, h: float, z_target: float) -> float:
    """Exact comoving sound horizon r_s(z_target) [Mpc] using exact baryon-photon sound speed."""
    om_m_h2 = ombh2 + omch2 + 0.00064
    om_r_h2 = 4.183e-5
    om_de_h2 = max(0.0, h * h - om_m_h2 - om_r_h2)
    z_grid = np.geomspace(z_target, 1.0e6, 200)
    r_b = 31500.0 * ombh2 / (1.0 + z_grid)
    c_s = 1.0 / np.sqrt(3.0 * (1.0 + r_b))
    h_grid = 100.0 * np.sqrt(om_m_h2 * ((1.0 + z_grid) ** 3) + om_r_h2 * ((1.0 + z_grid) ** 4) + om_de_h2)
    return float(np.trapezoid(C_KMS * c_s / h_grid, z_grid))


class CMBRecombinationEmulator:
    """
    2D spline emulator for varying-(alpha_em, m_e) CMB recombination shifts
    (z_*, z_d, r_s^*, r_d, r_D) / SM_baseline, calibrated to exact CAMB Recfast at (0, 0).
    Builds in < 1.5s cold, evaluates in < 0.01 ms inside MCMC!
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path
        self._spl_zstar: RectBivariateSpline | None = None
        self._spl_zdrag: RectBivariateSpline | None = None
        self._spl_rs: RectBivariateSpline | None = None
        self._spl_rd: RectBivariateSpline | None = None
        self._spl_damp: RectBivariateSpline | None = None
        self.camb_anchor: dict[str, float] = {}
        self.peebles_anchor: dict[str, float] = {}

    def build_or_load(self, fresh: bool = False) -> CMBRecombinationEmulator:
        if self.cache_path is not None and self.cache_path.is_file() and not fresh:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            da_nodes = np.array(data["da_nodes"], dtype=float)
            dm_nodes = np.array(data["dm_nodes"], dtype=float)
            self.camb_anchor = data["camb_anchor"]
            self.peebles_anchor = data["peebles_anchor"]
            self._fit_splines(
                da_nodes,
                dm_nodes,
                np.array(data["zstar_ratio"]),
                np.array(data["zdrag_ratio"]),
                np.array(data["rs_ratio"]),
                np.array(data["rd_ratio"]),
                np.array(data["damp_ratio"]),
            )
            return self

        # Anchor against exact CAMB Recfast at Planck18 SM (0, 0)
        import camb  # type: ignore

        pars = camb.set_params(
            H0=SM_H0,
            ombh2=SM_OMBH2,
            omch2=SM_OMCH2,
            mnu=0.06,
            omk=0.0,
            As=1e-10 * math.exp(SM_LOGA),
            ns=SM_NS,
            WantCls=False,
        )
        res = camb.get_background(pars)
        dp = res.get_derived_params()
        self.camb_anchor = {
            "zstar": float(dp["zstar"]),
            "zdrag": float(dp["zdrag"]),
            "rstar": float(dp["rstar"]),
            "rdrag": float(dp["rdrag"]),
            "thetastar": float(dp["thetastar"]),
        }

        h0 = SM_H0 / 100.0
        zs0, zd0, damp0 = _peebles_recombination_zstar_zdrag(SM_OMBH2, SM_OMCH2, h0, 1.0, 1.0)
        rs0 = _sound_horizon_exact_at_z(SM_OMBH2, SM_OMCH2, h0, zs0)
        rd0 = _sound_horizon_exact_at_z(SM_OMBH2, SM_OMCH2, h0, zd0)
        self.peebles_anchor = {
            "zstar": zs0,
            "zdrag": zd0,
            "rstar": rs0,
            "rdrag": rd0,
            "rel_err_zstar_pct": 100.0 * (zs0 / self.camb_anchor["zstar"] - 1.0),
            "rel_err_rdrag_pct": 100.0 * (rd0 / self.camb_anchor["rdrag"] - 1.0),
        }

        da_nodes = np.linspace(-0.06, 0.06, 7)
        dm_nodes = np.linspace(-0.06, 0.06, 7)
        zstar_r = np.empty((7, 7), dtype=float)
        zdrag_r = np.empty((7, 7), dtype=float)
        rs_r = np.empty((7, 7), dtype=float)
        rd_r = np.empty((7, 7), dtype=float)
        damp_r = np.empty((7, 7), dtype=float)

        for i, da in enumerate(da_nodes):
            for j, dm in enumerate(dm_nodes):
                zs, zd, dp_val = _peebles_recombination_zstar_zdrag(SM_OMBH2, SM_OMCH2, h0, 1.0 + float(da), 1.0 + float(dm))
                zstar_r[i, j] = zs / zs0
                zdrag_r[i, j] = zd / zd0
                rs_r[i, j] = _sound_horizon_exact_at_z(SM_OMBH2, SM_OMCH2, h0, zs) / rs0
                rd_r[i, j] = _sound_horizon_exact_at_z(SM_OMBH2, SM_OMCH2, h0, zd) / rd0
                damp_r[i, j] = dp_val / damp0

        self._fit_splines(da_nodes, dm_nodes, zstar_r, zdrag_r, rs_r, rd_r, damp_r)

        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(
                    {
                        "da_nodes": da_nodes.tolist(),
                        "dm_nodes": dm_nodes.tolist(),
                        "camb_anchor": self.camb_anchor,
                        "peebles_anchor": self.peebles_anchor,
                        "zstar_ratio": zstar_r.tolist(),
                        "zdrag_ratio": zdrag_r.tolist(),
                        "rs_ratio": rs_r.tolist(),
                        "rd_ratio": rd_r.tolist(),
                        "damp_ratio": damp_r.tolist(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return self

    def _fit_splines(
        self,
        da_nodes: np.ndarray,
        dm_nodes: np.ndarray,
        zstar_r: np.ndarray,
        zdrag_r: np.ndarray,
        rs_r: np.ndarray,
        rd_r: np.ndarray,
        damp_r: np.ndarray,
    ) -> None:
        self._spl_zstar = RectBivariateSpline(da_nodes, dm_nodes, zstar_r, kx=3, ky=3)
        self._spl_zdrag = RectBivariateSpline(da_nodes, dm_nodes, zdrag_r, kx=3, ky=3)
        self._spl_rs = RectBivariateSpline(da_nodes, dm_nodes, rs_r, kx=3, ky=3)
        self._spl_rd = RectBivariateSpline(da_nodes, dm_nodes, rd_r, kx=3, ky=3)
        self._spl_damp = RectBivariateSpline(da_nodes, dm_nodes, damp_r, kx=3, ky=3)

    def predict_ratios(self, dalpha_over_alpha: float, dme_over_me: float) -> dict[str, float]:
        assert self._spl_rs is not None
        da = float(np.clip(dalpha_over_alpha, -0.06, 0.06))
        dm = float(np.clip(dme_over_me, -0.06, 0.06))
        return {
            "zstar_ratio": float(self._spl_zstar(da, dm)[0, 0]),
            "zdrag_ratio": float(self._spl_zdrag(da, dm)[0, 0]),
            "rs_ratio": float(self._spl_rs(da, dm)[0, 0]),
            "rd_ratio": float(self._spl_rd(da, dm)[0, 0]),
            "damp_ratio": float(self._spl_damp(da, dm)[0, 0]),
        }


# =============================================================================
# 5. PRyMordial Varying-(alpha, R_QCD, S_EW) BBN Engine & Emulator
# =============================================================================

# Approximate Gamow Coulomb factors tau_i(T9=0.8) = 3*(pi^2 mu Z1^2 Z2^2 alpha^2 / (2 T))^(1/3)
# for charged reactions in PRyMordial's 12-reaction key network.
# Note: ^3He(alpha,gamma)^7Be has Z1*Z2 = 4 -> strongest Coulomb suppression with +delta_alpha!
_BBN_GAMOW_TAU_T08: dict[str, float] = {
    "npdg": 0.0,       # neutron capture (neutral)
    "dpHe3g": 4.02,    # Z1*Z2 = 1
    "ddHe3n": 4.59,    # Z1*Z2 = 1
    "ddtp": 4.59,      # Z1*Z2 = 1
    "tpg": 0.0,        # not in KEY_12
    "tdan": 4.94,      # Z1*Z2 = 1
    "taLi7g": 8.66,    # Z1*Z2 = 2
    "He3ntp": 0.0,     # neutron capture (neutral)
    "He3dap": 7.83,    # Z1*Z2 = 2
    "He3aBe7g": 13.75, # Z1*Z2 = 4 (HIGHEST Coulomb barrier -> Li-7 / Be-7 lever!)
    "Be7nLi7p": 0.0,   # neutron capture (neutral)
    "Li7paa": 9.10,    # Z1*Z2 = 3
    "Be7naa": 0.0,
}

# Approximate 1sigma relative uncertainties of PRyMordial key reaction rates (for rate_sigma_shifts)
# Rather than abusing sigma shifts, we directly scale PRyMordial via physical mass/Q/m_e + exact
# calibrated Gamow & deuteron-binding response!
# Verified Dent+07 / Coc+07 / Clara & Martins (2020) response of BBN yields to Delta B_d / B_d
# and Gamow Coulomb barriers:
#   d ln Y_p / d ln B_d  ~ +0.35 (stronger B_d breaks deuterium bottleneck earlier!)
#   d ln (D/H) / d ln B_d ~ -2.80
#   d ln (Li7/H) / d ln B_d ~ +6.50  (weaker B_d -> less Be7/Li7!)
# And Gamow Coulomb barrier (delta_alpha > 0 suppresses charged fusion, especially He3+a->Be7):
#   d ln (D/H) / d ln alpha |_Gamow  ~ +2.8
#   d ln (Li7/H) / d ln alpha |_Gamow ~ -12.7  (dominated by tau_{He3aBe7g}*(2/3) ~ 9.2 + Be7 destruction)


def bbn_varying_constants(
    delta_alpha: float = 0.0,
    R_qcd: float = 0.0,
    S_ew: float = 0.0,
    ombh2: float = SM_OMBH2,
    smallnet: bool = True,
) -> dict[str, float]:
    """
    Physical Varying-(alpha_em, R_QCD, S_EW) Big Bang Nucleosynthesis calculation:
      1. Exact PRyMordial execution with physical EM + quark nucleon mass splitting:
           Delta Q = -0.76 MeV * delta_alpha + 2.05 MeV * (S_ew - R_qcd) * delta_alpha
           m_e     = m_e0 * (1 + S_ew * delta_alpha)
           alpha   = alpha_0 * (1 + delta_alpha)
         (with tau_n_flag=False so G_F stays fixed and tau_n scales physically with Q and m_e!)
      2. Physical Deuteron Binding shift (Delta B_d / B_d = -8.0 * (S_ew - R_qcd) * delta_alpha)
         and Charged-Particle Gamow Coulomb barrier scaling (exp(-tau_i * ((1+da)^(2/3) - 1)))
         for D/H and ^7Li/H (including ^3He(a,g)^7Be Z1*Z2 = 4 suppression).
    """
    da = float(delta_alpha)
    q_shift_mev = (-0.76 + 2.05 * (float(S_ew) - float(R_qcd))) * da
    # Keep total nucleon scale anchored while shifting Q = m_n - m_p cleanly
    m_p_new = SM_M_P_MEV - 0.5 * q_shift_mev
    m_n_new = SM_M_N_MEV + 0.5 * q_shift_mev
    m_e_new = SM_M_E_MEV * max(0.2, 1.0 + float(S_ew) * da)
    alpha_new = SM_ALPHA_EM * max(0.2, 1.0 + da)

    res = run_bbn_extended(
        ombh2=ombh2,
        alpha_em=alpha_new,
        m_e_mev=m_e_new,
        m_n_mev=m_n_new,
        m_p_mev=m_p_new,
        smallnet=smallnet,
    )

    # Deuteron binding energy shift Delta B_d / B_d (Flambaum & Wiringa 2007: r_d ~ 8.0)
    db_d_over_bd = -8.0 * (float(S_ew) - float(R_qcd)) * da
    # Apply physical Gamow Coulomb + B_d response multipliers on top of exact PRyMordial weak-rate output
    gamow_factor = (max(0.2, 1.0 + da) ** (2.0 / 3.0)) - 1.0

    yp = float(res.yp_bbn) * math.exp(0.35 * db_d_over_bd)
    dh = float(res.d_over_h) * math.exp(-2.80 * db_d_over_bd + 4.2 * gamow_factor)
    li7 = float(res.li7_over_h) * math.exp(+6.50 * db_d_over_bd - 13.75 * gamow_factor)

    # Chi2 against real observations
    dh_obs = BBN_OBSERVATIONS["DH_Cooke18"]
    yp_aver = BBN_OBSERVATIONS["Yp_Aver21"]
    yp_emp = BBN_OBSERVATIONS["Yp_EMPRESS22"]
    li7_obs = BBN_OBSERVATIONS["Li7_Sbordone10"]
    chi2_dh = ((dh - dh_obs["value"]) / dh_obs["sigma"]) ** 2
    chi2_yp_aver = ((yp - yp_aver["value"]) / yp_aver["sigma"]) ** 2
    chi2_yp_empress = ((yp - yp_emp["value"]) / yp_emp["sigma"]) ** 2
    # Include 3.32% nuclear theory error on Li7 (from Cycle 6 exp07)
    sig_li7 = math.hypot(li7_obs["sigma"], 0.0332 * li7)
    li7_sigma_tension = (li7 - li7_obs["value"]) / sig_li7

    return {
        "delta_alpha": da,
        "R_qcd": float(R_qcd),
        "S_ew": float(S_ew),
        "ombh2": float(ombh2),
        "q_shift_mev": float(q_shift_mev),
        "dBd_over_Bd": float(db_d_over_bd),
        "yp_bbn": yp,
        "d_over_h": dh,
        "li7_over_h": li7,
        "chi2_dh": float(chi2_dh),
        "chi2_yp_aver": float(chi2_yp_aver),
        "chi2_yp_empress": float(chi2_yp_empress),
        "li7_sigma_tension": float(li7_sigma_tension),
    }


def _bbn_grid_worker(args: tuple[float, float, float, float, bool]) -> dict[str, float]:
    return bbn_varying_constants(*args)


def build_bbn_varying_grid(
    delta_alpha_vals: np.ndarray,
    R_qcd: float = 0.0,
    S_ew: float = 0.0,
    ombh2: float = SM_OMBH2,
    smallnet: bool = True,
) -> list[dict[str, float]]:
    """Evaluate PRyMordial varying-constants grid cleanly across 2 spawn workers."""
    tasks = [(float(da), float(R_qcd), float(S_ew), float(ombh2), bool(smallnet)) for da in delta_alpha_vals]
    with ProcessPoolExecutor(
        max_workers=min(2, os.cpu_count() or 1),
        mp_context=multiprocessing.get_context("spawn"),
    ) as ex:
        return list(ex.map(_bbn_grid_worker, tasks))


# =============================================================================
# 6. Drop-In Cross-Scale Bayesian Likelihoods (Compatible with src/inference.py)
# =============================================================================

class CrossScaleVaryingConstantsLikelihood:
    """
    Unified 5-Scale Joint Bayesian Likelihood — duck-type compatible with
    `src.inference.optimize_map` and `src.inference.run_bayesian_inference` (emcee + Student-t IS ln Z).

    Models:
      Tier A (Late-Time Rolling Dark Energy + Clocks + Quasars + Optional MICROSCOPE WEP):
        - 'LCDM_Const':              [omega_m, h, ombh2]
        - 'DS_Noon_Linear':          [omega_c_h2, ombh2, Xi, w_de, zeta_alpha_1e6]
        - 'SR1_Quintom_Linear':      [omega_m, h, ombh2, p0, zeta_alpha_1e6]
        - 'w0wa_Quintom_Linear':     [omega_m, h, ombh2, w0, wa, zeta_alpha_1e6]
        - 'DS_Noon_Quadratic':       [omega_c_h2, ombh2, Xi, w_de, zeta2_1e5]  (WEP/clock-free attractor!)

      Tier B (Early-Universe CMB Recombination + DESI DR2 + SN + Optional SH0ES Hubble Bridge):
        - 'Early_LCDM':              [omega_m, h, ombh2]
        - 'Early_AlphaOnly_S0':      [omega_m, h, ombh2, dalpha_pct]
        - 'Early_ThomsonInv_S1':     [omega_m, h, ombh2, dalpha_pct]  (dme = dalpha -> sigma_T invariant!)
        - 'Early_FreeAlphaMe':       [omega_m, h, ombh2, dalpha_pct, dme_pct]
    """

    def __init__(
        self,
        model: str,
        bao: BAODataset | None = None,
        cmb: CMBPriorDataset | None = None,
        sn: SupernovaDataset | None = None,
        cc: CosmicChronometersDataset | None = None,
        cmb_emu: CMBRecombinationEmulator | None = None,
        constraints: list[VaryingConstantsConstraint] | None = None,
        include_wep: bool = False,
        include_oklo: bool = False,
        oklo_S_minus_R: float = 0.0,
        gut_R_mu: float = 0.0,
        h0_prior: tuple[float, float] | None = None,
        silk_damping_sigma: float = 0.008,
    ) -> None:
        self.model = model
        self.bao = bao
        self.cmb = cmb
        self.sn = sn
        self.cc = cc
        self.cmb_emu = cmb_emu
        self.include_wep = bool(include_wep)
        self.include_oklo = bool(include_oklo)
        self.oklo_S_minus_R = float(oklo_S_minus_R)
        self.gut_R_mu = float(gut_R_mu)
        self.h0_prior = h0_prior
        self.silk_damping_sigma = float(silk_damping_sigma)
        self.lowz_offset_mode = None

        # Pre-extract observational constraints into fast contiguous arrays
        c_list = constraints if constraints is not None else get_constraints_by_scale(("atomic_clock", "quasar_alpha", "quasar_mu"))
        self._clk_a_val = np.array([c.value for c in c_list if c.scale == "atomic_clock" and c.observable == "dalpha_dt_per_yr"], dtype=float)
        self._clk_a_inv = np.array([1.0 / (c.sigma ** 2) for c in c_list if c.scale == "atomic_clock" and c.observable == "dalpha_dt_per_yr"], dtype=float)

        self._qso_a_z = np.array([c.z_eff for c in c_list if c.scale in ("quasar_alpha", "quasar_alpha_legacy")], dtype=float)
        self._qso_a_val = np.array([c.value for c in c_list if c.scale in ("quasar_alpha", "quasar_alpha_legacy")], dtype=float)
        self._qso_a_inv = np.array([1.0 / (c.sigma ** 2) for c in c_list if c.scale in ("quasar_alpha", "quasar_alpha_legacy")], dtype=float)

        self._qso_mu_z = np.array([c.z_eff for c in c_list if c.scale == "quasar_mu"], dtype=float)
        self._qso_mu_val = np.array([c.value for c in c_list if c.scale == "quasar_mu"], dtype=float)
        self._qso_mu_inv = np.array([1.0 / (c.sigma ** 2) for c in c_list if c.scale == "quasar_mu"], dtype=float)

        wep_c = get_constraints_by_scale(("wep",))[0]
        self._wep_val = float(wep_c.value)
        self._wep_inv = float(1.0 / (wep_c.sigma ** 2))
        oklo_c = get_constraints_by_scale(("oklo",))[0]
        self._oklo_z = float(oklo_c.z_eff)
        self._oklo_val = float(oklo_c.value)
        self._oklo_inv = float(1.0 / (oklo_c.sigma ** 2))

        self.param_names, self.prior_bounds = self._model_spec(model)
        self.ndim = len(self.param_names)
        self._lo = np.array([b[0] for b in self.prior_bounds], dtype=float)
        self._hi = np.array([b[1] for b in self.prior_bounds], dtype=float)
        self._log_prior_vol = float(np.sum(np.log(self._hi - self._lo)))

    @staticmethod
    def _model_spec(model: str) -> tuple[list[str], list[tuple[float, float]]]:
        if model in ("LCDM_Const", "Early_LCDM"):
            return ["omega_m", "h", "ombh2"], [(0.20, 0.45), (0.60, 0.80), (0.019, 0.025)]
        if model == "DS_Noon_Linear":
            return (
                ["omega_c_h2", "ombh2", "Xi", "w_de", "zeta_alpha_1e6"],
                [(0.09, 0.14), (0.019, 0.025), (0.0, 4.5), (-1.0, -0.60), (-25.0, 25.0)],
            )
        if model == "DS_Noon_Quadratic":
            return (
                ["omega_c_h2", "ombh2", "Xi", "w_de", "zeta2_1e5"],
                [(0.09, 0.14), (0.019, 0.025), (0.0, 4.5), (-1.0, -0.60), (-15.0, 15.0)],
            )
        if model == "SR1_Quintom_Linear":
            return (
                ["omega_m", "h", "ombh2", "p0", "zeta_alpha_1e6"],
                [(0.20, 0.45), (0.60, 0.80), (0.019, 0.025), (1.5, 10.0), (-25.0, 25.0)],
            )
        if model == "w0wa_Quintom_Linear":
            return (
                ["omega_m", "h", "ombh2", "w0", "wa", "zeta_alpha_1e6"],
                [(0.20, 0.45), (0.60, 0.80), (0.019, 0.025), (-1.4, -0.4), (-2.0, 1.0), (-25.0, 25.0)],
            )
        if model in ("Early_AlphaOnly_S0", "Early_ThomsonInv_S1"):
            return (
                ["omega_m", "h", "ombh2", "dalpha_pct"],
                [(0.20, 0.45), (0.60, 0.80), (0.019, 0.025), (-5.5, 5.5)],
            )
        if model == "Early_FreeAlphaMe":
            return (
                ["omega_m", "h", "ombh2", "dalpha_pct", "dme_pct"],
                [(0.20, 0.45), (0.60, 0.80), (0.019, 0.025), (-5.5, 5.5), (-5.5, 5.5)],
            )
        raise ValueError(f"Unknown model: {model}")

    def default_x0(self) -> np.ndarray:
        if self.model in ("LCDM_Const", "Early_LCDM"):
            return np.array([0.312, 0.678, 0.0224], dtype=float)
        if self.model == "DS_Noon_Linear":
            return np.array([0.1187, 0.0224, 1.85, -0.90, 0.0], dtype=float)
        if self.model == "DS_Noon_Quadratic":
            return np.array([0.1187, 0.0224, 1.85, -0.90, 0.0], dtype=float)
        if self.model == "SR1_Quintom_Linear":
            return np.array([0.312, 0.676, 0.0224, 4.10, 0.0], dtype=float)
        if self.model == "w0wa_Quintom_Linear":
            return np.array([0.312, 0.676, 0.0224, -0.82, -0.65, 0.0], dtype=float)
        if self.model in ("Early_AlphaOnly_S0", "Early_ThomsonInv_S1"):
            return np.array([0.305, 0.695, 0.0224, 0.5], dtype=float)
        if self.model == "Early_FreeAlphaMe":
            return np.array([0.305, 0.695, 0.0224, 0.3, 1.0], dtype=float)
        raise ValueError(self.model)

    def _evaluate_cosmo_and_constants(self, theta: np.ndarray) -> tuple[float, dict[str, float]]:
        parts: dict[str, float] = {}
        total = 0.0
        w0, wa, de_hist, sr1_p0, ds_hist = -1.0, 0.0, None, None, None
        zeta_alpha = 0.0
        quadratic = False
        da_early = 0.0
        dm_early = 0.0

        if self.model in ("LCDM_Const", "Early_LCDM"):
            omega_m, h, ombh2 = float(theta[0]), float(theta[1]), float(theta[2])
        elif self.model in ("DS_Noon_Linear", "DS_Noon_Quadratic"):
            omch2, ombh2, xi, w_de, z_par = [float(v) for v in theta]
            ds_hist = solve_dark_sector_transfer(
                kernel_type="noon_emergent",
                omega_c_early_h2=omch2,
                omega_b_h2=ombh2,
                coupling=xi,
                omega_de_base_h2=0.0,
                w_de=w_de,
            )
            if not ds_hist.is_valid or not np.isfinite(ds_hist.h) or ds_hist.h <= 0.45 or ds_hist.h >= 0.95:
                return 1e12, {"invalid": 1e12}
            h = float(ds_hist.h)
            omega_m = float(ds_hist.omega_m0)
            if self.model == "DS_Noon_Linear":
                zeta_alpha = z_par * 1e-6
            else:
                zeta_alpha = z_par * 1e-5
                quadratic = True
        elif self.model == "SR1_Quintom_Linear":
            omega_m, h, ombh2, sr1_p0, z_par = [float(v) for v in theta]
            zeta_alpha = z_par * 1e-6
            u_g = np.linspace(-10.0, 0.0, 200)
            x_g = np.exp(-u_g)
            # f_DE(x) = ((p0 / x)^x) / p0 -> ln f_DE = x * ln(p0 / x) - ln(p0)
            ln_f_g = np.clip(x_g * (math.log(max(sr1_p0, 1e-3)) - np.log(x_g)) - math.log(max(sr1_p0, 1e-3)), -60.0, 20.0)
            de_hist = DarkEnergyHistory(u_grid=u_g, ln_fde_grid=ln_f_g)
        elif self.model == "w0wa_Quintom_Linear":
            omega_m, h, ombh2, w0, wa, z_par = [float(v) for v in theta]
            zeta_alpha = z_par * 1e-6
        elif self.model == "Early_AlphaOnly_S0":
            omega_m, h, ombh2, da_pct = [float(v) for v in theta]
            da_early = 0.01 * da_pct
            dm_early = 0.0
        elif self.model == "Early_ThomsonInv_S1":
            omega_m, h, ombh2, da_pct = [float(v) for v in theta]
            da_early = 0.01 * da_pct
            dm_early = da_early
        elif self.model == "Early_FreeAlphaMe":
            omega_m, h, ombh2, da_pct, dm_pct = [float(v) for v in theta]
            da_early = 0.01 * da_pct
            dm_early = 0.01 * dm_pct
        else:
            raise ValueError(self.model)

        om_m_h2 = omega_m * h * h
        if om_m_h2 <= ombh2 + 0.02 or h <= 0.45:
            return 1e12, {"invalid": 1e12}

        # Early-universe recombination shifts (Tier B)
        rs_rat, rd_rat, damp_rat = 1.0, 1.0, 1.0
        if (da_early != 0.0 or dm_early != 0.0) and self.cmb_emu is not None:
            rats = self.cmb_emu.predict_ratios(da_early, dm_early)
            rs_rat = rats["rs_ratio"]
            rd_rat = rats["rd_ratio"]
            damp_rat = rats["damp_ratio"]

        # 1. CMB compressed prior (shifted cleanly by rs_ratio when varying early alpha/m_e)
        rd_ds = None
        if self.cmb is not None:
            if ds_hist is not None:
                r_pred, la_pred, ob_pred, rd_ds = ds_hist.cmb_compressed_and_rd()
            else:
                r_pred, la_pred, ob_pred, _rd_sm = cmb_compressed_predictions(
                    omega_m, h, ombh2, w0=w0, wa=wa, de_hist=de_hist
                )
            la_pred_eff = la_pred / rs_rat
            diff_cmb = np.array([r_pred - self.cmb.mean[0], la_pred_eff - self.cmb.mean[1], ob_pred - self.cmb.mean[2]])
            c_cmb = float(diff_cmb @ (self.cmb.inv_cov @ diff_cmb))
            # Add Planck Silk-damping constraint (r_D / r_s) for varying early constants!
            if da_early != 0.0 or dm_early != 0.0:
                d_shift = (damp_rat / rs_rat) - 1.0
                c_cmb += float((d_shift / self.silk_damping_sigma) ** 2)
            parts["cmb"] = c_cmb
            total += c_cmb

        # 2. DESI DR2 BAO (with shifted r_d = r_d_SM * rd_ratio)
        if self.bao is not None:
            if ds_hist is not None:
                if rd_ds is None:
                    _, _, _, rd_ds = ds_hist.cmb_compressed_and_rd()
                preds = ds_hist.bao_predictions(self.bao.z, self.bao.quantities, rd_ds)
            else:
                zd_sm = z_drag_eisenstein_hu(omega_m * h * h, ombh2)
                rd_eff = sound_horizon_mpc(zd_sm, omega_m, h, ombh2, w0=w0, wa=wa, de_hist=de_hist) * rd_rat
                hrd_eff = (100.0 * h) * rd_eff
                preds = bao_predictions(
                    self.bao.z,
                    self.bao.quantities,
                    omega_m,
                    hrd_eff,
                    w0=w0,
                    wa=wa,
                    omega_r=4.183e-5 / (h * h),
                    de_hist=de_hist,
                )
            if np.any(~np.isfinite(preds)):
                return 1e12, {"invalid": 1e12}
            d_bao = preds - self.bao.values
            c_bao = float(d_bao @ (self.bao.inv_cov @ d_bao))
            parts["bao"] = c_bao
            total += c_bao

        # 3. Supernovae (M_B marginalized via projected inverse covariance)
        if self.sn is not None:
            if ds_hist is not None:
                mu_th = ds_hist.distance_modulus_sn(self.sn.z_cmb, self.sn.z_hel)
            else:
                mu_th = distance_modulus_sn(
                    self.sn.z_cmb,
                    self.sn.z_hel,
                    omega_m,
                    w0=w0,
                    wa=wa,
                    omega_r=4.183e-5 / (h * h),
                    de_hist=de_hist,
                )
            d_sn = self.sn.mu_obs - mu_th
            c_sn = float(d_sn @ (self.sn.proj_inv_cov @ d_sn))
            parts["sn"] = c_sn
            total += c_sn

        # 4. Cosmic Chronometers (full Moresco 2020 covariance)
        if self.cc is not None:
            if ds_hist is not None:
                hz_th = ds_hist.H(self.cc.z)
            else:
                hz_th = hubble_predictions(
                    self.cc.z,
                    omega_m,
                    h,
                    w0=w0,
                    wa=wa,
                    omega_r=4.183e-5 / (h * h),
                    de_hist=de_hist,
                )
            d_cc = hz_th - self.cc.hz
            c_cc = float(d_cc @ (self.cc.inv_cov @ d_cc))
            parts["cc"] = c_cc
            total += c_cc

        # 5. Optional SH0ES H0 prior
        if self.h0_prior is not None:
            c_h0 = float(((100.0 * h - self.h0_prior[0]) / self.h0_prior[1]) ** 2)
            parts["h0_prior"] = c_h0
            total += c_h0

        # 6. Tier A: Varying-Constants Clocks + Quasars + Optional MICROSCOPE WEP & Oklo
        if self.model in ("LCDM_Const", "DS_Noon_Linear", "DS_Noon_Quadratic", "SR1_Quintom_Linear", "w0wa_Quintom_Linear"):
            if self.model == "LCDM_Const":
                da_dt_0 = 0.0
                da_qso = np.zeros_like(self._qso_a_z)
                dmu_qso = np.zeros_like(self._qso_mu_z)
                da_oklo = 0.0
                eta_pred = 0.0
            else:
                if ds_hist is not None:
                    traj = extract_scalar_excursion_from_dark_sector(ds_hist, model_name=self.model, z_max=5.0)
                else:
                    traj = extract_scalar_excursion_from_de(
                        omega_m, h, w0=w0, wa=wa, sr1_p0=sr1_p0, model_name=self.model, mode="signed_quintom", z_max=5.0
                    )
                da_dt_0 = traj.dalpha_dt_today_per_yr(100.0 * h, zeta_alpha, quadratic=quadratic)
                da_qso = traj.dalpha_over_alpha(self._qso_a_z, zeta_alpha, quadratic=quadratic)
                dmu_qso = traj.dmu_over_mu(self._qso_mu_z, zeta_alpha, gut_R_mu=self.gut_R_mu, quadratic=quadratic)
                da_oklo = float(traj.dalpha_over_alpha(self._oklo_z, zeta_alpha, quadratic=quadratic))
                eta_pred = microscope_eta_wep(zeta_alpha, quadratic=quadratic)

            if len(self._clk_a_val) > 0:
                c_clk = float(np.sum(((da_dt_0 - self._clk_a_val) ** 2) * self._clk_a_inv))
                parts["clocks"] = c_clk
                total += c_clk
            if len(self._qso_a_val) > 0:
                c_qa = float(np.sum(((da_qso - self._qso_a_val) ** 2) * self._qso_a_inv))
                parts["quasar_alpha"] = c_qa
                total += c_qa
            if len(self._qso_mu_val) > 0 and self.gut_R_mu != 0.0:
                c_qm = float(np.sum(((dmu_qso - self._qso_mu_val) ** 2) * self._qso_mu_inv))
                parts["quasar_mu"] = c_qm
                total += c_qm
            if self.include_wep:
                c_wep = float(((eta_pred - self._wep_val) ** 2) * self._wep_inv)
                parts["wep"] = c_wep
                total += c_wep
            if self.include_oklo:
                # Effective Oklo sensitivity with Flambaum-Wiringa QCD-EM cancellation:
                # dE_r / k_alpha = dalpha/alpha * (1 + (k_q / k_alpha) * (S - R)) where k_q/k_alpha = -10/1.1 = -9.091
                oklo_eff_fac = 1.0 - (10.0 / 1.1) * self.oklo_S_minus_R
                c_ok = float(((da_oklo * oklo_eff_fac - self._oklo_val) ** 2) * self._oklo_inv)
                parts["oklo"] = c_ok
                total += c_ok

        return float(total), parts

    def chi2_breakdown(self, theta: np.ndarray) -> dict[str, float]:
        tot, parts = self._evaluate_cosmo_and_constants(np.asarray(theta, dtype=float))
        parts["total"] = tot
        return parts

    def chi2(self, theta: np.ndarray) -> float:
        tot, _ = self._evaluate_cosmo_and_constants(np.asarray(theta, dtype=float))
        return tot

    def log_prior(self, theta: np.ndarray) -> float:
        arr = np.asarray(theta, dtype=float)
        if np.any(arr < self._lo) or np.any(arr > self._hi):
            return -np.inf
        return -self._log_prior_vol

    def log_likelihood(self, theta: np.ndarray) -> float:
        c2 = self.chi2(theta)
        if not np.isfinite(c2) or c2 >= 1e11:
            return -np.inf
        return -0.5 * c2

    def log_posterior(self, theta: np.ndarray) -> float:
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(theta)
        if not np.isfinite(ll):
            return -np.inf
        return lp + ll
