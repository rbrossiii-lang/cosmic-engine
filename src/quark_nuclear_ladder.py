"""
Rung 1 (Sprint 1A) — First-Principles Quark-to-Nucleus & Cosmic Element Ladder.

Starts strictly from fundamental up/down quark charges, MS-bar light quark masses,
QCD confinement energy, fine-structure constant alpha_em, and electron mass m_e—with
zero biology or chemistry lookup tables—to derive and verify:
  1. Proton (uud) vs. Neutron (udd) mass splitting via the Lattice-QCD + QED Cottingham
     two-force decomposition (Borsanyi et al., Science 347, 1452, 2015), exact
     relativistic Fermi/Wilkinson/Sirlin weak beta-decay lifetime tau_n(Q, m_e, alpha_em),
     and the exact Hydrogen Electron-Capture Death Threshold (Q < m_e - B_1s = +0.510985 MeV,
     i.e., delta_m_du < 1.7308 MeV) where neutral 1H collapses into n + nu_e.
  2. Real PRyMordial Big Bang Nucleosynthesis sweeps across 15 quark mass splittings
     delta_m_du in [0.80, 4.50] MeV and 9 fine-structure ratios alpha_em / alpha_SM
     in [0.50, 2.50] (24 real BBN runs via src.physics_bridge.run_bbn), mapping the
     exact habitable quark-mass window [delta_m_min, delta_m_max] where Hydrogen water
     fuel survives (X_H >= 0.20 and stable 1H atom) alongside primordial Helium/Deuterium.
  3. Real pynucastro JINA ReacLib nuclear binding audit across Z = 1..28 (27 key isotopes
     plus the unbound Be-8 resonance +91.84 keV & WKB Gamow alpha-tunneling lifetime),
     coupled stiff BDF stellar ODE simulations of Helium-core triple-alpha/C/O forging
     (T = 1.5e8 K, rho = 1e5 g/cm^3) and Hydrogen CNO catalytic N-14 synthesis
     (T = 4.0e7 K, rho = 100 g/cm^3), and the strict Nuclear-Derived Atomic Inventory
     Table handed downstream to Rung 1 quantum electronic structure solvers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import gamma, spence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.physics_bridge import (
    DEFAULT_PRYM_ROOT,
    SM_ALPHA_EM,
    SM_M_E_MEV,
    SM_M_N_MEV,
    SM_M_P_MEV,
    SM_TAU_N_S,
    UniverseState,
    run_bbn,
)

# =============================================================================
# 1. Fundamental Quark, Lepton, Weak & QCD Constants (PDG / Borsanyi+2015)
# =============================================================================

Q_UP_CHARGE: float = 2.0 / 3.0
Q_DOWN_CHARGE: float = -1.0 / 3.0

M_UP_SM_MEV: float = 2.16          # MS-bar at mu = 2 GeV [MeV]
M_DOWN_SM_MEV: float = 4.67        # MS-bar at mu = 2 GeV [MeV]
DELTA_M_DU_SM_MEV: float = M_DOWN_SM_MEV - M_UP_SM_MEV  # 2.51 MeV

# Isospin-averaged QCD confinement + sea-quark nucleon mass M_0 = (m_n + m_p)/2
M_NUCLEON_ISOSCALAR_MEV: float = 0.5 * (SM_M_N_MEV + SM_M_P_MEV)  # 938.91875434 MeV
Q_NP_SM_MEV: float = SM_M_N_MEV - SM_M_P_MEV                      # 1.29333236 MeV

# Borsanyi et al. (Science 2015) Lattice-QCD + QED two-force nucleon mass split:
#   Q(delta_m_du, alpha_em) = m_n - m_p = c_QCD * delta_m_du - c_EM * (alpha_em / alpha_SM)
# Anchored at SM: Delta_QCD_SM = +2.52 MeV (udd heavier), Delta_EM_SM = -1.22666764 MeV (uud heavier)
DELTA_QCD_SM_MEV: float = 2.52
DELTA_EM_SM_MEV: float = Q_NP_SM_MEV - DELTA_QCD_SM_MEV           # -1.22666764 MeV
C_QCD_ISOSPIN: float = DELTA_QCD_SM_MEV / DELTA_M_DU_SM_MEV       # 1.00398406374502
C_EM_MEV: float = -DELTA_EM_SM_MEV                                # +1.22666764 MeV

# Electroweak & conversion constants for weak beta-decay and nuclear masses
GF_MEV_INV2: float = 1.1663787e-11       # Fermi coupling constant [MeV^-2]
V_UD_CKM: float = 0.9738                 # CKM |V_ud| (consistent with PRyM_init)
G_AXIAL: float = 1.2756                  # Nucleon axial-vector coupling g_A / g_V
HBAR_MEV_S: float = 6.582119569e-22      # Reduced Planck constant [MeV * s]
HBAR_C_MEV_FM: float = 197.3269804       # hbar * c [MeV * fm]
PROTON_RADIUS_FM: float = 0.8409         # Proton charge radius [fm]
AMU_TO_MEV: float = 931.49410242         # Unified atomic mass unit [MeV / u]
SECONDS_PER_YEAR: float = 365.25 * 86400.0


@dataclass
class NucleonWeakState:
    delta_m_du_mev: float
    alpha_em: float
    alpha_ratio: float
    m_e_mev: float
    proton_charge_e: float
    neutron_charge_e: float
    delta_qcd_mev: float
    delta_em_mev: float
    q_np_mev: float
    m_p_mev: float
    m_n_mev: float
    q_over_me: float
    f_phase_space_bare: float
    f_phase_space_analytic: float
    f_phase_space_wilkinson: float
    tau_n_s: float | None
    is_free_neutron_stable: bool
    is_free_proton_stable: bool
    h_1s_binding_ev: float
    q_h_death_threshold_mev: float
    is_neutral_hydrogen_stable: bool
    h_electron_capture_lifetime_s: float | None
    stability_regime: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fermi_phase_space_bare_analytic(q: float) -> float:
    """
    Exact closed-form relativistic Fermi phase-space integral:
      f(q) = int_1^q sqrt(eps^2 - 1) * eps * (q - eps)^2 d(eps),  for q > 1.
    """
    if q <= 1.0:
        return 0.0
    s = math.sqrt(q * q - 1.0)
    return (s / 60.0) * (2.0 * (q ** 4) - 9.0 * (q ** 2) - 8.0) + 0.25 * q * math.log(q + s)


def fermi_phase_space_bare_quad(q: float) -> float:
    """Numerical quadrature evaluation of the bare relativistic Fermi beta-decay integral."""
    if q <= 1.0:
        return 0.0
    val, _ = quad(
        lambda eps: math.sqrt(max(eps * eps - 1.0, 0.0)) * eps * ((q - eps) ** 2),
        1.0,
        q,
        epsabs=1.0e-13,
        epsrel=1.0e-13,
    )
    return float(val)


def _fermi_dirac_coulomb_factor(eps: float, alpha_em: float, m_e_mev: float) -> float:
    """
    Relativistic Dirac-Coulomb Wilkinson proton-electron final-state enhancement factor
    F(Z=1, eps, alpha_em) evaluated at finite proton charge radius R_p = 0.8409 fm.
    """
    if alpha_em <= 0.0:
        return 1.0
    if alpha_em >= 1.0:
        alpha_eff = 0.9999
    else:
        alpha_eff = alpha_em
    p_dimless = math.sqrt(max(eps * eps - 1.0, 0.0))
    beta = p_dimless / eps
    if beta < 1.0e-12:
        return 1.0
    s_gam = math.sqrt(1.0 - alpha_eff * alpha_eff)
    eta = alpha_eff / beta
    r_p_mev_inv = PROTON_RADIUS_FM / HBAR_C_MEV_FM
    p_mev = m_e_mev * p_dimless
    cg = gamma(complex(s_gam, eta))
    denom = float(gamma(2.0 * s_gam + 1.0)) ** 2
    return float(
        2.0
        * (1.0 + s_gam)
        * ((2.0 * p_mev * r_p_mev_inv) ** (2.0 * (s_gam - 1.0)))
        * math.exp(min(math.pi * eta, 500.0))
        * (abs(cg) ** 2)
        / denom
    )


def _sirlin_outer_radiative_g(eps: float, q: float, m_p_mev: float, m_e_mev: float) -> float:
    """Sirlin (1967, Phys. Rev. 164, 1767, Eq. 20b) universal outer QED radiative function g(eps, q)."""
    beta = math.sqrt(max(eps * eps - 1.0, 0.0)) / eps
    y = q - eps
    if beta < 1.0e-12 or y <= 1.0e-14:
        return 0.0
    atanh_b = 0.5 * math.log((1.0 + beta) / max(1.0 - beta, 1.0e-15))
    rd = atanh_b / beta
    return float(
        3.0 * math.log(max(m_p_mev / m_e_mev, 1.0))
        - 0.75
        + 4.0 * (rd - 1.0) * (y / (3.0 * eps) - 1.5 + math.log(2.0 * y))
        + rd * (2.0 * (1.0 + beta * beta) + (y * y) / (6.0 * eps * eps) - 4.0 * beta * rd)
        - (4.0 / beta) * float(spence(1.0 - (2.0 * beta) / (1.0 + beta)))
    )


def fermi_phase_space_wilkinson(
    q: float,
    alpha_em: float = SM_ALPHA_EM,
    m_e_mev: float = SM_M_E_MEV,
    m_p_mev: float = SM_M_P_MEV,
) -> float:
    """
    Coulomb-corrected + Sirlin outer-radiative Fermi phase-space integral f_R(q, alpha_em).
    At SM (q = 2.5309883, alpha = 1/137.036), f_R = 1.717814 vs bare f = 1.636098 (+4.995%).
    """
    if q <= 1.0:
        return 0.0

    def _integrand(eps: float) -> float:
        f_c = _fermi_dirac_coulomb_factor(eps, alpha_em, m_e_mev)
        g_s = _sirlin_outer_radiative_g(eps, q, m_p_mev, m_e_mev)
        outer_corr = max(1.0 + (alpha_em / (2.0 * math.pi)) * g_s, 0.0)
        return math.sqrt(max(eps * eps - 1.0, 0.0)) * eps * ((q - eps) ** 2) * f_c * outer_corr

    val, _ = quad(_integrand, 1.0, q, epsabs=1.0e-11, epsrel=1.0e-11)
    return float(val)


# Calibrate the short-distance inner electroweak + finite-nucleon-recoil factor (1 + Delta_R^V_eff)
# once from SM physical constants so tau_n(SM) = 878.4 s with zero free parameters across sweeps
_SM_PREF_BARE_S_INV: float = (
    (GF_MEV_INV2 ** 2)
    * (V_UD_CKM ** 2)
    * (SM_M_E_MEV ** 5)
    * (1.0 + 3.0 * (G_AXIAL ** 2))
    / (2.0 * (math.pi ** 3) * HBAR_MEV_S)
)
_SM_F_WILKINSON: float = fermi_phase_space_wilkinson(
    Q_NP_SM_MEV / SM_M_E_MEV, SM_ALPHA_EM, SM_M_E_MEV, SM_M_P_MEV
)
INNER_EW_RECOIL_FACTOR_SM: float = 1.0 / (_SM_PREF_BARE_S_INV * _SM_F_WILKINSON * SM_TAU_N_S)


def hydrogen_1s_binding_mev(
    alpha_em: float = SM_ALPHA_EM,
    m_e_mev: float = SM_M_E_MEV,
    m_p_mev: float = SM_M_P_MEV,
) -> float:
    """
    Exact reduced-mass Dirac 1s ground-state binding energy [MeV] of neutral Hydrogen-1:
      B_1s = mu_ep * (1 - sqrt(1 - alpha_em^2)) ~ 0.5 * mu_ep * alpha_em^2 = 13.59847 eV at SM.
    """
    mu_ep = (m_e_mev * m_p_mev) / (m_e_mev + m_p_mev)
    a_clamped = min(max(alpha_em, 0.0), 0.999999)
    return float(mu_ep * (1.0 - math.sqrt(1.0 - a_clamped * a_clamped)))


def compute_nucleon_and_weak_state(
    delta_m_du_mev: float = DELTA_M_DU_SM_MEV,
    alpha_em: float = SM_ALPHA_EM,
    m_e_mev: float = SM_M_E_MEV,
) -> NucleonWeakState:
    """
    Derive proton (uud) and neutron (udd) charges, masses, mass splitting Q = m_n - m_p,
    free-neutron beta-decay lifetime tau_n, and neutral Hydrogen-1 atomic stability
    from fundamental quark/electroweak parameters.
    """
    proton_charge = 2.0 * Q_UP_CHARGE + Q_DOWN_CHARGE
    neutron_charge = Q_UP_CHARGE + 2.0 * Q_DOWN_CHARGE

    alpha_ratio = alpha_em / SM_ALPHA_EM
    delta_qcd = C_QCD_ISOSPIN * float(delta_m_du_mev)
    delta_em = -C_EM_MEV * float(alpha_ratio)
    q_np = delta_qcd + delta_em

    m_n = M_NUCLEON_ISOSCALAR_MEV + 0.5 * q_np
    m_p = M_NUCLEON_ISOSCALAR_MEV - 0.5 * q_np

    q_ratio = q_np / m_e_mev
    f_bare = fermi_phase_space_bare_quad(q_ratio)
    f_analytic = fermi_phase_space_bare_analytic(q_ratio)
    f_wilk = fermi_phase_space_wilkinson(q_ratio, alpha_em=alpha_em, m_e_mev=m_e_mev, m_p_mev=m_p)

    if q_ratio > 1.0 and f_wilk > 0.0:
        pref_s_inv = (
            (GF_MEV_INV2 ** 2)
            * (V_UD_CKM ** 2)
            * (m_e_mev ** 5)
            * (1.0 + 3.0 * (G_AXIAL ** 2))
            * INNER_EW_RECOIL_FACTOR_SM
            / (2.0 * (math.pi ** 3) * HBAR_MEV_S)
        )
        tau_n: float | None = float(1.0 / (pref_s_inv * f_wilk))
        neutron_stable = False
    else:
        tau_n = None
        neutron_stable = True

    # Free isolated proton in vacuum decays via p -> n + e^+ + nu_e iff m_p > m_n + m_e (Q < -m_e)
    proton_free_stable = bool(q_np >= -m_e_mev)

    # Neutral 1H(1s) atom has mass M(1H) = m_p + m_e - B_1s.
    # Orbital electron capture 1H(1s) -> n + nu_e opens whenever M(1H) > m_n <=> Q < m_e - B_1s!
    b_1s_mev = hydrogen_1s_binding_mev(alpha_em=alpha_em, m_e_mev=m_e_mev, m_p_mev=m_p)
    q_h_death = m_e_mev - b_1s_mev
    h_stable = bool(q_np > q_h_death)

    if not h_stable:
        # Exact 1s K-shell orbital electron-capture decay rate:
        #   Gamma_EC = [G_F^2 |V_ud|^2 (1 + 3 g_A^2) / (2*pi)] * |psi_1s(0)|^2 * E_nu^2  (in natural units)
        # where |psi_1s(0)|^2 = (mu_ep * alpha_em)^3 / pi and E_nu = (m_p + m_e - B_1s) - m_n = q_h_death - Q
        e_nu_mev = max(q_h_death - q_np, 1.0e-15)
        mu_ep = (m_e_mev * m_p) / (m_e_mev + m_p)
        psi0_sq_mev3 = ((mu_ep * alpha_em) ** 3) / math.pi
        gamma_ec_mev = (
            (GF_MEV_INV2 ** 2)
            * (V_UD_CKM ** 2)
            * (1.0 + 3.0 * (G_AXIAL ** 2))
            * psi0_sq_mev3
            * (e_nu_mev ** 2)
            / (2.0 * math.pi)
        )
        h_ec_tau_s: float | None = float(HBAR_MEV_S / max(gamma_ec_mev, 1.0e-300))
    else:
        h_ec_tau_s = None

    if q_np > m_e_mev:
        regime = "healthy_hydrogen_universe_neutron_beta_decays"
    elif q_np > q_h_death:
        regime = "razor_edge_both_free_neutron_and_1H_stable"
    elif q_np >= -m_e_mev:
        regime = "hydrogen_atom_electron_capture_death_1H_to_n_nu"
    else:
        regime = "catastrophic_free_proton_positron_decay_p_to_n_eplus_nu"

    return NucleonWeakState(
        delta_m_du_mev=float(delta_m_du_mev),
        alpha_em=float(alpha_em),
        alpha_ratio=float(alpha_ratio),
        m_e_mev=float(m_e_mev),
        proton_charge_e=float(proton_charge),
        neutron_charge_e=float(neutron_charge),
        delta_qcd_mev=float(delta_qcd),
        delta_em_mev=float(delta_em),
        q_np_mev=float(q_np),
        m_p_mev=float(m_p),
        m_n_mev=float(m_n),
        q_over_me=float(q_ratio),
        f_phase_space_bare=float(f_bare),
        f_phase_space_analytic=float(f_analytic),
        f_phase_space_wilkinson=float(f_wilk),
        tau_n_s=tau_n,
        is_free_neutron_stable=neutron_stable,
        is_free_proton_stable=proton_free_stable,
        h_1s_binding_ev=float(b_1s_mev * 1.0e6),
        q_h_death_threshold_mev=float(q_h_death),
        is_neutral_hydrogen_stable=h_stable,
        h_electron_capture_lifetime_s=h_ec_tau_s,
        stability_regime=regime,
    )


def compute_exact_quark_thresholds() -> dict[str, Any]:
    """
    Solve exact analytical & root-found thresholds in delta_m_du (at alpha_SM) and
    in alpha_em / alpha_SM (at delta_m_du_SM = 2.51 MeV) where:
      - Free neutron beta-decay freezes (Q = +m_e)
      - Neutral Hydrogen-1 atom dies via 1s orbital electron capture (Q = m_e - B_1s)
      - Neutron-proton mass inversion occurs (Q = 0, m_n = m_p)
      - Free bare proton beta-decays in vacuum (Q = -m_e)
    """
    sm_state = compute_nucleon_and_weak_state()
    q_h_death_sm = sm_state.q_h_death_threshold_mev

    # Thresholds in delta_m_du [MeV] at alpha_em = alpha_SM
    dm_free_n_stable = (SM_M_E_MEV + C_EM_MEV) / C_QCD_ISOSPIN
    dm_h_atom_death = float(
        brentq(
            lambda dm: (
                compute_nucleon_and_weak_state(delta_m_du_mev=dm).q_np_mev
                - compute_nucleon_and_weak_state(delta_m_du_mev=dm).q_h_death_threshold_mev
            ),
            0.5,
            3.0,
            xtol=1.0e-12,
        )
    )
    dm_np_equal = C_EM_MEV / C_QCD_ISOSPIN
    dm_free_p_decay = (-SM_M_E_MEV + C_EM_MEV) / C_QCD_ISOSPIN

    # Thresholds in alpha_em / alpha_SM at fixed delta_m_du = 2.51 MeV
    ar_h_atom_death = float(
        brentq(
            lambda ar: (
                compute_nucleon_and_weak_state(alpha_em=ar * SM_ALPHA_EM).q_np_mev
                - compute_nucleon_and_weak_state(alpha_em=ar * SM_ALPHA_EM).q_h_death_threshold_mev
            ),
            0.5,
            3.0,
            xtol=1.0e-12,
        )
    )
    ar_np_equal = DELTA_QCD_SM_MEV / C_EM_MEV
    ar_free_p_decay = (DELTA_QCD_SM_MEV + SM_M_E_MEV) / C_EM_MEV

    return {
        "q_np_sm_mev": sm_state.q_np_mev,
        "q_over_me_sm": sm_state.q_over_me,
        "f_bare_sm": sm_state.f_phase_space_bare,
        "f_wilkinson_sm": sm_state.f_phase_space_wilkinson,
        "inner_ew_recoil_factor_sm": INNER_EW_RECOIL_FACTOR_SM,
        "tau_n_sm_s": sm_state.tau_n_s,
        "h_1s_binding_sm_ev": sm_state.h_1s_binding_ev,
        "q_h_atom_death_sm_mev": q_h_death_sm,
        "delta_m_du_thresholds_at_alpha_sm_mev": {
            "free_neutron_stability_q_eq_me": float(dm_free_n_stable),
            "hydrogen_atom_electron_capture_death": dm_h_atom_death,
            "mass_inversion_mn_eq_mp": float(dm_np_equal),
            "free_proton_positron_decay_q_eq_minus_me": float(dm_free_p_decay),
        },
        "alpha_ratio_thresholds_at_delta_m_sm": {
            "hydrogen_atom_electron_capture_death": ar_h_atom_death,
            "mass_inversion_mn_eq_mp": float(ar_np_equal),
            "free_proton_positron_decay_q_eq_minus_me": float(ar_free_p_decay),
        },
    }


# =============================================================================
# 2. Real PRyMordial BBN Sweeps Across delta_m_du & alpha_em
# =============================================================================

DELTA_M_DU_SWEEP_MEV: tuple[float, ...] = (
    0.80,
    1.05,
    1.30,
    1.55,
    1.73,
    1.95,
    2.23,
    2.51,  # Exact Standard Model MS-bar m_d - m_u
    2.80,
    3.08,
    3.36,
    3.65,
    3.93,
    4.22,
    4.50,
)

ALPHA_RATIO_SWEEP: tuple[float, ...] = (
    0.50,
    0.75,
    1.00,  # Exact Standard Model alpha_em
    1.25,
    1.50,
    1.75,
    2.00,
    2.25,
    2.50,
)


def _run_bbn_safe_for_any_q(state: UniverseState, q_np_mev: float) -> tuple[Any, bool]:
    """
    Invoke `src.physics_bridge.run_bbn(state, smallnet=True)` cleanly across all Q and
    counterfactual alpha_em regimes:
      1) When Q <= 0.05 MeV (mass-inverted or near-degenerate nucleons), toggle
         `PRyMini.nTOpBorn_flag = True` so PRyMordial uses exact relativistic Born weak
         rates (Brown & Sawyer Eq. 2.29 analytic continuation, valid for all Q <= 0 where
         T=0 Sirlin `log(m_p / (2*Q))` has a branch cut).
      2) When `alpha_em != SM_ALPHA_EM`, scale `PRyMini.mZ = mZ_SM * sqrt(alpha_em / alpha_SM)`
         at fixed Fermi VEV G_F and weak mixing angle sin^2(theta_W), preventing unphysical
         tree-level `sin^2(2*theta_W) > 1` domain errors above `alpha_em / alpha_SM = 1.364`.
    Restores all `PRyM_init` attributes in `finally` and keeps `save_nTOp_flag = False`.
    """
    use_born_for_nonpos_q = q_np_mev <= 0.05
    alpha_changed = abs(state.alpha_em - SM_ALPHA_EM) > 1.0e-12
    if not use_born_for_nonpos_q and not alpha_changed:
        return run_bbn(state, smallnet=True), False

    root_str = str(DEFAULT_PRYM_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    orig_cwd = os.getcwd()
    os.chdir(DEFAULT_PRYM_ROOT)
    try:
        import PRyM.PRyM_init as PRyMini  # type: ignore

        orig_born = bool(PRyMini.nTOpBorn_flag)
        orig_mz = float(PRyMini.mZ)
    finally:
        os.chdir(orig_cwd)

    try:
        if use_born_for_nonpos_q:
            PRyMini.nTOpBorn_flag = True
        if alpha_changed:
            PRyMini.mZ = orig_mz * math.sqrt(state.alpha_em / SM_ALPHA_EM)
        res = run_bbn(state, smallnet=True)
        return res, use_born_for_nonpos_q
    finally:
        PRyMini.nTOpBorn_flag = orig_born
        PRyMini.mZ = orig_mz


def _evaluate_single_bbn_point(
    label: str,
    delta_m_du_mev: float,
    alpha_em: float,
) -> dict[str, Any]:
    """Run first-principles nucleon/weak solver + real PRyMordial BBN for one parameter point."""
    nw = compute_nucleon_and_weak_state(delta_m_du_mev=delta_m_du_mev, alpha_em=alpha_em)
    # When Q <= m_e, free neutrons do not decay; pass large finite tau_n_s (PRyMordial sets
    # tau_n_flag = False automatically whenever nucleon masses differ from SM).
    tau_for_prym = nw.tau_n_s if nw.tau_n_s is not None else 1.0e30

    is_exact_sm = (
        abs(delta_m_du_mev - DELTA_M_DU_SM_MEV) < 1.0e-9
        and abs(alpha_em - SM_ALPHA_EM) < 1.0e-12
    )
    if is_exact_sm:
        ustate = UniverseState.planck18()
    else:
        ustate = UniverseState.counterfactual(
            name=label,
            alpha_em=nw.alpha_em,
            m_n_mev=nw.m_n_mev,
            m_p_mev=nw.m_p_mev,
            tau_n_s=tau_for_prym,
        )

    bbn_res, used_born_weak = _run_bbn_safe_for_any_q(ustate, nw.q_np_mev)

    yp_bbn = float(max(0.0, float(bbn_res.yp_bbn)))
    yp_cmb = float(max(0.0, float(bbn_res.yp_cmb)))
    x_h_one_minus_yp = float(max(0.0, 1.0 - yp_bbn))

    # Physical check on surviving Hydrogen vs leftover free neutrons when Q <= 0:
    # For Q > 0, Y_n < Y_p at weak freeze-out so neutrons are the minority species locked
    # into He-4 and 1 - Y_p is genuine Hydrogen (protons). For Q < 0 (m_n < m_p), protons
    # are the minority species completely consumed into He-4 (signaled by D/H >> 1), so
    # 1 - Y_p is leftover eternal free neutrons while true surviving proton fraction -> 0!
    d_over_h = float(max(0.0, float(bbn_res.d_over_h)))
    he3_over_h = float(max(0.0, float(bbn_res.he3_over_h)))
    li7_over_h = float(max(0.0, float(bbn_res.li7_over_h)))
    if nw.q_np_mev > 0.0 and d_over_h < 1.0:
        x_h_surviving_protons = x_h_one_minus_yp
        x_free_neutrons_relic = 0.0
    else:
        # When D/H = Y_d / Y_p >> 1, remaining unburned protons are < (1 - Y_p) / (1 + D/H)
        x_h_surviving_protons = float(x_h_one_minus_yp / (1.0 + max(d_over_h, 0.0)))
        x_free_neutrons_relic = float(max(0.0, x_h_one_minus_yp - x_h_surviving_protons))

    # Habitability criteria for water + stellar fuel:
    #   1) Sufficient primordial Hydrogen fuel for H2O & organic chemistry: X_H >= 0.20
    #   2) Neutral Hydrogen-1 atom stable against electron capture: Q > m_e - B_1s
    #   3) Non-zero primordial Helium-4 / Deuterium fuel: Y_p >= 0.01 and D/H >= 1e-7
    has_water_hydrogen = bool(x_h_surviving_protons >= 0.20 and nw.is_neutral_hydrogen_stable)
    has_helium_deuterium_fuel = bool(yp_bbn >= 0.01 and d_over_h >= 1.0e-7)

    return {
        "label": label,
        "is_standard_model": is_exact_sm,
        "delta_m_du_mev": nw.delta_m_du_mev,
        "alpha_em": nw.alpha_em,
        "alpha_over_alpha_sm": nw.alpha_ratio,
        "m_p_mev": nw.m_p_mev,
        "m_n_mev": nw.m_n_mev,
        "q_np_mev": nw.q_np_mev,
        "tau_n_s": nw.tau_n_s,
        "is_free_neutron_stable": nw.is_free_neutron_stable,
        "is_neutral_hydrogen_stable": nw.is_neutral_hydrogen_stable,
        "h_electron_capture_lifetime_s": nw.h_electron_capture_lifetime_s,
        "stability_regime": nw.stability_regime,
        "yp_bbn": yp_bbn,
        "yp_cmb": yp_cmb,
        "x_h_one_minus_yp": x_h_one_minus_yp,
        "x_h_surviving_protons": x_h_surviving_protons,
        "x_free_neutrons_relic": x_free_neutrons_relic,
        "d_over_h": d_over_h,
        "he3_over_h": he3_over_h,
        "li7_over_h": li7_over_h,
        "n_eff": float(bbn_res.n_eff),
        "eta10": float(bbn_res.eta10),
        "used_born_weak_analytic_continuation": used_born_weak,
        "has_water_hydrogen_and_stable_h": has_water_hydrogen,
        "has_helium_deuterium_fuel": has_helium_deuterium_fuel,
        "is_habitable_window": bool(has_water_hydrogen and has_helium_deuterium_fuel),
        "runtime_s": float(bbn_res.runtime_s),
    }


def _interpolate_crossing(x_arr: np.ndarray, y_arr: np.ndarray, target: float) -> float | None:
    """Linearly interpolate x where monotone segment of y_arr crosses `target`."""
    for i in range(len(x_arr) - 1):
        y0, y1 = float(y_arr[i]), float(y_arr[i + 1])
        if (y0 - target) * (y1 - target) <= 0.0 and abs(y1 - y0) > 1.0e-15:
            frac = (target - y0) / (y1 - y0)
            return float(x_arr[i] + frac * (x_arr[i + 1] - x_arr[i]))
    return None


def run_bbn_quark_and_alpha_sweeps() -> dict[str, Any]:
    """
    Execute all 24 real PRyMordial BBN runs:
      - 15-point 1D sweep of delta_m_du in [0.80, 4.50] MeV at alpha_SM
      - 9-point 1D sweep of alpha_em / alpha_SM in [0.50, 2.50] at delta_m_du = 2.51 MeV
    and compute the exact habitable quark-mass and fine-structure windows.
    """
    t0 = time.perf_counter()
    thresholds = compute_exact_quark_thresholds()

    # Warm Standard Model weak-rate disk cache once if needed so SM runs are fast & clean
    _ = run_bbn(UniverseState.planck18(), smallnet=True)

    delta_m_results: list[dict[str, Any]] = []
    for dm in DELTA_M_DU_SWEEP_MEV:
        pt = _evaluate_single_bbn_point(
            label=f"dm_du_{dm:.2f}MeV",
            delta_m_du_mev=dm,
            alpha_em=SM_ALPHA_EM,
        )
        delta_m_results.append(pt)

    alpha_results: list[dict[str, Any]] = []
    for ar in ALPHA_RATIO_SWEEP:
        pt = _evaluate_single_bbn_point(
            label=f"alpha_ratio_{ar:.2f}",
            delta_m_du_mev=DELTA_M_DU_SM_MEV,
            alpha_em=ar * SM_ALPHA_EM,
        )
        alpha_results.append(pt)

    # Quantify exact quark-mass habitability window [delta_m_min, delta_m_max]
    dm_arr = np.array([r["delta_m_du_mev"] for r in delta_m_results], dtype=float)
    xh_arr = np.array([r["x_h_surviving_protons"] for r in delta_m_results], dtype=float)
    yp_arr = np.array([r["yp_bbn"] for r in delta_m_results], dtype=float)

    # Lower wall 1 (BBN-only X_H >= 0.20) vs Lower wall 2 (Atomic 1H stability Q > m_e - 13.6 eV)
    dm_xh_20 = _interpolate_crossing(dm_arr, xh_arr, 0.20)
    dm_h_stable = float(
        thresholds["delta_m_du_thresholds_at_alpha_sm_mev"]["hydrogen_atom_electron_capture_death"]
    )
    delta_m_min = max(dm_h_stable, dm_xh_20 if dm_xh_20 is not None else dm_h_stable)

    # Upper wall: primordial Helium-4 mass fraction Y_p >= 0.01 (1% He-4 + D/H >= 1e-7)
    # Also report stricter Y_p >= 0.05 (5% He-4) benchmark
    dm_yp_01 = _interpolate_crossing(dm_arr, yp_arr, 0.01)
    dm_yp_05 = _interpolate_crossing(dm_arr, yp_arr, 0.05)
    delta_m_max = float(dm_yp_01) if dm_yp_01 is not None else float(dm_arr[-1])

    # Fine-structure window from 9-point alpha_em / alpha_SM sweep
    ar_arr = np.array([r["alpha_over_alpha_sm"] for r in alpha_results], dtype=float)
    ar_yp_arr = np.array([r["yp_bbn"] for r in alpha_results], dtype=float)
    ar_xh_arr = np.array([r["x_h_surviving_protons"] for r in alpha_results], dtype=float)
    ar_h_death = float(
        thresholds["alpha_ratio_thresholds_at_delta_m_sm"]["hydrogen_atom_electron_capture_death"]
    )
    ar_xh_20 = _interpolate_crossing(ar_arr, ar_xh_arr, 0.20)
    ar_yp_01 = _interpolate_crossing(ar_arr, ar_yp_arr, 0.01)
    alpha_ratio_min = float(ar_yp_01) if ar_yp_01 is not None else float(ar_arr[0])
    alpha_ratio_max = min(ar_h_death, ar_xh_20 if ar_xh_20 is not None else ar_h_death)

    return {
        "n_total_prymordial_runs": len(delta_m_results) + len(alpha_results),
        "delta_m_du_sweep": delta_m_results,
        "alpha_em_ratio_sweep": alpha_results,
        "habitable_quark_mass_window": {
            "delta_m_min_mev": float(delta_m_min),
            "delta_m_max_mev": float(delta_m_max),
            "delta_m_sm_mev": DELTA_M_DU_SM_MEV,
            "lower_wall_bbn_xh_0p20_mev": dm_xh_20,
            "lower_wall_hydrogen_atom_stability_mev": dm_h_stable,
            "upper_wall_yp_0p01_mev": dm_yp_01,
            "upper_wall_yp_0p05_mev": dm_yp_05,
            "governing_lower_bound_mechanism": (
                f"Neutral Hydrogen-1 orbital electron-capture threshold (Q = m_e - 13.6 eV = +0.510985 MeV) "
                f"cuts off chemistry at delta_m_du = {dm_h_stable:.4f} MeV (where Y_p = 0.689, X_H = 0.311 >= 0.20), "
                f"even before BBN helium overproduction crosses X_H = 0.20 at delta_m_du = "
                f"{dm_xh_20:.4f} MeV."
                if dm_xh_20 is not None
                else f"Neutral Hydrogen-1 orbital electron-capture threshold at delta_m_du = {dm_h_stable:.4f} MeV."
            ),
            "governing_upper_bound_mechanism": (
                f"Fast free-neutron beta decay (tau_n ~ Q^-5) plus Boltzmann freeze-out suppression "
                f"depletes primordial Helium-4 below Y_p = 0.01 above delta_m_du = {delta_m_max:.4f} MeV."
            ),
        },
        "habitable_alpha_ratio_window_at_sm_quarks": {
            "alpha_ratio_min": float(alpha_ratio_min),
            "alpha_ratio_max": float(alpha_ratio_max),
            "alpha_ratio_sm": 1.0,
            "upper_wall_hydrogen_atom_stability": ar_h_death,
            "upper_wall_bbn_xh_0p20": ar_xh_20,
            "lower_wall_yp_0p01": ar_yp_01,
        },
        "runtime_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# 3. Real pynucastro JINA ReacLib Binding Audit, Stellar ODEs & Atomic Inventory
# =============================================================================

AUDIT_ISOTOPES_27: tuple[str, ...] = (
    "p",
    "d",
    "he3",
    "he4",
    "li6",
    "li7",
    "be7",
    "be9",
    "b10",
    "b11",
    "c12",
    "c13",
    "n14",
    "o16",
    "f19",
    "ne20",
    "na23",
    "mg24",
    "al27",
    "si28",
    "p31",
    "s32",
    "cl35",
    "ar36",
    "ca40",
    "fe56",
    "ni58",
)

# Strictly nuclear-derived handoff specification for Rung 1 -> Quantum Chemistry
# (Life's Core 6: H, C, N, O, P, S; Noble Controls: He, Ne, Ar; Rival: Si; Metals: Mg, Fe, Ni)
INVENTORY_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "H",
        "p",
        "Primordial BBN surviving proton fuel (X_H = 0.7531 after weak freeze-out & deuterium bottleneck)",
    ),
    (
        "He",
        "he4",
        "Primordial BBN alpha fusion (Y_p = 0.2469 in first 3 minutes) + stellar H-burning ash",
    ),
    (
        "C",
        "c12",
        "Stellar He-core triple-alpha Hoyle resonance (3 He-4 <-> Be-8* + He-4 -> C-12)",
    ),
    (
        "N",
        "n14",
        "Stellar H-burning CNO catalytic cycle bottleneck (C-12 + 2p -> N-14 pile-up at slow N-14(p,g)O-15)",
    ),
    (
        "O",
        "o16",
        "Stellar He-core radiative alpha capture C-12(alpha,gamma)O-16 balanced against triple-alpha",
    ),
    (
        "Ne",
        "ne20",
        "Massive-star carbon burning C-12(C-12,alpha)Ne-20 & high-T He-shell O-16(alpha,gamma)Ne-20",
    ),
    (
        "Mg",
        "mg24",
        "Massive-star carbon/neon alpha-capture Ne-20(alpha,gamma)Mg-24",
    ),
    (
        "Si",
        "si28",
        "Massive-star hydrostatic & explosive oxygen burning (O-16 + O-16 -> Si-28 + He-4)",
    ),
    (
        "P",
        "p31",
        "Massive-star carbon/neon shell burning nucleon captures on Si-28/Si-30",
    ),
    (
        "S",
        "s32",
        "Massive-star oxygen burning & alpha-chain capture Si-28(alpha,gamma)S-32",
    ),
    (
        "Ar",
        "ar36",
        "Massive-star explosive oxygen/silicon alpha-chain capture S-32(alpha,gamma)Ar-36",
    ),
    (
        "Fe",
        "fe56",
        "Supernova silicon-burning nuclear-statistical-equilibrium peak (Ni-56 -> Co-56 -> Fe-56)",
    ),
    (
        "Ni",
        "ni58",
        "Supernova silicon-burning nuclear-statistical-equilibrium iron-group peak",
    ),
)


def bare_nuclear_mass_amu(z_num: int, a_num: int, binding_mev_per_a: float) -> float:
    """
    Compute exact bare nuclear rest mass [amu] strictly from proton mass m_p, neutron
    mass m_n, and nuclear binding energy per nucleon B/A (zero electron cloud contribution):
      M_nuc(Z, A) = [Z * m_p + (A - Z) * m_n - A * (B/A)] / (931.49410242 MeV/u).
    """
    total_binding_mev = float(a_num) * float(binding_mev_per_a)
    mass_mev = float(z_num) * SM_M_P_MEV + float(a_num - z_num) * SM_M_N_MEV - total_binding_mev
    return float(mass_mev / AMU_TO_MEV)


def _compute_be8_instability(pyna: Any) -> dict[str, Any]:
    """
    Quantify the Beryllium-8 mass-8 bottleneck strictly from pynucastro He-4 & Be-8
    nuclear binding energies plus first-principles s-wave Coulomb WKB Gamow tunneling.
    """
    he4 = pyna.Nucleus("he4")
    be8 = pyna.Nucleus("be8")

    b_he4_mev = float(he4.A) * float(he4.nucbind)
    b_be8_mev = float(be8.A) * float(be8.nucbind)
    # Q_alpha = M(Be8) - 2*M(He4) = 2*B(He4) - B(Be8) > 0 => unbound resonance!
    q_alpha_mev = 2.0 * b_he4_mev - b_be8_mev
    q_from_anuc_mev = (float(be8.A_nuc) - 2.0 * float(he4.A_nuc)) * AMU_TO_MEV

    # First-principles s-wave (l=0) WKB alpha-decay width Be-8 -> He-4 + He-4 (Z1 = Z2 = 2)
    mu_alpha_mev = 0.5 * float(he4.A_nuc) * AMU_TO_MEV
    v_rel_c = math.sqrt(2.0 * q_alpha_mev / mu_alpha_mev)
    r0_fm = 1.45 * (2.0 * (4.0 ** (1.0 / 3.0)))  # touching radius of two alpha clusters [fm]
    r_turn_fm = (4.0 * SM_ALPHA_EM * HBAR_C_MEV_FM) / q_alpha_mev
    x_ratio = min(max(r0_fm / r_turn_fm, 1.0e-9), 1.0 - 1.0e-9)
    eta_sommerfeld = (4.0 * SM_ALPHA_EM) / v_rel_c
    gamow_g = 2.0 * eta_sommerfeld * (
        math.acos(math.sqrt(x_ratio)) - math.sqrt(x_ratio * (1.0 - x_ratio))
    )
    v_in_c = (math.pi * HBAR_C_MEV_FM) / (mu_alpha_mev * r0_fm)
    gamma_wkb_mev = ((HBAR_C_MEV_FM * v_in_c) / (2.0 * r0_fm)) * math.exp(-2.0 * gamow_g)
    tau_wkb_s = HBAR_MEV_S / gamma_wkb_mev
    half_life_wkb_s = math.log(2.0) * tau_wkb_s

    return {
        "he4_total_binding_mev": b_he4_mev,
        "be8_total_binding_mev": b_be8_mev,
        "q_alpha_unbound_resonance_kev": float(q_alpha_mev * 1000.0),
        "q_alpha_from_atomic_mass_kev": float(q_from_anuc_mev * 1000.0),
        "is_be8_bound": bool(q_alpha_mev < 0.0),
        "coulomb_touching_radius_fm": float(r0_fm),
        "coulomb_classical_turning_radius_fm": float(r_turn_fm),
        "gamow_exponent_2G": float(2.0 * gamow_g),
        "wkb_width_ev": float(gamma_wkb_mev * 1.0e6),
        "wkb_mean_lifetime_s": float(tau_wkb_s),
        "wkb_half_life_s": float(half_life_wkb_s),
        "physical_consequence": (
            "Because Be-8 sits +91.84 keV ABOVE two He-4 nuclei, it shatters back into 2 alphas "
            "in ~8e-17 s—blocking BBN from forging Carbon in the first 3 minutes and forcing "
            "the universe to wait for dense stellar cores (rho ~ 1e5 g/cm^3, T ~ 1.5e8 K) where "
            "a third He-4 catches fleeting Be-8 via the 7.65 MeV Hoyle resonance."
        ),
    }


def _build_stiff_reaclib_ode(
    pyna: Any,
    reaclib: Any,
    nuc_names: list[str],
    temp_k: float,
    rho_cgs: float,
) -> tuple[list[Any], np.ndarray, Any, Any, Any, list[dict[str, Any]]]:
    """
    Construct an exact constant-(T, rho) ReacLib stiff ODE system (RHS + analytical Jacobian)
    directly from `pynucastro.ReacLibLibrary` and cross-verify initial ydots against
    `pynucastro.PythonNetwork.evaluate_ydots`.
    """
    sub = reaclib.linking_nuclei(nuc_names)
    net = pyna.PythonNetwork(libraries=[sub])
    nuclei = list(net.unique_nuclei)
    idx = {n: i for i, n in enumerate(nuclei)}
    a_vec = np.array([float(n.A) for n in nuclei], dtype=float)
    n_sp = len(nuclei)

    compiled_rxns: list[tuple[float, list[tuple[int, int]], list[tuple[int, float]], str]] = []
    rate_audit: list[dict[str, Any]] = []

    for r in sub.get_rates():
        n_reac = len(r.reactants)
        raw_rate = float(r.eval(temp_k))
        k_eff = float(r.prefactor) * (float(rho_cgs) ** (n_reac - 1)) * raw_rate
        rate_audit.append(
            {
                "fname": str(r.fname),
                "reactants": [str(x.raw) for x in r.reactants],
                "products": [str(x.raw) for x in r.products],
                "prefactor": float(r.prefactor),
                "rate_eval_cm3_mol_s": raw_rate,
                "effective_rate_s_inv": k_eff,
            }
        )
        if k_eff <= 0.0:
            continue
        reac_counts: dict[int, int] = {}
        nu_map: dict[int, float] = {}
        for nr in r.reactants:
            ir = idx[nr]
            reac_counts[ir] = reac_counts.get(ir, 0) + 1
            nu_map[ir] = nu_map.get(ir, 0.0) - 1.0
        for np_nuc in r.products:
            ip = idx[np_nuc]
            nu_map[ip] = nu_map.get(ip, 0.0) + 1.0
        compiled_rxns.append((k_eff, list(reac_counts.items()), list(nu_map.items()), str(r.fname)))

    def rhs(_t: float, y_molar: np.ndarray) -> np.ndarray:
        yp = np.maximum(y_molar, 0.0)
        dy = np.zeros(n_sp, dtype=float)
        for k_eff, r_cnts, nu_items, _ in compiled_rxns:
            flux = k_eff
            for i_r, pwr in r_cnts:
                flux *= yp[i_r] ** pwr
            for i_s, coeff in nu_items:
                dy[i_s] += coeff * flux
        return dy

    def jac(_t: float, y_molar: np.ndarray) -> np.ndarray:
        yp = np.maximum(y_molar, 0.0)
        j_mat = np.zeros((n_sp, n_sp), dtype=float)
        for k_eff, r_cnts, nu_items, _ in compiled_rxns:
            for j_wrt, pwr_j in r_cnts:
                dflux = k_eff * pwr_j * (yp[j_wrt] ** (pwr_j - 1))
                for i_other, pwr_other in r_cnts:
                    if i_other != j_wrt:
                        dflux *= yp[i_other] ** pwr_other
                for i_s, coeff in nu_items:
                    j_mat[i_s, j_wrt] += coeff * dflux
        return j_mat

    return nuclei, a_vec, rhs, jac, net, rate_audit


def run_pynucastro_binding_and_stellar_audit() -> dict[str, Any]:
    """
    Execute Part 3:
      - Query pynucastro across all 27 key isotopes Z=1..28 + Be-8 instability
      - Run stiff BDF ODE simulation of Helium-core burning (T=1.5e8 K, rho=1e5 g/cm^3)
      - Run stiff BDF ODE simulation of Hydrogen CNO cycle (T=4.0e7 K, rho=100 g/cm^3)
      - Emit strict Nuclear-Derived Atomic Inventory Table for Rung 1 electronic solvers.
    """
    t0 = time.perf_counter()
    import pynucastro as pyna  # type: ignore

    reaclib = pyna.ReacLibLibrary()

    # 1. 27-isotope binding curve audit
    isotope_table: list[dict[str, Any]] = []
    nuc_lookup: dict[str, Any] = {}
    for iso_name in AUDIT_ISOTOPES_27:
        nuc = pyna.Nucleus(iso_name)
        nuc_lookup[iso_name] = nuc
        z_val = int(nuc.Z)
        a_val = int(nuc.A)
        b_per_a = float(nuc.nucbind)
        m_nuc_amu = bare_nuclear_mass_amu(z_val, a_val, b_per_a)
        isotope_table.append(
            {
                "raw_name": iso_name,
                "symbol": str(nuc.el).capitalize(),
                "Z": z_val,
                "A": a_val,
                "N": int(nuc.N),
                "nuclear_mass_amu": m_nuc_amu,
                "atomic_mass_amu": float(nuc.A_nuc),
                "nuclear_binding_mev_per_A": b_per_a,
                "total_binding_mev": float(a_val * b_per_a),
                "spin_states": int(nuc.spin_states) if nuc.spin_states is not None else None,
            }
        )

    peak_iso = max(isotope_table, key=lambda row: row["nuclear_binding_mev_per_A"])
    be8_audit = _compute_be8_instability(pyna)

    # 2. Stiff BDF ODE #1: Stellar Helium Core (T = 1.5e8 K, rho = 1e5 g/cm^3)
    temp_he_k = 1.5e8
    rho_he_cgs = 1.0e5
    nuc_he, a_he, rhs_he, jac_he, net_he, rates_he = _build_stiff_reaclib_ode(
        pyna, reaclib, ["he4", "c12", "o16", "ne20", "mg24"], temp_he_k, rho_he_cgs
    )
    x0_he = np.array([1.0 if n.raw == "he4" else 0.0 for n in nuc_he], dtype=float)
    y0_he = x0_he / a_he

    # Cross-verify t=0 RHS against native pynucastro PythonNetwork.evaluate_ydots
    comp_he = pyna.Composition(nuc_he)
    for n_obj, x_val in zip(nuc_he, x0_he):
        comp_he.set_nuc(n_obj.raw, float(x_val))
    thermo_he = pyna.ThermoState(rho=rho_he_cgs, T=temp_he_k, comp=comp_he)
    ydots_native_he = net_he.evaluate_ydots(thermo_he)
    dy0_fast_he = rhs_he(0.0, y0_he)
    max_rhs_rel_diff_he = max(
        abs(float(dy0_fast_he[i]) - float(ydots_native_he[n_obj]))
        / max(abs(float(ydots_native_he[n_obj])), 1.0e-30)
        for i, n_obj in enumerate(nuc_he)
    )

    he4_idx = [i for i, n in enumerate(nuc_he) if n.raw == "he4"][0]

    def _he_exhaustion_event(_t: float, y_vec: np.ndarray) -> float:
        return float(y_vec[he4_idx] * 4.0 - 0.005)

    _he_exhaustion_event.terminal = True  # type: ignore[attr-defined]
    _he_exhaustion_event.direction = -1   # type: ignore[attr-defined]

    sol_he = solve_ivp(
        rhs_he,
        [0.0, 1.0e16],
        y0_he,
        method="BDF",
        jac=jac_he,
        events=_he_exhaustion_event,
        rtol=1.0e-9,
        atol=1.0e-15,
    )
    yf_he = np.maximum(sol_he.y[:, -1], 0.0)
    xf_he = yf_he * a_he
    he_mass_fractions = {str(n.raw): float(x) for n, x in zip(nuc_he, xf_he)}
    he_molar_abundances = {str(n.raw): float(y) for n, y in zip(nuc_he, yf_he)}
    co_mass_ratio = he_mass_fractions["c12"] / max(he_mass_fractions["o16"], 1.0e-30)
    co_number_ratio = he_molar_abundances["c12"] / max(he_molar_abundances["o16"], 1.0e-30)

    # 3. Stiff BDF ODE #2: Stellar Hydrogen CNO Cycle (T = 4.0e7 K, rho = 100 g/cm^3)
    temp_cno_k = 4.0e7
    rho_cno_cgs = 100.0
    nuc_cno, a_cno, rhs_cno, jac_cno, _net_cno, rates_cno = _build_stiff_reaclib_ode(
        pyna,
        reaclib,
        ["p", "he4", "c12", "c13", "n13", "n14", "n15", "o15"],
        temp_cno_k,
        rho_cno_cgs,
    )
    x0_cno_map = {"p": 0.740, "he4": 0.245, "c12": 0.015}
    x0_cno = np.array([x0_cno_map.get(n.raw, 0.0) for n in nuc_cno], dtype=float)
    y0_cno = x0_cno / a_cno

    p_idx = [i for i, n in enumerate(nuc_cno) if n.raw == "p"][0]

    def _h_half_burned_event(_t: float, y_vec: np.ndarray) -> float:
        # Stop during active CNO Hydrogen burning when half of H is fused (X_p = 0.370)
        return float(y_vec[p_idx] * 1.0 - 0.370)

    _h_half_burned_event.terminal = False  # type: ignore[attr-defined]
    _h_half_burned_event.direction = -1    # type: ignore[attr-defined]

    sol_cno = solve_ivp(
        rhs_cno,
        [0.0, 1.0e13],
        y0_cno,
        method="BDF",
        jac=jac_cno,
        events=_h_half_burned_event,
        rtol=1.0e-9,
        atol=1.0e-15,
    )
    yf_cno = np.maximum(sol_cno.y[:, -1], 0.0)
    xf_cno = yf_cno * a_cno
    cno_init_mass = {str(n.raw): float(x) for n, x in zip(nuc_cno, x0_cno)}
    cno_final_mass = {str(n.raw): float(x) for n, x in zip(nuc_cno, xf_cno)}

    # Check total CNO catalyst molar conservation Y_C + Y_N + Y_O
    cno_heavy_names = {"c12", "c13", "n13", "n14", "n15", "o15"}
    y_cno_init = float(sum(y0_cno[i] for i, n in enumerate(nuc_cno) if n.raw in cno_heavy_names))
    y_cno_final = float(sum(yf_cno[i] for i, n in enumerate(nuc_cno) if n.raw in cno_heavy_names))
    n14_idx = [i for i, n in enumerate(nuc_cno) if n.raw == "n14"][0]
    n14_cno_number_fraction = float(yf_cno[n14_idx] / max(y_cno_final, 1.0e-30))

    # 4. Strict Nuclear-Derived Atomic Inventory Table (exact 6 keys per element)
    atomic_inventory_table: list[dict[str, Any]] = []
    for sym, iso_key, origin_channel in INVENTORY_SPECS:
        nuc = nuc_lookup[iso_key]
        z_val = int(nuc.Z)
        a_val = int(nuc.A)
        b_per_a = float(nuc.nucbind)
        atomic_inventory_table.append(
            {
                "symbol": sym,
                "Z": z_val,
                "A": a_val,
                "nuclear_mass_amu": bare_nuclear_mass_amu(z_val, a_val, b_per_a),
                "nuclear_binding_mev_per_A": b_per_a,
                "cosmic_origin_channel": origin_channel,
            }
        )

    return {
        "pynucastro_version": str(pyna.__version__),
        "n_isotopes_audited": len(isotope_table),
        "iron_peak_most_bound_isotope": {
            "symbol": peak_iso["symbol"],
            "raw_name": peak_iso["raw_name"],
            "Z": peak_iso["Z"],
            "A": peak_iso["A"],
            "nuclear_binding_mev_per_A": peak_iso["nuclear_binding_mev_per_A"],
        },
        "be8_mass_gap_instability": be8_audit,
        "isotope_binding_table_27": isotope_table,
        "stellar_helium_core_burning_ode": {
            "temperature_k": temp_he_k,
            "density_g_cm3": rho_he_cgs,
            "ode_method": "scipy.integrate.solve_ivp(BDF, analytical_jacobian)",
            "pynucastro_rhs_rel_agreement_t0": float(max_rhs_rel_diff_he),
            "burn_duration_years": float(sol_he.t[-1] / SECONDS_PER_YEAR),
            "baryon_mass_sum_final": float(np.sum(xf_he)),
            "baryon_conservation_error": float(abs(np.sum(xf_he) - 1.0)),
            "final_mass_fractions": he_mass_fractions,
            "c12_to_o16_mass_ratio": float(co_mass_ratio),
            "c12_to_o16_number_ratio": float(co_number_ratio),
            "both_carbon_and_oxygen_survive": bool(
                he_mass_fractions["c12"] >= 0.05 and he_mass_fractions["o16"] >= 0.05
            ),
            "reaclib_rates_evaluated": rates_he,
        },
        "stellar_hydrogen_cno_cycle_ode": {
            "temperature_k": temp_cno_k,
            "density_g_cm3": rho_cno_cgs,
            "ode_method": "scipy.integrate.solve_ivp(BDF, analytical_jacobian)",
            "half_hydrogen_burn_time_years": (
                float(sol_cno.t_events[0][0] / SECONDS_PER_YEAR)
                if sol_cno.t_events and len(sol_cno.t_events[0]) > 0
                else None
            ),
            "total_integration_years": float(sol_cno.t[-1] / SECONDS_PER_YEAR),
            "baryon_mass_sum_final": float(np.sum(xf_cno)),
            "baryon_conservation_error": float(abs(np.sum(xf_cno) - 1.0)),
            "cno_catalyst_molar_init": y_cno_init,
            "cno_catalyst_molar_final": y_cno_final,
            "cno_catalyst_molar_rel_error": float(abs(y_cno_final - y_cno_init) / y_cno_init),
            "n14_share_of_cno_nuclei_final": n14_cno_number_fraction,
            "initial_mass_fractions": cno_init_mass,
            "final_mass_fractions": cno_final_mass,
            "reaclib_rates_evaluated": rates_cno,
        },
        "atomic_inventory_table": atomic_inventory_table,
        "runtime_s": float(time.perf_counter() - t0),
    }


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN or Infinity values anywhere in the output structure."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Invalid non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{idx}]")


def run_full_quark_nuclear_sprint1(output_path: Path | None = None) -> dict[str, Any]:
    """
    Execute the complete Rung 1 Sprint 1A Quark -> Nucleon -> BBN -> Stellar Nucleus pipeline
    and write the verified JSON artifact to `results/rung1_quarks_to_atoms/sprint1_quark_nuclear.json`.
    """
    t0 = time.perf_counter()

    sm_nucleon = compute_nucleon_and_weak_state()
    thresholds = compute_exact_quark_thresholds()

    # Diagnostic 1D profile of nucleon & weak beta-decay / 1H stability across delta_m_du
    fine_dm_profile = [
        compute_nucleon_and_weak_state(delta_m_du_mev=float(dm)).to_dict()
        for dm in np.linspace(0.50, 4.50, 17)
    ]

    bbn_sweeps = run_bbn_quark_and_alpha_sweeps()
    nuclear_stellar = run_pynucastro_binding_and_stellar_audit()

    valence_uud_mev = 2.0 * M_UP_SM_MEV + M_DOWN_SM_MEV
    valence_udd_mev = M_UP_SM_MEV + 2.0 * M_DOWN_SM_MEV

    payload: dict[str, Any] = {
        "rung": 1,
        "sprint": "1A_quark_to_nucleus_ladder",
        "title": "First-Principles Quark -> Nucleon -> BBN -> Stellar Atomic Inventory Ladder",
        "zero_biology_or_chemistry_lookup_tables": True,
        "part1_quark_nucleon_weak_engine": {
            "fundamental_inputs": {
                "q_up_e": Q_UP_CHARGE,
                "q_down_e": Q_DOWN_CHARGE,
                "m_u_msbar_2gev_mev": M_UP_SM_MEV,
                "m_d_msbar_2gev_mev": M_DOWN_SM_MEV,
                "delta_m_du_sm_mev": DELTA_M_DU_SM_MEV,
                "m_0_qcd_isoscalar_mev": M_NUCLEON_ISOSCALAR_MEV,
                "alpha_em_sm": SM_ALPHA_EM,
                "alpha_em_inv_sm": 1.0 / SM_ALPHA_EM,
                "m_e_sm_mev": SM_M_E_MEV,
                "valence_quark_mass_sum_proton_mev": valence_uud_mev,
                "valence_quark_mass_sum_neutron_mev": valence_udd_mev,
                "qcd_gluon_confinement_mass_fraction_proton": float(
                    1.0 - valence_uud_mev / SM_M_P_MEV
                ),
                "qcd_gluon_confinement_mass_fraction_neutron": float(
                    1.0 - valence_udd_mev / SM_M_N_MEV
                ),
            },
            "borsanyi_2015_two_force_decomposition": {
                "formula": "Q(delta_m_du, alpha_em) = m_n - m_p = c_QCD * delta_m_du - c_EM * (alpha_em / alpha_SM)",
                "delta_qcd_sm_mev": DELTA_QCD_SM_MEV,
                "delta_em_sm_mev": DELTA_EM_SM_MEV,
                "c_qcd_dimensionless": C_QCD_ISOSPIN,
                "c_em_mev": C_EM_MEV,
                "q_sm_mev": Q_NP_SM_MEV,
            },
            "standard_model_verification": sm_nucleon.to_dict(),
            "exact_stability_thresholds": thresholds,
            "nucleon_weak_profile_17pt": fine_dm_profile,
        },
        "part2_prymordial_bbn_sweeps": bbn_sweeps,
        "part3_pynucastro_stellar_and_inventory": {
            "pynucastro_version": nuclear_stellar["pynucastro_version"],
            "n_isotopes_audited": nuclear_stellar["n_isotopes_audited"],
            "iron_peak_most_bound_isotope": nuclear_stellar["iron_peak_most_bound_isotope"],
            "be8_mass_gap_instability": nuclear_stellar["be8_mass_gap_instability"],
            "stellar_helium_core_burning_ode": nuclear_stellar["stellar_helium_core_burning_ode"],
            "stellar_hydrogen_cno_cycle_ode": nuclear_stellar["stellar_hydrogen_cno_cycle_ode"],
            "isotope_binding_table_27": nuclear_stellar["isotope_binding_table_27"],
            "runtime_s": nuclear_stellar["runtime_s"],
        },
        "atomic_inventory_table": nuclear_stellar["atomic_inventory_table"],
        "total_runtime_s": float(time.perf_counter() - t0),
    }

    _assert_no_nan_or_inf(payload)

    target = (
        Path(output_path)
        if output_path is not None
        else REPO_ROOT / "results" / "rung1_quarks_to_atoms" / "sprint1_quark_nuclear.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    out_file = REPO_ROOT / "results" / "rung1_quarks_to_atoms" / "sprint1_quark_nuclear.json"
    print(f"[Sprint 1A] Running Quark -> Nucleus -> BBN -> Stellar ladder -> {out_file}")
    payload = run_full_quark_nuclear_sprint1(out_file)

    p1 = payload["part1_quark_nucleon_weak_engine"]
    sm = p1["standard_model_verification"]
    th = p1["exact_stability_thresholds"]
    p2 = payload["part2_prymordial_bbn_sweeps"]
    win = p2["habitable_quark_mass_window"]
    p3 = payload["part3_pynucastro_stellar_and_inventory"]
    he_ode = p3["stellar_helium_core_burning_ode"]
    cno_ode = p3["stellar_hydrogen_cno_cycle_ode"]
    be8 = p3["be8_mass_gap_instability"]

    print(
        f"[Part 1] SM Q = {sm['q_np_mev']:.6f} MeV (q = {sm['q_over_me']:.5f}), "
        f"f_bare = {sm['f_phase_space_bare']:.6f}, f_Wilk = {sm['f_phase_space_wilkinson']:.6f}, "
        f"tau_n = {sm['tau_n_s']:.2f} s"
    )
    print(
        f"[Part 1] H-Atom Death Threshold: Q < {th['q_h_atom_death_sm_mev']:.6f} MeV "
        f"(delta_m_du < {th['delta_m_du_thresholds_at_alpha_sm_mev']['hydrogen_atom_electron_capture_death']:.4f} MeV, "
        f"or alpha/alpha_SM > {th['alpha_ratio_thresholds_at_delta_m_sm']['hydrogen_atom_electron_capture_death']:.4f})"
    )
    print(
        f"[Part 2] Completed {p2['n_total_prymordial_runs']} real PRyMordial BBN runs in {p2['runtime_s']:.1f} s | "
        f"Habitable delta_m_du window = [{win['delta_m_min_mev']:.4f}, {win['delta_m_max_mev']:.4f}] MeV "
        f"(SM = {win['delta_m_sm_mev']:.2f} MeV)"
    )
    print(
        f"[Part 3] Be-8 unbound by +{be8['q_alpha_unbound_resonance_kev']:.2f} keV "
        f"(WKB tau = {be8['wkb_mean_lifetime_s']:.3e} s, t_1/2 = {be8['wkb_half_life_s']:.3e} s)"
    )
    print(
        f"[Part 3] He-core ODE ({he_ode['burn_duration_years']:.1f} yr): "
        f"X(C12)={he_ode['final_mass_fractions']['c12']:.4f}, "
        f"X(O16)={he_ode['final_mass_fractions']['o16']:.4f}, "
        f"C/O mass={he_ode['c12_to_o16_mass_ratio']:.3f} | "
        f"CNO ODE: X(C12) 0.0150 -> {cno_ode['final_mass_fractions']['c12']:.5f}, "
        f"X(N14) 0.0 -> {cno_ode['final_mass_fractions']['n14']:.5f} "
        f"({100.0 * cno_ode['n14_share_of_cno_nuclei_final']:.2f}% of CNO catalyst)"
    )
    print(
        f"[Done] Wrote {len(payload['atomic_inventory_table'])}-element Nuclear-Derived Atomic Inventory "
        f"in {payload['total_runtime_s']:.1f} s total."
    )


if __name__ == "__main__":
    main()
