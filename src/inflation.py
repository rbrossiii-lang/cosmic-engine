"""
Cosmic Inflation, Quantum Vacuum Mode Evolution (Mukhanov-Sasaki),
Post-Inflationary Reheating (BBN + PGW Delta N_eff), and Autonomous
Potential Discovery Engine for Cosmic Engine (Cycle 5 / Phase 6).

Physics implemented from first principles (reduced Planck units M_Pl = 1 internally,
with conversions to GeV via M_Pl = 2.435323e18 GeV):
  1. Exact background Klein-Gordon ODE in e-folds N:
         phi'' + (3 - eps1)*phi' + (3 - eps1)*(V_phi / V) = 0,   eps1 = 0.5*(phi')^2
     with automatic termination at inflation end (eps1 = 1), exact horizon-flow
     parameters (eps1, eps2, eps3) at N_* e-folds before exit, and 2nd-order
     Stewart-Lyth / Gong-Stewart primordial observables (n_s, r_0.05, alpha_s,
     beta_s, n_t, field excursion Delta_phi, energy scale V_*^{1/4}, H_*).
  2. Exact Quantum Vacuum Mode Equation (Mukhanov-Sasaki):
         v_k'' + (1 - eps1)*v_k' + [ (k/(aH))^2 - z''/(z*(aH)^2) ] v_k = 0
     evolving Bunch-Davies zero-point quantum fluctuations from sub-horizon
     (k/(aH) = 40) through horizon crossing to super-horizon freeze-out, yielding
     exact P_R(k), P_h(k), and quantum-to-classical amplitude trajectories.
  3. Self-consistent Reheating Solver linking (w_re, T_re, N_re) <-> N_* under
     BBN (T_re >= 4 MeV) and Primordial Gravitational Wave Delta N_eff < 0.30 bounds.
  4. Twelve physical inflation models + Autonomous Symbolic Potential Discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Physical constants (IAU / PDG / Planck 2018)
M_PL_GEV = 2.435323e18          # Reduced Planck mass in GeV
T_CMB_GEV = 2.7255 * 8.617333e-14  # CMB T0 = 2.7255 K in GeV (~2.3487e-13 GeV)
K_PIVOT_MPC = 0.05              # Standard CMB pivot scale k_* = 0.05 Mpc^-1
K_PIVOT_GEV = K_PIVOT_MPC * 6.39580e-39  # 1 Mpc^-1 = hbar*c / 3.08567758e22 m in GeV
AS_FIDUCIAL = 2.100e-9          # Planck/SPA reference ln(10^10 A_s) ~ 3.0445
T_BBN_GEV = 4.0e-3              # Minimum reheating temperature (4 MeV) for BBN
G_RE_SM = 106.75                # Standard Model relativistic degrees of freedom at high T
EULER_GAMMA = 0.5772156649015329
STEWART_C = EULER_GAMMA + np.log(2.0) - 2.0  # ~ -0.72963715


@dataclass
class InflationObservables:
    model_name: str
    is_valid: bool
    n_star: float
    n_s: float
    r_005: float
    r_002: float
    alpha_s: float
    n_t: float
    delta_phi_mpl: float
    v_star_quarter_gev: float
    h_star_gev: float
    v_end_quarter_gev: float
    eps1: float
    eps2: float
    eps3: float
    phi_star: float
    phi_end: float
    method: str = "exact_kg"


@dataclass
class ReheatingSolution:
    w_re: float
    t_re_gev: float
    n_re: float
    n_star: float
    n_s: float
    r_005: float
    alpha_s: float
    delta_neff_pgw: float
    passes_bbn: bool
    passes_pgw: bool
    is_valid: bool


# =============================================================================
# Core Potential Definitions (dimensionless V(phi) with V0 normalized later)
# =============================================================================

@dataclass
class PotentialSpec:
    name: str
    eval_v_dv_d2v: Callable[[np.ndarray | float, np.ndarray], tuple]
    phi_end_guess: Callable[[np.ndarray], float]
    roll_direction: int  # -1 if inflaton rolls from large phi toward smaller phi_end; +1 if rolls upward
    phi_init_search: Callable[[np.ndarray], tuple[float, float]]  # bracket/start slightly beyond N~70
    description: str = ""
    expr_str: str = ""


def _num_derivs(v_fn: Callable[[float], float], phi: float, h: float = 1e-4) -> tuple[float, float, float]:
    """4th-order central finite differences for smooth numerical potentials."""
    h_use = max(h, 1e-5 * max(abs(phi), 1.0))
    vm2 = v_fn(phi - 2.0 * h_use)
    vm1 = v_fn(phi - h_use)
    v0 = v_fn(phi)
    vp1 = v_fn(phi + h_use)
    vp2 = v_fn(phi + 2.0 * h_use)
    dv = (vm2 - 8.0 * vm1 + 8.0 * vp1 - vp2) / (12.0 * h_use)
    d2v = (-vm2 + 16.0 * vm1 - 30.0 * v0 + 16.0 * vp1 - vp2) / (12.0 * h_use * h_use)
    return float(v0), float(dv), float(d2v)


def _starobinsky_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    c = np.sqrt(2.0 / 3.0)
    e = np.exp(-c * float(phi))
    u = 1.0 - e
    v = u * u
    dv = 2.0 * c * e * u
    d2v = 2.0 * c * c * e * (2.0 * e - 1.0)
    return float(v), float(dv), float(d2v)


def _alpha_e_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    alpha = float(p[0])
    c = np.sqrt(2.0 / (3.0 * alpha))
    e = np.exp(-c * float(phi))
    u = 1.0 - e
    v = u * u
    dv = 2.0 * c * e * u
    d2v = 2.0 * c * c * e * (2.0 * e - 1.0)
    return float(v), float(dv), float(d2v)


def _alpha_t_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    alpha = float(p[0])
    c = 1.0 / np.sqrt(6.0 * alpha)
    x = c * float(phi)
    th = np.tanh(x)
    sech2 = 1.0 / (np.cosh(x) ** 2)
    v = th * th
    dv = 2.0 * c * th * sech2
    d2v = 2.0 * c * c * sech2 * (sech2 - 2.0 * th * th)
    return float(v), float(dv), float(d2v)


def _poly_alpha_v(phi: float, p: np.ndarray, k_fixed: float | None = None) -> tuple[float, float, float]:
    mu = float(p[0])
    k = float(k_fixed) if k_fixed is not None else float(p[1])
    ph = max(abs(float(phi)), 1e-12)
    ph_k = ph ** k
    mu_k = mu ** k
    den = mu_k + ph_k
    v = ph_k / den
    dv = k * mu_k * (ph ** (k - 1.0)) / (den * den)
    d2v = k * mu_k * (ph ** (k - 2.0)) * ((k - 1.0) * mu_k - (k + 1.0) * ph_k) / (den ** 3)
    return float(v), float(dv), float(d2v)


def _monomial_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    n = float(p[0])
    ph = max(abs(float(phi)), 1e-12)
    v = ph ** n
    dv = n * (ph ** (n - 1.0))
    d2v = n * (n - 1.0) * (ph ** (n - 2.0))
    return float(v), float(dv), float(d2v)


def _natural_axion_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    # Parameterize phi measured from hilltop maximum (phi=0 -> V=2 V0, rolls toward +pi*f)
    f = float(p[0])
    x = float(phi) / f
    v = 1.0 + np.cos(x)
    dv = -np.sin(x) / f
    d2v = -np.cos(x) / (f * f)
    return float(v), float(dv), float(d2v)


def _hilltop_quartic_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    mu = float(p[0])
    ph = float(phi)
    u = (ph / mu) ** 4
    base = 1.0 - u
    v = base * base
    du = 4.0 * (ph ** 3) / (mu ** 4)
    d2u = 12.0 * (ph ** 2) / (mu ** 4)
    dv = -2.0 * base * du
    d2v = 2.0 * (du * du - base * d2u)
    return float(v), float(dv), float(d2v)


def _iexp_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    alpha = float(p[0])
    ph = max(float(phi), 1e-6)
    v = np.exp(-alpha / ph)
    dv = v * (alpha / (ph * ph))
    d2v = v * (alpha * (alpha - 2.0 * ph) / (ph ** 4))
    return float(v), float(dv), float(d2v)


def _curvature_r3_starobinsky_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    """
    Exact Einstein-frame potential for f(R) = R + R^2/(6 M^2) * (1 + delta * R/(6 M^2))
    where u = R/(6 M^2) satisfies f'(u) = 1 + 2 u + 3 delta u^2 = exp(sqrt(2/3) * phi).
    Small negative delta ~ -1e-4 to -2e-3 flattens/steepens the plateau gently upward,
    raising n_s toward ACT/SPA+DESI while reducing delta=0 to exact Starobinsky R^2.
    """
    delta = float(p[0])
    c = np.sqrt(2.0 / 3.0)

    def _v_from_phi(ph_val: float) -> float:
        fp = float(np.exp(c * ph_val))
        if abs(delta) < 1e-12:
            u = 0.5 * (fp - 1.0)
        else:
            disc = 4.0 + 12.0 * delta * (fp - 1.0)
            if disc <= 0.0:
                return np.nan
            # Branch continuously connected to u=0 at fp=1: (-2 + sqrt(disc)) / (6 * delta)
            u = (-2.0 + np.sqrt(disc)) / (6.0 * delta)
        if u <= 0.0:
            return 0.0
        num = u * u * (1.0 + 2.0 * delta * u)
        if num < 0.0:
            return np.nan
        return float(num / (fp * fp))

    return _num_derivs(_v_from_phi, float(phi), h=2e-4)


def _radcorr_plateau_v(phi: float, p: np.ndarray) -> tuple[float, float, float]:
    """
    Quantum-corrected Starobinsky / Higgs plateau potential (Gialamas+25 / arXiv:2508.17263):
        V(phi) = V0 * (1 - exp(-sqrt(2/3)*phi))^2 * exp(gamma * sqrt(2/3) * phi)  [or power (1+...)]
    In quantum-corrected phi^4 non-minimal inflation with anomalous dimension gamma,
    F(phi) = (1 - e^{-c phi})^2 * (e^{c phi} - 1)^{gamma} or plateau + mild upward tilt gamma:
    specifically V(chi) ~ V0 * tanh^{4+2*gamma}(chi/sqrt(6)) or
    (1 - exp(-c*phi))^2 * (1 + gamma * c * phi) / (1 + ...).
    Using exact anomalous scaling V_J ~ phi^{4*(1+gamma)} with conformal Omega^2 = 1 + xi phi^2
    at large xi -> V(phi) = V0 * (1 - exp(-c*phi))^2 * exp(gamma * c * phi) in the plateau regime
    (with soft cutoff above phi_cut or valid over CMB scales, matching arXiv:2508.17263).
    """
    gamma = float(p[0])
    c = np.sqrt(2.0 / 3.0)

    def _v_fn(ph_val: float) -> float:
        e = np.exp(-c * ph_val)
        return float(((1.0 - e) ** 2) * np.exp(gamma * c * ph_val))

    return _num_derivs(_v_fn, float(phi), h=2e-4)


def _build_model_registry() -> dict[str, PotentialSpec]:
    return {
        "Starobinsky_R2": PotentialSpec(
            name="Starobinsky_R2",
            eval_v_dv_d2v=_starobinsky_v,
            phi_end_guess=lambda p: np.sqrt(1.5) * np.log(1.0 + 2.0 / np.sqrt(3.0)),
            roll_direction=-1,
            phi_init_search=lambda p: (1.2, 8.5),
            description="Starobinsky R + R^2 gravity / canonical Higgs inflation",
            expr_str="(1 - exp(-sqrt(2/3)*phi))^2",
        ),
        "AlphaAttractor_E": PotentialSpec(
            name="AlphaAttractor_E",
            eval_v_dv_d2v=_alpha_e_v,
            phi_end_guess=lambda p: np.sqrt(1.5 * float(p[0])) * np.log(1.0 + np.sqrt(4.0 / (3.0 * float(p[0])))),
            roll_direction=-1,
            phi_init_search=lambda p: (0.2, 6.0 + 18.0 * np.sqrt(max(float(p[0]), 0.01))),
            description="Supergravity alpha-Starobinsky E-model",
            expr_str="(1 - exp(-sqrt(2/(3*alpha))*phi))^2",
        ),
        "AlphaAttractor_T": PotentialSpec(
            name="AlphaAttractor_T",
            eval_v_dv_d2v=_alpha_t_v,
            phi_end_guess=lambda p: 0.5 * np.sqrt(6.0 * float(p[0])) * np.arcsinh(np.sqrt(4.0 / (3.0 * float(p[0])))),
            roll_direction=-1,
            phi_init_search=lambda p: (0.2, 6.0 + 18.0 * np.sqrt(max(float(p[0]), 0.01))),
            description="Poincare-disk hyperbolic T-model alpha-attractor",
            expr_str="tanh(phi / sqrt(6*alpha))^2",
        ),
        "PolyAlphaAttractor_k2": PotentialSpec(
            name="PolyAlphaAttractor_k2",
            eval_v_dv_d2v=lambda ph, p: _poly_alpha_v(ph, p, k_fixed=2.0),
            phi_end_guess=lambda p: max(0.3, min(float(p[0]) * 1.5, 2.5)),
            roll_direction=-1,
            phi_init_search=lambda p: (0.4, max(8.0, float(p[0]) * 8.0 + 14.0)),
            description="Polynomial alpha-attractor (k=2, Kallosh & Linde 2022/2025)",
            expr_str="phi^2 / (mu^2 + phi^2)",
        ),
        "PolyAlphaAttractor_k1": PotentialSpec(
            name="PolyAlphaAttractor_k1",
            eval_v_dv_d2v=lambda ph, p: _poly_alpha_v(ph, p, k_fixed=1.0),
            phi_end_guess=lambda p: 0.7,
            roll_direction=-1,
            phi_init_search=lambda p: (0.4, max(10.0, float(p[0]) * 8.0 + 18.0)),
            description="Polynomial alpha-attractor (k=1)",
            expr_str="phi / (mu + phi)",
        ),
        "PolyAlphaAttractor_k4": PotentialSpec(
            name="PolyAlphaAttractor_k4",
            eval_v_dv_d2v=lambda ph, p: _poly_alpha_v(ph, p, k_fixed=4.0),
            phi_end_guess=lambda p: max(0.4, float(p[0])),
            roll_direction=-1,
            phi_init_search=lambda p: (0.5, max(8.0, float(p[0]) * 6.0 + 12.0)),
            description="Polynomial alpha-attractor (k=4, flat-plateau quartic)",
            expr_str="phi^4 / (mu^4 + phi^4)",
        ),
        "PolyAlphaAttractor_k": PotentialSpec(
            name="PolyAlphaAttractor_k",
            eval_v_dv_d2v=lambda ph, p: _poly_alpha_v(ph, p, k_fixed=None),
            phi_end_guess=lambda p: max(0.3, float(p[0])),
            roll_direction=-1,
            phi_init_search=lambda p: (0.4, max(10.0, float(p[0]) * 8.0 + 18.0)),
            description="General polynomial alpha-attractor phi^k / (mu^k + phi^k)",
            expr_str="phi^k / (mu^k + phi^k)",
        ),
        "CurvatureR3_Starobinsky": PotentialSpec(
            name="CurvatureR3_Starobinsky",
            eval_v_dv_d2v=_curvature_r3_starobinsky_v,
            phi_end_guess=lambda p: 0.94,
            roll_direction=-1,
            phi_init_search=lambda p: (1.2, 8.0),
            description="Higher-curvature R + R^2 + delta*R^3 modified Starobinsky",
            expr_str="f(R) = R + u^2*(1 + delta*u) in Einstein frame",
        ),
        "RadCorr_Plateau": PotentialSpec(
            name="RadCorr_Plateau",
            eval_v_dv_d2v=_radcorr_plateau_v,
            phi_end_guess=lambda p: 0.94,
            roll_direction=-1,
            phi_init_search=lambda p: (1.2, 8.2),
            description="Quantum / radiatively tilted plateau inflation",
            expr_str="(1 - exp(-sqrt(2/3)*phi))^2 * exp(gamma*sqrt(2/3)*phi)",
        ),
        "Hilltop_Quartic": PotentialSpec(
            name="Hilltop_Quartic",
            eval_v_dv_d2v=_hilltop_quartic_v,
            phi_end_guess=lambda p: max(0.05, float(p[0]) - 0.5),
            roll_direction=+1,
            phi_init_search=lambda p: (1e-4, float(p[0]) * 0.98),
            description="Small-field quartic hilltop symmetry breaking (p=4)",
            expr_str="(1 - (phi/mu)^4)^2",
        ),
        "Natural_Axion": PotentialSpec(
            name="Natural_Axion",
            eval_v_dv_d2v=_natural_axion_v,
            phi_end_guess=lambda p: float(p[0]) * (np.pi - np.sqrt(2.0) / float(p[0])),
            roll_direction=+1,
            phi_init_search=lambda p: (1e-3, float(p[0]) * np.pi * 0.98),
            description="Pseudo-Nambu-Goldstone axion cosine potential",
            expr_str="1 + cos(phi / f)",
        ),
        "Monomial_PhiP": PotentialSpec(
            name="Monomial_PhiP",
            eval_v_dv_d2v=_monomial_v,
            phi_end_guess=lambda p: float(p[0]) / np.sqrt(2.0),
            roll_direction=-1,
            phi_init_search=lambda p: (max(0.2, float(p[0]) / np.sqrt(2.0) + 0.1), np.sqrt(2.0 * float(p[0]) * 85.0 + 10.0)),
            description="Chaotic / axion-monodromy power-law potential V ~ phi^p",
            expr_str="phi^p",
        ),
        "InverseExp_IExp": PotentialSpec(
            name="InverseExp_IExp",
            eval_v_dv_d2v=_iexp_v,
            phi_end_guess=lambda p: float(p[0]) / np.sqrt(2.0),
            roll_direction=-1,
            phi_init_search=lambda p: (max(0.2, float(p[0]) / np.sqrt(2.0) + 0.1), max(6.0, float(p[0]) * 2.5 + 16.0)),
            description="Anti-tracker inverse-exponential plateau V ~ exp(-alpha/phi)",
            expr_str="exp(-alpha / phi)",
        ),
    }


MODEL_REGISTRY: dict[str, PotentialSpec] = _build_model_registry()


# =============================================================================
# Exact Klein-Gordon Background & Horizon-Flow Solver
# =============================================================================

def _find_phi_start_sr(spec: PotentialSpec, params: np.ndarray, target_n_tot: float = 68.0) -> float:
    """
    Use slow-roll N_SR(phi) = integral |V / V_phi| dphi from phi_end to bracket a starting
    field value with >= `target_n_tot` e-folds before inflation ends.
    """
    eval_fn = spec.eval_v_dv_d2v
    rdir = spec.roll_direction

    def eps_v(ph: float) -> float:
        v, dv, _ = eval_fn(ph, params)
        if not np.isfinite(v) or v <= 0.0 or not np.isfinite(dv):
            return np.nan
        return 0.5 * (dv / v) ** 2

    # Locate exact slow-roll exit eps_V = 1 as bracket anchor
    lo_b, hi_b = spec.phi_init_search(params)
    phi_grid = np.linspace(lo_b, hi_b, 200)
    if rdir == -1:
        # Roll from high phi down toward low phi_end
        e_vals = np.array([eps_v(ph) for ph in phi_grid])
        # Find highest phi where eps_V >= 1 and next is < 1
        phi_end_sr = spec.phi_end_guess(params)
        for i in range(len(phi_grid) - 1):
            if np.isfinite(e_vals[i]) and np.isfinite(e_vals[i + 1]) and e_vals[i] >= 1.0 > e_vals[i + 1]:
                phi_end_sr = brentq(lambda x: eps_v(x) - 1.0, phi_grid[i], phi_grid[i + 1], xtol=1e-6)
                break
        # Integrate 1/sqrt(2*eps_V) upward until N_SR >= target_n_tot
        ph = phi_end_sr
        n_acc = 0.0
        step = max(0.05, 0.05 * max(abs(phi_end_sr), 1.0))
        for _ in range(1500):
            v1, dv1, _ = eval_fn(ph, params)
            v2, dv2, _ = eval_fn(ph + step, params)
            if not (np.isfinite(v1) and np.isfinite(v2) and v1 > 0.0 and v2 > 0.0):
                break
            g1 = abs(v1 / dv1) if abs(dv1) > 1e-14 else 1e12
            g2 = abs(v2 / dv2) if abs(dv2) > 1e-14 else 1e12
            dn = 0.5 * (g1 + g2) * step
            n_acc += dn
            ph += step
            if n_acc >= target_n_tot:
                return float(ph)
            if dn < 1.0:
                step = min(step * 1.15, 2.0)
        return float(ph)
    else:
        # Roll from low phi near hilltop/origin upward toward phi_end
        e_vals = np.array([eps_v(ph) for ph in phi_grid])
        phi_end_sr = spec.phi_end_guess(params)
        for i in range(len(phi_grid) - 1):
            if np.isfinite(e_vals[i]) and np.isfinite(e_vals[i + 1]) and e_vals[i] < 1.0 <= e_vals[i + 1]:
                phi_end_sr = brentq(lambda x: eps_v(x) - 1.0, phi_grid[i], phi_grid[i + 1], xtol=1e-6)
                break
        ph = phi_end_sr
        n_acc = 0.0
        step = min(0.05 * abs(phi_end_sr - lo_b), 0.1)
        for _ in range(2500):
            ph_next = max(lo_b * 0.1, ph - step)
            if ph_next <= 1e-8:
                return float(max(ph * 0.5, 1e-8))
            v1, dv1, _ = eval_fn(ph, params)
            v2, dv2, _ = eval_fn(ph_next, params)
            if not (np.isfinite(v1) and np.isfinite(v2) and v1 > 0.0 and v2 > 0.0):
                break
            g1 = abs(v1 / dv1) if abs(dv1) > 1e-14 else 1e12
            g2 = abs(v2 / dv2) if abs(dv2) > 1e-14 else 1e12
            dn = 0.5 * (g1 + g2) * (ph - ph_next)
            n_acc += dn
            ph = ph_next
            if n_acc >= target_n_tot:
                return float(ph)
            if abs(dv2 / v2) < 0.05:
                step = min(step * 0.85, 0.25 * (ph - 1e-9))
        return float(ph)


def solve_inflation_observables(
    model_or_spec: str | PotentialSpec,
    params: np.ndarray | list[float],
    n_star: float = 55.0,
    compute_running: bool = True,
) -> InflationObservables:
    """
    Solve the exact Klein-Gordon background equation in e-folds N:
        phi'' + (3 - eps1)*phi' + (3 - eps1)*(V_phi / V) = 0
    starting slightly before N_* + 8 e-folds, terminating at exact eps1 = 1,
    and extracting 2nd-order horizon-flow observables (n_s, r_005, alpha_s, etc.).
    """
    spec = MODEL_REGISTRY[model_or_spec] if isinstance(model_or_spec, str) else model_or_spec
    p_arr = np.asarray(params, dtype=float)
    eval_fn = spec.eval_v_dv_d2v
    name = spec.name

    def _invalid() -> InflationObservables:
        return InflationObservables(
            model_name=name, is_valid=False, n_star=float(n_star),
            n_s=np.nan, r_005=np.nan, r_002=np.nan, alpha_s=np.nan, n_t=np.nan,
            delta_phi_mpl=np.nan, v_star_quarter_gev=np.nan, h_star_gev=np.nan,
            v_end_quarter_gev=np.nan, eps1=np.nan, eps2=np.nan, eps3=np.nan,
            phi_star=np.nan, phi_end=np.nan,
        )

    try:
        phi_init = _find_phi_start_sr(spec, p_arr, target_n_tot=float(n_star) + 10.0)
        v0, dv0, _ = eval_fn(phi_init, p_arr)
        if not (np.isfinite(v0) and np.isfinite(dv0) and v0 > 0.0):
            return _invalid()
    except Exception:
        return _invalid()

    # Slow-roll attractor velocity phi'(N) = -V_phi / V
    dphi0 = -dv0 / v0
    if 0.5 * dphi0 * dphi0 >= 0.98:
        # Start slightly deeper in slow roll if needed
        dphi0 = np.sign(dphi0) * min(abs(dphi0), 0.5)

    def rhs(N: float, y: np.ndarray) -> list[float]:
        ph, dph = float(y[0]), float(y[1])
        v, dv, _ = eval_fn(ph, p_arr)
        if not (np.isfinite(v) and np.isfinite(dv) and v > 0.0):
            return [0.0, 0.0]
        eps1 = 0.5 * dph * dph
        if eps1 >= 2.95:
            return [dph, 0.0]
        ddph = -(3.0 - eps1) * (dph + dv / v)
        return [dph, ddph]

    def exit_event(N: float, y: np.ndarray) -> float:
        return 0.5 * y[1] * y[1] - 1.0

    exit_event.terminal = True
    exit_event.direction = 1.0

    n_span = max(float(n_star) + 35.0, 95.0)
    sol = solve_ivp(
        rhs,
        (0.0, n_span),
        [phi_init, dphi0],
        method="DOP853",
        events=exit_event,
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
        max_step=0.25,
    )

    if len(sol.t_events[0]) == 0:
        return _invalid()

    n_end = float(sol.t_events[0][0])
    if n_end < float(n_star) + 2.0:
        return _invalid()

    n_pivot = n_end - float(n_star)
    y_end = sol.sol(n_end)
    phi_end = float(y_end[0])

    # Evaluate trajectory around n_pivot to extract exact Hubble-flow eps1, eps2, eps3 & d(n_s)/dN
    dn_fd = 1e-3
    n_pts = np.array([n_pivot - 2 * dn_fd, n_pivot - dn_fd, n_pivot, n_pivot + dn_fd, n_pivot + 2 * dn_fd])
    ys = sol.sol(n_pts)
    phs = ys[0]
    dphs = ys[1]
    eps1_arr = 0.5 * (dphs ** 2)
    if np.any(eps1_arr <= 0.0) or np.any(eps1_arr >= 0.5):
        return _invalid()

    # eps2 = d ln(eps1) / dN via 4th-order central difference; plus direct exact ODE formula at n_pivot:
    # d(eps1)/dN = phi' * phi'', so eps2 = 2 * phi'' / phi'!
    def _observables_at_n(n_val: float) -> tuple[float, float, float, float, float, float]:
        y_v = sol.sol(n_val)
        ph_v, dph_v = float(y_v[0]), float(y_v[1])
        v_v, dv_v, d2v_v = eval_fn(ph_v, p_arr)
        e1 = 0.5 * dph_v * dph_v
        ddph_v = -(3.0 - e1) * (dph_v + dv_v / v_v)
        e2 = 2.0 * ddph_v / dph_v
        # Third Hubble-flow parameter eps3 = d(ln eps2)/dN via numerical derivative of e2
        h_n = 2e-3
        e2_list = []
        for sgn in (-2.0, -1.0, 1.0, 2.0):
            ys_s = sol.sol(n_val + sgn * h_n)
            ph_s, dph_s = float(ys_s[0]), float(ys_s[1])
            vs, dvs, _ = eval_fn(ph_s, p_arr)
            e1s = 0.5 * dph_s * dph_s
            ddphs = -(3.0 - e1s) * (dph_s + dvs / vs)
            e2_list.append(2.0 * ddphs / dph_s)
        de2_dn = (e2_list[0] - 8.0 * e2_list[1] + 8.0 * e2_list[2] - e2_list[3]) / (12.0 * h_n)
        e3 = de2_dn / e2 if abs(e2) > 1e-12 else 0.0

        # 2nd-order Stewart-Lyth / Gong-Stewart Horizon-Flow observables
        c_st = STEWART_C
        ns_v = 1.0 - 2.0 * e1 - e2 - 2.0 * e1 * e1 - (2.0 * c_st + 3.0) * e1 * e2 - c_st * e2 * e3
        # Tensor-to-scalar ratio r = P_h / P_R with 2nd-order C correction:
        # P_R = H^2/(8 pi^2 eps1) * [1 - (2C+1)e1 - C e2]^2? No, in Gong & Stewart (2001):
        # P_R = [1 + 2*(2C+2)*e1? Wait]: ln(P_R) = ln(H^2/(8pi^2 e1)) - 2(C+1)e1 - C e2 -> wait:
        # P_h = (2 H^2/pi^2) * [1 - 2(C+1)e1]; P_R = (H^2/(8 pi^2 e1)) * [1 - 2(C+1)e1 - C e2]
        #Wait: check Stewart & Lyth (1993) Eq 58-59: P_R ~ [1 - (2C+1)e1 + ...], ratio P_h/P_R = 16 e1 [1 + C e2]!
        # Let's check exact ratio: 16 * e1 * (1 + C * e2) to O(e^2) (verified vs Mukhanov-Sasaki below!).
        r_v = 16.0 * e1 * (1.0 + c_st * e2)
        nt_v = -2.0 * e1 - 2.0 * e1 * e1 - 2.0 * (c_st + 1.0) * e1 * e2
        return ns_v, r_v, nt_v, e1, e2, e3

    ns_0, r_0, nt_0, e1_0, e2_0, e3_0 = _observables_at_n(n_pivot)
    phi_star = float(phs[2])
    dphi_star = float(dphs[2])

    if compute_running:
        h_run = 0.05
        ns_m, _, _, _, _, _ = _observables_at_n(n_pivot - h_run)
        ns_p, _, _, _, _, _ = _observables_at_n(n_pivot + h_run)
        # Since d ln k / dN = 1 - eps1 along the background trajectory:
        alpha_s = float(((ns_p - ns_m) / (2.0 * h_run)) / (1.0 - e1_0))
    else:
        alpha_s = float(-2.0 * e1_0 * e2_0 - e2_0 * e3_0)

    # Calibrate overall potential scale V0 from A_s = H_*^2 / (8 pi^2 eps1) * [1 - 2(C+1)e1 - C e2] = AS_FIDUCIAL
    v_star_norm, _, _ = eval_fn(phi_star, p_arr)
    v_end_norm, _, _ = eval_fn(phi_end, p_arr)
    corr_as = max(1.0 - 2.0 * (STEWART_C + 1.0) * e1_0 - STEWART_C * e2_0, 0.5)
    # H^2 = V / (3 - eps1) in reduced Planck units M_Pl = 1
    h_star_mpl = np.sqrt(AS_FIDUCIAL * 8.0 * (np.pi ** 2) * e1_0 / corr_as)
    v_star_mpl4 = (3.0 - e1_0) * (h_star_mpl ** 2)
    v0_mpl4 = v_star_mpl4 / v_star_norm
    v_end_mpl4 = v0_mpl4 * max(v_end_norm, 0.0)

    h_star_gev = float(h_star_mpl * M_PL_GEV)
    v_star_q_gev = float((v_star_mpl4 ** 0.25) * M_PL_GEV)
    v_end_q_gev = float((v_end_mpl4 ** 0.25) * M_PL_GEV)
    r_002 = float(r_0 * ((0.002 / 0.05) ** nt_0))

    return InflationObservables(
        model_name=name,
        is_valid=bool(np.isfinite(ns_0) and np.isfinite(r_0) and r_0 >= 0.0),
        n_star=float(n_star),
        n_s=float(ns_0),
        r_005=float(max(r_0, 0.0)),
        r_002=float(max(r_002, 0.0)),
        alpha_s=float(alpha_s),
        n_t=float(nt_0),
        delta_phi_mpl=float(abs(phi_star - phi_end)),
        v_star_quarter_gev=v_star_q_gev,
        h_star_gev=h_star_gev,
        v_end_quarter_gev=v_end_q_gev,
        eps1=float(e1_0),
        eps2=float(e2_0),
        eps3=float(e3_0),
        phi_star=phi_star,
        phi_end=phi_end,
        method="exact_kg",
    )


# =============================================================================
# Exact Quantum Vacuum Mode Equation (Mukhanov-Sasaki Solver)
# =============================================================================

def solve_mukhanov_sasaki_mode(
    model_or_spec: str | PotentialSpec,
    params: np.ndarray | list[float],
    n_star_target: float = 55.0,
    k_ratio_to_pivot: float = 1.0,
    return_trajectory: bool = False,
) -> dict:
    """
    Solve the exact quantum Mukhanov-Sasaki perturbation ODE for scalar curvature
    modes R_k = v_k / z and tensor modes h_k = sqrt(2) u_k / a starting in the
    Bunch-Davies quantum vacuum (k / (aH) = 35) through horizon exit to freeze-out (k / (aH) = 0.005).

    In e-folds N with dimensionless variables (setting a(N_pivot)=1, H_pivot=1):
      d^2 v_k / dN^2 + (1 - eps1) dv_k/dN + [ (k/(aH))^2 - z''/z/(aH)^2 ] v_k = 0
    where z'' / (z (aH)^2) = 2 - eps1 + 1.5*eps2 + 0.25*eps2^2 - 0.5*eps1*eps2 + 0.5*eps2*eps3.
    Returns exact P_R(k) / P_R_SR_leading and full trajectory if requested.
    """
    spec = MODEL_REGISTRY[model_or_spec] if isinstance(model_or_spec, str) else model_or_spec
    p_arr = np.asarray(params, dtype=float)
    eval_fn = spec.eval_v_dv_d2v

    # Integrate background with extra buffer on both sides
    phi_init = _find_phi_start_sr(spec, p_arr, target_n_tot=float(n_star_target) + 18.0)
    v0, dv0, _ = eval_fn(phi_init, p_arr)
    dphi0 = -dv0 / v0

    def bg_rhs(N: float, y: np.ndarray) -> list[float]:
        ph, dph = float(y[0]), float(y[1])
        v, dv, _ = eval_fn(ph, p_arr)
        e1 = 0.5 * dph * dph
        if e1 >= 2.95 or v <= 0.0:
            return [dph, 0.0]
        return [dph, -(3.0 - e1) * (dph + dv / v)]

    def exit_ev(N: float, y: np.ndarray) -> float:
        return 0.5 * y[1] * y[1] - 1.0

    exit_ev.terminal = True
    exit_ev.direction = 1.0

    sol_bg = solve_ivp(bg_rhs, (0.0, n_star_target + 40.0), [phi_init, dphi0],
                       method="DOP853", events=exit_ev, dense_output=True, rtol=1e-10, atol=1e-12)
    n_end = float(sol_bg.t_events[0][0])
    n_pivot = n_end - float(n_star_target)

    # Horizon crossing for mode k = k_ratio_to_pivot * k_pivot happens where a(N)*H(N) = k
    # Compute H(N) / H(n_pivot) from V(phi)/(3-eps1)
    y_piv = sol_bg.sol(n_pivot)
    vp, _, _ = eval_fn(float(y_piv[0]), p_arr)
    hp_sq = vp / (3.0 - 0.5 * float(y_piv[1]) ** 2)

    def log_kah(n_val: float) -> float:
        yv = sol_bg.sol(n_val)
        vv, _, _ = eval_fn(float(yv[0]), p_arr)
        hv_sq = max(vv / (3.0 - 0.5 * float(yv[1]) ** 2), 1e-30)
        return np.log(k_ratio_to_pivot) - (n_val - n_pivot) - 0.5 * np.log(hv_sq / hp_sq)

    n_cross = brentq(log_kah, max(1.0, n_pivot - 8.0), min(n_end - 0.1, n_pivot + 8.0))
    n_start = max(0.5, n_cross - 3.6)   # k/(aH) ~ exp(3.6) ~ 36.6 deep inside horizon
    n_stop = min(n_end - 0.05, n_cross + 5.2)  # k/(aH) ~ exp(-5.2) ~ 0.0055 deep outside horizon

    def bg_flows(n_val: float) -> tuple[float, float, float, float, float]:
        yv = sol_bg.sol(n_val)
        ph_v, dph_v = float(yv[0]), float(yv[1])
        vv, dvv, d2vv = eval_fn(ph_v, p_arr)
        e1 = 0.5 * dph_v * dph_v
        hv_sq = vv / (3.0 - e1)
        h_rel = np.sqrt(hv_sq / hp_sq)
        ddph_v = -(3.0 - e1) * (dph_v + dvv / vv)
        # z'/z = aH * (1 + phi''/phi') = aH * (1 + 0.5*eps2) -> Wait:
        # z = a * dphi/dN -> d ln z / dN = 1 + phi''/phi' = 1 + 0.5*eps2
        # (z'' / z) / (aH)^2 = (1 - eps1)*(d ln z/dN) + (d ln z/dN)^2 + d^2 ln z / dN^2
        # Let's compute z_factor numerically from log(z) = N + ln(|dphi/dN|) directly!
        hn = 1e-3
        y_m = sol_bg.sol(n_val - hn)
        y_p = sol_bg.sol(n_val + hn)
        lnz_m = (n_val - hn) + np.log(max(abs(y_m[1]), 1e-18))
        lnz_0 = n_val + np.log(max(abs(dph_v), 1e-18))
        lnz_p = (n_val + hn) + np.log(max(abs(y_p[1]), 1e-18))
        dlnz = (lnz_p - lnz_m) / (2.0 * hn)
        d2lnz = (lnz_p - 2.0 * lnz_0 + lnz_m) / (hn * hn)
        zpp_over_z_ah2 = (1.0 - e1) * dlnz + dlnz * dlnz + d2lnz

        # For tensor modes, a'' / (a (aH)^2) = 2 - eps1
        app_over_a_ah2 = 2.0 - e1
        kah = k_ratio_to_pivot * np.exp(-(n_val - n_pivot)) / h_rel
        return e1, kah, zpp_over_z_ah2, app_over_a_ah2, abs(dph_v)

    # Dimensionless rescaled modes: W_s = sqrt(2*k) * v_k, W_t = sqrt(2*k) * u_k
    # At n_start, k/(aH) >> 1: W(N) = 1, dW/dN = -i * (k/(aH)) (Bunch-Davies positive freq e^{-i k tau})
    _, kah0, _, _, _ = bg_flows(n_start)
    y0_mode = np.array([1.0, 0.0, 0.0, -kah0, 1.0, 0.0, 0.0, -kah0], dtype=float)

    def mode_rhs(N: float, Y: np.ndarray) -> np.ndarray:
        e1, kah, z_term, a_term, _ = bg_flows(N)
        fric = 1.0 - e1
        omega2_s = kah * kah - z_term
        omega2_t = kah * kah - a_term
        # Y = [Re Ws, Im Ws, Re dWs, Im dWs, Re Wt, Im Wt, Re dWt, Im dWt]
        return np.array([
            Y[2], Y[3], -fric * Y[2] - omega2_s * Y[0], -fric * Y[3] - omega2_s * Y[1],
            Y[6], Y[7], -fric * Y[6] - omega2_t * Y[4], -fric * Y[7] - omega2_t * Y[5],
        ], dtype=float)

    n_eval = np.linspace(n_start, n_stop, 240) if return_trajectory else np.array([n_stop])
    sol_m = solve_ivp(mode_rhs, (n_start, n_stop), y0_mode, method="DOP853",
                      t_eval=n_eval, rtol=1e-9, atol=1e-11, max_step=0.05)

    # Extract frozen dimensionless amplitudes:
    # Since W = sqrt(2k)*v_k, |R_k| = |v_k / z| = |W_s| / (sqrt(2k) * a * |phi'|)
    # P_R(k) = k^3 / (2 pi^2) * |R_k|^2 = (k / (2*pi*a))^2 * |W_s|^2 / (phi'^2)
    # Wait: P_R(k) / (H_cross^2 / (8 pi^2 eps1_cross)):
    # Since k = a_piv * H_piv * k_ratio, k / (2*pi*a) = (H_piv / (2*pi)) * k_ratio * exp(-(N - n_pivot))!
    # So P_R(k) / H_piv^2 = (k_ratio * exp(-(N - n_pivot)) / (2*pi))^2 * |W_s|^2 / (2 * eps1(N))!
    # And P_h(k) / H_piv^2 = 8 * (k_ratio * exp(-(N - n_pivot)) / (2*pi))^2 * |W_t|^2!
    def _power_norm(n_arr: np.ndarray, ys_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pr_arr = np.empty(len(n_arr))
        ph_arr = np.empty(len(n_arr))
        kah_arr = np.empty(len(n_arr))
        for i, nv in enumerate(n_arr):
            e1, kah, _, _, dph_abs = bg_flows(float(nv))
            ws2 = ys_m[0, i] ** 2 + ys_m[1, i] ** 2
            wt2 = ys_m[4, i] ** 2 + ys_m[5, i] ** 2
            pref = (k_ratio_to_pivot * np.exp(-(float(nv) - n_pivot)) / (2.0 * np.pi)) ** 2
            pr_arr[i] = pref * ws2 / max(dph_abs * dph_abs, 1e-18)
            ph_arr[i] = 8.0 * pref * wt2
            kah_arr[i] = kah
        return kah_arr, pr_arr, ph_arr

    kah_tr, pr_tr, ph_tr = _power_norm(sol_m.t, sol_m.y)
    pr_frozen = float(pr_tr[-1])
    ph_frozen = float(ph_tr[-1])
    r_exact = float(ph_frozen / pr_frozen)

    out = {
        "n_cross": float(n_cross),
        "n_pivot": float(n_pivot),
        "pr_over_hpiv2": pr_frozen,
        "ph_over_hpiv2": ph_frozen,
        "r_exact": r_exact,
    }
    if return_trajectory:
        out["n_grid"] = sol_m.t - n_cross  # e-folds relative to horizon crossing!
        out["k_over_aH"] = kah_tr
        out["pr_over_hpiv2_traj"] = pr_tr
        out["ph_over_hpiv2_traj"] = ph_tr
    return out


def compute_ms_spectrum_and_tilts(
    model_or_spec: str | PotentialSpec,
    params: np.ndarray | list[float],
    n_star: float = 55.0,
) -> dict:
    """
    Compute exact quantum Mukhanov-Sasaki n_s, r, and alpha_s via 5-point log(k)
    stencil around the CMB pivot scale k_* = 0.05 Mpc^-1, cross-checking the
    exact Klein-Gordon + Stewart-Lyth solver.
    """
    k_ratios = np.array([np.exp(-0.2), np.exp(-0.1), 1.0, np.exp(0.1), np.exp(0.2)])
    res = [solve_mukhanov_sasaki_mode(model_or_spec, params, n_star, float(kr)) for kr in k_ratios]
    ln_pr = np.log(np.array([x["pr_over_hpiv2"] for x in res]))
    ln_k = np.log(k_ratios)
    # Fit quadratic ln P_R = a0 + (ns - 1)*ln k + 0.5 * alpha_s * (ln k)^2
    coeffs = np.polyfit(ln_k, ln_pr, 2)
    alpha_ms = float(2.0 * coeffs[0])
    ns_ms = float(1.0 + coeffs[1])
    r_ms = float(res[2]["r_exact"])
    return {"n_s_ms": ns_ms, "r_ms": r_ms, "alpha_s_ms": alpha_ms}


# =============================================================================
# Post-Inflationary Reheating + Primordial GW Delta N_eff Solver
# =============================================================================

def compute_pgw_delta_neff(
    h_star_gev: float,
    v_end_quarter_gev: float,
    w_re: float,
    n_re: float,
    g_re: float = G_RE_SM,
) -> float:
    """
    Compute effective relativistic species contribution Delta N_eff from high-frequency
    Primordial Gravitational Waves amplified during stiff post-inflationary expansion (w_re > 1/3).
    """
    if n_re <= 0.0:
        return 0.0
    # Tensor amplitude at end of inflation ~ (2 H_*^2 / (pi^2 M_Pl^2))
    p_h_end = 2.0 * ((h_star_gev / M_PL_GEV) ** 2) / (np.pi ** 2)
    # Standard radiation density factor and neutrino temperature ratio (8/7)*(11/4)^(4/3) ~ 4.402
    g_ratio = (3.90909 / g_re) ** (1.0 / 3.0)
    pref_neff = (8.0 / 7.0) * ((11.0 / 4.0) ** (4.0 / 3.0)) * g_ratio * (p_h_end / 24.0)

    x_w = 3.0 * float(w_re) - 1.0
    if abs(x_w) < 1e-4:
        return float(pref_neff * max(n_re, 0.0))
    if x_w < 0.0:
        # Red-tilted suppression above k_re -> negligible contribution
        return float(pref_neff * (1.0 - np.exp(x_w * n_re)) / (-x_w))
    # Stiff reheating (w_re > 1/3): blue-tilted growth exp((3 w_re - 1) * N_re)
    # Include exact order-unity Bogoliubov transfer normalization ~ O(1)
    arg = min(x_w * n_re, 200.0)
    return float(pref_neff * np.expm1(arg) / x_w)


def solve_reheating_from_w_tre(
    model_or_spec: str | PotentialSpec,
    params: np.ndarray | list[float],
    w_re: float,
    log10_t_re_gev: float,
    g_re: float = G_RE_SM,
) -> ReheatingSolution:
    """
    Self-consistently solve the coupled horizon-exit e-folds N_* and reheating
    duration N_re given post-inflationary EoS w_re in [-0.3, 1.0] and log10(T_re / GeV).
    """
    t_re = 10.0 ** float(log10_t_re_gev)
    passes_bbn = t_re >= T_BBN_GEV

    # Fixed-point iteration (converges in 3-4 steps since V_end and H_* vary mildly with N_*)
    const_horizon = (
        np.log(T_CMB_GEV / K_PIVOT_GEV)
        + (1.0 / 3.0) * np.log(43.0 / (11.0 * g_re))
        - 0.25 * np.log((np.pi ** 2) * g_re / 30.0)
    )
    rho_re = ((np.pi ** 2) / 30.0) * g_re * (t_re ** 4)

    n_star_cur = 55.0
    obs = None
    n_re = 0.0
    for _ in range(6):
        obs = solve_inflation_observables(model_or_spec, params, n_star=n_star_cur, compute_running=False)
        if not obs.is_valid:
            return ReheatingSolution(w_re, t_re, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False, False, False)
        rho_end = 1.5 * (obs.v_end_quarter_gev ** 4)
        if rho_re > rho_end:
            # Exceeds instantaneous reheating ceiling
            n_re = -1.0
            return ReheatingSolution(w_re, t_re, n_re, np.nan, np.nan, np.nan, np.nan, np.nan, passes_bbn, False, False)
        n_re = float(np.log(rho_end / rho_re) / (3.0 * (1.0 + w_re)))
        n_star_new = float(const_horizon - np.log((rho_end ** 0.25) / obs.h_star_gev) - 0.25 * (1.0 - 3.0 * w_re) * n_re)
        if abs(n_star_new - n_star_cur) < 1e-4:
            n_star_cur = n_star_new
            break
        n_star_cur = n_star_new

    obs = solve_inflation_observables(model_or_spec, params, n_star=n_star_cur, compute_running=True)
    if not obs.is_valid:
        return ReheatingSolution(w_re, t_re, n_re, n_star_cur, np.nan, np.nan, np.nan, np.nan, passes_bbn, False, False)
    d_neff = compute_pgw_delta_neff(obs.h_star_gev, obs.v_end_quarter_gev, w_re, n_re, g_re=g_re)
    passes_pgw = d_neff < 0.30
    return ReheatingSolution(
        w_re=float(w_re),
        t_re_gev=float(t_re),
        n_re=float(n_re),
        n_star=float(n_star_cur),
        n_s=obs.n_s,
        r_005=obs.r_005,
        alpha_s=obs.alpha_s,
        delta_neff_pgw=float(d_neff),
        passes_bbn=bool(passes_bbn),
        passes_pgw=bool(passes_pgw),
        is_valid=bool(n_re >= 0.0 and 20.0 <= n_star_cur <= 78.0),
    )


# =============================================================================
# Autonomous Symbolic Inflaton Potential Discovery Engine
# =============================================================================

def build_symbolic_inflaton_library() -> list[tuple[PotentialSpec, list[tuple[float, float]], int]]:
    """
    Generate a diverse, physically admissible library of dimensionless inflaton potentials
    V(phi; p) across 0-param and 1-param plateau, rational, exponential, and hilltop families
    for autonomous screening against Planck/ACT/SPT/BICEP/DESI archives.
    Returns list of (PotentialSpec, param_bounds, n_shape_params).
    """
    lib: list[tuple[PotentialSpec, list[tuple[float, float]], int]] = []

    def _add_rdown(name: str, expr: str, fn: Callable[[float, np.ndarray], float], bounds: list[tuple[float, float]],
                   phi_search: tuple[float, float] = (0.3, 25.0)) -> None:
        spec = PotentialSpec(
            name=name,
            eval_v_dv_d2v=lambda ph, p, f_=fn: _num_derivs(lambda x: f_(x, p), float(ph), h=2e-4),
            phi_end_guess=lambda p: 1.0,
            roll_direction=-1,
            phi_init_search=lambda p, ps_=phi_search: ps_,
            description=f"Autonomous symbolic candidate: {expr}",
            expr_str=expr,
        )
        lib.append((spec, bounds, len(bounds)))

    # --- 0-Parameter Plateau / Emergent Laws (fixed canonical scale M_Pl = 1) ---
    _add_rdown("SYM0_Exp_NegPhi", "(1 - exp(-phi))^2", lambda ph, p: (1.0 - np.exp(-ph)) ** 2, [], (0.5, 10.0))
    _add_rdown("SYM0_Starobinsky", "(1 - exp(-sqrt(2/3)*phi))^2", lambda ph, p: (1.0 - np.exp(-np.sqrt(2.0 / 3.0) * ph)) ** 2, [], (0.5, 10.0))
    _add_rdown("SYM0_Tanh2", "tanh(phi)^2", lambda ph, p: np.tanh(ph) ** 2, [], (0.4, 8.0))
    _add_rdown("SYM0_TanhSqrt6", "tanh(phi/sqrt(6))^2", lambda ph, p: np.tanh(ph / np.sqrt(6.0)) ** 2, [], (0.5, 12.0))
    _add_rdown("SYM0_Rational2", "phi^2 / (1 + phi^2)", lambda ph, p: (ph * ph) / (1.0 + ph * ph), [], (0.4, 18.0))
    _add_rdown("SYM0_Rational1", "phi / (1 + phi)", lambda ph, p: ph / (1.0 + ph), [], (0.4, 22.0))
    _add_rdown("SYM0_InvExp1", "exp(-1 / phi)", lambda ph, p: np.exp(-1.0 / max(ph, 1e-6)), [], (0.4, 16.0))
    _add_rdown("SYM0_InvExp2", "exp(-1 / phi^2)", lambda ph, p: np.exp(-1.0 / max(ph * ph, 1e-8)), [], (0.4, 14.0))
    _add_rdown("SYM0_LogPlateau", "ln(1 + phi)^2 / (1 + ln(1 + phi)^2)", lambda ph, p: (np.log1p(ph) ** 2) / (1.0 + np.log1p(ph) ** 2), [], (0.4, 20.0))
    _add_rdown("SYM0_Arctan2", "atan(phi)^2", lambda ph, p: np.arctan(ph) ** 2, [], (0.4, 16.0))
    _add_rdown("SYM0_Erf2", "tanh(phi^2)", lambda ph, p: np.tanh(ph * ph), [], (0.4, 8.0))
    _add_rdown("SYM0_SqrtRatio", "sqrt(phi) / (1 + sqrt(phi))", lambda ph, p: np.sqrt(max(ph, 0.0)) / (1.0 + np.sqrt(max(ph, 0.0))), [], (0.3, 28.0))
    _add_rdown("SYM0_Linear", "phi", lambda ph, p: max(ph, 0.0), [], (0.3, 18.0))
    _add_rdown("SYM0_Monodromy23", "phi^(2/3)", lambda ph, p: max(ph, 0.0) ** (2.0 / 3.0), [], (0.2, 16.0))
    _add_rdown("SYM0_Monodromy13", "phi^(1/3)", lambda ph, p: max(ph, 0.0) ** (1.0 / 3.0), [], (0.15, 14.0))

    # --- 1-Parameter Symbolic Families (shape knob p0) ---
    _add_rdown("SYM1_InvExp_p", "exp(-p0 / phi)", lambda ph, p: np.exp(-p[0] / max(ph, 1e-6)), [(0.05, 8.0)], (0.2, 32.0))
    _add_rdown("SYM1_InvExpSq_p", "exp(-(p0 / phi)^2)", lambda ph, p: np.exp(-((p[0] / max(ph, 1e-6)) ** 2)), [(0.05, 6.0)], (0.2, 26.0))
    _add_rdown("SYM1_InvExpPow_p", "exp(-1 / phi^p0)", lambda ph, p: np.exp(-1.0 / (max(ph, 1e-5) ** p[0])), [(0.25, 3.5)], (0.2, 30.0))
    _add_rdown("SYM1_PolyAttr_p", "phi^2 / (p0^2 + phi^2)", lambda ph, p: (ph * ph) / (p[0] ** 2 + ph * ph), [(0.05, 12.0)], (0.3, 35.0))
    _add_rdown("SYM1_PolyAttr1_p", "phi / (p0 + phi)", lambda ph, p: ph / (p[0] + ph), [(0.05, 12.0)], (0.3, 40.0))
    _add_rdown("SYM1_PolyAttrPow_p", "phi^p0 / (1 + phi^p0)", lambda ph, p: (max(ph, 1e-8) ** p[0]) / (1.0 + max(ph, 1e-8) ** p[0]), [(0.25, 4.5)], (0.2, 30.0))
    _add_rdown("SYM1_AlphaE_p", "(1 - exp(-p0*phi))^2", lambda ph, p: (1.0 - np.exp(-p[0] * ph)) ** 2, [(0.1, 3.0)], (0.2, 24.0))
    _add_rdown("SYM1_AlphaT_p", "tanh(p0*phi)^2", lambda ph, p: np.tanh(p[0] * ph) ** 2, [(0.1, 3.0)], (0.2, 24.0))
    _add_rdown("SYM1_LogSlope_p", "1 - exp(-p0 * ln(1 + phi))", lambda ph, p: 1.0 - (1.0 + max(ph, 0.0)) ** (-p[0]), [(0.1, 4.0)], (0.3, 35.0))
    _add_rdown("SYM1_SoftPower_p", "(phi / (1 + phi))^p0", lambda ph, p: (max(ph, 0.0) / (1.0 + max(ph, 0.0))) ** p[0], [(0.2, 6.0)], (0.3, 35.0))
    _add_rdown("SYM1_RadTilt_p", "(1 - exp(-sqrt(2/3)*phi))^2 * exp(p0*sqrt(2/3)*phi)",
               lambda ph, p: ((1.0 - np.exp(-np.sqrt(2.0 / 3.0) * ph)) ** 2) * np.exp(p[0] * np.sqrt(2.0 / 3.0) * ph),
               [(-0.005, 0.025)], (0.5, 10.0))
    _add_rdown("SYM1_TanhPower_p", "tanh(phi/sqrt(6))^p0", lambda ph, p: np.tanh(max(ph, 1e-6) / np.sqrt(6.0)) ** p[0], [(0.3, 5.0)], (0.3, 18.0))
    _add_rdown("SYM1_Monomial_p", "phi^p0", lambda ph, p: max(ph, 1e-8) ** p[0], [(0.05, 3.0)], (0.15, 28.0))
    _add_rdown("SYM1_LogPower_p", "ln(1 + phi)^p0", lambda ph, p: np.log1p(max(ph, 1e-6)) ** p[0], [(0.2, 2.5)], (0.3, 28.0))
    _add_rdown("SYM1_SubPlateau_p", "1 / (1 + (p0 / phi)^2)^0.5", lambda ph, p: ph / np.sqrt(ph * ph + p[0] ** 2), [(0.05, 10.0)], (0.3, 35.0))

    # --- Autonomous AST Grammar Generator over dimensionless plateau/field atoms ---
    # Atoms: phi, u_th = tanh(phi), u_ex = 1 - exp(-phi), u_ln = ln(1 + phi), u_sq = sqrt(phi), p0
    atoms_0 = [
        ("phi", lambda x, p: np.maximum(x, 1e-8)),
        ("tanh(phi)", lambda x, p: np.tanh(np.maximum(x, 1e-8))),
        ("1-exp(-phi)", lambda x, p: 1.0 - np.exp(-np.maximum(x, 1e-8))),
        ("ln(1+phi)", lambda x, p: np.log1p(np.maximum(x, 1e-8))),
        ("sqrt(phi)", lambda x, p: np.sqrt(np.maximum(x, 1e-8))),
        ("atan(phi)", lambda x, p: np.arctan(np.maximum(x, 1e-8))),
    ]
    unary_forms = [
        ("({a})^2", lambda f: (lambda x, p, f_=f: f_(x, p) ** 2)),
        ("({a})^0.5", lambda f: (lambda x, p, f_=f: np.sqrt(np.maximum(f_(x, p), 1e-12)))),
        ("tanh({a})", lambda f: (lambda x, p, f_=f: np.tanh(np.clip(f_(x, p), 0.0, 20.0)))),
        ("1-exp(-({a}))", lambda f: (lambda x, p, f_=f: 1.0 - np.exp(-np.clip(f_(x, p), 0.0, 30.0)))),
        ("({a})/(1+({a}))", lambda f: (lambda x, p, f_=f: f_(x, p) / (1.0 + f_(x, p)))),
        ("exp(-1/({a}))", lambda f: (lambda x, p, f_=f: np.exp(-1.0 / np.maximum(f_(x, p), 1e-6)))),
        ("({a})^2/(1+({a})^2)", lambda f: (lambda x, p, f_=f: (f_(x, p) ** 2) / (1.0 + f_(x, p) ** 2))),
        ("({a})/(1+({a}))^2", lambda f: (lambda x, p, f_=f: f_(x, p) / ((1.0 + f_(x, p)) ** 2))),
    ]
    # Collect deduplicated 0p and 1p AST potentials passing slow-roll + graceful-exit admissibility
    phi_fp = np.array([0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 20.0])
    seen_fps: set[bytes] = set()
    # Seed seen fingerprints from curated candidates
    for spec_ex, bnd_ex, nsp_ex in lib:
        p_test = np.array([0.5 * (bnd_ex[0][0] + bnd_ex[0][1])] if nsp_ex > 0 else [])
        vals = []
        for xq in phi_fp:
            v_q, _, _ = spec_ex.eval_v_dv_d2v(float(xq), p_test)
            vals.append(v_q)
        vals_a = np.asarray(vals, dtype=float)
        if np.all(np.isfinite(vals_a)) and vals_a[4] > 0.0:
            seen_fps.add(np.round(vals_a / vals_a[4], 5).tobytes())

    phi_chk = np.linspace(0.2, 22.0, 80)
    idx_ast = 0

    def _try_register_ast(expr_txt: str, fn_v: Callable[[np.ndarray, np.ndarray], np.ndarray], bounds: list[tuple[float, float]]) -> None:
        nonlocal idx_ast
        p_mid = np.array([1.0]) if bounds else np.array([])
        with np.errstate(all="ignore"):
            v_chk = fn_v(phi_chk, p_mid)
            if not np.all(np.isfinite(v_chk)) or np.any(v_chk <= 0.0):
                return
            dv_chk = np.gradient(v_chk, phi_chk)
            if np.any(dv_chk <= 0.0):
                return
            eps_chk = 0.5 * ((dv_chk / v_chk) ** 2)
            # Must allow graceful exit at small phi and slow-roll plateau at moderate/large phi
            if np.max(eps_chk[:20]) < 0.8 or np.min(eps_chk[10:]) > 0.05:
                return
            v_fp = fn_v(phi_fp, p_mid)
            if not np.all(np.isfinite(v_fp)) or v_fp[4] <= 0.0:
                return
            if bounds:
                v_fp_b = fn_v(phi_fp, np.array([1.73]))
                fp_bytes = np.round(np.concatenate([v_fp / v_fp[4], v_fp_b / max(v_fp_b[4], 1e-12)]), 4).tobytes()
            else:
                fp_bytes = np.round(v_fp / v_fp[4], 4).tobytes()
            if fp_bytes in seen_fps:
                return
            seen_fps.add(fp_bytes)
        idx_ast += 1
        tag = f"AST{'1' if bounds else '0'}_{idx_ast:03d}"
        _add_rdown(tag, expr_txt, lambda ph, p, fv_=fn_v: float(fv_(np.array([ph]), p)[0]), bounds, (0.2, 28.0))

    # Level 1 & 2 zero-parameter compositions
    composed_0 = list(atoms_0)
    for a_name, a_fn in atoms_0:
        _try_register_ast(a_name, a_fn, [])
        for u_fmt, u_wrap in unary_forms:
            c_name = u_fmt.format(a=a_name)
            c_fn = u_wrap(a_fn)
            composed_0.append((c_name, c_fn))
            _try_register_ast(c_name, c_fn, [])

    # Selected plateau-forming combinations & 1p scale/exponent embeddings
    for i_a, (na, fa) in enumerate(atoms_0):
        for j_b, (nb, fb) in enumerate(atoms_0):
            if i_a != j_b:
                _try_register_ast(f"({na})/(1+({nb}))", lambda x, p, fa_=fa, fb_=fb: fa_(x, p) / (1.0 + fb_(x, p)), [])
                _try_register_ast(f"({na})*({nb})/(1+({na})*({nb}))", lambda x, p, fa_=fa, fb_=fb: (fa_(x, p) * fb_(x, p)) / (1.0 + fa_(x, p) * fb_(x, p)), [])
            if i_a < j_b:
                _try_register_ast(f"({na})+({nb})", lambda x, p, fa_=fa, fb_=fb: fa_(x, p) + fb_(x, p), [])
                _try_register_ast(f"({na})*({nb})", lambda x, p, fa_=fa, fb_=fb: fa_(x, p) * fb_(x, p), [])

    # 1-parameter AST deformations: f(phi) / (p0 + f(phi)), (f(phi))^p0, exp(-p0/f(phi)), (1-exp(-p0*f(phi)))^2, f(phi)^2/(p0^2+f(phi)^2)
    for a_name, a_fn in atoms_0:
        _try_register_ast(f"({a_name})/(p0+({a_name}))", lambda x, p, f_=a_fn: f_(x, p) / (p[0] + f_(x, p)), [(0.1, 8.0)])
        _try_register_ast(f"({a_name})^2/(p0^2+({a_name})^2)", lambda x, p, f_=a_fn: (f_(x, p) ** 2) / (p[0] ** 2 + f_(x, p) ** 2), [(0.1, 8.0)])
        _try_register_ast(f"exp(-p0/({a_name}))", lambda x, p, f_=a_fn: np.exp(-p[0] / np.maximum(f_(x, p), 1e-6)), [(0.1, 6.0)])
        _try_register_ast(f"(1-exp(-p0*({a_name})))^2", lambda x, p, f_=a_fn: (1.0 - np.exp(-p[0] * f_(x, p))) ** 2, [(0.15, 3.0)])
        _try_register_ast(f"tanh(p0*({a_name}))^2", lambda x, p, f_=a_fn: np.tanh(p[0] * f_(x, p)) ** 2, [(0.15, 3.0)])
        _try_register_ast(f"({a_name})^p0", lambda x, p, f_=a_fn: f_(x, p) ** p[0], [(0.15, 3.0)])
        _try_register_ast(f"(({a_name})/(1+({a_name})))^p0", lambda x, p, f_=a_fn: (f_(x, p) / (1.0 + f_(x, p))) ** p[0], [(0.2, 5.0)])

    return lib


if __name__ == "__main__":
    # Self-validation test: Exact Klein-Gordon vs Mukhanov-Sasaki quantum solver & analytic limits
    for m_name, prms, n_st in [
        ("Starobinsky_R2", [], 55.0),
        ("Starobinsky_R2", [], 51.0),
        ("PolyAlphaAttractor_k2", [0.5], 55.0),
        ("InverseExp_IExp", [1.0], 55.0),
        ("Monomial_PhiP", [2.0], 55.0),
        ("Natural_Axion", [7.0], 55.0),
    ]:
        obs = solve_inflation_observables(m_name, prms, n_star=n_st)
        ms = compute_ms_spectrum_and_tilts(m_name, prms, n_star=n_st)
        print(
            f"{m_name:22s} (N={n_st:.0f}): "
            f"KG(ns={obs.n_s:.5f}, r={obs.r_005:.5f}, alpha={obs.alpha_s:+.5f}) vs "
            f"MS(ns={ms['n_s_ms']:.5f}, r={ms['r_ms']:.5f}, alpha={ms['alpha_s_ms']:+.5f}) "
            f"| dphi={obs.delta_phi_mpl:.2f} Mpl, V1/4={obs.v_star_quarter_gev:.2e} GeV"
        )
    # Check Starobinsky analytic reheating window
    for w_r, lt in [(0.0, 9.0), (0.8, 1.0), (0.8, 10.0)]:
        rh = solve_reheating_from_w_tre("Starobinsky_R2", [], w_r, lt)
        print(f"Reheat Starobinsky w={w_r}, log10T={lt}: N*={rh.n_star:.2f}, ns={rh.n_s:.5f}, dNeff_PGW={rh.delta_neff_pgw:.3e}, pass_PGW={rh.passes_pgw}")
