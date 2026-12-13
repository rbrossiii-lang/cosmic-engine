"""
Phase 6 Primordial Inflation Bayesian Arena & Cross-Horizon Early-CMB-to-Cosmos Engine.

Unifies:
  1. Real public CMB + B-mode + BAO archive likelihoods (`data/inflation/inflation_archives.npz`):
       - Planck18_only, Planck18_BK18, Planck_cut_BK18, ACT_DR6_BK18,
         P_ACT_BK18, P_ACT_LB_BK18, Planck_LB_BK18, SPA_BK18, SPA_BK18_DESI2
       - Running spectral index (n_s, alpha_s): Planck_LB_nrun, P_ACT_nrun, P_ACT_LB_nrun
       - Exact 1D BK18 r-likelihood
  2. Deterministic Gauss-Legendre Bayesian Evidence (ln Z) & Profile MAP Scorer
     across 12 physical inflation paradigms and 150 symbolic inflaton potentials.
  3. Cross-Horizon `EarlyCMBJointLikelihood` coupling 6D Early-CMB priors
     [omega_b_h2, omega_c_h2, theta_100, logA, n_s, tau_reio] to late-time
     DESI DR2 BAO, 32 Cosmic Chronometers, Supernovae (Pantheon+/Dovekie/Union3),
     and Poisson-calibrated (logA, n_s)-dependent RSD f*sigma8(z) structure growth
     across Horizon I models (LCDM, w0waCDM, SR_Best_0p, SR_Best_1p, DS_Noon_Thawing).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import emcee
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2 as chi2_dist, norm

from src.cosmology import (
    C_KM_S,
    OMEGA_R_H2,
    DarkEnergyHistory,
    E_flat_general,
    bao_predictions,
    comoving_distance_grid,
    cmb_early_observables_exact,
    distance_modulus_sn,
    hubble_predictions,
)
from src.dark_sector import make_x_history, solve_dark_sector_transfer
from src.datasets import (
    BAODataset,
    CosmicChronometersDataset,
    GrowthRSDDataset,
    SupernovaDataset,
)
from src.growth import chi2_growth_rsd, compute_uncoupled_growth
from src.inflation import MODEL_REGISTRY, PotentialSpec, solve_inflation_observables


# =============================================================================
# 1. Public Archive Likelihood Loader
# =============================================================================

class InflationArchive:
    """Fast vectorized access to extracted Planck / ACT / SPT / BK18 / DESI likelihoods."""

    def __init__(self, root_dir: str | Path = "."):
        inf_dir = Path(root_dir) / "data" / "inflation"
        self.npz = np.load(inf_dir / "inflation_archives.npz")
        self.summaries = json.loads((inf_dir / "chain_summaries.json").read_text())

        self.ns_grid_r = np.asarray(self.npz["ns_grid_r"], dtype=float)
        self.r_grid = np.asarray(self.npz["r_grid"], dtype=float)
        self.ns_grid_nrun = np.asarray(self.npz["ns_grid_nrun"], dtype=float)
        self.alpha_s_grid = np.asarray(self.npz["alpha_s_grid"], dtype=float)
        self.bk18_r = np.asarray(self.npz["BK18_1d_r"], dtype=float)
        self.bk18_logl = np.asarray(self.npz["BK18_1d_logL"], dtype=float)

        self._r2d_interps: dict[str, RegularGridInterpolator] = {}
        self._r2d_stats: dict[str, tuple[float, float]] = {}
        for k in self.summaries["metadata"]["grids"]["r_2d"]["keys"]:
            short = k.replace("logL_", "")
            grid = np.asarray(self.npz[k], dtype=float)
            self._r2d_interps[short] = RegularGridInterpolator(
                (self.ns_grid_r, self.r_grid),
                grid,
                method="linear",
                bounds_error=False,
                fill_value=np.nan,
            )
            # Extract fallback center/scale for far out-of-bounds points
            if short in self.summaries.get("chain_summaries", {}):
                cs = self.summaries["chain_summaries"][short]["params"]
                self._r2d_stats[short] = (float(cs["n_s"]["mean"]), float(cs["n_s"]["std"]))
            elif short in self.summaries.get("r002_to_r005_conversions", {}):
                rs = self.summaries["r002_to_r005_conversions"][short]
                self._r2d_stats[short] = (float(rs["ns_mean"]), float(rs["ns_std"]))
            else:
                self._r2d_stats[short] = (0.968, 0.004)

        self._nrun_interps: dict[str, RegularGridInterpolator] = {}
        for k in self.summaries["metadata"]["grids"]["nrun_2d"]["keys"]:
            short = k.replace("logL_", "")
            grid = np.asarray(self.npz[k], dtype=float)
            self._nrun_interps[short] = RegularGridInterpolator(
                (self.ns_grid_nrun, self.alpha_s_grid),
                grid,
                method="linear",
                bounds_error=False,
                fill_value=np.nan,
            )

    @property
    def dataset_keys_2d(self) -> list[str]:
        return list(self._r2d_interps.keys())

    def eval_logL_ns_r(self, dataset_key: str, n_s: np.ndarray | float, r: np.ndarray | float) -> np.ndarray | float:
        ns_arr = np.asarray(n_s, dtype=float)
        r_arr = np.asarray(r, dtype=float)
        scalar = ns_arr.ndim == 0 and r_arr.ndim == 0
        ns_b, r_b = np.broadcast_arrays(ns_arr, r_arr)
        pts = np.column_stack([ns_b.ravel(), r_b.ravel()])
        vals = self._r2d_interps[dataset_key](pts).reshape(ns_b.shape)

        # Smooth quadratic penalty if (ns, r) lies outside grid box [0.93, 1.01] x [0, 0.16]
        bad = ~np.isfinite(vals)
        if np.any(bad):
            ns_c = np.clip(ns_b, self.ns_grid_r[0], self.ns_grid_r[-1])
            r_c = np.clip(r_b, self.r_grid[0], self.r_grid[-1])
            edge_pts = np.column_stack([ns_c.ravel(), r_c.ravel()])
            edge_vals = self._r2d_interps[dataset_key](edge_pts).reshape(ns_b.shape)
            mu_ns, sd_ns = self._r2d_stats[dataset_key]
            dist2 = ((ns_b - ns_c) / max(sd_ns, 0.003)) ** 2 + ((r_b - r_c) / 0.012) ** 2
            vals = np.where(bad, edge_vals - 0.5 * dist2, vals)
        vals = np.where(r_b < 0.0, -1e9, vals)
        return float(vals) if scalar else vals

    def eval_logL_ns_alpha(self, dataset_key: str, n_s: np.ndarray | float, alpha_s: np.ndarray | float) -> np.ndarray | float:
        ns_arr = np.asarray(n_s, dtype=float)
        al_arr = np.asarray(alpha_s, dtype=float)
        scalar = ns_arr.ndim == 0 and al_arr.ndim == 0
        ns_b, al_b = np.broadcast_arrays(ns_arr, al_arr)
        pts = np.column_stack([ns_b.ravel(), al_b.ravel()])
        vals = self._nrun_interps[dataset_key](pts).reshape(ns_b.shape)
        bad = ~np.isfinite(vals)
        if np.any(bad):
            ns_c = np.clip(ns_b, self.ns_grid_nrun[0], self.ns_grid_nrun[-1])
            al_c = np.clip(al_b, self.alpha_s_grid[0], self.alpha_s_grid[-1])
            edge = self._nrun_interps[dataset_key](np.column_stack([ns_c.ravel(), al_c.ravel()])).reshape(ns_b.shape)
            dist2 = ((ns_b - ns_c) / 0.0035) ** 2 + ((al_b - al_c) / 0.0055) ** 2
            vals = np.where(bad, edge - 0.5 * dist2, vals)
        return float(vals) if scalar else vals

    def eval_logL_bk18_1d(self, r: np.ndarray | float) -> np.ndarray | float:
        r_arr = np.asarray(r, dtype=float)
        scalar = r_arr.ndim == 0
        out = np.interp(np.clip(r_arr, 0.0, self.bk18_r[-1]), self.bk18_r, self.bk18_logl)
        out = np.where(r_arr > self.bk18_r[-1], self.bk18_logl[-1] - 0.5 * ((r_arr - self.bk18_r[-1]) / 0.012) ** 2, out)
        return float(out) if scalar else out

    def get_early_cmb_prior(self, dataset_key: str) -> dict:
        """Return 6D Gaussian mean, cov, inv_cov over [omega_b_h2, omega_c_h2, theta_100, logA, n_s, tau_reio]."""
        mean = np.asarray(self.npz[f"cmb_early_mean_{dataset_key}"], dtype=float)
        cov = np.asarray(self.npz[f"cmb_early_cov_{dataset_key}"], dtype=float)
        inv_cov = np.asarray(self.npz[f"cmb_early_invcov_{dataset_key}"], dtype=float)
        code = "class" if dataset_key.startswith("SPA") else "camb"
        params = [str(x) for x in self.npz["cmb_early_params"]]
        return {"key": dataset_key, "params": params, "mean": mean, "cov": cov, "inv_cov": inv_cov, "code": code}


# =============================================================================
# 2. Inflation Model Benchmark Suite & Exact Deterministic Bayesian Evidence
# =============================================================================

@dataclass
class InflationModelConfig:
    model_id: str
    registry_name: str
    param_names: list[str]
    param_bounds: list[tuple[float, float]]
    transform_to_phys: Callable[[np.ndarray], np.ndarray]  # maps sampled shape params -> V(phi) params
    n_star_bounds: tuple[float, float] = (50.0, 60.0)
    fixed_n_star: float | None = None
    label: str = ""
    category: str = ""


def _build_benchmark_configs() -> list[InflationModelConfig]:
    return [
        InflationModelConfig(
            "Starobinsky_R2", "Starobinsky_R2", [], [], lambda p: np.array([]),
            n_star_bounds=(50.0, 60.0), label=r"Starobinsky $R^2$ / Higgs ($N_*\in[50,60]$)", category="Plateau (0p)",
        ),
        InflationModelConfig(
            "Starobinsky_N51", "Starobinsky_R2", [], [], lambda p: np.array([]),
            n_star_bounds=(51.0, 51.0), fixed_n_star=51.0, label=r"Starobinsky $R^2$ ($N_*=51$)", category="Benchmark Point",
        ),
        InflationModelConfig(
            "Higgs_N55", "Starobinsky_R2", [], [], lambda p: np.array([]),
            n_star_bounds=(55.0, 55.0), fixed_n_star=55.0, label=r"Higgs NMC ($N_*=55$)", category="Benchmark Point",
        ),
        InflationModelConfig(
            "AlphaAttractor_E", "AlphaAttractor_E", ["log10_alpha"], [(-2.5, 1.8)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"$\alpha$-Attractor E-Model", category="SUGRA Attractor (1p)",
        ),
        InflationModelConfig(
            "AlphaAttractor_T", "AlphaAttractor_T", ["log10_alpha"], [(-2.5, 1.8)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"$\alpha$-Attractor T-Model", category="SUGRA Attractor (1p)",
        ),
        InflationModelConfig(
            "PolyAlphaAttractor_k1", "PolyAlphaAttractor_k1", ["log10_mu"], [(-2.0, 1.4)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Polynomial $\alpha$-Attractor ($k=1$)", category="Poly Attractor (1p)",
        ),
        InflationModelConfig(
            "PolyAlphaAttractor_k2", "PolyAlphaAttractor_k2", ["log10_mu"], [(-2.0, 1.4)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Polynomial $\alpha$-Attractor ($k=2$)", category="Poly Attractor (1p)",
        ),
        InflationModelConfig(
            "PolyAlphaAttractor_k4", "PolyAlphaAttractor_k4", ["log10_mu"], [(-2.0, 1.4)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Polynomial $\alpha$-Attractor ($k=4$)", category="Poly Attractor (1p)",
        ),
        InflationModelConfig(
            "CurvatureR3_Starobinsky", "CurvatureR3_Starobinsky", ["delta_R3"], [(-2.2e-3, 0.8e-3)],
            lambda p: np.array([float(p[0])]), label=r"$R + R^2 + \delta R^3$ Gravity", category="Modified Starobinsky (1p)",
        ),
        InflationModelConfig(
            "RadCorr_Plateau", "RadCorr_Plateau", ["gamma_rad"], [(-0.002, 0.018)],
            lambda p: np.array([float(p[0])]), label=r"Quantum-Tilted Plateau", category="Radiative Higgs (1p)",
        ),
        InflationModelConfig(
            "Hilltop_Quartic", "Hilltop_Quartic", ["log10_mu"], [(-0.3, 1.6)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Quartic Hilltop ($p=4$)", category="Small-Field (1p)",
        ),
        InflationModelConfig(
            "Natural_Axion", "Natural_Axion", ["log10_f"], [(0.55, 1.75)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Natural Axion ($\cos$)", category="PNGB Axion (1p)",
        ),
        InflationModelConfig(
            "Monomial_PhiP", "Monomial_PhiP", ["p_exp"], [(0.15, 2.5)],
            lambda p: np.array([float(p[0])]), label=r"Monomial $V \propto \phi^p$", category="Chaotic / Monodromy (1p)",
        ),
        InflationModelConfig(
            "Monomial_Phi2_N55", "Monomial_PhiP", [], [], lambda p: np.array([2.0]),
            n_star_bounds=(55.0, 55.0), fixed_n_star=55.0, label=r"Quadratic $\phi^2$ ($N_*=55$)", category="Benchmark Point",
        ),
        InflationModelConfig(
            "Monomial_Phi13_N55", "Monomial_PhiP", [], [], lambda p: np.array([1.0 / 3.0]),
            n_star_bounds=(55.0, 55.0), fixed_n_star=55.0, label=r"Monodromy $\phi^{1/3}$ ($N_*=55$)", category="Benchmark Point",
        ),
        InflationModelConfig(
            "InverseExp_IExp", "InverseExp_IExp", ["log10_alpha"], [(-1.3, 1.0)],
            lambda p: np.array([10.0 ** float(p[0])]), label=r"Anti-Tracker $e^{-\alpha/\phi}$", category="Inverse-Exp (1p)",
        ),
    ]


INFLATION_BENCHMARK_MODELS: list[InflationModelConfig] = _build_benchmark_configs()


def precompute_inflation_surface(
    cfg: InflationModelConfig,
    spec_override: PotentialSpec | None = None,
    n_quad_shape: int = 24,
    n_quad_nstar: int = 18,
) -> dict:
    """
    Precompute exact Klein-Gordon (n_s, r_005, alpha_s, dphi, V_*^{1/4}) over a
    Gauss-Legendre quadrature grid covering the model's prior box x N_* in [50, 60].
    Once computed (~0.3-1.2s), scoring against all 8+ CMB datasets takes < 1 ms!
    """
    spec = spec_override if spec_override is not None else MODEL_REGISTRY[cfg.registry_name]

    if cfg.fixed_n_star is not None:
        n_pts = np.array([cfg.fixed_n_star], dtype=float)
        w_n = np.array([1.0], dtype=float)
    else:
        xn, wn = np.polynomial.legendre.leggauss(n_quad_nstar)
        n_lo, n_hi = cfg.n_star_bounds
        n_pts = 0.5 * (n_hi - n_lo) * xn + 0.5 * (n_hi + n_lo)
        w_n = 0.5 * wn  # normalized to sum = 1.0 over uniform prior

    n_shape = len(cfg.param_bounds)
    if n_shape == 0:
        sh_pts = np.zeros((1, 0), dtype=float)
        w_sh = np.array([1.0], dtype=float)
    elif n_shape == 1:
        xs, ws = np.polynomial.legendre.leggauss(n_quad_shape)
        lo, hi = cfg.param_bounds[0]
        sh_pts = (0.5 * (hi - lo) * xs + 0.5 * (hi + lo))[:, None]
        w_sh = 0.5 * ws
    else:
        raise ValueError("Precomputed GL grid supports 0 or 1 shape param.")

    n_s_tot = len(sh_pts)
    n_n_tot = len(n_pts)
    ns_arr = np.full((n_s_tot, n_n_tot), np.nan)
    r_arr = np.full((n_s_tot, n_n_tot), np.nan)
    alpha_arr = np.full((n_s_tot, n_n_tot), np.nan)
    dphi_arr = np.full((n_s_tot, n_n_tot), np.nan)
    v14_arr = np.full((n_s_tot, n_n_tot), np.nan)
    valid_arr = np.zeros((n_s_tot, n_n_tot), dtype=bool)
    weights = np.outer(w_sh, w_n)

    for i in range(n_s_tot):
        phys_p = cfg.transform_to_phys(sh_pts[i]) if n_shape > 0 else np.array([])
        for j in range(n_n_tot):
            obs = solve_inflation_observables(spec, phys_p, n_star=float(n_pts[j]), compute_running=True)
            if obs.is_valid:
                ns_arr[i, j] = obs.n_s
                r_arr[i, j] = obs.r_005
                alpha_arr[i, j] = obs.alpha_s
                dphi_arr[i, j] = obs.delta_phi_mpl
                v14_arr[i, j] = obs.v_star_quarter_gev
                valid_arr[i, j] = True

    return {
        "model_id": cfg.model_id,
        "label": cfg.label,
        "category": cfg.category,
        "param_names": list(cfg.param_names),
        "n_shape": n_shape,
        "sh_pts": sh_pts,
        "n_pts": n_pts,
        "weights": weights,
        "ns": ns_arr,
        "r": r_arr,
        "alpha_s": alpha_arr,
        "dphi": dphi_arr,
        "v14_gev": v14_arr,
        "valid": valid_arr,
    }


def score_surface_on_dataset(surface: dict, archive: InflationArchive, dataset_key: str) -> dict:
    """Compute exact Bayesian Evidence ln(Z), MAP observables, and posterior stats on `dataset_key`."""
    valid = surface["valid"]
    w = surface["weights"]
    ns = surface["ns"]
    r = surface["r"]
    alpha = surface["alpha_s"]

    logl = np.full_like(ns, -1e9, dtype=float)
    if np.any(valid):
        logl[valid] = archive.eval_logL_ns_r(dataset_key, ns[valid], r[valid])

    log_terms = np.where(valid & (w > 0.0), np.log(np.maximum(w, 1e-300)) + logl, -np.inf)
    finite_mask = np.isfinite(log_terms)
    if not np.any(finite_mask):
        return {"model_id": surface["model_id"], "valid": False, "lnZ": -1e9, "chi2_eff": 1e9}

    ln_z = float(logsumexp(log_terms[finite_mask]))
    i_best, j_best = np.unravel_index(int(np.argmax(np.where(valid, logl, -1e12))), logl.shape)
    best_logl = float(logl[i_best, j_best])
    chi2_eff = float(-2.0 * best_logl)

    # Posterior averages over prior x likelihood
    p_post = np.zeros_like(logl)
    p_post[finite_mask] = np.exp(log_terms[finite_mask] - ln_z)
    ns_post = float(np.sum(p_post[finite_mask] * ns[finite_mask]))
    r_post = float(np.sum(p_post[finite_mask] * r[finite_mask]))
    al_post = float(np.sum(p_post[finite_mask] * alpha[finite_mask]))
    dphi_best = float(surface["dphi"][i_best, j_best])
    v14_best = float(surface["v14_gev"][i_best, j_best])

    best_shape = (
        {nm: round(float(surface["sh_pts"][i_best, k]), 5) for k, nm in enumerate(surface["param_names"])}
        if surface["n_shape"] > 0
        else {}
    )

    return {
        "model_id": surface["model_id"],
        "label": surface["label"],
        "category": surface["category"],
        "n_shape": int(surface["n_shape"]),
        "valid_frac": round(float(np.sum(w[valid])), 4),
        "lnZ": round(ln_z, 4),
        "chi2_eff": round(chi2_eff, 4),
        "sigma_vs_peak_2d": round(float(norm.isf(max(chi2_dist.sf(max(chi2_eff, 0.0), 2), 1e-16) / 2.0)), 3),
        "sigma_vs_peak_1d": round(float(np.sqrt(max(chi2_eff, 0.0))), 3),
        "map_n_s": round(float(ns[i_best, j_best]), 5),
        "map_r_005": round(float(r[i_best, j_best]), 6),
        "map_alpha_s": round(float(alpha[i_best, j_best]), 6),
        "map_n_star": round(float(surface["n_pts"][j_best]), 3),
        "map_dphi_mpl": round(dphi_best, 3),
        "map_v14_gev": float(f"{v14_best:.3e}"),
        "map_shape_params": best_shape,
        "post_mean_n_s": round(ns_post, 5),
        "post_mean_r_005": round(r_post, 6),
        "post_mean_alpha_s": round(al_post, 6),
    }


# =============================================================================
# 3. Cross-Horizon Early-CMB-to-Late-Cosmos Joint Likelihood Engine
# =============================================================================

class EarlyCMBJointLikelihood:
    """
    Jointly samples early-universe primordial + CMB parameters
    [omega_b_h2, omega_c_h2, h (or Xi), logA, n_s, tau_reio, ...]
    against:
      1. 6D Early-CMB covariance from SPA_BK18 / P_ACT_BK18 / Planck_cut_BK18
         over [omega_b_h2, omega_c_h2, theta_100, logA, n_s, tau_reio]
      2. DESI DR2 BAO
      3. Cosmic Chronometers (optional)
      4. Supernovae: Pantheon+ / DES-Dovekie / Union3 (optional)
      5. RSD Growth f*sigma8(z) with full Poisson (logA, n_s)-calibrated sigma8 (optional)
    """

    def __init__(
        self,
        model: str,
        early_cmb_prior: dict,
        bao: BAODataset | None = None,
        sn: SupernovaDataset | None = None,
        cc: CosmicChronometersDataset | None = None,
        growth_rsd: GrowthRSDDataset | None = None,
        tau_reprior: tuple[float, float] | None = None,
        tau_baseline: tuple[float, float] = (0.051, 0.006),
    ):
        self.model = model
        self.cmb_early = early_cmb_prior
        self.code = early_cmb_prior["code"]
        self.bao = bao
        self.sn = sn
        self.cc = cc
        self.growth_rsd = growth_rsd
        self.tau_reprior = tau_reprior
        self.tau_baseline = tau_baseline

        if model in ("LCDM", "SR_Best_0p"):
            self.param_names = ["omega_b_h2", "omega_c_h2", "h", "logA", "n_s", "tau_reio"]
            self.prior_bounds = [
                (0.0210, 0.0238),
                (0.105, 0.135),
                (0.58, 0.78),
                (2.90, 3.20),
                (0.92, 1.01),
                (0.02, 0.12),
            ]
        elif model == "SR_Best_1p":
            self.param_names = ["omega_b_h2", "omega_c_h2", "h", "logA", "n_s", "tau_reio", "p0"]
            self.prior_bounds = [
                (0.0210, 0.0238),
                (0.105, 0.135),
                (0.58, 0.78),
                (2.90, 3.20),
                (0.92, 1.01),
                (0.02, 0.12),
                (1.5, 9.0),
            ]
        elif model == "w0waCDM":
            self.param_names = ["omega_b_h2", "omega_c_h2", "h", "logA", "n_s", "tau_reio", "w0", "wa"]
            self.prior_bounds = [
                (0.0210, 0.0238),
                (0.105, 0.135),
                (0.58, 0.78),
                (2.90, 3.20),
                (0.92, 1.01),
                (0.02, 0.12),
                (-1.6, -0.2),
                (-2.5, 1.0),
            ]
        elif model == "DS_Noon_Thawing":
            # In DS_Noon_Thawing, h is solved self-consistently from (omega_c_early, omega_b, Xi, w_de)!
            self.param_names = ["omega_b_h2", "omega_c_h2", "Xi", "w_de", "logA", "n_s", "tau_reio"]
            self.prior_bounds = [
                (0.0210, 0.0238),
                (0.105, 0.135),
                (0.2, 4.0),
                (-1.15, -0.35),
                (2.90, 3.20),
                (0.92, 1.01),
                (0.02, 0.12),
            ]
        else:
            raise ValueError(f"Unsupported EarlyCMBJointLikelihood model: {model}")

        self.ndim = len(self.param_names)
        self._lo = np.array([b[0] for b in self.prior_bounds], dtype=float)
        self._hi = np.array([b[1] for b in self.prior_bounds], dtype=float)
        self._flat_log_prior = -float(np.sum(np.log(self._hi - self._lo)))

        # Prebuild SR histories if fixed 0p
        self._sr0_hist = make_x_history(lambda z: (1.0 + np.asarray(z, dtype=float)) ** np.exp(-(1.0 + np.asarray(z, dtype=float))))

    def log_prior(self, theta: np.ndarray) -> float:
        if np.any(theta <= self._lo) or np.any(theta >= self._hi):
            return -np.inf
        return self._flat_log_prior

    def _evaluate(self, theta: np.ndarray) -> tuple[float, dict]:
        ob_h2 = float(theta[0])
        oc_h2 = float(theta[1])
        sum_mnu = 0.06
        omega_nu0_h2 = sum_mnu / 93.14

        if self.model == "DS_Noon_Thawing":
            xi_val = float(theta[2])
            w_de = float(theta[3])
            logA = float(theta[4])
            n_s = float(theta[5])
            tau = float(theta[6])
            ds = solve_dark_sector_transfer("noon_emergent", oc_h2, ob_h2, xi_val, omega_de_base_h2=0.0, w_de=w_de)
            if not ds.is_valid:
                return 1e12, {}
            h = float(ds.h)
            om0 = float(ds.omega_m0)
            theta_100, r_d, _, _ = ds.early_cmb_observables_exact(code=self.code)
            if not (np.isfinite(theta_100) and np.isfinite(r_d) and r_d > 0.0):
                return 1e12, {}
            e_fn = ds.E
            de_hist = None
            w0, wa = -1.0, 0.0
        else:
            h = float(theta[2])
            logA = float(theta[3])
            n_s = float(theta[4])
            tau = float(theta[5])
            om_h2 = ob_h2 + oc_h2 + omega_nu0_h2
            om0 = om_h2 / (h * h)
            if om0 <= 0.12 or om0 >= 0.55:
                return 1e12, {}
            ds = None
            if self.model == "LCDM":
                de_hist, w0, wa = None, -1.0, 0.0
            elif self.model == "w0waCDM":
                w0, wa = float(theta[6]), float(theta[7])
                if w0 + wa >= 0.0:
                    return 1e12, {}
                de_hist = None
            elif self.model == "SR_Best_0p":
                de_hist, w0, wa = self._sr0_hist, -1.0, 0.0
            elif self.model == "SR_Best_1p":
                p0 = float(theta[6])
                de_hist = make_x_history(
                    lambda z, p_=p0: (((p_ / (1.0 + np.asarray(z, dtype=float))) ** (1.0 + np.asarray(z, dtype=float))) / p_)
                )
                w0, wa = -1.0, 0.0
            else:
                return 1e12, {}

            theta_100, r_d, _, _ = cmb_early_observables_exact(
                ob_h2, oc_h2, h, de_hist=de_hist, w0=w0, wa=wa, sum_mnu=sum_mnu, code=self.code
            )
            if not (np.isfinite(theta_100) and np.isfinite(r_d) and r_d > 0.0):
                return 1e12, {}
            # Check high-z DE subdominance for SR models (allow harmless float64 underflow == 0.0 at z=1090)
            if de_hist is not None:
                x_hi = np.asarray(de_hist.f_de_of_z(np.array([10.0, 100.0, 1090.0])), dtype=float)
                if np.any(~np.isfinite(x_hi)) or np.any(x_hi < 0.0):
                    return 1e12, {}
                if np.any((1.0 - om0) * x_hi > 0.05 * om0 * ((1.0 + np.array([10.0, 100.0, 1090.0])) ** 3)):
                    return 1e12, {}
            omega_r = OMEGA_R_H2 / (h * h)
            e_fn = lambda z, om_=om0, dh_=de_hist, w0_=w0, wa_=wa, or_=omega_r: E_flat_general(
                z, om_, de_hist=dh_, w0=w0_, wa=wa_, omega_r=or_
            )

        # 1. 6D Early-CMB likelihood
        v_obs = np.array([ob_h2, oc_h2, theta_100, logA, n_s, tau], dtype=float)
        diff_cmb = v_obs - self.cmb_early["mean"]
        c2_cmb = float(diff_cmb @ (self.cmb_early["inv_cov"] @ diff_cmb))
        if self.tau_reprior is not None:
            # Swap baseline tau prior for test tau prior cleanly via precision surgery
            t_b_mu, t_b_sig = self.tau_baseline
            t_n_mu, t_n_sig = self.tau_reprior
            c2_cmb = c2_cmb - ((tau - t_b_mu) / t_b_sig) ** 2 + ((tau - t_n_mu) / t_n_sig) ** 2
        total_chi2 = c2_cmb

        # 2. DESI DR2 BAO
        if self.bao is not None:
            if ds is not None:
                bao_pred = ds.bao_predictions(self.bao.z, self.bao.quantities, r_d)
            else:
                bao_pred = bao_predictions(
                    self.bao.z, self.bao.quantities, om0, (100.0 * h) * r_d, w0, wa, OMEGA_R_H2 / (h * h), de_hist=de_hist
                )
            if np.any(~np.isfinite(bao_pred)):
                return 1e12, {}
            d_bao = self.bao.values - bao_pred
            total_chi2 += float(d_bao @ (self.bao.inv_cov @ d_bao))

        # 3. Supernovae
        if self.sn is not None:
            if ds is not None:
                mu_th = ds.distance_modulus_sn(self.sn.z_cmb, self.sn.z_hel)
            else:
                mu_th = distance_modulus_sn(
                    self.sn.z_cmb, self.sn.z_hel, om0, w0, wa, OMEGA_R_H2 / (h * h), de_hist=de_hist
                )
            if np.any(~np.isfinite(mu_th)):
                return 1e12, {}
            d_sn = mu_th - self.sn.mu_obs
            total_chi2 += float(d_sn @ (self.sn.proj_inv_cov @ d_sn))

        # 4. Cosmic Chronometers
        if self.cc is not None:
            if ds is not None:
                hz_pred = np.asarray(ds.H(self.cc.z), dtype=float)
            else:
                hz_pred = hubble_predictions(self.cc.z, om0, h, w0, wa, OMEGA_R_H2 / (h * h), de_hist=de_hist)
            if np.any(~np.isfinite(hz_pred)):
                return 1e12, {}
            d_cc = self.cc.hz - hz_pred
            total_chi2 += float(d_cc @ (self.cc.inv_cov @ d_cc))

        # 5. Poisson-calibrated (logA, n_s) RSD f*sigma8(z) Growth
        sigma8_val = np.nan
        s8_val = np.nan
        if self.growth_rsd is not None:
            if ds is not None:
                gh = ds.compute_growth(logA=logA, n_s=n_s, alpha_s=0.0, poisson_norm=True)
            else:
                gh = compute_uncoupled_growth(
                    om0, h, ob_h2, e_fn, logA=logA, n_s=n_s, alpha_s=0.0, poisson_norm=True
                )
            c2_gr = chi2_growth_rsd(self.growth_rsd, gh, e_fn, apply_ap=True)
            if c2_gr >= 1e11:
                return 1e12, {}
            total_chi2 += c2_gr
            sigma8_val = float(gh.sigma8_0)
            s8_val = float(gh.S8)

        if not np.isfinite(total_chi2):
            return 1e12, {}

        derived = {
            "H0": float(100.0 * h),
            "Omega_m": float(om0),
            "r_d": float(r_d),
            "theta_100": float(theta_100),
            "sigma8": sigma8_val,
            "S8": s8_val,
            "n_s": float(n_s),
            "tau_reio": float(tau),
            "logA": float(logA),
        }
        return float(total_chi2), derived

    def chi2(self, theta: np.ndarray) -> float:
        theta_arr = np.asarray(theta, dtype=float)
        if np.any(theta_arr <= self._lo) or np.any(theta_arr >= self._hi):
            return 1e12
        c2, _ = self._evaluate(theta_arr)
        return c2

    def derived(self, theta: np.ndarray) -> dict:
        _, drv = self._evaluate(np.asarray(theta, dtype=float))
        return drv

    def log_posterior(self, theta: np.ndarray) -> float:
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        c2 = self.chi2(theta)
        if c2 >= 1e11:
            return -np.inf
        return -0.5 * c2 + lp


def _default_x0_joint(like: EarlyCMBJointLikelihood) -> np.ndarray:
    m = like.cmb_early["mean"]
    # [ob, oc, theta_100, logA, n_s, tau]
    ob0, oc0, logA0, ns0, tau0 = float(m[0]), float(m[1]), float(m[3]), float(m[4]), float(m[5])
    if like.tau_reprior is not None:
        tau0 = float(like.tau_reprior[0])
    if like.model in ("LCDM", "SR_Best_0p"):
        return np.array([ob0, oc0, 0.680, logA0, ns0, tau0], dtype=float)
    if like.model == "SR_Best_1p":
        return np.array([ob0, oc0, 0.676, logA0, ns0, tau0, 4.04], dtype=float)
    if like.model == "w0waCDM":
        return np.array([ob0, oc0, 0.680, logA0, ns0, tau0, -0.82, -0.65], dtype=float)
    if like.model == "DS_Noon_Thawing":
        return np.array([ob0, oc0, 1.45, -0.90, logA0, ns0, tau0], dtype=float)
    raise ValueError(like.model)


def run_early_cmb_bayesian(
    like: EarlyCMBJointLikelihood,
    n_walkers: int | None = None,
    n_steps: int = 420,
    discard: int = 140,
    n_is: int = 1600,
    seed: int = 42,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Run unit-cube MAP -> emcee MCMC -> Student-t Importance Sampling ln(Z) on EarlyCMBJointLikelihood."""
    rng = np.random.default_rng(seed)
    d = like.ndim
    if n_walkers is None:
        n_walkers = max(20, 4 * d)
    lo, hi = like._lo, like._hi
    x0 = _default_x0_joint(like)
    u0 = np.clip((x0 - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)

    def obj(u):
        if np.any(u <= 0.0) or np.any(u >= 1.0):
            return 1e12
        return like.chi2(lo + u * (hi - lo))

    res = minimize(obj, u0, method="L-BFGS-B", bounds=[(1e-5, 1.0 - 1e-5)] * d, options={"ftol": 1e-11, "maxiter": 350})
    u_nm0 = np.clip(res.x if res.fun < 1e11 else u0, 2e-5, 1.0 - 2e-5)
    res2 = minimize(obj, u_nm0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 2000})
    u_best = res2.x if res2.fun <= res.fun else res.x
    best_theta = lo + np.clip(u_best, 1e-5, 1.0 - 1e-5) * (hi - lo)
    best_chi2 = float(like.chi2(best_theta))

    step_scale = np.minimum(0.005 * (hi - lo), 1e-3 * np.maximum(np.abs(best_theta), 0.02))
    p0 = np.clip(best_theta + rng.normal(size=(n_walkers, d)) * step_scale, lo + 1e-5 * (hi - lo), hi - 1e-5 * (hi - lo))

    sampler = emcee.EnsembleSampler(n_walkers, d, like.log_posterior)
    sampler.run_mcmc(p0, n_steps, progress=False)
    samples = sampler.get_chain(discard=discard, flat=True)
    lp_flat = sampler.get_log_prob(discard=discard, flat=True)

    if len(lp_flat) > 0:
        idx_max = int(np.argmax(lp_flat))
        c2_m = like.chi2(samples[idx_max])
        if c2_m < best_chi2:
            best_chi2 = float(c2_m)
            best_theta = samples[idx_max]

    # Student-t (df=5) Importance Sampling for exact ln(Z)
    mu = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False) * (1.30 ** 2) + np.eye(d) * 1e-12
    df_t = 5.0
    chol = np.linalg.cholesky(cov)
    g = rng.normal(size=(n_is, d)) @ chol.T
    chi2_draws = rng.chisquare(df_t, size=n_is)
    is_pts = mu + g / np.sqrt(chi2_draws / df_t)[:, None]

    sign, logdet = np.linalg.slogdet(cov)
    inv_cov = np.linalg.inv(cov)
    diff = is_pts - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    log_q = (
        gammaln(0.5 * (df_t + d))
        - gammaln(0.5 * df_t)
        - 0.5 * d * np.log(df_t * np.pi)
        - 0.5 * float(logdet)
        - 0.5 * (df_t + d) * np.log1p(maha / df_t)
    )
    log_w = np.full(n_is, -np.inf, dtype=float)
    for i, pt in enumerate(is_pts):
        lp = like.log_posterior(pt)
        if np.isfinite(lp):
            log_w[i] = lp - log_q[i]

    valid = np.isfinite(log_w)
    if np.sum(valid) < 15:
        log_z, ess, log_z_err = -1e9, 0.0, 99.0
    else:
        log_z = float(logsumexp(log_w[valid]) - np.log(n_is))
        w_norm = np.exp(log_w[valid] - logsumexp(log_w[valid]))
        ess = 1.0 / float(np.sum(w_norm ** 2))
        log_z_err = float(np.sqrt(max(1.0 / ess, 1e-6)))

    # Derived posterior summaries on thinned 400 samples
    thin_idx = rng.choice(len(samples), size=min(400, len(samples)), replace=False)
    drv_list = [like.derived(samples[k]) for k in thin_idx]
    drv_keys = [k for k in ("H0", "Omega_m", "r_d", "sigma8", "S8", "n_s", "tau_reio", "logA") if any(np.isfinite(d0.get(k, np.nan)) for d0 in drv_list)]
    derived_stats = {}
    for k in drv_keys:
        vals = np.array([d0[k] for d0 in drv_list if np.isfinite(d0.get(k, np.nan))], dtype=float)
        if len(vals) > 10:
            derived_stats[k] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals)), 5),
                "median": round(float(np.median(vals)), 5),
                "q16": round(float(np.percentile(vals, 16)), 5),
                "q84": round(float(np.percentile(vals, 84)), 5),
            }

    summary = {
        "model": like.model,
        "early_cmb": like.cmb_early["key"],
        "ndim": d,
        "logZ": round(log_z, 3),
        "logZ_err": round(log_z_err, 3),
        "IS_ESS": round(ess, 1),
        "chi2_min": round(best_chi2, 3),
        "best_fit": {nm: round(float(v), 5) for nm, v in zip(like.param_names, best_theta)},
        "posterior_68": {
            nm: {
                "mean": round(float(np.mean(samples[:, i])), 5),
                "std": round(float(np.std(samples[:, i])), 5),
                "median": round(float(np.median(samples[:, i])), 5),
            }
            for i, nm in enumerate(like.param_names)
        },
        "derived": derived_stats,
    }
    return summary, samples, best_theta
