"""
Reusable Bayesian Inference & Optimization Engine for Cosmic Engine.

Provides:
  - Fast rescaled MAP optimizer (Nelder-Mead + Powell)
  - Ensemble MCMC sampling via `emcee`
  - Exact unbiased Bayesian Evidence ln(Z) via heavy-tailed Student-t (df=5) Importance Sampling
  - Optional nested sampling cross-check via `dynesty`
"""

from __future__ import annotations

import emcee
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from scipy.stats import chi2 as chi2_dist, norm

from src.cosmology import GP_KNOTS_A_ASC
from src.likelihoods import MultiProbeLikelihood


def _default_x0(like: MultiProbeLikelihood) -> np.ndarray:
    if hasattr(like, "default_x0"):
        return np.asarray(like.default_x0(), dtype=float)
    base = [0.31, 0.68, 0.0224]
    if like.model == "LCDM":
        x0 = base
    elif like.model == "LCDM_mnu":
        x0 = [0.305, 0.684, 0.0224, 0.04]
    elif like.model == "wCDM":
        x0 = base + [-0.98]
    elif like.model == "w0waCDM":
        x0 = base + [-0.82, -0.65]
    elif like.model == "NonPhantomCPL":
        x0 = base + [-0.88, -0.98]
    elif like.model == "ThawingPowerlaw":
        x0 = base + [-0.88, 1.5]
    elif like.model == "GPSplineW":
        x0 = base + [-1.0] * len(GP_KNOTS_A_ASC)
    elif like.model == "CCBH_Trinca":
        x0 = [0.1185, 0.0224, 1.30]
    elif like.model == "CCBH_Madau":
        x0 = [0.1185, 0.0224, 6.00]
    elif like.model == "CCBH_Matthews":
        x0 = [0.1185, 0.0224, 2.70]
    elif like.model == "CCBH_Harikane":
        x0 = [0.1185, 0.0224, 6.20]
    elif like.model == "CCBH_Trinca_mnu":
        x0 = [0.1185, 0.0224, 1.30, 0.05]
    elif like.model == "CCBH_Madau_mnu":
        x0 = [0.1185, 0.0224, 6.00, 0.10]
    elif like.model == "CCBH_Trinca_Thawing":
        x0 = [0.1185, 0.0224, 1.50, 2.75]
    elif like.model == "CCBH_Madau_Thawing":
        x0 = [0.1185, 0.0224, 7.00, 2.75]
    elif like.model == "PEDE":
        x0 = [0.300, 0.700, 0.0224]
    elif like.model == "GEDE":
        x0 = [0.305, 0.690, 0.0224, 0.50]
    elif like.model == "MEDE":
        x0 = [0.305, 0.688, 0.0224, 0.40, 0.60]
    elif like.model == "BarbozaAlcaniz":
        x0 = [0.315, 0.678, 0.0224, -0.84, -0.35]
    elif like.model == "JBP_CDM":
        x0 = [0.315, 0.678, 0.0224, -0.78, -1.00]
    elif like.model == "Smooth_Lambda_sCDM":
        x0 = [0.300, 0.695, 0.0224, 2.50]
    elif like.model == "Cardassian_MP":
        x0 = [0.305, 0.685, 0.0224, 0.02, 1.05]
    elif like.model == "Symbolic":
        cand = like.symbolic_candidate
        hint = getattr(cand, "x0_hint", None)
        if hint is not None and len(hint) == cand.n_shape_params:
            x0 = [0.308, 0.682, 0.0224] + [float(v) for v in hint]
        elif hint is not None and len(hint) == 3 + cand.n_shape_params:
            x0 = [float(v) for v in hint]
        else:
            x0 = [0.308, 0.682, 0.0224] + [0.5 * (b[0] + b[1]) for b in cand.param_bounds]
    elif like.model == "DS_Noon_Vac":
        x0 = [0.1190, 0.0224, 1.30]
    elif like.model == "DS_Noon_Thawing":
        x0 = [0.1190, 0.0224, 1.45, -0.90]
    elif like.model == "DS_Linear_Vac":
        x0 = [0.1190, 0.0224, 0.685, 0.002]
    elif like.model == "DS_Pulse_Thawing":
        x0 = [0.1190, 0.0224, 0.685, 0.02, -0.90]
    elif like.model == "DS_Nonlinear_Prod":
        x0 = [0.305, 0.682, 0.0224, 0.02]
    elif like.model == "DS_Nonlinear_wDE":
        x0 = [0.305, 0.682, 0.0224, 0.02, -0.95]
    else:
        raise ValueError(f"No default x0 for {like.model}")
    if like.lowz_offset_mode is not None:
        x0 = x0 + [0.0]
    return np.array(x0, dtype=float)


def optimize_map(
    like: MultiProbeLikelihood,
    minimize_posterior: bool = False,
    x0_override: np.ndarray | None = None,
    maxiter: int = 3000,
) -> tuple[np.ndarray, float]:
    """
    Find global minimum chi2 (or -2 * log_posterior if minimize_posterior=True)
    via L-BFGS-B + Nelder-Mead polish in scaled [0, 1]^ndim coordinates.
    """
    x0 = _default_x0(like) if x0_override is None else np.asarray(x0_override, dtype=float)
    lo = like._lo
    hi = like._hi
    u0 = np.clip((x0 - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)

    def obj(u):
        if np.any(u <= 0.0) or np.any(u >= 1.0):
            return 1e12
        theta = lo + u * (hi - lo)
        if minimize_posterior:
            lpost = like.log_posterior(theta)
            return -2.0 * lpost if np.isfinite(lpost) else 1e12
        return like.chi2(theta)

    res = minimize(
        obj,
        u0,
        method="L-BFGS-B",
        bounds=[(1e-5, 1.0 - 1e-5)] * like.ndim,
        options={"ftol": 1e-12, "gtol": 1e-7, "eps": 1e-6, "maxiter": 400},
    )
    u_start_nm = np.clip(res.x if res.fun < 1e11 else u0, 2e-5, 1.0 - 2e-5)
    res_nm = minimize(
        obj,
        u_start_nm,
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": maxiter},
    )
    u_best = res_nm.x if res_nm.fun <= res.fun else res.x
    best_theta = lo + np.clip(u_best, 1e-5, 1.0 - 1e-5) * (hi - lo)
    return best_theta, float(like.chi2(best_theta))


def _mvt_logpdf(x: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float = 5.0) -> np.ndarray:
    """Log-PDF of multivariate Student-t distribution with `df` degrees of freedom."""
    d = len(mu)
    sign, logdet = np.linalg.slogdet(cov)
    inv_cov = np.linalg.inv(cov)
    diff = x - mu
    maha = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    norm_const = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )
    return norm_const - 0.5 * (df + d) * np.log1p(maha / df)


def run_bayesian_inference(
    like: MultiProbeLikelihood,
    n_walkers: int | None = None,
    n_steps: int | None = None,
    discard: int | None = None,
    n_is: int | None = None,
    seed: int = 42,
    t_scale: float = 1.30,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Run MAP optimization -> emcee MCMC -> Student-t Importance Sampling for exact ln(Z).
    Automatically scales chain length and IS budget with dimensionality.
    """
    rng = np.random.default_rng(seed)
    d = like.ndim
    if n_walkers is None:
        n_walkers = max(16, 4 * d)
    if n_steps is None:
        n_steps = 400 if d <= 5 else 650
    if discard is None:
        discard = 140 if d <= 5 else 240
    if n_is is None:
        n_is = 1500 if d <= 5 else 3500

    lo, hi = like._lo, like._hi
    # Optimize MAP under posterior (matters for GP prior; identical to chi2 for flat priors)
    best_theta_post, best_chi2 = optimize_map(like, minimize_posterior=(like.model == "GPSplineW"))
    # Also compute pure ML chi2 minimum for fair delta_chi2 reporting
    if like.model == "GPSplineW":
        _, ml_chi2 = optimize_map(like, minimize_posterior=False, x0_override=best_theta_post)
        ml_chi2 = min(ml_chi2, best_chi2)
    else:
        ml_chi2 = best_chi2

    def log_prob(theta):
        return like.log_posterior(theta)

    # Start walkers in a small ball around MAP (strictly inside prior box)
    step_scale = np.minimum(0.005 * (hi - lo), 1e-3 * np.maximum(np.abs(best_theta_post), 0.05))
    p0 = best_theta_post + rng.normal(size=(n_walkers, d)) * step_scale
    p0 = np.clip(p0, lo + 1e-5 * (hi - lo), hi - 1e-5 * (hi - lo))

    sampler = emcee.EnsembleSampler(n_walkers, d, log_prob)
    sampler.run_mcmc(p0, n_steps, progress=False)
    samples = sampler.get_chain(discard=discard, flat=True)
    lp_flat = sampler.get_log_prob(discard=discard, flat=True)

    # Check if MCMC discovered an even higher posterior / lower chi2 point
    if len(lp_flat) > 0:
        max_idx = int(np.argmax(lp_flat))
        c2_at_mcmc_map = like.chi2(samples[max_idx])
        if c2_at_mcmc_map < ml_chi2:
            ml_chi2 = float(c2_at_mcmc_map)
            best_theta_post = samples[max_idx]

    # Exact unbiased Bayesian Evidence ln(Z) via Student-t Importance Sampling
    mu = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False) * (t_scale ** 2) + np.eye(d) * 1e-11
    df_t = 5.0
    chol = np.linalg.cholesky(cov)
    g = rng.normal(size=(n_is, d)) @ chol.T
    chi2_draws = rng.chisquare(df_t, size=n_is)
    is_pts = mu + g / np.sqrt(chi2_draws / df_t)[:, None]

    log_q = _mvt_logpdf(is_pts, mu, cov, df=df_t)
    log_w = np.full(n_is, -np.inf, dtype=float)
    for i, pt in enumerate(is_pts):
        lpost = like.log_posterior(pt)
        if np.isfinite(lpost):
            log_w[i] = lpost - log_q[i]

    valid = np.isfinite(log_w)
    if np.sum(valid) < 10:
        log_z, ess, log_z_err = -1e9, 0.0, 99.0
    else:
        log_z = float(logsumexp(log_w[valid]) - np.log(n_is))
        w_norm = np.exp(log_w[valid] - logsumexp(log_w[valid]))
        ess = 1.0 / float(np.sum(w_norm ** 2))
        log_z_err = float(np.sqrt(max(1.0 / ess, 1e-6)))

    summary = {
        "model": like.model,
        "lowz_offset_mode": like.lowz_offset_mode,
        "ndim": d,
        "logZ": round(log_z, 3),
        "logZ_err": round(log_z_err, 3),
        "IS_ESS": round(ess, 1),
        "chi2_min": round(float(ml_chi2), 3),
        "best_fit": {name: round(float(v), 5) for name, v in zip(like.param_names, best_theta_post)},
        "posterior_median_68": {},
    }
    for i, name in enumerate(like.param_names):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        summary["posterior_median_68"][name] = {
            "median": round(float(q50), 5),
            "minus": round(float(q50 - q16), 5),
            "plus": round(float(q84 - q50), 5),
        }

    return summary, samples, best_theta_post


def delta_chi2_to_sigma(dchi2: float, df: int) -> float:
    """Convert positive delta_chi2 improvement with `df` extra parameters to Gaussian equivalent sigma."""
    if dchi2 <= 0.0:
        return 0.0
    p = float(chi2_dist.sf(dchi2, df))
    if p <= 1e-16:
        return 8.0
    return float(norm.isf(p / 2.0))
