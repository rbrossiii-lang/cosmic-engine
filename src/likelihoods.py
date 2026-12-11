"""
Vectorized Multi-Probe Likelihood Engine for Cosmic Engine.

Combines any subset of:
  - DESI DR2 BAO
  - Planck 2018 CMB compressed distance priors
  - Pantheon+SH0ES Supernovae (analytically marginalized over M_B)
  - DES-SN5YR / DES-Dovekie Supernovae (analytically marginalized over M_B)
"""

from __future__ import annotations

import numpy as np

from src.cosmology import (
    OMEGA_R_H2,
    bao_predictions,
    cmb_compressed_predictions,
    distance_modulus_sn,
)
from src.datasets import BAODataset, CMBPriorDataset, SupernovaDataset


def chi2_sn(sn: SupernovaDataset, omega_m: float, w0: float = -1.0, wa: float = 0.0, omega_r: float = 0.0) -> float:
    """Exact analytically M_B-marginalized chi-squared for a supernova catalog."""
    mu_th = distance_modulus_sn(sn.z_cmb, sn.z_hel, omega_m, w0, wa, omega_r)
    if np.any(~np.isfinite(mu_th)):
        return 1e12
    delta = (mu_th - sn.mu_obs).astype(np.float32)
    return float(delta @ (sn.proj_inv_cov @ delta))


class MultiProbeLikelihood:
    """
    Joint cosmological log-likelihood across CMB + BAO + Supernovae.

    Parameter vectors by model:
      - 'LCDM':    [omega_m, h, omega_b_h2]                  (k = 3)
      - 'wCDM':    [omega_m, h, omega_b_h2, w0]              (k = 4)
      - 'w0waCDM': [omega_m, h, omega_b_h2, w0, wa]          (k = 5)
    """

    def __init__(
        self,
        model: str,
        bao: BAODataset | None = None,
        cmb: CMBPriorDataset | None = None,
        sn: SupernovaDataset | None = None,
    ):
        self.model = model
        self.bao = bao
        self.cmb = cmb
        self.sn = sn

        # Shared nuisance priors (>10-sigma around Planck+DESI); Bayes factors between
        # LCDM, wCDM, and w0waCDM depend only on the extra (w0, wa) prior volumes.
        if model == "LCDM":
            self.param_names = ["omega_m", "h", "omega_b_h2"]
            self.prior_bounds = [(0.22, 0.42), (0.60, 0.76), (0.0210, 0.0238)]
        elif model == "wCDM":
            self.param_names = ["omega_m", "h", "omega_b_h2", "w0"]
            self.prior_bounds = [(0.22, 0.42), (0.60, 0.76), (0.0210, 0.0238), (-1.6, -0.4)]
        elif model == "w0waCDM":
            self.param_names = ["omega_m", "h", "omega_b_h2", "w0", "wa"]
            self.prior_bounds = [(0.22, 0.42), (0.60, 0.76), (0.0210, 0.0238), (-1.6, -0.2), (-2.5, 1.0)]
        else:
            raise ValueError(f"Unknown model: {model}")

        self.ndim = len(self.param_names)

    def unpack(self, theta: np.ndarray) -> tuple[float, float, float, float, float]:
        om, h, obh2 = float(theta[0]), float(theta[1]), float(theta[2])
        if self.model == "LCDM":
            return om, h, obh2, -1.0, 0.0
        elif self.model == "wCDM":
            return om, h, obh2, float(theta[3]), 0.0
        else:
            return om, h, obh2, float(theta[3]), float(theta[4])

    def prior_transform(self, u: np.ndarray) -> np.ndarray:
        """Transform unit hypercube u in [0, 1]^ndim to physical parameter space for dynesty."""
        theta = np.empty(self.ndim, dtype=float)
        for i, (lo, hi) in enumerate(self.prior_bounds):
            theta[i] = lo + u[i] * (hi - lo)
        return theta

    def chi2(self, theta: np.ndarray) -> float:
        om, h, obh2, w0, wa = self.unpack(theta)
        # Early-universe physical stability check: dark energy must not blow up at high z
        if w0 + wa >= 0.0:
            return 1e12

        omega_r = OMEGA_R_H2 / (h * h)
        total_chi2 = 0.0

        # 1. CMB + physical sound horizon r_d
        r_d = None
        if self.cmb is not None or self.bao is not None:
            R, l_A, ob_out, r_d = cmb_compressed_predictions(om, h, obh2, w0, wa)
            if not (np.isfinite(R) and np.isfinite(l_A) and np.isfinite(r_d)):
                return 1e12
            if self.cmb is not None:
                diff_cmb = np.array([R, l_A, ob_out]) - self.cmb.mean
                total_chi2 += float(diff_cmb @ (self.cmb.inv_cov @ diff_cmb))

        # 2. DESI DR2 BAO
        if self.bao is not None:
            hrd = (100.0 * h) * r_d
            preds = bao_predictions(self.bao.z, self.bao.quantities, om, hrd, w0, wa, omega_r)
            if np.any(~np.isfinite(preds)):
                return 1e12
            diff_bao = self.bao.values - preds
            total_chi2 += float(diff_bao @ (self.bao.inv_cov @ diff_bao))

        # 3. Supernovae
        if self.sn is not None:
            c2_sn = chi2_sn(self.sn, om, w0, wa, omega_r)
            if c2_sn >= 1e11:
                return 1e12
            total_chi2 += c2_sn

        return total_chi2

    def log_likelihood(self, theta: np.ndarray) -> float:
        c2 = self.chi2(theta)
        if c2 >= 1e11:
            return -1e30
        return -0.5 * c2
