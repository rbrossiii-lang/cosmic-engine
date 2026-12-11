"""
Vectorized Multi-Probe Likelihood Engine for Cosmic Engine (Cycle 2).

Combines any subset of:
  - DESI DR2 BAO
  - Planck 2018 CMB compressed distance priors
  - Supernovae (Pantheon+, DES-Dovekie, Legacy DES-SN5YR, or Union3)
  - Cosmic Chronometers (32 H(z) points with Moresco+2020 stat+sys covariance)

Models supported:
  - 'LCDM':            [omega_m, h, omega_b_h2]
  - 'wCDM':            [omega_m, h, omega_b_h2, w0]
  - 'w0waCDM':         [omega_m, h, omega_b_h2, w0, wa]
  - 'NonPhantomCPL':   [omega_m, h, omega_b_h2, w0, w_early]      (strictly w(a) >= -1)
  - 'ThawingPowerlaw': [omega_m, h, omega_b_h2, w0, alpha]        (w(a) = -1 + (1+w0)*a^alpha >= -1)
  - 'GPSplineW':       [omega_m, h, omega_b_h2, wk0..wk4]         (5-knot GP-prior spline w(a))

Optional nuisance calibration offset:
  - `lowz_offset_mode`: None | 'z_lt_0.1' | 'external_survey'
    Adds 1 parameter `delta_m_lowz` shifting low-z SN distances to audit calibration systematics.
"""

from __future__ import annotations

import numpy as np

from src.cosmology import (
    GP_KNOTS_A_ASC,
    OMEGA_R_H2,
    DarkEnergyHistory,
    bao_predictions,
    build_dark_energy_history,
    build_gp_spline_history,
    cmb_compressed_predictions,
    distance_modulus_sn,
    hubble_predictions,
    make_thawing_powerlaw_w_fn,
    matern32_kernel,
)
from src.datasets import BAODataset, CMBPriorDataset, CosmicChronometersDataset, SupernovaDataset


def chi2_sn(
    sn: SupernovaDataset,
    omega_m: float,
    w0: float = -1.0,
    wa: float = 0.0,
    omega_r: float = 0.0,
    de_hist: DarkEnergyHistory | None = None,
    delta_m_lowz: float = 0.0,
    lowz_mask: np.ndarray | None = None,
) -> float:
    """Exact analytically M_B-marginalized chi-squared for a supernova catalog."""
    mu_th = distance_modulus_sn(sn.z_cmb, sn.z_hel, omega_m, w0, wa, omega_r, de_hist=de_hist)
    if np.any(~np.isfinite(mu_th)):
        return 1e12
    if lowz_mask is not None and delta_m_lowz != 0.0:
        mu_th = mu_th + delta_m_lowz * lowz_mask
    delta = mu_th - sn.mu_obs
    return float(delta @ (sn.proj_inv_cov @ delta))


class MultiProbeLikelihood:
    """Joint cosmological log-likelihood & normalized log-prior across CMB + BAO + SNe + CC."""

    def __init__(
        self,
        model: str,
        bao: BAODataset | None = None,
        cmb: CMBPriorDataset | None = None,
        sn: SupernovaDataset | None = None,
        cc: CosmicChronometersDataset | None = None,
        lowz_offset_mode: str | None = None,
        gp_sigma_w: float = 0.45,
        gp_ell_a: float = 0.35,
    ):
        self.model = model
        self.bao = bao
        self.cmb = cmb
        self.sn = sn
        self.cc = cc
        self.lowz_offset_mode = lowz_offset_mode

        # Build low-z calibration mask if requested
        self.lowz_mask: np.ndarray | None = None
        if lowz_offset_mode is not None:
            if sn is None:
                raise ValueError("lowz_offset_mode requires a SupernovaDataset")
            if lowz_offset_mode == "z_lt_0.1":
                self.lowz_mask = (sn.z_cmb < 0.1).astype(float)
            elif lowz_offset_mode == "external_survey":
                if sn.idsurvey is None:
                    raise ValueError("external_survey mode requires sn.idsurvey")
                # In DES, IDSURVEY == 10 is DES itself; others are low-z external anchors
                self.lowz_mask = (sn.idsurvey != 10).astype(float)
            else:
                raise ValueError(f"Unknown lowz_offset_mode: {lowz_offset_mode}")

        # Base cosmological parameters
        base_names = ["omega_m", "h", "omega_b_h2"]
        base_bounds = [(0.22, 0.42), (0.60, 0.76), (0.0210, 0.0238)]

        self._gp_inv_k = None
        self._gp_log_norm = 0.0

        if model == "LCDM":
            self.param_names = base_names
            self.prior_bounds = base_bounds
        elif model == "wCDM":
            self.param_names = base_names + ["w0"]
            self.prior_bounds = base_bounds + [(-1.6, -0.4)]
        elif model == "w0waCDM":
            self.param_names = base_names + ["w0", "wa"]
            self.prior_bounds = base_bounds + [(-1.6, -0.2), (-2.5, 1.0)]
        elif model == "NonPhantomCPL":
            self.param_names = base_names + ["w0", "w_early"]
            self.prior_bounds = base_bounds + [(-1.0, -0.2), (-1.0, -0.1)]
        elif model == "ThawingPowerlaw":
            self.param_names = base_names + ["w0", "alpha"]
            self.prior_bounds = base_bounds + [(-1.0, -0.2), (0.4, 4.0)]
        elif model == "GPSplineW":
            knot_names = [f"w_z{z:.2f}".replace(".", "p") for z in (1.0 / GP_KNOTS_A_ASC - 1.0)]
            self.param_names = base_names + knot_names
            self.prior_bounds = base_bounds + [(-2.8, -0.05)] * len(GP_KNOTS_A_ASC)
            K = matern32_kernel(GP_KNOTS_A_ASC, sigma_w=gp_sigma_w, ell_a=gp_ell_a)
            self._gp_inv_k = np.linalg.inv(K)
            sign, logdet = np.linalg.slogdet(2.0 * np.pi * K)
            assert sign > 0
            # Compute exact truncation probability inside [-2.8, -0.05]^5 for exact ln(Z)
            rng_trunc = np.random.default_rng(12345)
            draws = -1.0 + rng_trunc.multivariate_normal(np.zeros(len(GP_KNOTS_A_ASC)), K, size=200000)
            in_box = np.mean(np.all((draws >= -2.8) & (draws <= -0.05), axis=1))
            self._gp_log_norm = -0.5 * float(logdet) - float(np.log(max(in_box, 1e-6)))
        else:
            raise ValueError(f"Unknown model: {model}")

        if lowz_offset_mode is not None:
            self.param_names = self.param_names + ["delta_m_lowz"]
            self.prior_bounds = self.prior_bounds + [(-0.35, 0.35)]

        self.ndim = len(self.param_names)
        self._lo = np.array([b[0] for b in self.prior_bounds], dtype=float)
        self._hi = np.array([b[1] for b in self.prior_bounds], dtype=float)

        # Flat prior volume for non-GP parameters
        if model == "GPSplineW":
            idx_non_gp = [0, 1, 2] + ([self.ndim - 1] if lowz_offset_mode is not None else [])
            self._flat_log_prior = -float(np.sum(np.log(self._hi[idx_non_gp] - self._lo[idx_non_gp])))
        else:
            self._flat_log_prior = -float(np.sum(np.log(self._hi - self._lo)))

    def log_prior(self, theta: np.ndarray) -> float:
        """Exact normalized log-prior density (supports box priors and GP multivariate normal prior)."""
        if np.any(theta < self._lo) or np.any(theta > self._hi):
            return -np.inf
        if self.model == "GPSplineW":
            w_knots = theta[3:3 + len(GP_KNOTS_A_ASC)]
            dw = w_knots + 1.0  # Centered at Lambda-CDM (w = -1)
            lp_gp = -0.5 * float(dw @ (self._gp_inv_k @ dw)) + self._gp_log_norm
            return self._flat_log_prior + lp_gp
        return self._flat_log_prior

    def _decode_physics(self, theta: np.ndarray) -> tuple[float, float, float, float, float, DarkEnergyHistory | None, float, bool]:
        om, h, obh2 = float(theta[0]), float(theta[1]), float(theta[2])
        delta_m = float(theta[-1]) if self.lowz_offset_mode is not None else 0.0

        if self.model == "LCDM":
            return om, h, obh2, -1.0, 0.0, None, delta_m, True
        elif self.model == "wCDM":
            return om, h, obh2, float(theta[3]), 0.0, None, delta_m, True
        elif self.model == "w0waCDM":
            w0, wa = float(theta[3]), float(theta[4])
            if w0 + wa >= 0.0:
                return om, h, obh2, w0, wa, None, delta_m, False
            return om, h, obh2, w0, wa, None, delta_m, True
        elif self.model == "NonPhantomCPL":
            w0, w_early = float(theta[3]), float(theta[4])
            wa = w_early - w0
            return om, h, obh2, w0, wa, None, delta_m, True
        elif self.model == "ThawingPowerlaw":
            w0, alpha = float(theta[3]), float(theta[4])
            de_hist = build_dark_energy_history(make_thawing_powerlaw_w_fn(w0, alpha))
            return om, h, obh2, w0, 0.0, de_hist, delta_m, True
        elif self.model == "GPSplineW":
            w_knots = np.asarray(theta[3:3 + len(GP_KNOTS_A_ASC)], dtype=float)
            de_hist = build_gp_spline_history(w_knots)
            return om, h, obh2, float(w_knots[-1]), 0.0, de_hist, delta_m, True
        else:
            raise ValueError(f"Unknown model: {self.model}")

    def chi2(self, theta: np.ndarray) -> float:
        om, h, obh2, w0, wa, de_hist, delta_m, ok = self._decode_physics(theta)
        if not ok:
            return 1e12

        omega_r = OMEGA_R_H2 / (h * h)
        total_chi2 = 0.0

        # 1. CMB + physical sound horizon r_d
        r_d = None
        if self.cmb is not None or self.bao is not None:
            R, l_A, ob_out, r_d = cmb_compressed_predictions(om, h, obh2, w0, wa, de_hist=de_hist)
            if not (np.isfinite(R) and np.isfinite(l_A) and np.isfinite(r_d)):
                return 1e12
            if self.cmb is not None:
                diff_cmb = np.array([R, l_A, ob_out]) - self.cmb.mean
                total_chi2 += float(diff_cmb @ (self.cmb.inv_cov @ diff_cmb))

        # 2. DESI DR2 BAO
        if self.bao is not None:
            hrd = (100.0 * h) * r_d
            preds = bao_predictions(self.bao.z, self.bao.quantities, om, hrd, w0, wa, omega_r, de_hist=de_hist)
            if np.any(~np.isfinite(preds)):
                return 1e12
            diff_bao = self.bao.values - preds
            total_chi2 += float(diff_bao @ (self.bao.inv_cov @ diff_bao))

        # 3. Supernovae
        if self.sn is not None:
            c2_sn = chi2_sn(
                self.sn,
                om,
                w0,
                wa,
                omega_r,
                de_hist=de_hist,
                delta_m_lowz=delta_m,
                lowz_mask=self.lowz_mask,
            )
            if c2_sn >= 1e11:
                return 1e12
            total_chi2 += c2_sn

        # 4. Cosmic Chronometers H(z)
        if self.cc is not None:
            hz_pred = hubble_predictions(self.cc.z, om, h, w0, wa, omega_r, de_hist=de_hist)
            if np.any(~np.isfinite(hz_pred)):
                return 1e12
            diff_cc = self.cc.hz - hz_pred
            total_chi2 += float(diff_cc @ (self.cc.inv_cov @ diff_cc))

        return total_chi2

    def log_likelihood(self, theta: np.ndarray) -> float:
        c2 = self.chi2(theta)
        if c2 >= 1e11:
            return -1e30
        return -0.5 * c2

    def log_posterior(self, theta: np.ndarray) -> float:
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(theta)
        if ll <= -1e20:
            return -np.inf
        return ll + lp
