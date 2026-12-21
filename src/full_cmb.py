"""
Full-Sky Exact CAMB Boltzmann Likelihood & Inference Engine (Phase 10 / Cycle 15).

Upgrades Cosmic Engine from 3-number compressed Planck distance priors (R, l_A, omega_b h^2)
to the full 2,508-multipole sky using exact CAMB 2.0.5 radiative transfer:
  - Planck 2018 plik_lite_v22 high-l (TT+TE+EE, 613 bins, exact 613x613 covariance)
  - Planck 2018 low-l log-normal TT (2 bins) + offset log-normal EE (3 bins)
  - Planck PR4 (NPIPE) CMB Lensing C_l^{phi phi} (9 bins, window + linear delta_window corr)
  - Planck PR4 (NPIPE) ISW-Lensing cross-correlation C_l^{T phi} (l = 2..99)
  - Joint coupling with DESI DR2 BAO, Pantheon+/DES-Dovekie/Union3 SNe, 32 CC, & 24 RSD

Supports standard & Lab-discovered dark-energy models via CAMB DarkEnergyPPF:
  - LCDM, wCDM, w0waCDM
  - SR_Best_0p:      X(z) = (1+z)^(exp(-(1+z)))
  - SR_Best_1p:      X(z) = p0^z * (1+z)^(-(1+z))
  - DS_Noon_Thawing: Conserved-baryon cosmic-noon DM -> DE transfer (exact H(a) mapped via
                     exact w_eff(a) in CAMB PPF + parallel exact 2-fluid S8 cross-check)
  - _AL variants:    Phenomenological lensing peak-smoothing A_L (external C_l^pp unscaled!)
  - _mnu variants:   Free neutrino mass sum sum_m_nu [eV] >= 0

Inference Engine:
  1. Damped Levenberg-Marquardt / Gauss-Newton MAP solver using exact parallel Jacobian
  2. Exact parallel CAMB Student-t (df=5) Adaptive Importance Sampling (ln Z +/- SE)
     with exact truncated-prior handling for m_nu >= 0
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.linalg
from scipy.io import FortranFile
from scipy.special import gammaln, logsumexp

from src.cosmology import C_KM_S, OMEGA_GAMMA_H2, OMEGA_R_H2
from src.dark_sector import solve_dark_sector_transfer
from src.datasets import (
    BAODataset,
    CosmicChronometersDataset,
    GrowthRSDDataset,
    SupernovaDataset,
    load_cosmic_chronometers,
    load_des_sn5yr,
    load_desi_dr2_bao,
    load_growth_rsd,
    load_pantheon_plus,
    load_union3,
)
from src.growth import compute_coupled_growth
from src.likelihoods import chi2_sn

ROOT_DIR = Path(__file__).resolve().parents[1]
_A_TAB_DE = np.geomspace(1e-4, 1.0, 500)
_Z_DIST_GRID = np.linspace(0.0, 2.38, 120)

# Standard Planck 2018 baseline cosmological constants
MNU_FIXED_EV = 0.06
PLANCK_PRIOR_TAU = (0.0544, 0.0073)  # Used only when low-l EE is disabled


def _init_worker() -> None:
    """Keep each CAMB subprocess single-threaded to maximize 4-core throughput."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


# =============================================================================
# 1. Planck 2018 plik_lite_v22 High-l (TT + TE + EE, 613 bins)
# =============================================================================

class PlanckPlikLite2018:
    """Exact Python implementation of Planck 2018 foreground-marginalized plik_lite_v22."""

    def __init__(
        self,
        root_dir: str | Path = ROOT_DIR,
        spectra: str = "TTTEEE",
        lmin_cut: int | None = None,
        lmax_cut: int | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.spectra = spectra.upper()
        self.lmin_cut = lmin_cut
        self.lmax_cut = lmax_cut
        self.plmin = 30
        self.plmax = 2508
        self.nbintt = 215
        self.nbinte = 199
        self.nbinee = 199
        self.nbin_all = self.nbintt + self.nbinte + self.nbinee

        d = self.root_dir / "data" / "planck_full" / "planck2018_plik_lite"
        self.bval_all, self.X_data_all, self.X_sig_all = np.genfromtxt(
            d / "cl_cmb_plik_v22.dat", unpack=True
        )
        self.blmin = np.loadtxt(d / "blmin.dat").astype(int)
        self.blmax = np.loadtxt(d / "blmax.dat").astype(int)
        self.bin_w = np.loadtxt(d / "bweight.dat")

        f = FortranFile(d / "c_matrix_plik_v22.dat", "r")
        cov_full = f.read_reals(dtype=float).reshape((self.nbin_all, self.nbin_all))
        cov_full = np.tril(cov_full) + np.tril(cov_full, -1).T
        self.cov_full = cov_full

        # Build sparse-like binning matrices (n_bin, 2509) for blazing-fast vectorized binning
        self.W_tt = self._build_bin_matrix(self.nbintt)
        self.W_te = self._build_bin_matrix(self.nbinte)
        self.W_ee = self._build_bin_matrix(self.nbinee)

        # Select active spectra and multipole cuts
        mask = np.zeros(self.nbin_all, dtype=bool)
        if "TT" in self.spectra:
            mask[: self.nbintt] = True
        if "TE" in self.spectra:
            mask[self.nbintt : self.nbintt + self.nbinte] = True
        if "EE" in self.spectra:
            mask[self.nbintt + self.nbinte :] = True
        if lmin_cut is not None:
            mask &= self.bval_all >= lmin_cut
        if lmax_cut is not None:
            mask &= self.bval_all <= lmax_cut

        self.mask = mask
        self.idx_tt = np.where(mask[: self.nbintt])[0]
        self.idx_te = np.where(mask[self.nbintt : self.nbintt + self.nbinte])[0]
        self.idx_ee = np.where(mask[self.nbintt + self.nbinte :])[0]
        self.nbin = int(np.sum(mask))
        self.bval = self.bval_all[mask]
        self.X_data = self.X_data_all[mask]
        self.X_sig = self.X_sig_all[mask]
        self.cov = cov_full[np.ix_(mask, mask)]
        self.cho = scipy.linalg.cho_factor(self.cov)
        self.inv_cov = scipy.linalg.cho_solve(self.cho, np.eye(self.nbin))
        self.inv_cov = 0.5 * (self.inv_cov + self.inv_cov.T)

    def _build_bin_matrix(self, nbin: int) -> np.ndarray:
        W = np.zeros((nbin, self.plmax + 1), dtype=float)
        for i in range(nbin):
            lo, hi = self.blmin[i], self.blmax[i]
            ells = np.arange(lo, hi + 1) + self.plmin
            W[i, ells] = self.bin_w[lo : hi + 1]
        return W

    def bin_model(
        self, Dl_tt: np.ndarray, Dl_te: np.ndarray, Dl_ee: np.ndarray, ellmin: int = 0
    ) -> np.ndarray:
        """Convert D_l = l(l+1) C_l / (2 pi) [muK^2] arrays to binned C_l vector matching X_data."""
        if ellmin > 0:
            tt = np.zeros(self.plmax + 1)
            te = np.zeros(self.plmax + 1)
            ee = np.zeros(self.plmax + 1)
            n = min(len(Dl_tt), self.plmax + 1 - ellmin)
            tt[ellmin : ellmin + n] = Dl_tt[:n]
            te[ellmin : ellmin + n] = Dl_te[:n]
            ee[ellmin : ellmin + n] = Dl_ee[:n]
        else:
            tt = Dl_tt[: self.plmax + 1]
            te = Dl_te[: self.plmax + 1]
            ee = Dl_ee[: self.plmax + 1]

        ells = np.arange(self.plmax + 1, dtype=float)
        fac = np.where(ells >= 2.0, ells * (ells + 1.0) / (2.0 * np.pi), 1.0)
        parts = []
        if len(self.idx_tt):
            parts.append(self.W_tt[self.idx_tt] @ (tt / fac))
        if len(self.idx_te):
            parts.append(self.W_te[self.idx_te] @ (te / fac))
        if len(self.idx_ee):
            parts.append(self.W_ee[self.idx_ee] @ (ee / fac))
        return np.concatenate(parts)

    def chi2(
        self, Dl_tt: np.ndarray, Dl_te: np.ndarray, Dl_ee: np.ndarray, ellmin: int = 0
    ) -> float:
        diff = self.X_data - self.bin_model(Dl_tt, Dl_te, Dl_ee, ellmin=ellmin)
        return float(diff @ (self.inv_cov @ diff))

    def loglike(
        self, Dl_tt: np.ndarray, Dl_te: np.ndarray, Dl_ee: np.ndarray, ellmin: int = 0
    ) -> float:
        return -0.5 * self.chi2(Dl_tt, Dl_te, Dl_ee, ellmin=ellmin)

    def verify_reference(self) -> dict[str, float]:
        """Cross-check against heatherprince/planck-lite-py official Cobaya benchmark."""
        ref_path = self.root_dir / "data" / "planck_full" / "Dl_planck2015fit.dat"
        ls, dltt, dlte, dlee = np.genfromtxt(ref_path, unpack=True)
        ll = self.loglike(dltt, dlte, dlee, ellmin=int(ls[0]))
        expected = {
            "TTTEEE": -291.33481235418026,
            "TT": -101.58123068722583,
        }.get(self.spectra, np.nan)
        return {"loglike": ll, "expected": expected, "diff": ll - expected}


# =============================================================================
# 2. Planck 2018 Low-l Log-Normal TT + Offset Log-Normal EE (planck-low-py)
# =============================================================================

class PlanckLowPy2018:
    """Exact log-normal compressed low-l (2 <= l <= 29) TT (2 bins) + EE (3 bins)."""

    def __init__(self, root_dir: str | Path = ROOT_DIR) -> None:
        d = Path(root_dir) / "data" / "planck_full" / "planck_low_py"
        tt = np.loadtxt(d / "lognormal_fit_2bins_TT.txt")
        ee = np.loadtxt(d / "lognormal_fit_3bins_EE.txt")
        self.lmin_tt = tt[:, 0].astype(int)
        self.lmax_tt = tt[:, 1].astype(int)
        self.mu_tt = tt[:, 2]
        self.sig_tt = tt[:, 3]
        self.lmin_ee = ee[:, 0].astype(int)
        self.lmax_ee = ee[:, 1].astype(int)
        self.mu_ee = ee[:, 2]
        self.sig_ee = ee[:, 3]
        self.loc_ee = ee[:, 4]

        # Normalized max log-likelihood offsets so effective chi2 >= 0 at each bin's mode
        self._lmax_val_tt = self._ln_mode_logpdf(self.mu_tt, self.sig_tt, 0.0)
        self._lmax_val_ee = self._ln_mode_logpdf(self.mu_ee, self.sig_ee, self.loc_ee)

    @staticmethod
    def _ln_mode_logpdf(mu: np.ndarray, sig: np.ndarray, loc: np.ndarray | float) -> float:
        x_mode = loc + np.exp(mu - sig * sig)
        dx = x_mode - loc
        return float(
            np.sum(-np.log(dx * sig * np.sqrt(2.0 * np.pi)) - 0.5 * ((np.log(dx) - mu) / sig) ** 2)
        )

    @staticmethod
    def _lognormal_logpdf(
        vals: np.ndarray, mu: np.ndarray, sig: np.ndarray, loc: np.ndarray | float = 0.0
    ) -> float:
        dx = vals - loc
        if np.any(dx <= 0.0):
            return -1e9
        return float(
            np.sum(-np.log(dx * sig * np.sqrt(2.0 * np.pi)) - 0.5 * ((np.log(dx) - mu) / sig) ** 2)
        )

    def chi2_tt(self, Dl_tt: np.ndarray) -> float:
        vals = np.array(
            [np.mean(Dl_tt[lo : hi + 1]) for lo, hi in zip(self.lmin_tt, self.lmax_tt)]
        )
        ll = self._lognormal_logpdf(vals, self.mu_tt, self.sig_tt, 0.0)
        return float(-2.0 * (ll - self._lmax_val_tt))

    def chi2_ee(self, Dl_ee: np.ndarray) -> float:
        vals = np.array(
            [np.mean(Dl_ee[lo : hi + 1]) for lo, hi in zip(self.lmin_ee, self.lmax_ee)]
        )
        ll = self._lognormal_logpdf(vals, self.mu_ee, self.sig_ee, self.loc_ee)
        return float(-2.0 * (ll - self._lmax_val_ee))

    def chi2_raw_tt_ee(self, Dl_tt: np.ndarray, Dl_ee: np.ndarray) -> tuple[float, float]:
        return self.chi2_tt(Dl_tt), self.chi2_ee(Dl_ee)


# =============================================================================
# 3. Planck PR4 (NPIPE) CMB Lensing Power Spectrum C_l^{phi phi} (9 bins)
# =============================================================================

class PlanckPR4Lensing:
    """
    Official Planck PR4 (NPIPE) CMB Lensing likelihood (Carron, Mirmelstein & Lewis 2022).
    Exact window matrix + linear CMB fiducial correction (matches Cobaya CMBlikes).
    """

    def __init__(self, root_dir: str | Path = ROOT_DIR, cmb_marged: bool = False) -> None:
        d = Path(root_dir) / "data" / "cmb_lensing" / "planck_pr4"
        self.cmb_marged = cmb_marged
        prefix = "pp_consext8_npipe_smicaed_TiPi_jTP_pre30T_kfilt_rdn0cov_PS1"
        bp = np.loadtxt(d / f"{prefix}_bandpowers.dat")
        self.L_min = bp[:, 1].astype(int)
        self.L_max = bp[:, 2].astype(int)
        self.L_av = bp[:, 3]
        self.data_pp = bp[:, 4]
        self.err_pp = bp[:, 5]
        self.ahat_pub = bp[:, 6]
        self.nbins = len(self.data_pp)

        cov_name = f"{prefix}_CMBmarged_cov.dat" if cmb_marged else f"{prefix}_cov.dat"
        self.cov = np.loadtxt(d / cov_name)
        self.inv_cov = np.linalg.inv(self.cov)
        self.inv_cov = 0.5 * (self.inv_cov + self.inv_cov.T)

        fc_name = (
            f"{prefix}_CMBmarged_lensing_fiducial_correction.dat"
            if cmb_marged
            else f"{prefix}_lensing_fiducial_correction.dat"
        )
        self.fid_corr = np.loadtxt(d / fc_name)[:, 1]

        self.W_pp = np.zeros((self.nbins, 2501), dtype=float)
        dw_dir = (
            f"{prefix}_CMBmarged_lens_delta_window"
            if cmb_marged
            else f"{prefix}_lens_delta_window"
        )
        self.dW_tt = np.zeros((self.nbins, 2501), dtype=float)
        self.dW_ee = np.zeros((self.nbins, 2501), dtype=float)
        self.dW_te = np.zeros((self.nbins, 2501), dtype=float)
        self.dW_pp = np.zeros((self.nbins, 2501), dtype=float)

        for i in range(self.nbins):
            w = np.loadtxt(d / f"{prefix}_window" / f"window{i + 1}.dat")
            ells = w[:, 0].astype(int)
            keep = ells <= 2500
            self.W_pp[i, ells[keep]] = w[keep, 1]

            dw = np.loadtxt(d / dw_dir / f"window{i + 1}.dat")
            de = dw[:, 0].astype(int)
            dk = de <= 2500
            self.dW_tt[i, de[dk]] = dw[dk, 1]
            self.dW_ee[i, de[dk]] = dw[dk, 2]
            self.dW_te[i, de[dk]] = dw[dk, 3]
            self.dW_pp[i, de[dk]] = dw[dk, 4]

        # Store FFP10 fiducial baseline for validation
        fid_l = np.loadtxt(d / "FFP10_wdipole_lensedCls.dat")
        fid_u = np.loadtxt(d / "FFP10_wdipole_lenspotentialCls.dat")
        self.fid_tt = np.zeros(2501)
        self.fid_ee = np.zeros(2501)
        self.fid_te = np.zeros(2501)
        self.fid_pp = np.zeros(2501)
        self.fid_tt[1:2501] = fid_l[:2500, 1]
        self.fid_ee[1:2501] = fid_l[:2500, 2]
        self.fid_te[1:2501] = fid_l[:2500, 4]
        self.fid_pp[1:2501] = fid_u[:2500, 5]
        self.fid_pt = np.zeros(2501)
        self.fid_pt[1:2501] = fid_u[:2500, 6]

    def predict(
        self,
        Dl_pp: np.ndarray,
        Dl_tt: np.ndarray | None = None,
        Dl_ee: np.ndarray | None = None,
        Dl_te: np.ndarray | None = None,
        apply_linear_corr: bool = True,
    ) -> np.ndarray:
        """Predict binned [L(L+1)]^2 C_L^{phi phi} / (2 pi) including linear CMB correction."""
        pp = Dl_pp[:2501]
        pred = self.W_pp @ pp
        if apply_linear_corr and (Dl_tt is not None and Dl_ee is not None and Dl_te is not None):
            # Exact Cobaya CMBlikes linear correction: delta_window dot (Dl_theory - Dl_fid)
            lin = (
                self.dW_tt @ Dl_tt[:2501]
                + self.dW_ee @ Dl_ee[:2501]
                + self.dW_te @ Dl_te[:2501]
                + self.dW_pp @ pp
                - self.fid_corr
            )
            pred = pred + lin
        return pred

    def chi2(
        self,
        Dl_pp: np.ndarray,
        Dl_tt: np.ndarray | None = None,
        Dl_ee: np.ndarray | None = None,
        Dl_te: np.ndarray | None = None,
        apply_linear_corr: bool = True,
    ) -> float:
        diff = self.data_pp - self.predict(
            Dl_pp, Dl_tt=Dl_tt, Dl_ee=Dl_ee, Dl_te=Dl_te, apply_linear_corr=apply_linear_corr
        )
        return float(diff @ (self.inv_cov @ diff))

    def fit_amplitude(
        self,
        Dl_pp: np.ndarray,
        Dl_tt: np.ndarray | None = None,
        Dl_ee: np.ndarray | None = None,
        Dl_te: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Exact GLS fit of lensing amplitude A_L^recon relative to given theory spectrum."""
        t = self.predict(Dl_pp, Dl_tt=Dl_tt, Dl_ee=Dl_ee, Dl_te=Dl_te)
        prec_t = self.inv_cov @ t
        denom = float(t @ prec_t)
        a_hat = float(self.data_pp @ prec_t) / denom
        a_err = float(1.0 / np.sqrt(denom))
        return a_hat, a_err


# =============================================================================
# 4. Planck PR4 (NPIPE) ISW-Lensing Cross-Correlation (C_l^{T phi}, l = 2..99)
# =============================================================================

class PlanckPR4ISWLensing:
    """
    Planck PR4 ISW-lensing difference likelihood: chi2(TT, PT) - chi2(TT) over l = 2..99.
    Rebins unbinned PR4 bandpowers using Carron (2022) PRD 106, 103507 default edges.
    """

    def __init__(self, root_dir: str | Path = ROOT_DIR) -> None:
        d = Path(root_dir) / "data" / "cmb_lensing" / "planck_pr4" / "isw_lmax99"
        meas_all = np.loadtxt(d / "meas.txt")
        cov_all = np.loadtxt(d / "cov.txt")
        dfids_all = np.loadtxt(d / "Dl_fids.txt")
        bar_tt = np.loadtxt(d / "binarr_tt.txt")
        bar_pt = np.loadtxt(d / "binarr_pt.txt")
        bar_pp = np.loadtxt(d / "binarr_pp.txt")

        ls_tt = np.arange(np.nonzero(bar_tt)[0][0], len(bar_tt))
        ls_pt = np.arange(np.nonzero(bar_pt)[0][0], len(bar_pt))
        ls_pp = np.arange(np.nonzero(bar_pp)[0][0], len(bar_pp))
        ntt, npt = len(ls_tt), len(ls_pt)

        # Symmetrize upper-triangular stored cov if needed
        if not np.allclose(cov_all, cov_all.T):
            cov_all = np.triu(cov_all) + np.triu(cov_all, 1).T

        self.ls_tt = ls_tt
        self.ls_pt = ls_pt
        self.dfid_tt = dfids_all[:ntt]
        self.dfid_pt = dfids_all[ntt : ntt + npt]

        meas_tt = meas_all[:ntt]
        meas_pt = meas_all[ntt : ntt + npt]
        cov_sub = cov_all[: ntt + npt, : ntt + npt]

        # Rebin to Carron (2022) default bins using inverse-variance weights on fiducial
        edges_tt = np.arange(2, 100, 3)
        edges_pt = np.array([2, 15, 29, 40, 53, 68, 83, 98])
        P_tt = self._rebin_matrix(ls_tt, edges_tt, np.diag(cov_sub[:ntt, :ntt]))
        P_pt = self._rebin_matrix(ls_pt, edges_pt, np.diag(cov_sub[ntt:, ntt:]))
        self.P_tt = P_tt
        self.P_pt = P_pt
        self.ell_pt_eff = P_pt @ ls_pt.astype(float)
        self.ntt_bin = P_tt.shape[0]
        self.npt_bin = P_pt.shape[0]

        P_full = scipy.linalg.block_diag(P_tt, P_pt)
        self.meas_tt = P_tt @ meas_tt
        self.meas_pt = P_pt @ meas_pt
        self.meas_joint = np.concatenate([self.meas_tt, self.meas_pt])
        self.cov_tt = P_tt @ cov_sub[:ntt, :ntt] @ P_tt.T
        self.cov_pt = P_pt @ cov_sub[ntt:, ntt:] @ P_pt.T
        self.cov_joint = P_full @ cov_sub @ P_full.T
        self.inv_cov_tt = np.linalg.inv(self.cov_tt)
        self.inv_cov_pt = np.linalg.inv(self.cov_pt)
        self.inv_cov_joint = np.linalg.inv(self.cov_joint)

    @staticmethod
    def _rebin_matrix(ls: np.ndarray, edges: np.ndarray, diag_var: np.ndarray) -> np.ndarray:
        rows = []
        inv_v = 1.0 / np.maximum(diag_var, 1e-30)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ls >= lo) & (ls < hi)
            if not np.any(m):
                continue
            w = np.zeros(len(ls), dtype=float)
            w[m] = inv_v[m]
            w /= np.sum(w)
            rows.append(w)
        return np.vstack(rows)

    def predict_ratios(
        self, Dl_tt: np.ndarray, Dl_pt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r_tt = self.P_tt @ (Dl_tt[self.ls_tt] / self.dfid_tt)
        r_pt = self.P_pt @ (Dl_pt[self.ls_pt] / self.dfid_pt)
        return r_tt, r_pt

    def chi2_mtt(self, Dl_tt: np.ndarray, Dl_pt: np.ndarray) -> float:
        """ISW-lensing difference chi2(TT, PT) - chi2(TT) (matches Carron 2022)."""
        r_tt, r_pt = self.predict_ratios(Dl_tt, Dl_pt)
        d_tt = self.meas_tt - r_tt
        d_j = np.concatenate([d_tt, self.meas_pt - r_pt])
        c_j = float(d_j @ (self.inv_cov_joint @ d_j))
        c_t = float(d_tt @ (self.inv_cov_tt @ d_tt))
        return c_j - c_t

    def chi2_pt_only(self, Dl_tt: np.ndarray, Dl_pt: np.ndarray) -> float:
        _, r_pt = self.predict_ratios(Dl_tt, Dl_pt)
        d_pt = self.meas_pt - r_pt
        return float(d_pt @ (self.inv_cov_pt @ d_pt))

    def fit_a_isw(self, Dl_tt: np.ndarray, Dl_pt: np.ndarray) -> tuple[float, float]:
        """GLS fit of ISW-lensing cross-correlation amplitude A_ISW relative to theory."""
        _, r_pt = self.predict_ratios(Dl_tt, Dl_pt)
        prec_r = self.inv_cov_pt @ r_pt
        denom = float(r_pt @ prec_r)
        a_hat = float(self.meas_pt @ prec_r) / denom
        a_err = float(1.0 / np.sqrt(denom))
        return a_hat, a_err


# =============================================================================
# 5. Exact CAMB Cosmology Wrapper (Standard + Symbolic SR + DS_Noon + A_L + mnu)
# =============================================================================

def w_sr_best_1p(a: np.ndarray, p0: float) -> np.ndarray:
    """Exact w(a) for Cycle 4 winner SR_Best_1p: X(z) = p0^z * (1+z)^(-(1+z))."""
    w = -1.0 + (np.log(p0) - 1.0 + np.log(a)) / (3.0 * a)
    return np.clip(w, -4.0, 2.5)


def w_sr_best_0p(a: np.ndarray) -> np.ndarray:
    """Exact w(a) for Cycle 4 0-param winner SR_Best_0p: X(z) = (1+z)^(exp(-(1+z)))."""
    x = 1.0 / a
    return -1.0 + (1.0 / 3.0) * np.exp(-x) * (1.0 - x * np.log(x))


def get_model_spec(model: str) -> dict[str, Any]:
    """Return parameter names, bounds, and clean default starting points."""
    specs: dict[str, dict[str, Any]] = {
        "LCDM": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110)],
            "x0": [0.02242, 0.1193, 67.66, 3.047, 0.9665, 0.0561],
        },
        "wCDM": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "w0"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 82.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (-1.50, -0.50)],
            "x0": [0.02240, 0.1195, 68.00, 3.046, 0.9660, 0.0550, -0.98],
        },
        "w0waCDM": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "w0", "wa"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 80.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (-1.40, -0.20), (-2.60, 0.80)],
            "x0": [0.02238, 0.1197, 67.20, 3.045, 0.9660, 0.0545, -0.80, -0.70],
        },
        "SR_Best_0p": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110)],
            "x0": [0.02255, 0.1180, 67.10, 3.049, 0.9690, 0.0560],
        },
        "SR_Best_1p": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "p0"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (1.80, 7.50)],
            "x0": [0.02242, 0.1191, 67.50, 3.046, 0.9675, 0.0550, 4.10],
        },
        "DS_Noon_Thawing": {
            "names": ["ombh2", "omch2", "Xi", "w_de", "logA", "ns", "tau"],
            "bounds": [(0.0195, 0.0255), (0.102, 0.138), (0.80, 3.20), (-1.15, -0.45), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110)],
            "x0": [0.02242, 0.1186, 2.13, -0.89, 3.046, 0.9680, 0.0550],
        },
        "LCDM_AL": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "A_L"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (0.70, 1.65)],
            "x0": [0.02246, 0.1186, 68.00, 3.040, 0.9690, 0.0530, 1.08],
        },
        "w0waCDM_AL": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "w0", "wa", "A_L"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 80.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (-1.40, -0.20), (-2.60, 0.80), (0.70, 1.65)],
            "x0": [0.02245, 0.1188, 67.40, 3.040, 0.9685, 0.0530, -0.80, -0.68, 1.06],
        },
        "SR_Best_0p_AL": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "A_L"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (0.70, 1.65)],
            "x0": [0.02255, 0.1180, 67.20, 3.044, 0.9700, 0.0540, 1.08],
        },
        "SR_Best_1p_AL": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "p0", "A_L"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (1.80, 7.50), (0.70, 1.65)],
            "x0": [0.02246, 0.1186, 67.60, 3.040, 0.9685, 0.0530, 4.10, 1.07],
        },
        "DS_Noon_Thawing_AL": {
            "names": ["ombh2", "omch2", "Xi", "w_de", "logA", "ns", "tau", "A_L"],
            "bounds": [(0.0195, 0.0255), (0.102, 0.138), (0.80, 3.20), (-1.15, -0.45), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (0.70, 1.65)],
            "x0": [0.02246, 0.1180, 2.13, -0.89, 3.040, 0.9690, 0.0530, 1.07],
        },
        "LCDM_mnu": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "mnu"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (0.00, 0.50)],
            "x0": [0.02245, 0.1190, 67.80, 3.048, 0.9675, 0.0565, 0.03],
        },
        "w0waCDM_mnu": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "w0", "wa", "mnu"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 80.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (-1.40, -0.20), (-2.60, 0.80), (0.00, 0.60)],
            "x0": [0.02238, 0.1196, 67.20, 3.047, 0.9660, 0.0550, -0.78, -0.76, 0.08],
        },
        "SR_Best_1p_mnu": {
            "names": ["ombh2", "omch2", "H0", "logA", "ns", "tau", "p0", "mnu"],
            "bounds": [(0.0195, 0.0255), (0.100, 0.140), (58.0, 78.0), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (1.80, 7.50), (0.00, 0.60)],
            "x0": [0.02242, 0.1190, 67.40, 3.047, 0.9675, 0.0555, 4.15, 0.08],
        },
        "DS_Noon_Thawing_mnu": {
            "names": ["ombh2", "omch2", "Xi", "w_de", "logA", "ns", "tau", "mnu"],
            "bounds": [(0.0195, 0.0255), (0.102, 0.138), (0.80, 3.20), (-1.15, -0.45), (2.80, 3.28), (0.91, 1.02), (0.015, 0.110), (0.00, 0.60)],
            "x0": [0.02242, 0.1186, 2.13, -0.89, 3.047, 0.9680, 0.0555, 0.08],
        },
    }
    if model not in specs:
        raise ValueError(f"Unknown model: {model}")
    return specs[model]


def _unpack_params(model: str, theta: np.ndarray) -> dict[str, float]:
    spec = get_model_spec(model)
    return {k: float(v) for k, v in zip(spec["names"], theta)}


def _build_ds_effective_w(
    omch2_early: float, ombh2: float, xi: float, w_de: float
) -> tuple[bool, float, Any, np.ndarray | None, np.ndarray | None, float]:
    """Solve conserved-baryon DS_Noon_Thawing and return (ok, H0, ds_hist, a_tab, w_tab, dm_surv)."""
    ds = solve_dark_sector_transfer("noon_emergent", omch2_early, ombh2, xi, w_de=w_de)
    if not ds.is_valid or not np.isfinite(ds.h0) or not (55.0 <= ds.h0 <= 85.0):
        return False, np.nan, ds, None, None, np.nan
    a_ds = ds.a_grid
    rho_c_early = ds.omega_c_early_h2 / (a_ds ** 3)
    rho_c_actual = ds.yc_grid / (a_ds ** 3)
    rho_eff = ds.rho_de_h2_grid + (rho_c_actual - rho_c_early)
    if rho_eff[-1] <= 0.0:
        return False, np.nan, ds, None, None, np.nan
    pos = rho_eff > 1e-6 * rho_eff[-1]
    if np.sum(pos) < 8:
        return False, np.nan, ds, None, None, np.nan
    u_m = ds.u_grid[pos]
    w_m = np.clip(-1.0 - (1.0 / 3.0) * np.gradient(np.log(rho_eff[pos]), u_m), -4.0, 2.5)
    # Build smooth monotone a_tab extending down to 1e-4 with flat early extension
    a_m = np.exp(u_m)
    w_tab = np.interp(np.log(_A_TAB_DE), np.log(a_m), w_m, left=float(w_m[0]), right=float(w_m[-1]))
    return True, float(ds.h0), ds, _A_TAB_DE, w_tab, float(ds.dm_survival_frac)


def evaluate_camb_model(
    model: str,
    theta: np.ndarray,
    cs2_de: float = 1.0,
    high_accuracy: bool = False,
    compute_ds_coupled_growth: bool = False,
) -> dict[str, Any] | None:
    """Run exact CAMB 2.0.5 for any Cosmic Engine model and return spectra + background."""
    import camb
    from camb.dark_energy import DarkEnergyPPF

    p = _unpack_params(model, theta)
    ombh2 = p["ombh2"]
    omch2 = p["omch2"]
    logA = p["logA"]
    ns = p["ns"]
    tau = p["tau"]
    mnu = p.get("mnu", MNU_FIXED_EV)
    alens = p.get("A_L", 1.0)
    As = 1e-10 * float(np.exp(logA))

    if ombh2 <= 0.005 or omch2 <= 0.05 or tau <= 0.005 or mnu < 0.0 or alens <= 0.3:
        return None

    ds_hist = None
    dm_surv = 1.0
    a_tab, w_tab = None, None
    base_name = model.replace("_AL", "").replace("_mnu", "")

    if base_name == "DS_Noon_Thawing":
        ok, h0, ds_hist, a_tab, w_tab, dm_surv = _build_ds_effective_w(
            omch2, ombh2, p["Xi"], p["w_de"]
        )
        if not ok:
            return None
        # Shift H0 slightly if mnu differs from 0.06 so physical omega_nu0 is self-consistent
        if abs(mnu - 0.06) > 1e-5:
            h0 = float(np.sqrt(h0 * h0 + 10000.0 * (mnu - 0.06) / 93.14))
    else:
        h0 = p["H0"]

    lmax = 3000 if high_accuracy else 2550
    lp_acc = 3 if high_accuracy else 1
    acc_boost = 1.5 if high_accuracy else 1.0
    lsamp = 1.5 if high_accuracy else 1.0

    try:
        pars = camb.set_params(
            H0=h0,
            ombh2=ombh2,
            omch2=omch2,
            mnu=mnu,
            tau=tau,
            As=As,
            ns=ns,
            lmax=lmax,
            lens_potential_accuracy=lp_acc,
            AccuracyBoost=acc_boost,
            lSampleBoost=lsamp,
            Alens=alens,
            WantTransfer=True,
        )
        pars.DoLensing = True

        if base_name == "wCDM":
            de = DarkEnergyPPF()
            de.set_params(w=p["w0"], wa=0.0, cs2=cs2_de)
            pars.DarkEnergy = de
        elif base_name == "w0waCDM":
            de = DarkEnergyPPF()
            de.set_params(w=p["w0"], wa=p["wa"], cs2=cs2_de)
            pars.DarkEnergy = de
        elif base_name == "SR_Best_0p":
            de = DarkEnergyPPF()
            de.set_w_a_table(_A_TAB_DE, w_sr_best_0p(_A_TAB_DE))
            de.cs2 = cs2_de
            pars.DarkEnergy = de
        elif base_name == "SR_Best_1p":
            de = DarkEnergyPPF()
            de.set_w_a_table(_A_TAB_DE, w_sr_best_1p(_A_TAB_DE, p["p0"]))
            de.cs2 = cs2_de
            pars.DarkEnergy = de
        elif base_name == "DS_Noon_Thawing":
            de = DarkEnergyPPF()
            de.set_w_a_table(a_tab, w_tab)
            de.cs2 = cs2_de
            pars.DarkEnergy = de

        res = camb.get_results(pars)
        cmb = res.get_cmb_power_spectra(pars, CMB_unit="muK")["total"][:2509]
        lp = res.get_lens_potential_cls(lmax=2500, CMB_unit="muK")
        # CRITICAL: CAMB scales lens_potential_cls by Alens!
        # Planck's phenomenological A_L scales ONLY peak smoothing inside TT/TE/EE,
        # NOT the externally reconstructed lensing potential C_L^{phi phi}!
        dl_pp = lp[:, 0] / alens
        dl_pt = lp[:, 1] / np.sqrt(alens)

        sigma8 = float(res.get_sigma8_0())
        om_m = float((ombh2 + omch2 + mnu / 93.14) / ((h0 / 100.0) ** 2))
        om_m_eff = float((ombh2 + omch2 * dm_surv + mnu / 93.14) / ((h0 / 100.0) ** 2))
        s8_ppf = float(sigma8 * np.sqrt(om_m / 0.3))
        s8_cmbl = float(sigma8 * ((om_m / 0.3) ** 0.25))

        derived = res.get_derived_params()
        r_d = float(derived["rdrag"])
        z_star = float(derived["zstar"])
        r_star = float(derived["rstar"])
        theta_star_100 = float(derived["thetastar"])

        # Precompute exact distances on small grid (BAO + CC + SN)
        d_m_grid = np.asarray(res.comoving_radial_distance(_Z_DIST_GRID), dtype=float)
        h_grid = np.asarray(res.hubble_parameter(_Z_DIST_GRID), dtype=float)

        # Optional exact 2-fluid coupled growth cross-check for DS_Noon_Thawing
        s8_coupled = s8_ppf
        sig8_coupled = sigma8
        if compute_ds_coupled_growth and ds_hist is not None:
            gh = ds_hist.compute_growth(logA=logA, n_s=ns)
            sig8_coupled = float(gh.sigma8_0)
            s8_coupled = float(gh.S8)

        # Also extract late-ISW proxy via TT difference between low-l total and unlensed?
        # Even better, exact unlensed is available; we compute exact ISW delta separately when requested.
        return {
            "Dl_tt": np.ascontiguousarray(cmb[:, 0], dtype=float),
            "Dl_ee": np.ascontiguousarray(cmb[:, 1], dtype=float),
            "Dl_bb": np.ascontiguousarray(cmb[:, 2], dtype=float),
            "Dl_te": np.ascontiguousarray(cmb[:, 3], dtype=float),
            "Dl_pp": np.ascontiguousarray(dl_pp, dtype=float),
            "Dl_pt": np.ascontiguousarray(dl_pt, dtype=float),
            "H0": float(h0),
            "omega_m": om_m,
            "omega_m_eff": om_m_eff,
            "dm_surv": float(dm_surv),
            "r_d": r_d,
            "r_star": r_star,
            "z_star": z_star,
            "theta_star_100": theta_star_100,
            "sigma8": sigma8,
            "S8": s8_ppf,
            "S8_cmbl": s8_cmbl,
            "sigma8_coupled": sig8_coupled,
            "S8_coupled": s8_coupled,
            "D2_TT": float(cmb[2, 0]),
            "z_grid": _Z_DIST_GRID,
            "dm_grid": d_m_grid,
            "h_grid": h_grid,
            "ds_hist": ds_hist if compute_ds_coupled_growth else None,
            "res_ok": True,
        }
    except Exception:
        return None


def compute_rsd_chi2_from_camb(
    out: dict[str, Any], rsd: GrowthRSDDataset, model: str, theta: np.ndarray
) -> float:
    """Compute exact 24-point RSD f*sigma8(z) chi2 with AP correction via src.growth."""
    from src.growth import chi2_growth_rsd, compute_uncoupled_growth

    p = _unpack_params(model, theta)
    ombh2, omch2, logA, ns = p["ombh2"], p["omch2"], p["logA"], p["ns"]
    h = out["H0"] / 100.0

    def e_fn(z):
        return np.interp(z, out["z_grid"], out["h_grid"]) / out["H0"]

    if model.startswith("DS_Noon_Thawing"):
        ds = solve_dark_sector_transfer("noon_emergent", omch2, ombh2, p["Xi"], w_de=p["w_de"])
        gh = ds.compute_growth(logA=logA, n_s=ns)
        return float(chi2_growth_rsd(rsd, gh, ds.E, apply_ap=True))
    gh = compute_uncoupled_growth(
        omega_m0=out["omega_m"],
        h=h,
        omega_b_h2=ombh2,
        e_of_z_fn=e_fn,
        sigma8_override=out["sigma8"],
        logA=logA,
        n_s=ns,
    )
    return float(chi2_growth_rsd(rsd, gh, e_fn, apply_ap=True))


# =============================================================================
# 6. Full-Sky Multi-Probe Joint Likelihood
# =============================================================================

@dataclass
class FullSkyDataBundle:
    """Loaded once and shared across worker calls."""
    plik: PlanckPlikLite2018
    low_py: PlanckLowPy2018
    pr4_lens: PlanckPR4Lensing
    pr4_isw: PlanckPR4ISWLensing
    desi: BAODataset
    cc: CosmicChronometersDataset
    sn_pp: SupernovaDataset
    sn_des: SupernovaDataset
    sn_u3: SupernovaDataset
    rsd: GrowthRSDDataset


def load_full_sky_bundle(root_dir: str | Path = ROOT_DIR) -> FullSkyDataBundle:
    return FullSkyDataBundle(
        plik=PlanckPlikLite2018(root_dir, spectra="TTTEEE"),
        low_py=PlanckLowPy2018(root_dir),
        pr4_lens=PlanckPR4Lensing(root_dir, cmb_marged=False),
        pr4_isw=PlanckPR4ISWLensing(root_dir),
        desi=load_desi_dr2_bao(root_dir),
        cc=load_cosmic_chronometers(root_dir),
        sn_pp=load_pantheon_plus(root_dir),
        sn_des=load_des_sn5yr(root_dir),
        sn_u3=load_union3(root_dir),
        rsd=load_growth_rsd(root_dir, subset="primary_24"),
    )


class FullSkyJointLikelihood:
    """Evaluates exact CAMB full-sky CMB + Lensing + ISW + BAO + SN + CC + RSD."""

    def __init__(
        self,
        model: str,
        bundle: FullSkyDataBundle,
        use_plik: bool = True,
        plik_override: PlanckPlikLite2018 | None = None,
        use_low_tt: bool = True,
        use_low_ee: bool = True,
        use_pr4_lensing: bool = True,
        use_pr4_isw: bool = False,
        use_desi: bool = True,
        use_cc: bool = True,
        sn_name: str | None = "DES_Dovekie",
        use_rsd: bool = False,
        cs2_de: float = 1.0,
        high_accuracy: bool = False,
    ) -> None:
        self.model = model
        spec = get_model_spec(model)
        self.param_names = list(spec["names"])
        self.bounds = list(spec["bounds"])
        self._lo = np.array([b[0] for b in self.bounds], dtype=float)
        self._hi = np.array([b[1] for b in self.bounds], dtype=float)
        self.x0 = np.array(spec["x0"], dtype=float)
        self.ndim = len(self.param_names)
        self.log_prior_vol = float(np.sum(np.log(self._hi - self._lo)))

        self.bundle = bundle
        self.plik = plik_override if plik_override is not None else bundle.plik
        self.use_plik = use_plik
        self.use_low_tt = use_low_tt
        self.use_low_ee = use_low_ee
        self.use_pr4_lensing = use_pr4_lensing
        self.use_pr4_isw = use_pr4_isw
        self.use_desi = use_desi
        self.use_cc = use_cc
        self.sn_name = sn_name
        self.sn = None
        if sn_name == "PantheonPlus":
            self.sn = bundle.sn_pp
        elif sn_name == "DES_Dovekie":
            self.sn = bundle.sn_des
        elif sn_name == "Union3":
            self.sn = bundle.sn_u3
        self.use_rsd = use_rsd
        self.cs2_de = cs2_de
        self.high_accuracy = high_accuracy

    def in_bounds(self, theta: np.ndarray) -> bool:
        return bool(np.all(theta > self._lo) and np.all(theta < self._hi))

    def _compute_bg_predictions(self, out: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        dm_g, h_g, z_g = out["dm_grid"], out["h_grid"], out["z_grid"]
        bao_pred = None
        if self.use_desi:
            desi = self.bundle.desi
            dm_z = np.interp(desi.z, z_g, dm_g)
            dh_z = C_KM_S / np.interp(desi.z, z_g, h_g)
            r_d = out["r_d"]
            vals = np.empty(len(desi.z), dtype=float)
            for i, q in enumerate(desi.quantities):
                if q == "DM_over_rs":
                    vals[i] = dm_z[i] / r_d
                elif q == "DH_over_rs":
                    vals[i] = dh_z[i] / r_d
                elif q == "DV_over_rs":
                    vals[i] = ((desi.z[i] * (dm_z[i] ** 2) * dh_z[i]) ** (1.0 / 3.0)) / r_d
                else:
                    raise ValueError(q)
            bao_pred = vals

        cc_pred = np.interp(self.bundle.cc.z, z_g, h_g) if self.use_cc else None

        sn_mu = None
        if self.sn is not None:
            dm_sn = np.interp(self.sn.z_cmb, z_g, dm_g)
            dl_sn = (1.0 + self.sn.z_hel) * dm_sn
            sn_mu = 5.0 * np.log10(np.maximum(dl_sn, 1e-12)) + 25.0
        return bao_pred, cc_pred, sn_mu

    def evaluate(
        self, theta: np.ndarray, compute_ds_coupled: bool = False, include_diagnostics: bool = False
    ) -> dict[str, Any]:
        if not self.in_bounds(theta):
            return {"ok": False, "chi2": 1e12, "logpost": -1e12}
        out = evaluate_camb_model(
            self.model,
            theta,
            cs2_de=self.cs2_de,
            high_accuracy=self.high_accuracy,
            compute_ds_coupled_growth=compute_ds_coupled,
        )
        if out is None:
            return {"ok": False, "chi2": 1e12, "logpost": -1e12}

        parts: dict[str, float] = {}
        r_vec_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []
        tot = 0.0

        # Plik high-l TTTEEE
        if self.use_plik:
            m_plik = self.plik.bin_model(out["Dl_tt"], out["Dl_te"], out["Dl_ee"], ellmin=0)
            c_plik = float((self.plik.X_data - m_plik) @ (self.plik.inv_cov @ (self.plik.X_data - m_plik)))
            parts["plik_lite"] = c_plik
            tot += c_plik
            r_vec_list.append(m_plik)
            w_list.append(self.plik.inv_cov)

        # Low-l TT + EE
        if self.use_low_tt:
            c_ltt = self.bundle.low_py.chi2_tt(out["Dl_tt"])
            parts["low_tt"] = c_ltt
            tot += c_ltt
        if self.use_low_ee:
            c_lee = self.bundle.low_py.chi2_ee(out["Dl_ee"])
            parts["low_ee"] = c_lee
            tot += c_lee
        else:
            tau = float(theta[self.param_names.index("tau")])
            c_tau = ((tau - PLANCK_PRIOR_TAU[0]) / PLANCK_PRIOR_TAU[1]) ** 2
            parts["tau_prior"] = c_tau
            tot += c_tau

        # Planck PR4 Lensing
        if self.use_pr4_lensing:
            m_pp = self.bundle.pr4_lens.predict(
                out["Dl_pp"], Dl_tt=out["Dl_tt"], Dl_ee=out["Dl_ee"], Dl_te=out["Dl_te"]
            )
            diff_pp = self.bundle.pr4_lens.data_pp - m_pp
            c_pp = float(diff_pp @ (self.bundle.pr4_lens.inv_cov @ diff_pp))
            parts["pr4_lensing"] = c_pp
            tot += c_pp
            r_vec_list.append(m_pp)
            w_list.append(self.bundle.pr4_lens.inv_cov)

        # Planck PR4 ISW-Lensing (always recorded in diagnostics)
        c_isw = self.bundle.pr4_isw.chi2_mtt(out["Dl_tt"], out["Dl_pt"])
        if self.use_pr4_isw:
            parts["pr4_isw"] = c_isw
            tot += c_isw

        bao_pred, cc_pred, sn_mu = self._compute_bg_predictions(out)
        if self.use_desi and bao_pred is not None:
            db = self.bundle.desi.values - bao_pred
            c_b = float(db @ (self.bundle.desi.inv_cov @ db))
            parts["desi_dr2"] = c_b
            tot += c_b
            r_vec_list.append(bao_pred)
            w_list.append(self.bundle.desi.inv_cov)

        if self.use_cc and cc_pred is not None:
            dc = self.bundle.cc.hz - cc_pred
            c_c = float(dc @ (self.bundle.cc.inv_cov @ dc))
            parts["cosmic_chronometers"] = c_c
            tot += c_c
            r_vec_list.append(cc_pred)
            w_list.append(self.bundle.cc.inv_cov)

        if self.sn is not None and sn_mu is not None:
            delta_sn = sn_mu - self.sn.mu_obs
            c_s = float(delta_sn @ (self.sn.proj_inv_cov @ delta_sn))
            parts[self.sn_name] = c_s
            tot += c_s
            r_vec_list.append(sn_mu)
            w_list.append(self.sn.proj_inv_cov)

        if self.use_rsd:
            c_r = compute_rsd_chi2_from_camb(out, self.bundle.rsd, self.model, theta)
            parts["rsd_24"] = c_r
            tot += c_r

        # Derived observables
        res: dict[str, Any] = {
            "ok": True,
            "chi2": float(tot),
            "logpost": float(-0.5 * tot - self.log_prior_vol),
            "loglike": float(-0.5 * tot),
            "parts": parts,
            "isw_chi2_mtt_diag": float(c_isw),
            "H0": out["H0"],
            "omega_m": out["omega_m"],
            "omega_m_eff": out["omega_m_eff"],
            "dm_surv": out["dm_surv"],
            "r_d": out["r_d"],
            "z_star": out["z_star"],
            "theta_star_100": out["theta_star_100"],
            "sigma8": out["sigma8"],
            "S8": out["S8"],
            "S8_cmbl": out["S8_cmbl"],
            "sigma8_coupled": out["sigma8_coupled"],
            "S8_coupled": out["S8_coupled"],
            "D2_TT": out["D2_TT"],
            "gn_blocks": (r_vec_list, w_list),
        }
        if include_diagnostics:
            a_lens, a_lens_err = self.bundle.pr4_lens.fit_amplitude(
                out["Dl_pp"], Dl_tt=out["Dl_tt"], Dl_ee=out["Dl_ee"], Dl_te=out["Dl_te"]
            )
            a_isw, a_isw_err = self.bundle.pr4_isw.fit_a_isw(out["Dl_tt"], out["Dl_pt"])
            res["A_lens_pr4"] = a_lens
            res["A_lens_pr4_err"] = a_lens_err
            res["A_isw_pr4"] = a_isw
            res["A_isw_pr4_err"] = a_isw_err
            res["Dl_tt"] = out["Dl_tt"]
            res["Dl_te"] = out["Dl_te"]
            res["Dl_ee"] = out["Dl_ee"]
            res["Dl_pp"] = out["Dl_pp"]
            res["Dl_pt"] = out["Dl_pt"]
        return res


# Global worker state for fast multiprocessing (avoids pickling giant SN cov matrices per call!)
_WORKER_LIKE: FullSkyJointLikelihood | None = None


def _worker_set_like(like: FullSkyJointLikelihood) -> None:
    global _WORKER_LIKE
    _init_worker()
    _WORKER_LIKE = like


def _worker_eval(args: tuple[np.ndarray, bool]) -> dict[str, Any]:
    theta, keep_gn = args
    r = _WORKER_LIKE.evaluate(theta, compute_ds_coupled=False, include_diagnostics=False)
    if keep_gn and "gn_blocks" in r:
        r["gn_r"] = r["gn_blocks"][0]
    if "gn_blocks" in r:
        del r["gn_blocks"]
    return r


def _eval_batch_parallel(
    ex: ProcessPoolExecutor | None,
    like: FullSkyJointLikelihood,
    thetas: list[np.ndarray],
    keep_gn: bool = False,
) -> list[dict[str, Any]]:
    if ex is None or len(thetas) <= 1:
        out = []
        for th in thetas:
            r = like.evaluate(th, compute_ds_coupled=False, include_diagnostics=False)
            if keep_gn and "gn_blocks" in r:
                r["gn_r"] = r["gn_blocks"][0]
            if "gn_blocks" in r:
                del r["gn_blocks"]
            out.append(r)
        return out
    return list(ex.map(_worker_eval, [(th, keep_gn) for th in thetas]))


def _compute_gn_fisher_and_grad(
    ex: ProcessPoolExecutor | None,
    like: FullSkyJointLikelihood,
    theta: np.ndarray,
    f0: dict[str, Any],
    step_fracs: np.ndarray,
    w_blocks: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute central-difference gradient of chi2 and Gauss-Newton Hessian F = J^T C^-1 J."""
    d = like.ndim
    hs = step_fracs * (like._hi - like._lo)
    for i in range(d):
        max_h = 0.45 * min(theta[i] - like._lo[i], like._hi[i] - theta[i])
        if max_h < 1e-6:
            hs[i] = min(hs[i], 0.45 * (like._hi[i] - theta[i]))
        else:
            hs[i] = min(hs[i], max_h)

    eval_pts: list[np.ndarray] = []
    modes: list[tuple[int, int]] = []
    for i in range(d):
        can_m = (theta[i] - hs[i]) > like._lo[i]
        can_p = (theta[i] + hs[i]) < like._hi[i]
        if can_m and can_p:
            tp = theta.copy(); tp[i] += hs[i]
            tm = theta.copy(); tm[i] -= hs[i]
            eval_pts.extend([tp, tm])
            modes.append((i, 0))
        elif can_p:
            tp = theta.copy(); tp[i] += hs[i]
            eval_pts.append(tp)
            modes.append((i, 1))
        else:
            tm = theta.copy(); tm[i] -= hs[i]
            eval_pts.append(tm)
            modes.append((i, -1))

    res_list = _eval_batch_parallel(ex, like, eval_pts, keep_gn=True)

    g = np.zeros(d, dtype=float)
    r0_blocks = f0["gn_r"]
    n_blk = len(r0_blocks)
    J_blocks = [[None] * d for _ in range(n_blk)]
    diag_extra = np.zeros(d, dtype=float)

    cursor = 0
    for i, mode in modes:
        h = hs[i]
        if mode == 0:
            rp, rm = res_list[cursor], res_list[cursor + 1]
            cursor += 2
            if rp["ok"] and rm["ok"]:
                g[i] = (rp["chi2"] - rm["chi2"]) / (2.0 * h)
                diag_extra[i] = max(0.0, (rp["chi2"] - 2.0 * f0["chi2"] + rm["chi2"]) / (h * h))
                for b in range(n_blk):
                    J_blocks[b][i] = (rp["gn_r"][b] - rm["gn_r"][b]) / (2.0 * h)
            elif rp["ok"]:
                g[i] = (rp["chi2"] - f0["chi2"]) / h
                for b in range(n_blk):
                    J_blocks[b][i] = (rp["gn_r"][b] - r0_blocks[b]) / h
            elif rm["ok"]:
                g[i] = (f0["chi2"] - rm["chi2"]) / h
                for b in range(n_blk):
                    J_blocks[b][i] = (r0_blocks[b] - rm["gn_r"][b]) / h
        elif mode == 1:
            rp = res_list[cursor]; cursor += 1
            if rp["ok"]:
                g[i] = (rp["chi2"] - f0["chi2"]) / h
                for b in range(n_blk):
                    J_blocks[b][i] = (rp["gn_r"][b] - r0_blocks[b]) / h
        else:
            rm = res_list[cursor]; cursor += 1
            if rm["ok"]:
                g[i] = (f0["chi2"] - rm["chi2"]) / h
                for b in range(n_blk):
                    J_blocks[b][i] = (r0_blocks[b] - rm["gn_r"][b]) / h

    H = np.zeros((d, d), dtype=float)
    for b in range(n_blk):
        cols = [c if c is not None else np.zeros_like(r0_blocks[b]) for c in J_blocks[b]]
        J = np.column_stack(cols)
        H += 2.0 * (J.T @ (w_blocks[b] @ J))

    for i in range(d):
        if diag_extra[i] > H[i, i]:
            H[i, i] = 0.5 * H[i, i] + 0.5 * diag_extra[i]

    H = 0.5 * (H + H.T)
    return g, H, hs


def _student_t_logpdf(X: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float = 5.0) -> np.ndarray:
    """Multivariate Student-t log density."""
    d = len(mu)
    L = np.linalg.cholesky(cov)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    dx = (X - mu).T
    z = scipy.linalg.solve_triangular(L, dx, lower=True)
    maha2 = np.sum(z * z, axis=0)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * np.log(df * np.pi)
        - 0.5 * logdet
    )
    return c - 0.5 * (df + d) * np.log1p(maha2 / df)


def _sample_student_t(
    rng: np.random.Generator, mu: np.ndarray, cov: np.ndarray, n: int, df: float = 5.0
) -> np.ndarray:
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, len(mu))) @ L.T
    chi2_d = rng.chisquare(df, size=n)
    return mu[None, :] + z * np.sqrt(df / chi2_d)[:, None]


def run_full_cmb_inference(
    like: FullSkyJointLikelihood,
    n_workers: int = 4,
    max_gn_iters: int = 5,
    n_is: int = 160,
    seed: int = 20261220,
    x0_override: np.ndarray | None = None,
    do_is: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Exact parallel CAMB optimization (damped Gauss-Newton / Levenberg-Marquardt)
    + optional Student-t Importance Sampling for unbiased Bayesian Evidence ln Z.
    """
    rng = np.random.default_rng(seed)
    d = like.ndim
    lo, hi = like._lo, like._hi
    span = hi - lo

    # Tailored finite-difference steps per parameter (fraction of prior width)
    step_fracs = np.full(d, 0.008, dtype=float)
    for i, nm in enumerate(like.param_names):
        if nm in ("ombh2", "omch2", "logA", "ns", "tau"):
            step_fracs[i] = 0.012
        elif nm == "H0":
            step_fracs[i] = 0.012
        elif nm == "mnu":
            step_fracs[i] = 0.030
        elif nm in ("A_L", "w0", "wa", "p0", "Xi", "w_de"):
            step_fracs[i] = 0.015

    theta = (like.x0 if x0_override is None else np.asarray(x0_override, dtype=float)).copy()
    theta = np.clip(theta, lo + 1e-4 * span, hi - 1e-4 * span)

    ex = (
        ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_set_like,
            initargs=(like,),
        )
        if n_workers > 1
        else None
    )
    try:
        f_cur = like.evaluate(theta, compute_ds_coupled=False, include_diagnostics=False)
        if not f_cur["ok"]:
            theta = like.x0.copy()
            f_cur = like.evaluate(theta, compute_ds_coupled=False, include_diagnostics=False)
        w_blocks = f_cur["gn_blocks"][1]
        f_cur["gn_r"] = f_cur["gn_blocks"][0]
        del f_cur["gn_blocks"]
        best_theta = theta.copy()
        best_f = f_cur
        H_last = np.eye(d)
        last_dchi2 = 999.0

        lam = 1e-2
        for it in range(max_gn_iters):
            g, H, _ = _compute_gn_fisher_and_grad(ex, like, theta, f_cur, step_fracs, w_blocks)
            H_last = H.copy()
            # Work in unit-scaled coordinates u = (theta - lo) / span for conditioning
            gs = g * span
            Hs = (span[:, None] * H) * span[None, :]
            diag_h = np.maximum(np.diag(Hs), 1e-3)
            # Active-set projection for box-constrained parameters (e.g., mnu = 0!)
            free = np.ones(d, dtype=bool)
            for i in range(d):
                if (theta[i] <= lo[i] + 1e-3 * span[i] and gs[i] > 0) or (
                    theta[i] >= hi[i] - 1e-3 * span[i] and gs[i] < 0
                ):
                    free[i] = False
            if not np.any(free):
                last_dchi2 = 0.0
                break
            H_red = Hs[np.ix_(free, free)] + lam * np.diag(diag_h[free])
            try:
                du_free = -np.linalg.solve(H_red, gs[free])
            except np.linalg.LinAlgError:
                du_free = -gs[free] / (diag_h[free] * (1.0 + lam))
            du = np.zeros(d)
            du[free] = du_free
            max_u = float(np.max(np.abs(du)))
            if max_u > 0.18:
                du *= 0.18 / max_u

            cands = [
                np.clip(theta + alpha * du * span, lo + 1e-5 * span, hi - 1e-5 * span)
                for alpha in (1.0, 0.5, 0.25, 0.1)
            ]
            c_res = _eval_batch_parallel(ex, like, cands, keep_gn=True)
            improved = False
            best_idx = -1
            best_c = f_cur["chi2"]
            for idx, r in enumerate(c_res):
                if r["ok"] and r["chi2"] < best_c:
                    best_c = r["chi2"]
                    best_idx = idx
                    improved = True
            if improved:
                dchi2 = f_cur["chi2"] - best_c
                last_dchi2 = dchi2
                theta = cands[best_idx]
                f_cur = c_res[best_idx]
                if f_cur["chi2"] < best_f["chi2"]:
                    best_theta = theta.copy()
                    best_f = f_cur
                lam = max(1e-4, lam * 0.4)
                if verbose:
                    print(
                        f"  [{like.model}] GN it {it + 1}: chi2={f_cur['chi2']:.3f} "
                        f"(dchi2={dchi2:+.3f}) H0={f_cur['H0']:.2f} S8={f_cur['S8']:.4f}",
                        flush=True,
                    )
                if dchi2 < 0.05 and it >= 1:
                    break
            else:
                last_dchi2 = 0.0
                lam = min(1e3, lam * 5.0)
                if verbose:
                    print(f"  [{like.model}] GN it {it + 1}: no step (lam={lam:.2g})", flush=True)
                if lam >= 25.0:
                    break

        # Skip redundant Hessian refresh when last GN step already barely moved!
        if last_dchi2 >= 0.35 or np.allclose(H_last, np.eye(d)):
            _, H_map, _ = _compute_gn_fisher_and_grad(ex, like, best_theta, best_f, step_fracs, w_blocks)
            H_last = H_map

        # Compute positive-definite covariance of posterior = (0.5 * H_chi2)^-1
        Hs = (span[:, None] * (0.5 * H_last)) * span[None, :]
        eigvals, eigvecs = np.linalg.eigh(0.5 * (Hs + Hs.T))
        # Regularize tiny/negative modes to modest prior-fraction variance
        eigvals_reg = np.maximum(eigvals, 1.0 / (0.20 ** 2))
        cov_u = (eigvecs / eigvals_reg[None, :]) @ eigvecs.T
        cov_u = 0.5 * (cov_u + cov_u.T)
        cov_theta = (span[:, None] * cov_u) * span[None, :]
        std_theta = np.sqrt(np.maximum(np.diag(cov_theta), 1e-20))

        # Exact diagnostic eval at MAP (with A_lens, A_isw, spectra & DS coupled S8!)
        map_diag = like.evaluate(best_theta, compute_ds_coupled=True, include_diagnostics=True)

        # Laplace Evidence (with exact half-Gaussian/truncation factor if parameter sits on bound!)
        # For exact bounded Laplace: integrate N(theta_MAP, cov_theta) over box [lo, hi] via MC
        u_map = (best_theta - lo) / span
        mc_lap = _sample_student_t(rng, best_theta, cov_theta, 8000, df=100.0)
        in_box = np.all((mc_lap > lo[None, :]) & (mc_lap < hi[None, :]), axis=1)
        frac_in_box = max(float(np.mean(in_box)), 1e-4)
        sign, logdet_cov = np.linalg.slogdet(cov_theta)
        lnZ_laplace = (
            map_diag["logpost"]
            + 0.5 * d * np.log(2.0 * np.pi)
            + 0.5 * float(logdet_cov)
            + np.log(frac_in_box)
        )

        result: dict[str, Any] = {
            "model": like.model,
            "param_names": like.param_names,
            "ndim": d,
            "chi2_min": float(map_diag["chi2"]),
            "chi2_parts": map_diag["parts"],
            "isw_chi2_mtt_diag": float(map_diag["isw_chi2_mtt_diag"]),
            "theta_map": best_theta.tolist(),
            "std_laplace": std_theta.tolist(),
            "cov_theta": cov_theta.tolist(),
            "frac_in_box_laplace": frac_in_box,
            "lnZ_laplace": float(lnZ_laplace),
            "map_derived": {
                k: float(map_diag[k])
                for k in (
                    "H0",
                    "omega_m",
                    "omega_m_eff",
                    "dm_surv",
                    "r_d",
                    "z_star",
                    "theta_star_100",
                    "sigma8",
                    "S8",
                    "S8_cmbl",
                    "sigma8_coupled",
                    "S8_coupled",
                    "D2_TT",
                    "A_lens_pr4",
                    "A_lens_pr4_err",
                    "A_isw_pr4",
                    "A_isw_pr4_err",
                )
            },
            "map_spectra": {
                "Dl_tt": map_diag["Dl_tt"],
                "Dl_te": map_diag["Dl_te"],
                "Dl_ee": map_diag["Dl_ee"],
                "Dl_pp": map_diag["Dl_pp"],
                "Dl_pt": map_diag["Dl_pt"],
            },
        }

        if do_is and n_is > 0:
            # Draw slightly inflated Student-t (df=5) around MAP, filtering to prior box
            # Exact proposal q(theta) is unnormalized t(theta) * 1_box / Z_box where we include exact box ratio!
            prop_cov = (1.15 ** 2) * cov_theta
            #Oversample to keep exactly n_is in-box draws and estimate Z_box accurately
            pool_n = max(6000, n_is * 30)
            pool = _sample_student_t(rng, best_theta, prop_cov, pool_n, df=5.0)
            ok_box = np.all((pool > lo[None, :]) & (pool < hi[None, :]), axis=1)
            # Estimate P(theta in box under proposal) with high MC accuracy
            # Wait: exact unbiased IS does NOT even need Z_box if we evaluate ALL draws (out-of-box has weight 0)!
            # Even better: draw n_raw so ~n_is land in box, or draw n_is in-box and multiply by P_box!
            p_box = float(np.mean(ok_box))
            in_pts = pool[ok_box][:n_is]
            if len(in_pts) < n_is:
                # fallback
                in_pts = pool[ok_box]
            n_eval = len(in_pts)
            if verbose:
                print(
                    f"  [{like.model}] Running {n_eval} exact CAMB IS draws (p_box={p_box:.3f})...",
                    flush=True,
                )
            is_res = _eval_batch_parallel(ex, like, list(in_pts), keep_gn=False)
            log_q = _student_t_logpdf(in_pts, best_theta, prop_cov, df=5.0) - np.log(max(p_box, 1e-8))
            log_p = np.array([r["logpost"] if r["ok"] else -1e12 for r in is_res], dtype=float)
            valid = np.array([r["ok"] for r in is_res], dtype=bool)
            log_w = np.where(valid, log_p - log_q, -np.inf)

            # Adaptive check: compute lnZ and ESS
            lw_finite = log_w[np.isfinite(log_w)]
            lnZ_is = float(logsumexp(lw_finite) - np.log(n_eval))
            w_norm = np.exp(lw_finite - logsumexp(lw_finite))
            ess = float(1.0 / np.sum(w_norm * w_norm))
            # Standard error on ln Z from IS weights
            w_raw_scaled = np.exp(lw_finite - lnZ_is)
            rel_var = float(np.mean((w_raw_scaled - 1.0) ** 2) / n_eval)
            lnZ_err = float(np.sqrt(max(rel_var, 1e-10)))

            # Weighted quantiles for parameters and key derived quantities
            pts_v = in_pts[valid]
            res_v = [r for r in is_res if r["ok"]]
            # Update global MAP if IS found an even better point!
            best_is_i = int(np.argmin([r["chi2"] for r in res_v]))
            if res_v[best_is_i]["chi2"] < map_diag["chi2"]:
                best_theta = pts_v[best_is_i].copy()
                map_diag = like.evaluate(best_theta, compute_ds_coupled=True, include_diagnostics=True)
                result["chi2_min"] = float(map_diag["chi2"])
                result["chi2_parts"] = map_diag["parts"]
                result["theta_map"] = best_theta.tolist()
                result["map_derived"] = {
                    k: float(map_diag[k])
                    for k in result["map_derived"].keys()
                }
                result["map_spectra"] = {
                    "Dl_tt": map_diag["Dl_tt"],
                    "Dl_te": map_diag["Dl_te"],
                    "Dl_ee": map_diag["Dl_ee"],
                    "Dl_pp": map_diag["Dl_pp"],
                    "Dl_pt": map_diag["Dl_pt"],
                }

            post_summary: dict[str, dict[str, float]] = {}
            for i, nm in enumerate(like.param_names):
                vals = pts_v[:, i]
                q16, q50, q84, q95 = _weighted_quantiles(vals, w_norm, [0.15865, 0.5, 0.84135, 0.95])
                mu_w = float(np.sum(w_norm * vals))
                sd_w = float(np.sqrt(np.sum(w_norm * (vals - mu_w) ** 2)))
                post_summary[nm] = {
                    "mean": mu_w,
                    "std": sd_w,
                    "q16": q16,
                    "q50": q50,
                    "q84": q84,
                    "q95": q95,
                }
            for key in ("H0", "omega_m", "r_d", "sigma8", "S8", "S8_cmbl", "D2_TT"):
                vals = np.array([r[key] for r in res_v], dtype=float)
                q16, q50, q84, q95 = _weighted_quantiles(vals, w_norm, [0.15865, 0.5, 0.84135, 0.95])
                mu_w = float(np.sum(w_norm * vals))
                sd_w = float(np.sqrt(np.sum(w_norm * (vals - mu_w) ** 2)))
                post_summary[key] = {
                    "mean": mu_w,
                    "std": sd_w,
                    "q16": q16,
                    "q50": q50,
                    "q84": q84,
                    "q95": q95,
                }

            result["lnZ_is"] = lnZ_is
            result["lnZ_is_err"] = lnZ_err
            result["ess"] = ess
            result["n_is_valid"] = int(np.sum(valid))
            result["p_box"] = p_box
            result["posterior"] = post_summary
            if verbose:
                print(
                    f"  [{like.model}] DONE: chi2={result['chi2_min']:.2f} "
                    f"lnZ_IS={lnZ_is:.2f}+/-{lnZ_err:.2f} (Lap={lnZ_laplace:.2f}) "
                    f"ESS={ess:.1f}/{n_eval} H0={post_summary['H0']['mean']:.2f}+/-{post_summary['H0']['std']:.2f} "
                    f"S8={post_summary['S8']['mean']:.4f}+/-{post_summary['S8']['std']:.4f}",
                    flush=True,
                )
        return result
    finally:
        if ex is not None:
            ex.shutdown(wait=True)


def _weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(x)
    xs = x[order]
    ws = w[order]
    cdf = np.cumsum(ws)
    cdf /= cdf[-1]
    return [float(np.interp(q, cdf, xs)) for q in qs]
