#!/usr/bin/env python3
"""
Extract, verify, and compress all public CMB + BAO inflation MCMC chains and density grids
under `data/inflation/raw/` into compact scientific deliverables:
  - `data/inflation/inflation_archives.npz`
  - `data/inflation/chain_summaries.json`

Datasets processed:
  - SPA_BK.zip (CLASS, burn-in already removed: burn_removed=T)
  - SPA_BK_DESI.zip (CLASS, burn-in already removed: burn_removed=T)
  - planck-bk_r_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - actlite-bk_r_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - p-actlite-bk_r_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - p-actlite-bk-l-b_r_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - planck-bk-l-b_r_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - planck-l-b_nrun_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - p-actlite_nrun_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - p-actlite-l-b_nrun_camb.tar.gz (Cobaya/CAMB, 4 chains, 30% burn-in removed per chain)
  - rns_code/BK18density_*.txt & P18density_*.txt (r_{0.002} -> r_{0.05} Jacobian conversion)
  - data/inflation/BK18_r_likelihood_20210607.txt (1D BK18 r_{0.05} likelihood)
  - data/inflation/SPA_BK_r_ns_contour_lines.txt & SPA_BK_DESI_r_ns_contour_lines.txt
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tarfile
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cosmology import OMEGA_R_H2, bao_predictions, cmb_early_observables_exact  # noqa: E402
from src.datasets import load_desi_dr2_bao  # noqa: E402

INFLATION_DIR = ROOT_DIR / "data" / "inflation"
RAW_DIR = INFLATION_DIR / "raw"
RNS_DIR = RAW_DIR / "rns_code"

# Minimal neutrino mass sum(m_nu) = 0.06 eV used in both CLASS (SPA) and CAMB chains
OMEGA_NU_H2 = 0.06 / 93.14

# Target grids
NS_GRID_R = np.linspace(0.930, 1.010, 161)
R_GRID = np.linspace(0.0, 0.16, 161)

NS_GRID_NRUN = np.linspace(0.945, 1.005, 121)
ALPHA_S_GRID = np.linspace(-0.030, 0.035, 131)

SUMMARY_PARAMS_R = [
    "n_s",
    "r",
    "omega_b_h2",
    "omega_c_h2",
    "H0",
    "Omega_m",
    "tau_reio",
    "logA",
    "sigma8",
]

SUMMARY_PARAMS_NRUN = [
    "n_s",
    "alpha_s",
    "omega_b_h2",
    "omega_c_h2",
    "H0",
    "Omega_m",
    "tau_reio",
    "logA",
    "sigma8",
]

EARLY_CMB_PARAMS = [
    "omega_b_h2",
    "omega_c_h2",
    "100*theta_star",
    "logA",
    "n_s",
    "tau_reio",
]


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray | list[float]) -> np.ndarray:
    """Exact weighted linear-interpolated quantiles."""
    q = np.asarray(quantiles, dtype=float)
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) - 0.5 * w_s
    cdf /= np.sum(w_s)
    return np.interp(q, cdf, v_s)


def weighted_stats_and_corr(data_dict: dict[str, np.ndarray], weights: np.ndarray, param_names: list[str]) -> dict:
    """Compute weighted mean, std, 68% CI, 95% upper bound, and full correlation matrix."""
    w = weights / np.sum(weights)
    mat = np.column_stack([data_dict[p] for p in param_names])
    mean = np.average(mat, axis=0, weights=w)
    diff = mat - mean[None, :]
    cov = (diff * w[:, None]).T @ diff
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)

    stats = {}
    for i, p in enumerate(param_names):
        vals = mat[:, i]
        q16, q50, q84, q68_u, q95_u = weighted_quantile(vals, w, [0.158655, 0.50, 0.841345, 0.68, 0.95])
        entry = {
            "mean": float(mean[i]),
            "std": float(std[i]),
            "median": float(q50),
            "ci68": [float(q16), float(q84)],
        }
        if p == "r":
            entry["upper_68"] = float(q68_u)
            entry["upper_95"] = float(q95_u)
        stats[p] = entry

    corr_dict = {}
    for i, pi in enumerate(param_names):
        corr_dict[pi] = {pj: float(corr[i, j]) for j, pj in enumerate(param_names)}

    key_corrs = {}
    for target in ["Omega_m", "H0", "tau_reio", "omega_c_h2", "omega_b_h2", "logA", "sigma8"]:
        if "n_s" in param_names and target in param_names:
            i_ns = param_names.index("n_s")
            i_tg = param_names.index(target)
            key_corrs[f"corr(n_s, {target})"] = float(corr[i_ns, i_tg])

    return {
        "params": stats,
        "param_order": list(param_names),
        "corr_matrix": corr.tolist(),
        "corr_named": corr_dict,
        "key_ns_correlations": key_corrs,
        "n_samples": int(len(weights)),
        "n_eff_weights": float(1.0 / np.sum(w ** 2)),
    }


def extract_early_cmb_prior(data_dict: dict[str, np.ndarray], weights: np.ndarray, code: str, theta_col: str) -> dict:
    """Compute exact 6D Early-Universe Compressed CMB Gaussian prior mean, cov, inv_cov."""
    w = weights / np.sum(weights)
    vec = np.column_stack([data_dict[p] for p in EARLY_CMB_PARAMS])
    mean = np.average(vec, axis=0, weights=w)
    diff = vec - mean[None, :]
    cov = (diff * w[:, None]).T @ diff
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    inv_cov = np.linalg.inv(cov)
    return {
        "code": code,
        "theta_column": theta_col,
        "params": list(EARLY_CMB_PARAMS),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "cov": cov.tolist(),
        "inv_cov": inv_cov.tolist(),
        "corr": corr.tolist(),
    }


def gelman_rubin_rminus1(chains_vals: list[np.ndarray], chains_w: list[np.ndarray]) -> float:
    """Weighted Gelman-Rubin R - 1 diagnostic across independent MCMC chains."""
    means = np.array([np.average(v, weights=w) for v, w in zip(chains_vals, chains_w)])
    vars_ = np.array([np.average((v - mu) ** 2, weights=w) for v, w, mu in zip(chains_vals, chains_w, means)])
    n_eff = np.array([(np.sum(w) ** 2) / np.sum(w ** 2) for w in chains_w])
    n_avg = float(np.mean(n_eff))
    w_within = float(np.mean(vars_))
    b_over_n = float(np.var(means, ddof=1))
    r_hat = ((n_avg - 1.0) / n_avg * w_within + b_over_n) / w_within
    return float(r_hat - 1.0)


def load_spa_zip(zip_path: Path, prefix: str) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Load GetDist-formatted CLASS MCMC chain archive (burn-in already removed)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        props_txt = zf.read(f"{prefix}/CLASS.properties.ini").decode("utf-8")
        props = dict(
            line.strip().split("=", 1) for line in props_txt.splitlines() if "=" in line
        )
        if props.get("burn_removed", "").strip().upper() != "T":
            raise RuntimeError(f"Expected burn_removed=T in {zip_path}, got {props}")

        pnames = [
            line.strip().split()[0].rstrip("*")
            for line in zf.read(f"{prefix}/CLASS.paramnames").decode("utf-8").splitlines()
            if line.strip()
        ]
        with zf.open(f"{prefix}/CLASS.txt") as f:
            arr = np.loadtxt(f)

    cols = ["weight", "minuslogpost"] + pnames
    if arr.shape[1] != len(cols):
        raise ValueError(f"Column mismatch in {zip_path}: {arr.shape[1]} vs {len(cols)}")

    w = arr[:, 0]
    data = {
        "n_s": arr[:, cols.index("n_s")],
        "r": arr[:, cols.index("r")],
        "omega_b_h2": arr[:, cols.index("omega_b")],
        "omega_c_h2": arr[:, cols.index("omega_cdm")],
        "100*theta_star": arr[:, cols.index("theta_s_1e2")],
        "logA": arr[:, cols.index("logA")],
        "tau_reio": arr[:, cols.index("tau_reio")],
        "H0": arr[:, cols.index("H0")],
        "Omega_m": arr[:, cols.index("Omega_m")],
        "sigma8": arr[:, cols.index("sigma8")],
    }
    # Half-split stationarity diagnostic
    half = len(w) // 2
    half_shift_ns = abs(
        np.average(data["n_s"][:half], weights=w[:half])
        - np.average(data["n_s"][half:], weights=w[half:])
    ) / np.sqrt(np.average((data["n_s"] - np.average(data["n_s"], weights=w)) ** 2, weights=w))
    diag = {
        "source_archive": zip_path.name,
        "code": "class",
        "burn_removed_in_archive": True,
        "burn_fraction_applied": 0.0,
        "half_split_ns_shift_sigma": float(half_shift_ns),
        "theta_column": "theta_s_1e2",
    }
    return data, w, diag


def load_cobaya_tar(tar_path: Path, burn_frac: float = 0.30) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Load Cobaya/CAMB 4-chain archive and discard `burn_frac` initial samples per chain."""
    chains = []
    hdr = None
    per_chain_counts = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        txt_files = sorted(
            [n for n in members if n.endswith(".txt") and not n.endswith("minimum.txt")]
        )
        for tfname in txt_files:
            f = tf.extractfile(members[tfname])
            h = f.readline().decode("utf-8").lstrip("#").strip().split()
            if hdr is None:
                hdr = h
            elif hdr != h:
                raise ValueError(f"Header mismatch in {tar_path}: {tfname}")
            arr = np.loadtxt(f)
            cut = int(burn_frac * len(arr))
            per_chain_counts.append((len(arr), len(arr) - cut))
            chains.append(arr[cut:])

    # Gelman-Rubin diagnostics across chains
    rminus1 = {
        "ns": gelman_rubin_rminus1([c[:, hdr.index("ns")] for c in chains], [c[:, 0] for c in chains]),
        "ombh2": gelman_rubin_rminus1([c[:, hdr.index("ombh2")] for c in chains], [c[:, 0] for c in chains]),
        "omch2": gelman_rubin_rminus1([c[:, hdr.index("omch2")] for c in chains], [c[:, 0] for c in chains]),
        "H0": gelman_rubin_rminus1([c[:, hdr.index("H0")] for c in chains], [c[:, 0] for c in chains]),
    }
    if "r" in hdr:
        rminus1["r"] = gelman_rubin_rminus1([c[:, hdr.index("r")] for c in chains], [c[:, 0] for c in chains])
    if "nrun" in hdr:
        rminus1["alpha_s"] = gelman_rubin_rminus1([c[:, hdr.index("nrun")] for c in chains], [c[:, 0] for c in chains])

    arr_all = np.vstack(chains)
    w = arr_all[:, hdr.index("weight")]
    ob = arr_all[:, hdr.index("ombh2")]
    oc = arr_all[:, hdr.index("omch2")]
    h0 = arr_all[:, hdr.index("H0")]
    omega_m = (ob + oc + OMEGA_NU_H2) / ((h0 / 100.0) ** 2)

    data = {
        "n_s": arr_all[:, hdr.index("ns")],
        "omega_b_h2": ob,
        "omega_c_h2": oc,
        "100*theta_star": arr_all[:, hdr.index("thetastar")],
        "100*cosmomc_theta": 100.0 * arr_all[:, hdr.index("cosmomc_theta")],
        "logA": arr_all[:, hdr.index("logA")],
        "tau_reio": arr_all[:, hdr.index("tau")],
        "H0": h0,
        "Omega_m": omega_m,
        "sigma8": arr_all[:, hdr.index("sigma8")],
    }
    if "r" in hdr:
        data["r"] = arr_all[:, hdr.index("r")]
    if "nrun" in hdr:
        data["alpha_s"] = arr_all[:, hdr.index("nrun")]

    diag = {
        "source_archive": tar_path.name,
        "code": "camb",
        "burn_removed_in_archive": False,
        "burn_fraction_applied": float(burn_frac),
        "n_chains": len(chains),
        "per_chain_raw_to_kept": per_chain_counts,
        "gelman_rubin_Rminus1": rminus1,
        "theta_column": "thetastar",
    }
    return data, w, diag


def _smoothstep(edge0: float, edge1: float, val: np.ndarray) -> np.ndarray:
    t = np.clip((val - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fit_quadratic_tail(
    XG: np.ndarray,
    YG: np.ndarray,
    logL_core: np.ndarray,
    valid_mask: np.ndarray,
    x_pk: float,
    y_pk: float,
    sx: float,
    sy: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a negative-definite 2D quadratic log-likelihood approximation on [-6.0, -0.5]."""
    fit_m = valid_mask & (logL_core >= -6.0) & (logL_core <= -0.5)
    if np.sum(fit_m) < 20:
        fit_m = valid_mask & (logL_core >= -8.0) & (logL_core <= -0.2)

    dx_f = (XG[fit_m] - x_pk) / sx
    dy_f = (YG[fit_m] - y_pk) / sy
    # Weight core-ring points higher so outermost sparse-sample noise cannot distort curvature
    fit_w = np.sqrt(np.exp(0.30 * logL_core[fit_m]))
    A = np.column_stack([np.ones(fit_m.sum()), dx_f, dy_f, dx_f ** 2, dx_f * dy_f, dy_f ** 2])
    Aw = A * fit_w[:, None]
    yw = logL_core[fit_m] * fit_w
    coef = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    resid = float(np.max(np.abs(A @ coef - logL_core[fit_m])))

    Q = np.array([[2.0 * coef[3], coef[4]], [coef[4], 2.0 * coef[5]]], dtype=float)
    eigs = np.linalg.eigvalsh(Q)
    if np.any(eigs >= -1e-4):
        raise RuntimeError(f"Non-negative quadratic tail curvature encountered: eigs={eigs}")

    dx_g = (XG - x_pk) / sx
    dy_g = (YG - y_pk) / sy
    logL_quad = (
        coef[0]
        + coef[1] * dx_g
        + coef[2] * dy_g
        + coef[3] * (dx_g ** 2)
        + coef[4] * dx_g * dy_g
        + coef[5] * (dy_g ** 2)
    )
    return logL_quad, eigs, resid


def compute_2d_kde_logL(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    reflect_y0: bool = False,
    reflect_y_max: float = 0.04,
    bw_factor: float = 1.0,
    osamp: int = 6,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Compute weighted 2D Gaussian KDE on (x_grid, y_grid) with optional boundary reflection
    at y = 0 (for r >= 0) and smooth quadratic tail continuation beyond the MCMC sample envelope.
    """
    w_norm = w / np.sum(w)
    mu_x, mu_y = float(np.sum(w_norm * x)), float(np.sum(w_norm * y))
    dx_s, dy_s = x - mu_x, y - mu_y
    cov = np.array(
        [
            [np.sum(w_norm * dx_s * dx_s), np.sum(w_norm * dx_s * dy_s)],
            [np.sum(w_norm * dx_s * dy_s), np.sum(w_norm * dy_s * dy_s)],
        ],
        dtype=float,
    )
    neff = float(1.0 / np.sum(w_norm ** 2))
    h = bw_factor * (neff ** (-1.0 / 6.0))
    H = (h ** 2) * cov
    invH = np.linalg.inv(H)

    if reflect_y0:
        # Ensure reflection cutoff is at least max(reflect_y_max, 5 * bandwidth_y)
        r_ref_cut = max(reflect_y_max, 5.0 * float(np.sqrt(H[1, 1])))
        mask_ref = y < r_ref_cut
        x_all = np.concatenate([x, x[mask_ref]])
        y_all = np.concatenate([y, -y[mask_ref]])
        w_all = np.concatenate([w_norm, w_norm[mask_ref]])
        n_reflected = int(np.sum(mask_ref))
    else:
        r_ref_cut = 0.0
        x_all, y_all, w_all = x, y, w_norm
        n_reflected = 0

    dx_t = float(x_grid[1] - x_grid[0])
    dy_t = float(y_grid[1] - y_grid[0])
    dxf, dyf = dx_t / osamp, dy_t / osamp

    sig_x = float(np.sqrt(H[0, 0]))
    sig_y = float(np.sqrt(H[1, 1]))
    pad_x = int(np.ceil(5.5 * sig_x / dxf))
    pad_y_lo = int(np.ceil((max(r_ref_cut, 5.5 * sig_y) if reflect_y0 else 5.5 * sig_y) / dyf))
    pad_y_hi = int(np.ceil(5.5 * sig_y / dyf))

    nx_f = (len(x_grid) - 1) * osamp + 1 + 2 * pad_x
    ny_f = (len(y_grid) - 1) * osamp + 1 + pad_y_lo + pad_y_hi
    x0_f = float(x_grid[0]) - pad_x * dxf
    y0_f = float(y_grid[0]) - pad_y_lo * dyf

    hist = np.zeros((nx_f, ny_f), dtype=np.float64)
    fx = (x_all - x0_f) / dxf
    fy = (y_all - y0_f) / dyf
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    wx = fx - ix
    wy = fy - iy
    valid = (ix >= 0) & (ix < nx_f - 1) & (iy >= 0) & (iy < ny_f - 1)
    ix, iy, wx, wy, wa = ix[valid], iy[valid], wx[valid], wy[valid], w_all[valid]
    np.add.at(hist, (ix, iy), wa * (1.0 - wx) * (1.0 - wy))
    np.add.at(hist, (ix + 1, iy), wa * wx * (1.0 - wy))
    np.add.at(hist, (ix, iy + 1), wa * (1.0 - wx) * wy)
    np.add.at(hist, (ix + 1, iy + 1), wa * wx * wy)

    kx_half = int(np.ceil(5.5 * sig_x / dxf))
    ky_half = int(np.ceil(5.5 * sig_y / dyf))
    kx = np.arange(-kx_half, kx_half + 1) * dxf
    ky = np.arange(-ky_half, ky_half + 1) * dyf
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    quad = invH[0, 0] * (KX ** 2) + 2.0 * invH[0, 1] * KX * KY + invH[1, 1] * (KY ** 2)
    kern = np.exp(-0.5 * quad) / (2.0 * np.pi * np.sqrt(np.linalg.det(H)))

    conv = fftconvolve(hist, kern, mode="same")
    dens = conv[
        pad_x : pad_x + (len(x_grid) - 1) * osamp + 1 : osamp,
        pad_y_lo : pad_y_lo + (len(y_grid) - 1) * osamp + 1 : osamp,
    ]
    dens = np.maximum(dens, 0.0)
    max_d = float(np.max(dens))

    valid_kde = dens >= 1e-6 * max_d
    logL_kde = np.full_like(dens, -999.0)
    logL_kde[valid_kde] = np.log(dens[valid_kde]) - np.log(max_d)

    XG, YG = np.meshgrid(x_grid, y_grid, indexing="ij")
    ipk = np.unravel_index(np.argmax(dens), dens.shape)
    x_pk, y_pk = float(x_grid[ipk[0]]), float(y_grid[ipk[1]])
    sx, sy = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))

    logL_quad, eigs, fit_resid = _fit_quadratic_tail(XG, YG, logL_kde, valid_kde, x_pk, y_pk, sx, sy)

    alpha_q = 1.0 - _smoothstep(5.0, 8.0, -logL_quad)
    alpha_k = _smoothstep(-10.0, -6.5, logL_kde)
    alpha = np.where(valid_kde, alpha_q * alpha_k, 0.0)
    logL_final = alpha * logL_kde + (1.0 - alpha) * logL_quad
    logL_final = logL_final - float(np.max(logL_final))

    meta = {
        "kde_peak": [x_pk, y_pk],
        "bw_h": float(h),
        "bw_sigma_xy": [sig_x, sig_y],
        "n_reflected": n_reflected,
        "reflect_y_cutoff": float(r_ref_cut),
        "quad_tail_hessian_eigs": eigs.tolist(),
        "quad_tail_max_resid": fit_resid,
        "logL_min": float(np.min(logL_final)),
    }
    return logL_final, dens, meta


def transform_rns_density_to_r005(prefix: str, ns_grid: np.ndarray, r_grid: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Convert published GetDist (n_s, r_{0.002}) density grid (`P18density_*` or `BK18density_*`)
    onto uniform (n_s, r_{0.05}) grid with exact slow-roll Jacobian.
    """
    xy = np.loadtxt(RNS_DIR / f"{prefix}density_xy.txt")
    P_raw = np.maximum(np.loadtxt(RNS_DIR / f"{prefix}density_P.txt"), 0.0)
    ns_src = xy[:, 0]
    r002_src = xy[:, 1]
    interp = RegularGridInterpolator((r002_src, ns_src), P_raw, bounds_error=False, fill_value=0.0)

    NS, R05 = np.meshgrid(ns_grid, r_grid, indexing="ij")
    kap = np.log(0.002 / 0.05)

    # Exact physical relation: r_k = P_t(k)/P_s(k) => r_{0.002} = r_{0.05} * (0.002/0.05)^(n_t - (n_s - 1))
    # with slow-roll consistency n_t = -r_{0.05}/8.
    expo_full = -R05 / 8.0 - (NS - 1.0)
    r002_full = R05 * np.exp(kap * expo_full)
    jac_full = (1.0 - kap * R05 / 8.0) * np.exp(kap * expo_full)
    P05_full = interp(np.stack([r002_full, NS], axis=-1)) * jac_full

    # Comparison formula neglecting scalar tilt (tensor tilt only: r_002 = r_005 * (0.002/0.05)^(-r_005/8))
    expo_notilt = -R05 / 8.0
    r002_notilt = R05 * np.exp(kap * expo_notilt)
    jac_notilt = (1.0 - kap * R05 / 8.0) * np.exp(kap * expo_notilt)
    P05_notilt = interp(np.stack([r002_notilt, NS], axis=-1)) * jac_notilt

    # Marginalized 95% r_{0.05} bounds for diagnostic comparison
    def _marg_r95(P2d: np.ndarray) -> tuple[float, float]:
        marg = P2d.sum(axis=0)
        cdf = np.cumsum(marg) / np.sum(marg)
        r_pk = float(r_grid[int(np.argmax(marg))])
        r_95 = float(np.interp(0.95, cdf, r_grid))
        return r_pk, r_95

    marg_raw = P_raw.sum(axis=1)
    cdf_raw = np.cumsum(marg_raw) / np.sum(marg_raw)
    r002_95_raw = float(np.interp(0.95, cdf_raw, r002_src))
    r002_pk_raw = float(r002_src[int(np.argmax(marg_raw))])

    r05_pk_full, r05_95_full = _marg_r95(P05_full)
    r05_pk_notilt, r05_95_notilt = _marg_r95(P05_notilt)

    in_box = (NS >= ns_src[0]) & (NS <= ns_src[-1]) & (r002_full >= r002_src[0]) & (r002_full <= r002_src[-1])
    max_p = float(np.max(P05_full))
    valid = in_box & (P05_full >= 1e-6 * max_p)
    logL_core = np.full_like(P05_full, -999.0)
    logL_core[valid] = np.log(P05_full[valid]) - np.log(max_p)

    ipk = np.unravel_index(np.argmax(P05_full), P05_full.shape)
    ns_pk, r_pk = float(ns_grid[ipk[0]]), float(r_grid[ipk[1]])
    # Estimate marginal stds from P05_full for quadratic normalization scale
    p_norm = P05_full / np.sum(P05_full)
    mu_ns = float(np.sum(p_norm * NS))
    mu_r = float(np.sum(p_norm * R05))
    sx = float(np.sqrt(np.sum(p_norm * ((NS - mu_ns) ** 2))))
    sy = float(np.sqrt(np.sum(p_norm * ((R05 - mu_r) ** 2))))

    logL_quad, eigs, fit_resid = _fit_quadratic_tail(NS, R05, logL_core, valid, ns_pk, r_pk, sx, sy)
    alpha_q = 1.0 - _smoothstep(5.0, 8.0, -logL_quad)
    alpha_k = _smoothstep(-10.0, -6.5, logL_core)
    alpha = np.where(valid, alpha_q * alpha_k, 0.0)
    logL_final = alpha * logL_core + (1.0 - alpha) * logL_quad
    logL_final = logL_final - float(np.max(logL_final))

    # Max |delta logL| inside 95% region between full vs no-tilt mapping
    m95 = valid & (logL_core >= -3.0)
    max_p_nt = float(np.max(P05_notilt))
    logL_nt = np.where(P05_notilt > 1e-12 * max_p_nt, np.log(np.maximum(P05_notilt, 1e-300)) - np.log(max_p_nt), -999.0)
    max_dlogL_notilt_in_95 = float(np.max(np.abs(logL_final[m95] - logL_nt[m95])))

    # Summary stats on (n_s, r_{0.05}) from 2D grid posterior
    p_post = np.exp(logL_final)
    p_post /= np.sum(p_post)
    p_ns = p_post.sum(axis=1)
    p_r = p_post.sum(axis=0)
    cdf_ns = np.cumsum(p_ns)
    cdf_r = np.cumsum(p_r)

    diag = {
        "source_prefix": f"{prefix}density",
        "mapping_formula": "r_002 = r_005 * (0.002/0.05)^(-r_005/8 - (n_s - 1))",
        "jacobian": "|dr_002/dr_005| = (1 - (r_005/8)*ln(0.002/0.05)) * (0.002/0.05)^(-r_005/8 - (n_s - 1))",
        "raw_r002_peak": r002_pk_raw,
        "raw_r002_upper95": r002_95_raw,
        "full_map_r005_peak": r05_pk_full,
        "full_map_r005_upper95": r05_95_full,
        "notilt_map_r005_peak": r05_pk_notilt,
        "notilt_map_r005_upper95": r05_95_notilt,
        "max_dlogL_full_vs_notilt_in_95pct": max_dlogL_notilt_in_95,
        "ns_mean": float(np.sum(p_ns * ns_grid)),
        "ns_std": float(np.sqrt(np.sum(p_ns * (ns_grid - np.sum(p_ns * ns_grid)) ** 2))),
        "ns_ci68": [float(np.interp(0.158655, cdf_ns, ns_grid)), float(np.interp(0.841345, cdf_ns, ns_grid))],
        "r005_upper68": float(np.interp(0.68, cdf_r, r_grid)),
        "r005_upper95": float(np.interp(0.95, cdf_r, r_grid)),
        "quad_tail_hessian_eigs": eigs.tolist(),
        "quad_tail_max_resid": fit_resid,
    }
    return logL_final, diag


def compute_2d_credible_levels(x_grid: np.ndarray, y_grid: np.ndarray, logL: np.ndarray) -> tuple[float, float]:
    """Return exact logL levels enclosing 68% and 95% of posterior mass on (x_grid, y_grid)."""
    dens = np.exp(logL - np.max(logL))
    trap_w = np.ones_like(dens)
    trap_w[0, :] *= 0.5
    trap_w[-1, :] *= 0.5
    trap_w[:, 0] *= 0.5
    trap_w[:, -1] *= 0.5
    p = dens * trap_w
    p /= np.sum(p)

    idx = np.argsort(logL.ravel())[::-1]
    cdf = np.cumsum(p.ravel()[idx])
    lvl68 = float(logL.ravel()[idx[np.searchsorted(cdf, 0.68)]])
    lvl95 = float(logL.ravel()[idx[np.searchsorted(cdf, 0.95)]])
    return lvl68, lvl95


def verify_contours_against_reference(
    ns_grid: np.ndarray, r_grid: np.ndarray, logL: np.ndarray, ref_path: Path
) -> dict:
    """Compare extracted 68% and 95% contours against published GetDist reference contour lines."""
    ref = np.loadtxt(ref_path)
    lvl68, lvl95 = compute_2d_credible_levels(ns_grid, r_grid, logL)

    def _contour_diff(lvl: float, ref_ns: np.ndarray, ref_r: np.ndarray) -> dict:
        fig, ax = plt.subplots()
        cs = ax.contour(ns_grid, r_grid, logL.T, levels=[lvl])
        verts = cs.get_paths()[0].vertices
        plt.close(fig)
        ref_pts = np.column_stack([ref_ns, ref_r])
        d_ns = np.abs(ref_pts[:, 0:1] - verts[:, 0:1].T)
        d_r = np.abs(ref_pts[:, 1:2] - verts[:, 1:2].T)
        dist_sig = np.sqrt((d_ns / 0.003) ** 2 + (d_r / 0.012) ** 2)
        best_idx = np.argmin(dist_sig, axis=1)
        min_sig = np.min(dist_sig, axis=1)
        return {
            "logL_level": float(lvl),
            "max_sigma_discrepancy": float(np.max(min_sig)),
            "rms_sigma_discrepancy": float(np.sqrt(np.mean(min_sig ** 2))),
            "max_abs_dns": float(np.max(np.abs(ref_pts[:, 0] - verts[best_idx, 0]))),
            "max_abs_dr": float(np.max(np.abs(ref_pts[:, 1] - verts[best_idx, 1]))),
        }

    return {
        "ref_file": ref_path.name,
        "contour_68": _contour_diff(lvl68, ref[:, 0], ref[:, 1]),
        "contour_95": _contour_diff(lvl95, ref[:, 2], ref[:, 3]),
    }


def load_bk18_1d_likelihood(r_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load BK18 1D r_{0.05} likelihood and smoothly extrapolate above r=0.0785 onto r_grid."""
    arr = np.loadtxt(INFLATION_DIR / "BK18_r_likelihood_20210607.txt")
    r_tab = arr[:, 0]
    L_tab = arr[:, 1]
    logL_tab = np.log(L_tab) - float(np.max(np.log(L_tab)))

    # Fit smooth quadratic on outer wing r >= 0.025 for clean continuation above r_tab[-1] = 0.0785
    m_fit = r_tab >= 0.025
    X = np.column_stack([np.ones(m_fit.sum()), r_tab[m_fit], r_tab[m_fit] ** 2])
    coef = np.linalg.lstsq(X, logL_tab[m_fit], rcond=None)[0]
    quad_eval = coef[0] + coef[1] * r_grid + coef[2] * (r_grid ** 2)

    interp_vals = np.interp(r_grid, r_tab, logL_tab)
    w_blend = 1.0 - _smoothstep(r_tab[-1] - 0.008, r_tab[-1], r_grid)
    logL_rgrid = np.where(r_grid <= r_tab[-1], w_blend * interp_vals + (1.0 - w_blend) * quad_eval, quad_eval)
    logL_rgrid -= float(np.max(logL_rgrid))

    cdf_tab = np.cumsum(L_tab) / np.sum(L_tab)
    diag = {
        "source_file": "BK18_r_likelihood_20210607.txt",
        "n_points": int(len(r_tab)),
        "r_range": [float(r_tab[0]), float(r_tab[-1])],
        "r_peak": float(r_tab[int(np.argmax(logL_tab))]),
        "r_upper68": float(np.interp(0.68, cdf_tab, r_tab)),
        "r_upper95": float(np.interp(0.95, cdf_tab, r_tab)),
        "outer_quad_max_resid": float(np.max(np.abs(X @ coef - logL_tab[m_fit]))),
    }
    return r_tab, logL_tab, logL_rgrid, diag


def run_calibration_sanity_check(
    early_cmb_priors: dict[str, dict],
    chain_summaries: dict[str, dict],
) -> dict:
    """
    Calibration Sanity Check D:
    Take the extracted SPA_BK18 compressed 6D Early-CMB Gaussian prior over
      [omega_b_h2, omega_c_h2, theta_s_1e2, logA, n_s, tau_reio]
    and combine with exact DESI DR2 BAO (`data/desi_dr2`) under flat LCDM via
    `src.cosmology.cmb_early_observables_exact(..., code='class')`,
    recovering (n_s, Omega_m, H0, tau) and comparing directly to real SPA_BK_DESI!
    """
    bao = load_desi_dr2_bao(ROOT_DIR)
    spa_prior = early_cmb_priors["SPA_BK18"]
    mu_cmb = np.array(spa_prior["mean"], dtype=float)
    inv_cov_cmb = np.array(spa_prior["inv_cov"], dtype=float)

    def _joint_chi2(theta: np.ndarray) -> float:
        # theta = [omega_b_h2, omega_c_h2, h, logA, n_s, tau_reio]
        ob, oc, h, logA, ns, tau = theta
        th100, r_d, _, _ = cmb_early_observables_exact(ob, oc, h, code="class")
        if not (np.isfinite(th100) and np.isfinite(r_d) and r_d > 0.0):
            return 1e12
        v_cmb = np.array([ob, oc, th100, logA, ns, tau], dtype=float) - mu_cmb
        c2_cmb = float(v_cmb @ (inv_cov_cmb @ v_cmb))

        om_m = (ob + oc + OMEGA_NU_H2) / (h * h)
        omega_r = OMEGA_R_H2 / (h * h)
        hrd = (100.0 * h) * r_d
        bao_pred = bao_predictions(bao.z, bao.quantities, om_m, hrd, w0=-1.0, wa=0.0, omega_r=omega_r)
        if np.any(~np.isfinite(bao_pred)):
            return 1e12
        diff_bao = bao.values - bao_pred
        c2_bao = float(diff_bao @ (bao.inv_cov @ diff_bao))
        return c2_cmb + c2_bao

    p0 = np.array([mu_cmb[0], mu_cmb[1], 0.675, mu_cmb[3], mu_cmb[4], mu_cmb[5]], dtype=float)
    res = minimize(_joint_chi2, p0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 6000})
    res = minimize(_joint_chi2, res.x, method="BFGS")

    ob, oc, h, logA, ns, tau = res.x
    om_m = float((ob + oc + OMEGA_NU_H2) / (h * h))
    h0 = float(100.0 * h)

    # Central finite-difference Hessian of 0.5 * chi2 for Laplace posterior covariance
    eps = np.array([1e-6, 1e-5, 1e-5, 1e-4, 1e-5, 1e-5], dtype=float)
    hess = np.zeros((6, 6), dtype=float)
    for i in range(6):
        ei = np.zeros(6); ei[i] = eps[i]
        for j in range(i, 6):
            ej = np.zeros(6); ej[j] = eps[j]
            fpp = _joint_chi2(res.x + ei + ej)
            fpm = _joint_chi2(res.x + ei - ej)
            fmp = _joint_chi2(res.x - ei + ej)
            fmm = _joint_chi2(res.x - ei - ej)
            val = 0.5 * (fpp - fpm - fmp + fmm) / (4.0 * eps[i] * eps[j])
            hess[i, j] = hess[j, i] = val

    cov_post = np.linalg.inv(hess)
    sd_post = np.sqrt(np.diag(cov_post))

    # Propagate uncertainty on Omega_m = (ob + oc + mnu_h2) / h^2 via Jacobian
    grad_om = np.array([1.0 / (h * h), 1.0 / (h * h), -2.0 * om_m / h, 0.0, 0.0, 0.0])
    sd_om = float(np.sqrt(grad_om @ cov_post @ grad_om))

    spa_only = chain_summaries["SPA_BK18"]["params"]
    spa_desi = chain_summaries["SPA_BK18_DESI2"]["params"]

    return {
        "chi2_min": float(res.fun),
        "recovered_LCDM": {
            "n_s": [float(ns), float(sd_post[4])],
            "Omega_m": [om_m, sd_om],
            "H0": [h0, float(100.0 * sd_post[2])],
            "tau_reio": [float(tau), float(sd_post[5])],
            "omega_b_h2": [float(ob), float(sd_post[0])],
            "omega_c_h2": [float(oc), float(sd_post[1])],
            "logA": [float(logA), float(sd_post[3])],
        },
        "SPA_BK18_baseline": {
            "n_s": [spa_only["n_s"]["mean"], spa_only["n_s"]["std"]],
            "Omega_m": [spa_only["Omega_m"]["mean"], spa_only["Omega_m"]["std"]],
            "H0": [spa_only["H0"]["mean"], spa_only["H0"]["std"]],
            "tau_reio": [spa_only["tau_reio"]["mean"], spa_only["tau_reio"]["std"]],
        },
        "SPA_BK18_DESI2_real_chain": {
            "n_s": [spa_desi["n_s"]["mean"], spa_desi["n_s"]["std"]],
            "Omega_m": [spa_desi["Omega_m"]["mean"], spa_desi["Omega_m"]["std"]],
            "H0": [spa_desi["H0"]["mean"], spa_desi["H0"]["std"]],
            "tau_reio": [spa_desi["tau_reio"]["mean"], spa_desi["tau_reio"]["std"]],
        },
        "discrepancy_vs_real_SPA_BK_DESI": {
            "delta_n_s": float(ns - spa_desi["n_s"]["mean"]),
            "delta_Omega_m": float(om_m - spa_desi["Omega_m"]["mean"]),
            "delta_H0": float(h0 - spa_desi["H0"]["mean"]),
            "delta_tau": float(tau - spa_desi["tau_reio"]["mean"]),
        },
    }


def main() -> None:
    t_start = time.time()
    print("=== Cosmic Engine: Real CMB Chain Extraction & Likelihood Verification ===")

    npz_payload: dict[str, np.ndarray] = {
        "ns_grid_r": NS_GRID_R,
        "r_grid": R_GRID,
        "ns_grid_nrun": NS_GRID_NRUN,
        "alpha_s_grid": ALPHA_S_GRID,
        "cmb_early_params": np.array(EARLY_CMB_PARAMS),
    }

    chain_summaries: dict[str, dict] = {}
    early_cmb_priors: dict[str, dict] = {}
    kde_diagnostics: dict[str, dict] = {}
    rns_diagnostics: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1. r_{0.002} -> r_{0.05} converted density grids (P18, BK18)
    # ------------------------------------------------------------------
    for out_key, pref in [
        ("Planck18_BK18_r002_conv", "BK18"),
        ("Planck18_only_r002_conv", "P18"),
    ]:
        logL_2d, diag = transform_rns_density_to_r005(pref, NS_GRID_R, R_GRID)
        npz_payload[f"logL_{out_key}"] = logL_2d
        rns_diagnostics[out_key] = diag
        print(
            f"[rns_code] {out_key:26s} | r_002<0.05(95%)={diag['raw_r002_upper95']:.4f} "
            f"-> r_005< {diag['full_map_r005_upper95']:.4f} (no-tilt: {diag['notilt_map_r005_upper95']:.4f}, "
            f"max|dlogL_95|={diag['max_dlogL_full_vs_notilt_in_95pct']:.3f})"
        )

    # ------------------------------------------------------------------
    # 2. (n_s, r) MCMC archives
    # ------------------------------------------------------------------
    r_archives = [
        ("Planck_cut_BK18", "tar", RAW_DIR / "planck-bk_r_camb.tar.gz", None),
        ("ACT_DR6_BK18", "tar", RAW_DIR / "actlite-bk_r_camb.tar.gz", None),
        ("P_ACT_BK18", "tar", RAW_DIR / "p-actlite-bk_r_camb.tar.gz", None),
        ("P_ACT_LB_BK18", "tar", RAW_DIR / "p-actlite-bk-l-b_r_camb.tar.gz", None),
        ("Planck_LB_BK18", "tar", RAW_DIR / "planck-bk-l-b_r_camb.tar.gz", None),
        ("SPA_BK18", "zip", RAW_DIR / "SPA_BK.zip", "SPA_BK"),
        ("SPA_BK18_DESI2", "zip", RAW_DIR / "SPA_BK_DESI.zip", "SPA_BK_DESI"),
    ]

    for key, kind, path, prefix in r_archives:
        t0 = time.time()
        if kind == "zip":
            data, w, load_diag = load_spa_zip(path, prefix)
        else:
            data, w, load_diag = load_cobaya_tar(path, burn_frac=0.30)

        logL_2d, _, kde_meta = compute_2d_kde_logL(
            data["n_s"],
            data["r"],
            w,
            NS_GRID_R,
            R_GRID,
            reflect_y0=True,
            reflect_y_max=0.04,
            bw_factor=1.0,
            osamp=6,
        )
        lvl68, lvl95 = compute_2d_credible_levels(NS_GRID_R, R_GRID, logL_2d)
        kde_meta["credible_logL_68"] = lvl68
        kde_meta["credible_logL_95"] = lvl95
        npz_payload[f"logL_{key}"] = logL_2d
        kde_diagnostics[key] = kde_meta

        summary = weighted_stats_and_corr(data, w, SUMMARY_PARAMS_R)
        summary["loader_diagnostics"] = load_diag
        summary["kde_diagnostics"] = kde_meta
        chain_summaries[key] = summary

        # Extract 6D Early-Universe Compressed CMB Covariance Priors
        prior6 = extract_early_cmb_prior(
            data, w, code=load_diag["code"], theta_col=load_diag["theta_column"]
        )
        early_cmb_priors[key] = prior6
        npz_payload[f"cmb_early_mean_{key}"] = np.array(prior6["mean"], dtype=float)
        npz_payload[f"cmb_early_cov_{key}"] = np.array(prior6["cov"], dtype=float)
        npz_payload[f"cmb_early_invcov_{key}"] = np.array(prior6["inv_cov"], dtype=float)

        ns_s = summary["params"]["n_s"]
        r_s = summary["params"]["r"]
        print(
            f"[(n_s, r)] {key:18s} ({time.time() - t0:4.1f}s) | "
            f"n_s={ns_s['mean']:.5f}+-{ns_s['std']:.5f} | r< {r_s['upper_95']:.4f} (95%) | "
            f"corr(ns,Om)={summary['key_ns_correlations']['corr(n_s, Omega_m)']:+.3f}, "
            f"corr(ns,H0)={summary['key_ns_correlations']['corr(n_s, H0)']:+.3f}"
        )

    # ------------------------------------------------------------------
    # 3. Contour agreement checks for SPA_BK18 and SPA_BK18_DESI2
    # ------------------------------------------------------------------
    contour_checks = {
        "SPA_BK18": verify_contours_against_reference(
            NS_GRID_R,
            R_GRID,
            npz_payload["logL_SPA_BK18"],
            INFLATION_DIR / "SPA_BK_r_ns_contour_lines.txt",
        ),
        "SPA_BK18_DESI2": verify_contours_against_reference(
            NS_GRID_R,
            R_GRID,
            npz_payload["logL_SPA_BK18_DESI2"],
            INFLATION_DIR / "SPA_BK_DESI_r_ns_contour_lines.txt",
        ),
    }
    print("\n--- SPA Contour Agreement Verification ---")
    for k, cc in contour_checks.items():
        c68, c95 = cc["contour_68"], cc["contour_95"]
        print(
            f"  {k:15s} 68%: max_sig={c68['max_sigma_discrepancy']:.3f} "
            f"(max|dns|={c68['max_abs_dns']:.5f}, max|dr|={c68['max_abs_dr']:.5f})"
        )
        print(
            f"  {k:15s} 95%: max_sig={c95['max_sigma_discrepancy']:.3f} "
            f"(max|dns|={c95['max_abs_dns']:.5f}, max|dr|={c95['max_abs_dr']:.5f})"
        )

    # ------------------------------------------------------------------
    # 4. (n_s, alpha_s) nrun MCMC archives + 1D BK18 r likelihood
    # ------------------------------------------------------------------
    nrun_archives = [
        ("Planck_LB_nrun", RAW_DIR / "planck-l-b_nrun_camb.tar.gz"),
        ("P_ACT_nrun", RAW_DIR / "p-actlite_nrun_camb.tar.gz"),
        ("P_ACT_LB_nrun", RAW_DIR / "p-actlite-l-b_nrun_camb.tar.gz"),
    ]
    print("\n--- (n_s, alpha_s) Running-Spectral-Index Grids ---")
    for key, path in nrun_archives:
        t0 = time.time()
        data, w, load_diag = load_cobaya_tar(path, burn_frac=0.30)
        logL_2d, _, kde_meta = compute_2d_kde_logL(
            data["n_s"],
            data["alpha_s"],
            w,
            NS_GRID_NRUN,
            ALPHA_S_GRID,
            reflect_y0=False,
            bw_factor=1.0,
            osamp=6,
        )
        lvl68, lvl95 = compute_2d_credible_levels(NS_GRID_NRUN, ALPHA_S_GRID, logL_2d)
        kde_meta["credible_logL_68"] = lvl68
        kde_meta["credible_logL_95"] = lvl95
        npz_payload[f"logL_{key}"] = logL_2d
        kde_diagnostics[key] = kde_meta

        summary = weighted_stats_and_corr(data, w, SUMMARY_PARAMS_NRUN)
        summary["loader_diagnostics"] = load_diag
        summary["kde_diagnostics"] = kde_meta
        chain_summaries[key] = summary

        ns_s = summary["params"]["n_s"]
        as_s = summary["params"]["alpha_s"]
        print(
            f"  {key:18s} ({time.time() - t0:4.1f}s) | "
            f"n_s={ns_s['mean']:.5f}+-{ns_s['std']:.5f} | "
            f"alpha_s={as_s['mean']:+.5f}+-{as_s['std']:.5f}"
        )

    r_1d_tab, logL_1d_tab, logL_1d_rgrid, bk18_1d_diag = load_bk18_1d_likelihood(R_GRID)
    npz_payload["BK18_1d_r"] = r_1d_tab
    npz_payload["BK18_1d_logL"] = logL_1d_tab
    npz_payload["BK18_1d_logL_rgrid"] = logL_1d_rgrid
    print(
        f"\n[BK18 1D] peak r={bk18_1d_diag['r_peak']:.4f}, "
        f"68%<{bk18_1d_diag['r_upper68']:.4f}, 95%<{bk18_1d_diag['r_upper95']:.4f}"
    )

    # ------------------------------------------------------------------
    # 5. Calibration Sanity Check D (SPA_BK18 6D Early-CMB + DESI DR2 LCDM)
    # ------------------------------------------------------------------
    calib = run_calibration_sanity_check(early_cmb_priors, chain_summaries)
    rec = calib["recovered_LCDM"]
    real = calib["SPA_BK18_DESI2_real_chain"]
    disc = calib["discrepancy_vs_real_SPA_BK_DESI"]
    print("\n--- Calibration Sanity Check D: SPA_BK18 (6D Early-CMB) + DESI DR2 (LCDM) ---")
    print(f"  Joint min chi2 = {calib['chi2_min']:.3f}")
    print(
        f"  Recovered:  n_s={rec['n_s'][0]:.5f}+-{rec['n_s'][1]:.5f} | "
        f"Omega_m={rec['Omega_m'][0]:.5f}+-{rec['Omega_m'][1]:.5f} | "
        f"H0={rec['H0'][0]:.4f}+-{rec['H0'][1]:.4f} | "
        f"tau={rec['tau_reio'][0]:.5f}+-{rec['tau_reio'][1]:.5f}"
    )
    print(
        f"  Real Chain: n_s={real['n_s'][0]:.5f}+-{real['n_s'][1]:.5f} | "
        f"Omega_m={real['Omega_m'][0]:.5f}+-{real['Omega_m'][1]:.5f} | "
        f"H0={real['H0'][0]:.4f}+-{real['H0'][1]:.4f} | "
        f"tau={real['tau_reio'][0]:.5f}+-{real['tau_reio'][1]:.5f}"
    )
    print(
        f"  Discrepancy: d(n_s)={disc['delta_n_s']:+.5f}, "
        f"d(Omega_m)={disc['delta_Omega_m']:+.5f}, "
        f"d(H0)={disc['delta_H0']:+.4f}, "
        f"d(tau)={disc['delta_tau']:+.5f}"
    )

    # ------------------------------------------------------------------
    # 6. Write inflation_archives.npz and chain_summaries.json
    # ------------------------------------------------------------------
    npz_path = INFLATION_DIR / "inflation_archives.npz"
    np.savez_compressed(npz_path, **npz_payload)

    json_payload = {
        "metadata": {
            "description": "Extracted CMB+BAO inflation likelihood grids, 6D Early-CMB covariance priors, and chain summaries.",
            "omega_nu_h2_assumed_for_camb_omega_m": OMEGA_NU_H2,
            "grids": {
                "r_2d": {
                    "ns_range": [float(NS_GRID_R[0]), float(NS_GRID_R[-1])],
                    "ns_count": int(len(NS_GRID_R)),
                    "r_range": [float(R_GRID[0]), float(R_GRID[-1])],
                    "r_count": int(len(R_GRID)),
                    "shape": [int(len(NS_GRID_R)), int(len(R_GRID))],
                    "keys": [
                        "logL_Planck18_BK18_r002_conv",
                        "logL_Planck18_only_r002_conv",
                        "logL_Planck_cut_BK18",
                        "logL_ACT_DR6_BK18",
                        "logL_P_ACT_BK18",
                        "logL_P_ACT_LB_BK18",
                        "logL_Planck_LB_BK18",
                        "logL_SPA_BK18",
                        "logL_SPA_BK18_DESI2",
                    ],
                },
                "nrun_2d": {
                    "ns_range": [float(NS_GRID_NRUN[0]), float(NS_GRID_NRUN[-1])],
                    "ns_count": int(len(NS_GRID_NRUN)),
                    "alpha_s_range": [float(ALPHA_S_GRID[0]), float(ALPHA_S_GRID[-1])],
                    "alpha_s_count": int(len(ALPHA_S_GRID)),
                    "shape": [int(len(NS_GRID_NRUN)), int(len(ALPHA_S_GRID))],
                    "keys": [
                        "logL_Planck_LB_nrun",
                        "logL_P_ACT_nrun",
                        "logL_P_ACT_LB_nrun",
                    ],
                },
                "bk18_1d": {
                    "keys": ["BK18_1d_r", "BK18_1d_logL", "BK18_1d_logL_rgrid"],
                },
            },
            "npz_keys": sorted(list(npz_payload.keys())),
        },
        "r002_to_r005_conversions": rns_diagnostics,
        "bk18_1d_summary": bk18_1d_diag,
        "contour_verification": contour_checks,
        "early_cmb_compressed_priors": early_cmb_priors,
        "chain_summaries": chain_summaries,
        "calibration_sanity_check_D": calib,
    }

    json_path = INFLATION_DIR / "chain_summaries.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    print(f"\nSaved: {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved: {json_path} ({json_path.stat().st_size / 1e3:.1f} KB)")
    print(f"Total runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
