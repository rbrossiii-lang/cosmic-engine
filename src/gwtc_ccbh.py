"""
LIGO/Virgo/KAGRA GWTC-2.1 through GWTC-5.0 Multi-Messenger CCBH Population Test Suite.

Implements cosmology-consistent event re-projection (exact fiducial LVK redshift
inversion -> detector-frame masses m_det -> target-cosmology merger redshifts and
source masses) and rigorous CCBH survival likelihoods (Amendola et al. 2024;
Ghodla et al. 2023; Croker et al. 2024) with:
  - Direct event-by-event survival probability (m_1 conservative & m_2 constraining),
  - Both log-uniform delay-time DTD Psi(t_d) ~ 1/t_d and CCBH-accelerated Peters (1964)
    gravitational-wave inspiral DTD,
  - Sub-catalog splits (O1-O3 GWTC-2.1/3 vs O4 GWTC-4.1/5.0 vs uniform FAR<1/yr N=259),
  - Monte Carlo asymmetric 90% CI split-normal error propagation (uncorrelated & d_L-correlated),
  - Escape-hatch 2D scans (k vs m_th; t_max vs z_max),
  - PLPP birth-mass back-evolution & 34 M_sun peak-smearing audit,
  - Spin-redshift / spin-mass regression on 250 BBHs with non-null chi_eff.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.stats import norm, pearsonr, spearmanr

from src.ccbh import AGE_UNIT_GYR, CCBHHistory, sfrd_psi
from src.cosmology import C_KM_S, OMEGA_R_H2, E_flat_general

_GL24_X, _GL24_W = np.polynomial.legendre.leggauss(24)

# Standard 90% credible interval two-sided Gaussian quantile (0.95 -> 1.64485362695)
Z90_ONE_SIDED = float(norm.ppf(0.95))

# Exact LVK fiducial flat LCDM parameters per catalog release
CATALOG_FIDUCIAL_PARAMS: dict[str, tuple[float, float]] = {
    "GWTC-2.1-confident": (67.9, 0.3065),
    "GWTC-3-confident": (67.9, 0.3065),
    "GWTC-4.1": (67.4, 0.315),
    "GWTC-5.0": (67.4, 0.315),
}


@dataclass
class FlatCosmoBackground:
    """Lightweight cosmology wrapper compatible with CCBHHistory distance/age interface."""

    name: str
    h0: float
    omega_m: float
    w0: float = -1.0
    wa: float = 0.0

    def __post_init__(self):
        self.h = self.h0 / 100.0
        self.omega_r = OMEGA_R_H2 / (self.h * self.h)

    def luminosity_distance(self, z: np.ndarray | float) -> np.ndarray | float:
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        z_max = max(float(np.max(z_vec)) * 1.02, 0.05)
        zg = np.linspace(0.0, z_max, 2500)
        ez = E_flat_general(zg, self.omega_m, w0=self.w0, wa=self.wa, omega_r=self.omega_r)
        chi = np.concatenate([[0.0], cumulative_trapezoid(1.0 / ez, zg)])
        dl = (1.0 + z_vec) * (C_KM_S / self.h0) * np.interp(z_vec, zg, chi)
        return float(dl[0]) if scalar else dl

    def age_gyr(self, z: np.ndarray | float) -> np.ndarray | float:
        z_arr = np.asarray(z, dtype=float)
        scalar = z_arr.ndim == 0
        z_vec = np.atleast_1d(z_arr)
        a_pts = np.linspace(1e-6, 1.0, 3000)
        z_pts = 1.0 / a_pts - 1.0
        ez = E_flat_general(z_pts, self.omega_m, w0=self.w0, wa=self.wa, omega_r=self.omega_r)
        # age(a) = (AGE_UNIT_GYR / h) * integral_0^a da' / (a' * E(a'))
        integrand = 1.0 / (a_pts * ez)
        t_a = (AGE_UNIT_GYR / self.h) * np.concatenate([[0.0], cumulative_trapezoid(integrand, a_pts)])
        a_q = 1.0 / (1.0 + z_vec)
        out = np.interp(a_q, a_pts, t_a)
        return float(out[0]) if scalar else out


def _build_cosmo_lookup(cosmo, z_max_grid: float = 28.0, n_z: int = 4000) -> dict[str, np.ndarray]:
    """
    Precompute high-resolution monotonic grids in z for rapid d_L <-> z and age(z) lookup
    across thousands of MC event realizations.
    """
    # Use piecewise dense low-z [0, 3.0] + logarithmic high-z [3.0, z_max_grid]
    z_lo = np.linspace(0.0, 3.0, 2401)
    z_hi = np.geomspace(3.0, z_max_grid, n_z - 2400)[1:]
    z_grid = np.concatenate([z_lo, z_hi])

    if isinstance(cosmo, CCBHHistory):
        dl_grid = (1.0 + z_grid) * cosmo.comoving_distance_grid(z_grid, n_grid=2000)
        # Age on u-grid directly for fast smooth evaluation
        # Integrate da/(a * h_tilde) in y = sqrt(a) from y=1e-4 to 1.0
        y_grid = np.linspace(1e-4, 1.0, 3000)
        a_grid = y_grid * y_grid
        z_for_age = 1.0 / a_grid - 1.0
        ht_grid = cosmo.h * np.asarray(cosmo.E(z_for_age))
        t_y = AGE_UNIT_GYR * np.concatenate([[0.0], cumulative_trapezoid(2.0 / (y_grid * ht_grid), y_grid)])
        age_grid = np.interp(np.sqrt(1.0 / (1.0 + z_grid)), y_grid, t_y)
    else:
        dl_grid = np.asarray(cosmo.luminosity_distance(z_grid), dtype=float)
        age_grid = np.asarray(cosmo.age_gyr(z_grid), dtype=float)

    return {
        "z_grid": z_grid,
        "a_grid": 1.0 / (1.0 + z_grid),
        "dl_grid": dl_grid,
        "age_grid": age_grid,
    }


def load_gwtc_bbh_catalog(
    csv_path: str = "data/ligo/gwtc_confident_summary.csv",
    far_lt_1yr_only: bool = True,
) -> pd.DataFrame:
    """
    Load GWTC BBH catalog and reconstruct exact unrounded fiducial redshifts and
    cosmology-invariant detector-frame masses m1_det, m2_det from luminosity_distance.
    """
    df = pd.read_csv(csv_path)
    if far_lt_1yr_only:
        df = df[df["passes_far_lt_1yr"].astype(bool)].copy()
    else:
        df = df.copy()

    z_fid_exact = np.empty(len(df), dtype=float)
    fid_caches: dict[str, dict[str, np.ndarray]] = {}
    for cat_name, (h0_fid, om_fid) in CATALOG_FIDUCIAL_PARAMS.items():
        cosmo_fid = FlatCosmoBackground(cat_name, h0=h0_fid, omega_m=om_fid)
        fid_caches[cat_name] = _build_cosmo_lookup(cosmo_fid, z_max_grid=3.0, n_z=3000)

    for idx, (_, row) in enumerate(df.iterrows()):
        cat = str(row["catalog.shortName"])
        lookup = fid_caches[cat]
        z_fid_exact[idx] = float(np.interp(float(row["luminosity_distance"]), lookup["dl_grid"], lookup["z_grid"]))

    df["z_fid_exact"] = z_fid_exact
    df["m1_det"] = df["mass_1_source"].astype(float) * (1.0 + z_fid_exact)
    df["m2_det"] = df["mass_2_source"].astype(float) * (1.0 + z_fid_exact)
    df["era"] = np.where(df["catalog.shortName"].isin(["GWTC-4.1", "GWTC-5.0"]), "O4 (GWTC-4.1/5.0)", "O1-O3 (GWTC-2.1/3)")

    # Convert 90% signed CI offsets to 1-sigma equivalent widths
    for col in ["mass_1_source", "mass_2_source", "luminosity_distance", "chi_eff"]:
        df[f"{col}_sig_lo"] = np.abs(df[f"{col}_lower"].astype(float)) / Z90_ONE_SIDED
        df[f"{col}_sig_hi"] = np.abs(df[f"{col}_upper"].astype(float)) / Z90_ONE_SIDED

    return df.reset_index(drop=True)


def reproject_catalog_to_cosmology(df: pd.DataFrame, cosmo, lookup: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Recompute exact (z_m, m1_src, m2_src, t_m) for all GWTC BBHs under `cosmo`."""
    if lookup is None:
        lookup = _build_cosmo_lookup(cosmo)
    dl = df["luminosity_distance"].to_numpy(dtype=float)
    m1_det = df["m1_det"].to_numpy(dtype=float)
    m2_det = df["m2_det"].to_numpy(dtype=float)

    z_m = np.interp(dl, lookup["dl_grid"], lookup["z_grid"])
    t_m = np.interp(z_m, lookup["z_grid"], lookup["age_grid"])
    m1_src = m1_det / (1.0 + z_m)
    m2_src = m2_det / (1.0 + z_m)
    return {
        "z_m": z_m,
        "t_m_gyr": t_m,
        "m1_src": m1_src,
        "m2_src": m2_src,
        "m1_det": m1_det,
        "m2_det": m2_det,
        "lookup": lookup,
    }


def _split_normal_draws(
    median: np.ndarray,
    sig_lo: np.ndarray,
    sig_hi: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
    floor: float | None = None,
) -> np.ndarray:
    """
    Draw split-normal Monte Carlo realizations matching 5%, 50%, and 95% quantiles
    of asymmetric LVK posterior summaries. Returns shape (n_draws, n_events).
    """
    g = rng.normal(size=(n_draws, len(median)))
    draws = median[None, :] + np.where(g < 0.0, g * sig_lo[None, :], g * sig_hi[None, :])
    if floor is not None:
        draws = np.maximum(draws, floor)
    return draws


def _compute_p_survival_vectorized(
    z_m: np.ndarray,
    t_m: np.ndarray,
    m_src: np.ndarray,
    lookup: dict[str, np.ndarray],
    k: float,
    m_th: float = 2.0,
    t_min: float = 0.05,
    t_max: float = 13.0,
    z_max: float = 10.0,
    delay_model: str = "log_uniform",
    peters_j_grid: np.ndarray | None = None,
    peters_t_asc: np.ndarray | None = None,
    peters_a_asc: np.ndarray | None = None,
) -> np.ndarray:
    """
    Vectorized Amendola+24 event-by-event survival probability p_j for N events.
    Supports:
      - delay_model='log_uniform': conditional DTD Psi(t_d) ~ 1/t_d over [t_min, t_window],
        where t_window = min(t_m - t(z_max), t_max).
      - delay_model='peters_gw': exact CCBH-accelerated Peters (1964) inspiral time scaling
        t_GR(t_f) = int_{t_f}^{t_m} (a(t)/a(t_f))^{3k} dt with log-uniform birth t_GR.
    """
    n = len(z_m)
    p = np.ones(n, dtype=float)
    if k <= 1.0e-8:
        return np.where(m_src >= m_th, 1.0, 0.0)

    z_grid = lookup["z_grid"]
    age_grid = lookup["age_grid"]
    t_zmax = float(np.interp(z_max, z_grid, age_grid))

    # Horizon window length [t_min, t_window]
    t_window = np.minimum(t_m - t_zmax, t_max)
    valid_window = (t_window > t_min) & (z_m < z_max)

    # Mass threshold condition: m_m * ((1+z_m)/(1+z_f))^k >= m_th => 1+z_th = (1+z_m)*(m_m/m_th)^(1/k)
    above_th = m_src > m_th
    ratio = np.where(above_th, m_src / m_th, 1.0)
    z_th = (1.0 + z_m) * (ratio ** (1.0 / k)) - 1.0

    # Earliest formation epoch allowed by BOTH mass threshold and astrophysical z_max
    z_earliest = np.minimum(z_th, z_max)
    t_earliest = np.interp(z_earliest, z_grid, age_grid)
    t_earliest = np.maximum(t_earliest, t_m - t_max)
    t_upper_d = np.minimum(t_m - t_earliest, t_window)

    possible = valid_window & above_th & (t_upper_d > t_min)
    p[~possible] = 0.0
    if not np.any(possible):
        return p

    idx = np.where(possible)[0]
    if delay_model == "log_uniform":
        p[idx] = np.log(t_upper_d[idx] / t_min) / np.log(t_window[idx] / t_min)
        p[idx] = np.clip(p[idx], 0.0, 1.0)
        return p

    if delay_model in ("sfrd_log_uniform", "sfrd_trinca_log_uniform", "sfrd_madau_log_uniform"):
        sfrd_name = "MadauFragos17" if "madau" in delay_model else "Trinca24"
        u_hi = np.log(t_upper_d[idx] / t_min) / np.log(t_window[idx] / t_min)
        log_tw = np.log(t_window[idx] / t_min)
        t_asc = age_grid[::-1]
        z_desc = z_grid[::-1]
        # Integrate int_0^{u_hi} psi(z_f(t_d(u))) du / int_0^{1} psi(z_f(t_d(u))) du
        u_pts_hi = 0.5 * u_hi[:, None] * (_GL24_X[None, :] + 1.0)
        td_pts_hi = t_min * np.exp(u_pts_hi * log_tw[:, None])
        zf_hi = np.interp(t_m[idx][:, None] - td_pts_hi, t_asc, z_desc)
        psi_hi = np.asarray(sfrd_psi(zf_hi, model=sfrd_name))
        num = 0.5 * u_hi * (psi_hi @ _GL24_W)

        u_pts_all = 0.5 * (_GL24_X[None, :] + 1.0)
        td_pts_all = t_min * np.exp(u_pts_all * log_tw[:, None])
        zf_all = np.interp(t_m[idx][:, None] - td_pts_all, t_asc, z_desc)
        psi_all = np.asarray(sfrd_psi(zf_all, model=sfrd_name))
        den = 0.5 * (psi_all @ _GL24_W)
        p[idx] = np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)
        return p

    if delay_model == "peters_gw":
        # J_k(t) = int_{0}^{t} a(t')^{3k} dt' tabulated on ascending cosmic time grid
        assert peters_j_grid is not None and peters_t_asc is not None and peters_a_asc is not None
        tm_i = t_m[idx]
        jm = np.interp(tm_i, peters_t_asc, peters_j_grid)

        def _ik(t_f_arr: np.ndarray) -> np.ndarray:
            a_f = np.interp(t_f_arr, peters_t_asc, peters_a_asc)
            jf = np.interp(t_f_arr, peters_t_asc, peters_j_grid)
            return np.maximum((a_f ** (-3.0 * k)) * (jm - jf), 1e-12)

        t_f_latest = tm_i - t_min
        t_f_earliest_mass = tm_i - t_upper_d[idx]
        t_f_window_start = tm_i - t_window[idx]

        i_min = _ik(t_f_latest)
        i_mass = _ik(t_f_earliest_mass)
        i_win = _ik(t_f_window_start)
        denom = np.log(np.maximum(i_win / i_min, 1.0 + 1e-12))
        numer = np.log(np.maximum(i_mass / i_min, 1.0))
        p[idx] = np.clip(numer / denom, 0.0, 1.0)
        return p

    raise ValueError(f"Unknown delay_model: {delay_model}")


def _prepare_peters_grid(lookup: dict[str, np.ndarray], k: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute ascending cosmic-time cumulative integral J_k(t) = int a(t')^(3k) dt'."""
    t_asc = lookup["age_grid"][::-1]
    a_asc = lookup["a_grid"][::-1]
    j_grid = np.concatenate([[0.0], cumulative_trapezoid(a_asc ** (3.0 * k), t_asc)])
    return t_asc, a_asc, j_grid


def evaluate_ccbh_survival_suite(
    df: pd.DataFrame,
    cosmo,
    k: float = 3.0,
    m_th: float = 2.0,
    t_min: float = 0.05,
    t_max: float = 13.0,
    z_max: float = 10.0,
    delay_model: str = "log_uniform",
    mass_col: str = "m2",
    n_mc: int = 300,
    seed: int = 123,
    corr_mode: str = "dl_anticorr",
) -> dict:
    """
    Compute median and Monte Carlo uncertainty for total GWTC survival probability
    under cosmology `cosmo` and mass coupling k.

    corr_mode='dl_anticorr': draws luminosity distance d_L^{(r)} with full split-normal
      posterior error, recomputes z^{(r)}, and draws remaining independent detector-frame
      waveform mass uncertainty (conservative physical correlation).
    corr_mode='uncorr_msrc': draws reported m_src and d_L independently.
    """
    proj = reproject_catalog_to_cosmology(df, cosmo)
    lookup = proj["lookup"]
    t_asc, a_asc, j_grid = _prepare_peters_grid(lookup, k) if delay_model == "peters_gw" else (None, None, None)

    m_src_med = proj["m2_src"] if mass_col == "m2" else proj["m1_src"]
    p_med = _compute_p_survival_vectorized(
        proj["z_m"],
        proj["t_m_gyr"],
        m_src_med,
        lookup,
        k=k,
        m_th=m_th,
        t_min=t_min,
        t_max=t_max,
        z_max=z_max,
        delay_model=delay_model,
        peters_j_grid=j_grid,
        peters_t_asc=t_asc,
        peters_a_asc=a_asc,
    )

    with np.errstate(divide="ignore"):
        log10_p_med = float(np.sum(np.log10(np.maximum(p_med, 1e-300))))

    order = np.argsort(p_med)
    weakest = []
    for idx in order[:10]:
        weakest.append(
            {
                "event": str(df.loc[idx, "commonName"]),
                "catalog": str(df.loc[idx, "catalog.shortName"]),
                "z_m": round(float(proj["z_m"][idx]), 4),
                "m1_src": round(float(proj["m1_src"][idx]), 2),
                "m2_src": round(float(proj["m2_src"][idx]), 2),
                "p_j": round(float(p_med[idx]), 5),
            }
        )

    # Monte Carlo asymmetric posterior propagation
    rng = np.random.default_rng(seed)
    dl_med = df["luminosity_distance"].to_numpy(dtype=float)
    dl_slo = df["luminosity_distance_sig_lo"].to_numpy(dtype=float)
    dl_shi = df["luminosity_distance_sig_hi"].to_numpy(dtype=float)
    dl_draws = _split_normal_draws(dl_med, dl_slo, dl_shi, n_mc, rng, floor=5.0)

    src_col_name = "mass_2_source" if mass_col == "m2" else "mass_1_source"
    m_slo = df[f"{src_col_name}_sig_lo"].to_numpy(dtype=float)
    m_shi = df[f"{src_col_name}_sig_hi"].to_numpy(dtype=float)

    # Estimate relative detector-frame vs redshift uncertainty so dL anti-correlation is realistic
    z_slo_rel = df["redshift_lower"].abs().to_numpy(dtype=float) / Z90_ONE_SIDED / (1.0 + df["z_fid_exact"].to_numpy(dtype=float))
    z_shi_rel = df["redshift_upper"].abs().to_numpy(dtype=float) / Z90_ONE_SIDED / (1.0 + df["z_fid_exact"].to_numpy(dtype=float))
    m_slo_rel = m_slo / np.maximum(m_src_med, 1.0)
    m_shi_rel = m_shi / np.maximum(m_src_med, 1.0)
    det_slo_rel = np.sqrt(np.maximum(m_slo_rel ** 2 - z_slo_rel ** 2, (0.35 * m_slo_rel) ** 2))
    det_shi_rel = np.sqrt(np.maximum(m_shi_rel ** 2 - z_shi_rel ** 2, (0.35 * m_shi_rel) ** 2))

    m_det_med = proj["m2_det"] if mass_col == "m2" else proj["m1_det"]
    if corr_mode == "dl_anticorr":
        m_det_draws = _split_normal_draws(m_det_med, m_det_med * det_slo_rel, m_det_med * det_shi_rel, n_mc, rng, floor=1.0)
    else:
        m_src_draws_uncorr = _split_normal_draws(m_src_med, m_slo, m_shi, n_mc, rng, floor=1.0)

    mc_log10_p = np.empty(n_mc, dtype=float)
    mc_n_zero = np.empty(n_mc, dtype=int)
    for r in range(n_mc):
        z_r = np.interp(dl_draws[r], lookup["dl_grid"], lookup["z_grid"])
        t_r = np.interp(z_r, lookup["z_grid"], lookup["age_grid"])
        if corr_mode == "dl_anticorr":
            m_r = m_det_draws[r] / (1.0 + z_r)
        else:
            m_r = m_src_draws_uncorr[r]
        pr = _compute_p_survival_vectorized(
            z_r,
            t_r,
            m_r,
            lookup,
            k=k,
            m_th=m_th,
            t_min=t_min,
            t_max=t_max,
            z_max=z_max,
            delay_model=delay_model,
            peters_j_grid=j_grid,
            peters_t_asc=t_asc,
            peters_a_asc=a_asc,
        )
        mc_n_zero[r] = int(np.sum(pr <= 0.0))
        mc_log10_p[r] = float(np.sum(np.log10(np.maximum(pr, 1e-300))))

    q05, q16, q50, q84, q95 = np.percentile(mc_log10_p, [5, 16, 50, 84, 95])
    # Convert log likelihood ratio ln(P) to effective chi2 penalty = -2 ln(P) = -2 * ln(10) * log10_P
    chi2_equiv_mc_med = float(-2.0 * np.log(10.0) * q50)
    sigma_equiv_med = float(np.sqrt(max(-2.0 * np.log(10.0) * log10_p_med, 0.0)))
    sigma_equiv_mc_optimistic_95 = float(np.sqrt(max(-2.0 * np.log(10.0) * q95, 0.0)))

    return {
        "n_events": int(len(df)),
        "k": float(k),
        "m_th": float(m_th),
        "mass_col": mass_col,
        "delay_model": delay_model,
        "t_min": float(t_min),
        "t_max": float(t_max),
        "z_max": float(z_max),
        "log10_P_median_point": round(log10_p_med, 3),
        "n_zero_median_point": int(np.sum(p_med <= 0.0)),
        "n_lt_0p5_median_point": int(np.sum(p_med < 0.5)),
        "n_lt_0p9_median_point": int(np.sum(p_med < 0.9)),
        "min_pj_median_point": round(float(np.min(p_med)), 5),
        "mean_pj_median_point": round(float(np.mean(p_med)), 5),
        "sigma_equiv_median_point": round(sigma_equiv_med, 2),
        "mc_log10_P_q05_q16_q50_q84_q95": [round(float(v), 3) for v in (q05, q16, q50, q84, q95)],
        "mc_chi2_equiv_q50": round(chi2_equiv_mc_med, 2),
        "mc_sigma_equiv_95opt": round(sigma_equiv_mc_optimistic_95, 2),
        "mc_n_zero_median": float(np.median(mc_n_zero)),
        "weakest_10_events": weakest,
        "p_med_array": p_med,
        "z_m_array": proj["z_m"],
        "m1_src_array": proj["m1_src"],
        "m2_src_array": proj["m2_src"],
    }


def scan_k_and_mth_grid(
    df: pd.DataFrame,
    cosmo,
    k_grid: np.ndarray,
    m_th_grid: np.ndarray,
    mass_col: str = "m2",
    t_min: float = 0.05,
    t_max: float = 13.0,
    z_max: float = 10.0,
    n_mc: int = 80,
) -> dict:
    """Scan 2D parameter grid (k, m_th) for multi-messenger GWTC exclusion contours."""
    proj = reproject_catalog_to_cosmology(df, cosmo)
    lookup = proj["lookup"]
    m_src_med = proj["m2_src"] if mass_col == "m2" else proj["m1_src"]

    # Draw n_mc realizations once so contours are smooth across k and m_th
    rng = np.random.default_rng(777)
    dl_draws = _split_normal_draws(
        df["luminosity_distance"].to_numpy(dtype=float),
        df["luminosity_distance_sig_lo"].to_numpy(dtype=float),
        df["luminosity_distance_sig_hi"].to_numpy(dtype=float),
        n_mc,
        rng,
        floor=5.0,
    )
    src_col_name = "mass_2_source" if mass_col == "m2" else "mass_1_source"
    m_slo = df[f"{src_col_name}_sig_lo"].to_numpy(dtype=float)
    m_shi = df[f"{src_col_name}_sig_hi"].to_numpy(dtype=float)
    z_slo_rel = df["redshift_lower"].abs().to_numpy(dtype=float) / Z90_ONE_SIDED / (1.0 + df["z_fid_exact"].to_numpy(dtype=float))
    z_shi_rel = df["redshift_upper"].abs().to_numpy(dtype=float) / Z90_ONE_SIDED / (1.0 + df["z_fid_exact"].to_numpy(dtype=float))
    m_slo_rel = m_slo / np.maximum(m_src_med, 1.0)
    m_shi_rel = m_shi / np.maximum(m_src_med, 1.0)
    det_slo_rel = np.sqrt(np.maximum(m_slo_rel ** 2 - z_slo_rel ** 2, (0.35 * m_slo_rel) ** 2))
    det_shi_rel = np.sqrt(np.maximum(m_shi_rel ** 2 - z_shi_rel ** 2, (0.35 * m_shi_rel) ** 2))
    m_det_med = proj["m2_det"] if mass_col == "m2" else proj["m1_det"]
    m_det_draws = _split_normal_draws(m_det_med, m_det_med * det_slo_rel, m_det_med * det_shi_rel, n_mc, rng, floor=1.0)

    z_r_list = []
    t_r_list = []
    m_r_list = []
    for r in range(n_mc):
        zr = np.interp(dl_draws[r], lookup["dl_grid"], lookup["z_grid"])
        tr = np.interp(zr, lookup["z_grid"], lookup["age_grid"])
        mr = m_det_draws[r] / (1.0 + zr)
        z_r_list.append(zr)
        t_r_list.append(tr)
        m_r_list.append(mr)

    log10_p_med_grid = np.empty((len(k_grid), len(m_th_grid)), dtype=float)
    log10_p_mc95_grid = np.empty((len(k_grid), len(m_th_grid)), dtype=float)

    for ik, k_val in enumerate(k_grid):
        for im, m_val in enumerate(m_th_grid):
            p_m = _compute_p_survival_vectorized(
                proj["z_m"], proj["t_m_gyr"], m_src_med, lookup, k=float(k_val), m_th=float(m_val),
                t_min=t_min, t_max=t_max, z_max=z_max, delay_model="log_uniform"
            )
            log10_p_med_grid[ik, im] = float(np.sum(np.log10(np.maximum(p_m, 1e-300))))

            mc_vals = np.empty(n_mc, dtype=float)
            for r in range(n_mc):
                pr = _compute_p_survival_vectorized(
                    z_r_list[r], t_r_list[r], m_r_list[r], lookup, k=float(k_val), m_th=float(m_val),
                    t_min=t_min, t_max=t_max, z_max=z_max, delay_model="log_uniform"
                )
                mc_vals[r] = float(np.sum(np.log10(np.maximum(pr, 1e-300))))
            log10_p_mc95_grid[ik, im] = float(np.percentile(mc_vals, 95))

    return {
        "k_grid": k_grid.tolist(),
        "m_th_grid": m_th_grid.tolist(),
        "log10_p_med_grid": log10_p_med_grid.tolist(),
        "log10_p_mc95_grid": log10_p_mc95_grid.tolist(),
    }


def evaluate_plpp_peak_evolution(
    df: pd.DataFrame,
    cosmo,
    k: float = 3.0,
    z_max: float = 10.0,
    t_min: float = 0.05,
    t_max: float = 13.0,
) -> dict:
    """
    Back-evolve all observed primary BBH masses m_1 under M ∝ a^k using log-uniform delay times
    to inspect:
      1) Expected birth mass distribution across the catalog,
      2) Fraction of observed m1 >= 25 M_sun events (which define LVK's ~34 M_sun PPISN bump)
         whose inferred birth mass drops below 20 M_sun (breaking a narrow astrophysical bump!).
    """
    proj = reproject_catalog_to_cosmology(df, cosmo)
    lookup = proj["lookup"]
    z_grid = lookup["z_grid"]
    age_grid = lookup["age_grid"]
    t_zmax = float(np.interp(z_max, z_grid, age_grid))

    rng = np.random.default_rng(404)
    n_td = 200
    n_ev = len(df)
    m1 = proj["m1_src"]
    z_m = proj["z_m"]
    t_m = proj["t_m_gyr"]

    # Draw t_d log-uniformly on [t_min, min(t_m - t_zmax, t_max)] per event
    t_win = np.maximum(np.minimum(t_m - t_zmax, t_max), t_min * 1.01)
    u = rng.uniform(0.0, 1.0, size=(n_ev, n_td))
    td = t_min * ((t_win[:, None] / t_min) ** u)
    t_f = t_m[:, None] - td
    # Age -> redshift via descending lookup
    t_asc = age_grid[::-1]
    z_desc = z_grid[::-1]
    z_f = np.interp(t_f, t_asc, z_desc)
    m_birth = m1[:, None] * (((1.0 + z_m[:, None]) / (1.0 + z_f)) ** k)

    peak_mask = (m1 >= 28.0) & (m1 <= 42.0)
    mb_peak_band = m_birth[peak_mask]

    return {
        "n_events": n_ev,
        "k": float(k),
        "median_obs_m1": round(float(np.median(m1)), 2),
        "median_birth_m1": round(float(np.median(m_birth)), 2),
        "frac_birth_lt_2M": round(float(np.mean(m_birth < 2.0)), 4),
        "frac_birth_lt_3M": round(float(np.mean(m_birth < 3.0)), 4),
        "n_in_ppisn_band_28_42": int(np.sum(peak_mask)),
        "ppisn_band_birth_median": round(float(np.median(mb_peak_band)), 2),
        "ppisn_band_birth_q16_q84": [round(float(x), 2) for x in np.percentile(mb_peak_band, [16, 84])],
        "ppisn_band_frac_shifted_lt_20M": round(float(np.mean(mb_peak_band < 20.0)), 4),
    }


def analyze_spin_redshift_correlation(df: pd.DataFrame, cosmo, seed: int = 99) -> dict:
    """
    Test spin-dilution or hierarchical merger growth: chi_eff vs merger redshift z_m and m1_src
    across BBHs with non-null chi_eff.
    """
    mask = df["chi_eff"].notna().to_numpy()
    df_sub = df[mask].copy().reset_index(drop=True)
    proj = reproject_catalog_to_cosmology(df_sub, cosmo)
    z_m = proj["z_m"]
    m1 = proj["m1_src"]
    chi_eff = df_sub["chi_eff"].to_numpy(dtype=float)

    pr_z = pearsonr(z_m, chi_eff)
    sr_z = spearmanr(z_m, chi_eff)
    pr_m = pearsonr(np.log10(m1), chi_eff)
    sr_m = spearmanr(np.log10(m1), chi_eff)

    # OLS slope & bootstrap 68% CI accounting for chi_eff & z scatter
    slope_obs, intercept_obs = np.polyfit(z_m, chi_eff, 1)
    rng = np.random.default_rng(seed)
    n_boot = 500
    slopes = np.empty(n_boot, dtype=float)
    n = len(z_m)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        slopes[b], _ = np.polyfit(z_m[idx], chi_eff[idx], 1)
    s16, s50, s84 = np.percentile(slopes, [16, 50, 84])

    lo_z = z_m < 0.25
    hi_z = z_m > 0.45
    return {
        "n_bbh_with_chi_eff": int(n),
        "mean_chi_eff": round(float(np.mean(chi_eff)), 4),
        "std_chi_eff": round(float(np.std(chi_eff)), 4),
        "pearson_r_z": round(float(pr_z.statistic), 4),
        "pearson_p_z": float(pr_z.pvalue),
        "spearman_rho_z": round(float(sr_z.statistic), 4),
        "spearman_p_z": float(sr_z.pvalue),
        "ols_slope_dchi_dz": round(float(slope_obs), 4),
        "ols_slope_boot_68": [round(float(s16), 4), round(float(s50), 4), round(float(s84), 4)],
        "pearson_r_logm1": round(float(pr_m.statistic), 4),
        "spearman_rho_logm1": round(float(sr_m.statistic), 4),
        "mean_chi_eff_z_lt_0p25": round(float(np.mean(chi_eff[lo_z])), 4),
        "mean_chi_eff_z_gt_0p45": round(float(np.mean(chi_eff[hi_z])), 4),
    }


def evaluate_mixture_fraction_limit(
    df: pd.DataFrame,
    cosmo,
    k: float = 3.0,
    m_th: float = 2.0,
    mass_col: str = "m2",
    delay_model: str = "log_uniform",
) -> dict:
    """
    Bound the coupled fraction f_ccbh in [0, 1] for a two-channel mixture of
    cosmologically coupled BHs (probability p_j) and standard uncoupled BHs (probability 1).
    """
    proj = reproject_catalog_to_cosmology(df, cosmo)
    lookup = proj["lookup"]
    t_asc, a_asc, j_grid = _prepare_peters_grid(lookup, k) if delay_model == "peters_gw" else (None, None, None)
    m_src = proj["m2_src"] if mass_col == "m2" else proj["m1_src"]
    pj = _compute_p_survival_vectorized(
        proj["z_m"], proj["t_m_gyr"], m_src, lookup, k=k, m_th=m_th,
        delay_model=delay_model, peters_j_grid=j_grid, peters_t_asc=t_asc, peters_a_asc=a_asc
    )
    f_grid = np.linspace(0.0, 1.0, 2001)
    # logL(f) = sum_j log((1 - f) * 1.0 + f * pj)
    log_l = np.sum(np.log(np.maximum(1.0 - f_grid[:, None] + f_grid[:, None] * pj[None, :], 1e-300)), axis=1)
    # Uniform prior on f in [0, 1] -> normalized cumulative posterior
    post = np.exp(log_l - np.max(log_l))
    cdf = np.concatenate([[0.0], cumulative_trapezoid(post, f_grid)])
    cdf /= cdf[-1]
    return {
        "k": float(k),
        "m_th": float(m_th),
        "mass_col": mass_col,
        "delay_model": delay_model,
        "f_ccbh_68_upper": round(float(np.interp(0.68, cdf, f_grid)), 4),
        "f_ccbh_95_upper": round(float(np.interp(0.95, cdf, f_grid)), 4),
        "f_ccbh_999_upper": round(float(np.interp(0.999, cdf, f_grid)), 4),
        "log10_P_at_f1": round(float(log_l[-1] / np.log(10.0)), 3),
    }


if __name__ == "__main__":
    from src.ccbh import solve_ccbh_history

    df_259 = load_gwtc_bbh_catalog(far_lt_1yr_only=True)
    df_273 = load_gwtc_bbh_catalog(far_lt_1yr_only=False)
    print(f"Loaded {len(df_259)} uniform FAR<1/yr BBHs (and {len(df_273)} total).")
    print("Max |z_fid_exact - round_redshift|:", float(np.max(np.abs(df_259["z_fid_exact"] - df_259["redshift"]))))

    ccbh_tr = solve_ccbh_history("Trinca24", 0.1185, 0.0224, 1.30, k=3.0)
    res_m2 = evaluate_ccbh_survival_suite(df_259, ccbh_tr, k=3.0, m_th=2.0, mass_col="m2", n_mc=150)
    res_sfrd = evaluate_ccbh_survival_suite(df_259, ccbh_tr, k=3.0, m_th=2.0, mass_col="m2", delay_model="sfrd_trinca_log_uniform", n_mc=100)
    res_m1 = evaluate_ccbh_survival_suite(df_259, ccbh_tr, k=3.0, m_th=2.0, mass_col="m1", n_mc=150)
    res_pet = evaluate_ccbh_survival_suite(df_259, ccbh_tr, k=3.0, m_th=2.0, mass_col="m2", delay_model="peters_gw", n_mc=100)
    print("GWTC-259 m2 log_uniform k=3:", {k: res_m2[k] for k in ["log10_P_median_point", "mc_log10_P_q05_q16_q50_q84_q95", "sigma_equiv_median_point"]})
    print("GWTC-259 m2 SFRD+logU   k=3:", {k: res_sfrd[k] for k in ["log10_P_median_point", "mc_log10_P_q05_q16_q50_q84_q95", "sigma_equiv_median_point"]})
    print("GWTC-259 m1 log_uniform k=3:", {k: res_m1[k] for k in ["log10_P_median_point", "mc_log10_P_q05_q16_q50_q84_q95", "sigma_equiv_median_point"]})
    print("GWTC-259 m2 peters_gw k=3:  ", {k: res_pet[k] for k in ["log10_P_median_point", "mc_log10_P_q05_q16_q50_q84_q95", "sigma_equiv_median_point"]})
    print("Mixture limit (m2, log_uni):", evaluate_mixture_fraction_limit(df_259, ccbh_tr, k=3.0))
    print("Spin correlation:", analyze_spin_redshift_correlation(df_259, ccbh_tr))
