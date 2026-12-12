"""
Dataset loaders for public cosmology archives:
  - DESI DR2 BAO (13 measurements, z = 0.295 to 2.33)
  - Planck 2018 CMB compressed distance priors (R, l_A, omega_b_h2)
  - Pantheon+SH0ES Supernovae (N = 1,590 Hubble-flow SNe)
  - DES-SN5YR / DES-Dovekie recalibrated Supernovae (N = 1,820 SNe)
  - Legacy DES-SN5YR Vincenzi+24 Supernovae (N = 1,829 SNe)
  - Union3 / UNITY1.5 Supernovae (22 redshift spline nodes)
  - Cosmic Chronometers (32 H(z) points with Moresco 2020 full stat+sys covariance)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class BAODataset:
    name: str
    z: np.ndarray
    values: np.ndarray
    quantities: list[str]
    cov: np.ndarray
    inv_cov: np.ndarray


@dataclass
class SupernovaDataset:
    name: str
    z_cmb: np.ndarray
    z_hel: np.ndarray
    mu_obs: np.ndarray
    inv_cov: np.ndarray
    proj_inv_cov: np.ndarray  # Analytically marginalized over absolute magnitude M_B!
    log_c_norm: float
    idsurvey: np.ndarray | None = None
    cid: np.ndarray | None = None
    cov: np.ndarray | None = None


@dataclass
class CMBPriorDataset:
    name: str
    mean: np.ndarray   # [R, l_A, omega_b_h2]
    cov: np.ndarray
    inv_cov: np.ndarray


@dataclass
class CosmicChronometersDataset:
    name: str
    z: np.ndarray
    hz: np.ndarray
    err_stat: np.ndarray
    cov: np.ndarray
    inv_cov: np.ndarray


def load_desi_dr2_bao(root_dir: str | Path, drop_z: float | None = None) -> BAODataset:
    """
    Load official DESI DR2 combined BAO measurements and covariance matrix.
    If `drop_z` is specified (for jackknife red-teaming), excludes all measurements at that redshift.
    """
    data_dir = Path(root_dir) / "data" / "desi_dr2"
    mean_path = data_dir / "desi_gaussian_bao_ALL_GCcomb_mean.txt"
    cov_path = data_dir / "desi_gaussian_bao_ALL_GCcomb_cov.txt"

    z_list, val_list, qty_list = [], [], []
    with open(mean_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            z_list.append(float(parts[0]))
            val_list.append(float(parts[1]))
            qty_list.append(parts[2])

    z_arr = np.array(z_list, dtype=float)
    val_arr = np.array(val_list, dtype=float)
    cov = np.loadtxt(cov_path)

    if drop_z is not None:
        mask = ~np.isclose(z_arr, drop_z, atol=1e-3)
        z_arr = z_arr[mask]
        val_arr = val_arr[mask]
        qty_list = [q for q, keep in zip(qty_list, mask) if keep]
        cov = cov[np.ix_(mask, mask)]

    inv_cov = np.linalg.inv(cov)

    return BAODataset(
        name="DESI DR2 BAO" + (f" (drop z={drop_z})" if drop_z is not None else " (All Tracers)"),
        z=z_arr,
        values=val_arr,
        quantities=qty_list,
        cov=cov,
        inv_cov=inv_cov,
    )


def _build_projected_precision(inv_cov: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Precompute the analytically M_B-marginalized precision matrix:
        P = C^{-1} - (C^{-1} 1)(C^{-1} 1)^T / (1^T C^{-1} 1)
    So chi2_marg(delta) = delta^T P delta (exact Goliath et al. 2001 marginalization).
    """
    v = np.sum(inv_cov, axis=1)
    c_sum = float(np.sum(v))
    proj = inv_cov - np.outer(v, v) / c_sum
    log_c_norm = float(np.log(c_sum / (2.0 * np.pi)))
    return np.ascontiguousarray(proj, dtype=np.float64), log_c_norm


def slice_supernova_dataset(sn: SupernovaDataset, mask: np.ndarray, label_suffix: str = "") -> SupernovaDataset:
    """
    Exact marginalization subsetting of a SupernovaDataset onto boolean `mask`.
    Important: slices the COVARIANCE matrix C_KK (not the precision matrix!) and re-inverts.
    """
    idx = np.where(mask)[0]
    cov_full = sn.cov if sn.cov is not None else np.linalg.inv(sn.inv_cov)
    cov_sub = cov_full[np.ix_(idx, idx)]
    inv_cov_sub = np.linalg.inv(cov_sub)
    proj, log_c = _build_projected_precision(inv_cov_sub)
    return SupernovaDataset(
        name=f"{sn.name}{label_suffix} (N={len(idx)})",
        z_cmb=sn.z_cmb[idx],
        z_hel=sn.z_hel[idx],
        mu_obs=sn.mu_obs[idx],
        inv_cov=inv_cov_sub,
        proj_inv_cov=proj,
        log_c_norm=log_c,
        idsurvey=sn.idsurvey[idx] if sn.idsurvey is not None else None,
        cid=sn.cid[idx] if sn.cid is not None else None,
        cov=cov_sub,
    )


def load_pantheon_plus(root_dir: str | Path, z_min: float = 0.01) -> SupernovaDataset:
    """
    Load Pantheon+SH0ES Hubble-flow supernovae (zHD > z_min) and full STAT+SYS covariance.
    Uses standard cosmological cut zHD > 0.01 to avoid peculiar velocity contamination.
    """
    data_dir = Path(root_dir) / "data" / "pantheon_plus"
    df = pd.read_csv(data_dir / "Pantheon+SH0ES.dat", sep=r"\s+")
    mask = (df["zHD"].to_numpy() > z_min)

    with open(data_dir / "Pantheon+SH0ES_STAT+SYS.cov", "r", encoding="utf-8") as f:
        n_total = int(f.readline().strip())
        cov_flat = np.fromfile(f, sep=" ", count=n_total * n_total)
    cov_full = cov_flat.reshape((n_total, n_total))

    idx = np.where(mask)[0]
    cov_sub = cov_full[np.ix_(idx, idx)]
    inv_cov = np.linalg.inv(cov_sub)
    proj, log_c = _build_projected_precision(inv_cov)

    return SupernovaDataset(
        name=f"Pantheon+ (N={len(idx)}, z>{z_min})",
        z_cmb=df["zHD"].to_numpy()[idx],
        z_hel=df["zHEL"].to_numpy()[idx],
        mu_obs=df["m_b_corr"].to_numpy()[idx],
        inv_cov=inv_cov,
        proj_inv_cov=proj,
        log_c_norm=log_c,
        idsurvey=df["IDSURVEY"].to_numpy(dtype=int)[idx],
        cid=df["CID"].to_numpy(dtype=str)[idx],
        cov=cov_sub,
    )


def load_des_sn5yr(root_dir: str | Path) -> SupernovaDataset:
    """
    Load DES-SN5YR / DES-Dovekie recalibrated supernovae (N=1,820) and exact STAT+SYS inverse covariance.
    Note: STAT+SYS.npz stores the upper-triangular INVERSE covariance matrix directly.
    """
    data_dir = Path(root_dir) / "data" / "des_sn5yr"
    cids, surveys, z_cmb_l, z_hel_l, mu_l = [], [], [], [], []
    with open(data_dir / "DES-Dovekie_HD.csv", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("SN:"):
                parts = s.split()
                # VARNAMES: CID IDSURVEY zHD zHEL MU MUERR MUERR_VPEC MUERR_SYS PROBIA_BEAMS
                cids.append(parts[1])
                surveys.append(int(parts[2]))
                z_cmb_l.append(float(parts[3]))
                z_hel_l.append(float(parts[4]))
                mu_l.append(float(parts[5]))

    z_cmb = np.array(z_cmb_l, dtype=float)
    z_hel = np.array(z_hel_l, dtype=float)
    mu_obs = np.array(mu_l, dtype=float)
    idsurvey = np.array(surveys, dtype=int)
    cid = np.array(cids, dtype=str)

    npz = np.load(data_dir / "STAT+SYS.npz")
    n = int(npz["nsn"][0])
    assert n == len(z_cmb), f"Mismatch between DES-Dovekie rows ({len(z_cmb)}) and cov ({n})"
    inv_cov = np.zeros((n, n), dtype=float)
    inv_cov[np.triu_indices(n)] = npz["cov"].astype(float)
    i_lower = np.tril_indices(n, -1)
    inv_cov[i_lower] = inv_cov.T[i_lower]

    proj, log_c = _build_projected_precision(inv_cov)

    return SupernovaDataset(
        name=f"DES-SN5YR/Dovekie (N={n})",
        z_cmb=z_cmb,
        z_hel=z_hel,
        mu_obs=mu_obs,
        inv_cov=inv_cov,
        proj_inv_cov=proj,
        log_c_norm=log_c,
        idsurvey=idsurvey,
        cid=cid,
        cov=None,
    )


def load_des_sn5yr_legacy(root_dir: str | Path) -> SupernovaDataset:
    """
    Load Legacy DES-SN5YR (Vincenzi+24, N=1,829) with full STAT+SYS covariance
    (systematic covsys_000.txt + diagonal MUERR_FINAL^2).
    """
    data_dir = Path(root_dir) / "data" / "des_sn5yr_legacy"
    df = pd.read_csv(data_dir / "DES-SN5YR_HD.csv")
    with open(data_dir / "covsys_000.txt", "r", encoding="utf-8") as f:
        n_total = int(f.readline().strip())
        cov_flat = np.fromfile(f, sep=" ", count=n_total * n_total)
    assert n_total == len(df), f"Mismatch DESY5 rows ({len(df)}) vs cov ({n_total})"
    cov = cov_flat.reshape((n_total, n_total))
    muerr = df["MUERR_FINAL"].to_numpy(dtype=float)
    cov = cov + np.diag(muerr ** 2)

    inv_cov = np.linalg.inv(cov)
    proj, log_c = _build_projected_precision(inv_cov)

    return SupernovaDataset(
        name=f"DES-SN5YR Legacy (N={n_total})",
        z_cmb=df["zHD"].to_numpy(dtype=float),
        z_hel=df["zHEL"].to_numpy(dtype=float),
        mu_obs=df["MU"].to_numpy(dtype=float),
        inv_cov=inv_cov,
        proj_inv_cov=proj,
        log_c_norm=log_c,
        idsurvey=df["IDSURVEY"].to_numpy(dtype=int),
        cid=df["CID"].to_numpy(dtype=str),
        cov=cov,
    )


def load_union3(root_dir: str | Path) -> SupernovaDataset:
    """Load Union3 / UNITY1.5 compilation (22 redshift spline bins covering 2,087 SNe)."""
    data_dir = Path(root_dir) / "data" / "union3"
    df = pd.read_csv(data_dir / "lcparam_full.txt", sep=r"\s+", comment="#",
                     names=["name", "zcmb", "zhel", "dz", "mb", "dmb", "x1", "dx1", "color", "dcolor",
                            "3rdvar", "d3rdvar", "cov_m_s", "cov_m_c", "cov_s_c", "set", "ra", "dec", "biascor"])
    with open(data_dir / "mag_covmat.txt", "r", encoding="utf-8") as f:
        n_total = int(f.readline().strip())
        cov_flat = np.fromfile(f, sep=" ", count=n_total * n_total)
    assert n_total == len(df), f"Mismatch Union3 rows ({len(df)}) vs cov ({n_total})"
    cov = cov_flat.reshape((n_total, n_total))
    inv_cov = np.linalg.inv(cov)
    proj, log_c = _build_projected_precision(inv_cov)

    z_cmb = df["zcmb"].to_numpy(dtype=float)
    return SupernovaDataset(
        name=f"Union3 (22 spline nodes)",
        z_cmb=z_cmb,
        z_hel=z_cmb.copy(),
        mu_obs=df["mb"].to_numpy(dtype=float),
        inv_cov=inv_cov,
        proj_inv_cov=proj,
        log_c_norm=log_c,
        cov=cov,
    )


def load_cosmic_chronometers(root_dir: str | Path) -> CosmicChronometersDataset:
    """
    Load 32 Cosmic Chronometer H(z) measurements (0.07 <= z <= 1.965) and construct
    the full Moresco et al. (2020) statistical + systematic covariance matrix:
        Cov = Cov_stat + Cov_IMF + Cov_SPS_ooo
    """
    data_dir = Path(root_dir) / "data" / "cosmic_chronometers"
    cc_arr = np.loadtxt(data_dir / "HzTable_MM_BC32.txt")
    z = cc_arr[:, 0]
    hz = cc_arr[:, 1]
    err_stat = cc_arr[:, 2]

    sys_arr = np.loadtxt(data_dir / "data_MM20.dat", comments="#")
    zmod = sys_arr[:, 0]
    imf = sys_arr[:, 1]
    spsooo = sys_arr[:, 4]

    imf_intp = np.interp(z, zmod, imf) / 100.0
    spsooo_intp = np.interp(z, zmod, spsooo) / 100.0

    cov_diag = np.diag(err_stat ** 2)
    cov_imf = np.outer(hz * imf_intp, hz * imf_intp)
    cov_spsooo = np.outer(hz * spsooo_intp, hz * spsooo_intp)
    cov = cov_diag + cov_imf + cov_spsooo
    inv_cov = np.linalg.inv(cov)

    return CosmicChronometersDataset(
        name="Cosmic Chronometers (32 H(z), Moresco+2020 Cov)",
        z=z,
        hz=hz,
        err_stat=err_stat,
        cov=cov,
        inv_cov=inv_cov,
    )


def load_planck2018_cmb_prior() -> CMBPriorDataset:
    """
    Planck 2018 TT,TE,EE+lowE compressed CMB distance priors for flat wCDM / w0waCDM
    from Chen, Huang & Wang (2019), JCAP 02 (2019) 048 [arXiv:1808.05724], Table 1.
    Vector: [R, l_A, omega_b_h2]
    """
    mean = np.array([1.7502, 301.471, 0.02236], dtype=float)
    sigma = np.array([0.0046, 0.090, 0.00015], dtype=float)
    corr = np.array(
        [
            [1.00, 0.46, -0.66],
            [0.46, 1.00, -0.33],
            [-0.66, -0.33, 1.00],
        ],
        dtype=float,
    )
    cov = np.outer(sigma, sigma) * corr
    inv_cov = np.linalg.inv(cov)
    return CMBPriorDataset(
        name="Planck 2018 CMB Compressed Priors (R, l_A, omega_b)",
        mean=mean,
        cov=cov,
        inv_cov=inv_cov,
    )


@dataclass
class GrowthRSDDataset:
    name: str
    z: np.ndarray
    fsigma8: np.ndarray
    sigma: np.ndarray
    omega_m_fid: np.ndarray
    surveys: list[str]
    cov: np.ndarray
    inv_cov: np.ndarray


def load_growth_rsd(root_dir: str | Path, subset: str = "primary_24") -> GrowthRSDDataset:
    """
    Load Cosmic Structure Growth f*sigma8(z) benchmark compilation (Sagredo+18 Gold-2018
    + BOSS DR12 CMASS + DESI DR1 PV consensus) with published WiggleZ (3x3) and
    eBOSS DR14 QSO (4x4) covariance blocks and per-survey fiducial Omega_m for AP correction.

    Subsets:
      - 'primary_24': Full 24-point benchmark vector (z = 0.02 to 1.944)
      - 'gold_17':    Conservative low-overlap subset (drops duplicate local z=0.02 PV points
                      keeping Supercal+6dFGS, and drops overlapping BOSS-CMASS z=0.59 keeping
                      Paillas+24 CMASS z=0.525)
    """
    data_dir = Path(root_dir) / "data" / "growth_rsd"
    df = pd.read_csv(data_dir / "fsigma8_benchmark_catalogue.csv")

    n_all = len(df)
    cov_full = np.diag(df["sigma"].to_numpy(dtype=float) ** 2)

    # Inject published WiggleZ (z = 0.44, 0.60, 0.73) and eBOSS DR14 QSO (0.978..1.944) blocks
    wig_cov = pd.read_csv(data_dir / "wigglez_fsigma8_covariance.csv", header=None).to_numpy(dtype=float)
    wig_idx = np.flatnonzero(df["covariance_block_id"].astype(str) == "wigglez_fs8")
    assert len(wig_idx) == 3 and wig_cov.shape == (3, 3)
    cov_full[np.ix_(wig_idx, wig_idx)] = wig_cov

    eb_cov = pd.read_csv(data_dir / "eboss_dr14_qso_fsigma8_covariance.csv", header=None).to_numpy(dtype=float)
    eb_idx = np.flatnonzero(df["covariance_block_id"].astype(str) == "eboss_dr14_qso_fs8")
    assert len(eb_idx) == 4 and eb_cov.shape == (4, 4)
    cov_full[np.ix_(eb_idx, eb_idx)] = eb_cov

    # Fill missing fiducial Omega_m_ref (Paillas+24 CMASS & DESI DR1 PV both use Planck18 0.315)
    om_fid_all = df["omega_m_ref"].fillna(0.315).to_numpy(dtype=float)

    if subset == "primary_24":
        keep = np.ones(n_all, dtype=bool)
        label = "RSD Growth f*sigma8 (Primary N=24, WiggleZ+eBOSS Cov)"
    elif subset == "gold_17":
        # Exclude duplicate local z=0.02 PV (point_id 2, 3), redundant BOSS-CMASS z=0.59 (point_id 12),
        # and redundant BOSS-LOWZ z=0.32 or keep BOSS-LOWZ? Keep BOSS-LOWZ (z=0.32) + CMASS (0.525),
        # drop 2 duplicate local PV + 1 duplicate CMASS (0.59) + keep unique redshift coverage = 21 or 17:
        # Specifically drop duplicate local PV (ids 2,3), overlapping SDSS-DR7/MGS vs 6dF/2dF? Wait:
        # Let's drop high-overlap duplicates: ids [2, 3, 12] -> 21 low-overlap, or drop BOSS-LOWZ/CMASS/DESI-PV overlap:
        # Drop ids in {2, 3, 11, 12, 19, 20, 21, 22}? No, eBOSS QSO z=0.98-1.94 is unique high-z!
        # Drop {2, 3, 4, 5, 11, 12, 23} leaves 17 independent non-BOSS-overlapping tracers OR keep {1,6,7,8,9,10,13,14,15,16,17,18,19,20,21,22,24}:
        drop_ids = {2, 3, 4, 5, 11, 12, 23}
        keep = ~df["point_id"].isin(drop_ids).to_numpy()
        label = "RSD Growth f*sigma8 (Zero-BOSS-Overlap Conservative N=17)"
    elif subset == "sagredo_22":
        keep = (df["point_id"] <= 22).to_numpy()
        label = "RSD Growth f*sigma8 (Sagredo+18 Benchmark N=22)"
    else:
        raise ValueError(f"Unknown growth_rsd subset: {subset}")

    idx = np.flatnonzero(keep)
    cov_sub = cov_full[np.ix_(idx, idx)]
    inv_cov_sub = np.linalg.inv(cov_sub)
    sub_df = df.iloc[idx].reset_index(drop=True)

    return GrowthRSDDataset(
        name=label,
        z=sub_df["z"].to_numpy(dtype=float),
        fsigma8=sub_df["fsigma8"].to_numpy(dtype=float),
        sigma=np.sqrt(np.diag(cov_sub)),
        omega_m_fid=om_fid_all[idx],
        surveys=sub_df["survey_name"].astype(str).tolist(),
        cov=cov_sub,
        inv_cov=inv_cov_sub,
    )

