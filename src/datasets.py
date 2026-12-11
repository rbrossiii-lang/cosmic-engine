"""Dataset loaders for public cosmology archives (DESI DR2, Pantheon+, DES-SN5YR/Dovekie, Planck 2018 CMB)."""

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


@dataclass
class CMBPriorDataset:
    name: str
    mean: np.ndarray   # [R, l_A, omega_b_h2]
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
        name=f"DESI DR2 BAO" + (f" (drop z={drop_z})" if drop_z is not None else " (All Tracers)"),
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
    return np.ascontiguousarray(proj, dtype=np.float32), log_c_norm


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
    )


def load_des_sn5yr(root_dir: str | Path) -> SupernovaDataset:
    """
    Load DES-SN5YR / DES-Dovekie supernovae (N=1,820) and exact STAT+SYS inverse covariance.
    Note: STAT+SYS.npz stores the upper-triangular INVERSE covariance matrix directly.
    """
    data_dir = Path(root_dir) / "data" / "des_sn5yr"
    rows = []
    with open(data_dir / "DES-Dovekie_HD.csv", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("SN:"):
                parts = s.split()
                # VARNAMES: CID IDSURVEY zHD zHEL MU MUERR MUERR_VPEC MUERR_SYS PROBIA_BEAMS
                rows.append((float(parts[3]), float(parts[4]), float(parts[5])))

    arr = np.array(rows, dtype=float)
    z_cmb = arr[:, 0]
    z_hel = arr[:, 1]
    mu_obs = arr[:, 2]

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
