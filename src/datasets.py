"""Dataset loaders for public cosmology archives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class BAODataset:
    name: str
    z: np.ndarray
    values: np.ndarray
    quantities: list[str]
    cov: np.ndarray
    inv_cov: np.ndarray


def load_desi_dr2_bao(root_dir: str | Path) -> BAODataset:
    """Load official DESI DR2 combined BAO measurements and covariance matrix."""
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

    cov = np.loadtxt(cov_path)
    inv_cov = np.linalg.inv(cov)

    return BAODataset(
        name="DESI DR2 BAO (All Tracers)",
        z=np.array(z_list, dtype=float),
        values=np.array(val_list, dtype=float),
        quantities=qty_list,
        cov=cov,
        inv_cov=inv_cov,
    )
