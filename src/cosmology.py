"""
Core cosmological expansion models for Cosmic Engine.

All distances are expressed cleanly in units of c / H0 (or normalized by r_d for BAO),
with plain-English docstrings so every equation is transparent and verifiable.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

C_KM_S = 299792.458  # Speed of light in km/s


def E_flat_w0wa(z: float | np.ndarray, omega_m: float, w0: float = -1.0, wa: float = 0.0) -> np.ndarray:
    """
    Dimensionless expansion rate E(z) = H(z) / H0 for a flat universe with
    matter density omega_m and dark energy equation of state:
        w(a) = w0 + wa * (1 - a),  where a = 1 / (1 + z).

    Special cases:
      - Standard Constant Dark Energy (Lambda-CDM): w0 = -1.0, wa = 0.0
      - Constant-w Dark Energy (wCDM):              wa = 0.0
      - Evolving / Dying Dark Energy (w0waCDM):     free w0, wa
    """
    z_arr = np.asarray(z, dtype=float)
    omega_de = 1.0 - omega_m
    de_evolution = np.power(1.0 + z_arr, 3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * z_arr / (1.0 + z_arr))
    e2 = omega_m * np.power(1.0 + z_arr, 3.0) + omega_de * de_evolution
    if np.any(e2 <= 0):
        return np.full_like(z_arr, np.nan, dtype=float)
    return np.sqrt(e2)


def comoving_distance_dimless(z: float, omega_m: float, w0: float = -1.0, wa: float = 0.0) -> float:
    """Dimensionless comoving distance D_M(z) * H0 / c = integral_0^z dz' / E(z')."""
    val, _ = quad(lambda zp: 1.0 / float(E_flat_w0wa(zp, omega_m, w0, wa)), 0.0, float(z), epsabs=1e-10, epsrel=1e-10)
    return val


def bao_predictions(
    z_list: np.ndarray,
    quantities: list[str],
    omega_m: float,
    hrd: float,
    w0: float = -1.0,
    wa: float = 0.0,
) -> np.ndarray:
    """
    Predict DESI BAO observables (DM/r_d, DH/r_d, DV/r_d).

    Note: BAO alone measures the dimensionless combination:
        hrd = (H0 * r_d) / c  (or equivalently H0 [km/s/Mpc] * r_d [Mpc])
    Here `hrd` is H0 * r_d in km/s (typically ~10,000 km/s, e.g. 68 * 147 = 9996).
    Then:
        D_H(z) / r_d = c / (hrd * E(z))
        D_M(z) / r_d = (c / hrd) * integral_0^z dz' / E(z')
        D_V(z) / r_d = (z * (D_M/r_d)^2 * (D_H/r_d))^(1/3)
    """
    scale = C_KM_S / hrd
    preds = np.empty(len(z_list), dtype=float)
    dm_cache: dict[float, float] = {}

    for i, (z, q) in enumerate(zip(z_list, quantities)):
        zf = float(z)
        ez = float(E_flat_w0wa(zf, omega_m, w0, wa))
        if not np.isfinite(ez) or ez <= 0:
            return np.full(len(z_list), np.nan)
        dh_over_rd = scale / ez
        if q == "DH_over_rs":
            preds[i] = dh_over_rd
        else:
            if zf not in dm_cache:
                dm_cache[zf] = scale * comoving_distance_dimless(zf, omega_m, w0, wa)
            dm_over_rd = dm_cache[zf]
            if q == "DM_over_rs":
                preds[i] = dm_over_rd
            elif q == "DV_over_rs":
                preds[i] = np.cbrt(zf * dm_over_rd**2 * dh_over_rd)
            else:
                raise ValueError(f"Unknown BAO quantity: {q}")
    return preds
