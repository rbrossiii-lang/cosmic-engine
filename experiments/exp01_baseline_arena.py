"""
Experiment 01: Baseline Universe Model Arena on Real DESI DR2 BAO Data.

Compares three foundational models of cosmic expansion:
  1. Lambda-CDM (Constant Dark Energy: w0 = -1, wa = 0)  [2 free parameters: Omega_m, H0*r_d]
  2. wCDM       (Constant-w Dark Energy: wa = 0)         [3 free parameters: Omega_m, H0*r_d, w0]
  3. w0waCDM    (Evolving / Dying Dark Energy)           [4 free parameters: Omega_m, H0*r_d, w0, wa]

Uses chi-squared, AIC, and BIC to penalize extra model knobs fairly.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cosmology import bao_predictions
from src.datasets import load_desi_dr2_bao


def fit_model(bao, model_name: str):
    n_obs = len(bao.values)

    if model_name == "LCDM":
        x0 = [0.30, 1.00]
        bounds = [(0.05, 0.90), (0.70, 1.30)]
        k = 2
        def unpack(theta):
            return theta[0], theta[1] * 10000.0, -1.0, 0.0
    elif model_name == "wCDM":
        x0 = [0.30, 1.00, -1.0]
        bounds = [(0.05, 0.90), (0.70, 1.30), (-2.5, -0.2)]
        k = 3
        def unpack(theta):
            return theta[0], theta[1] * 10000.0, theta[2], 0.0
    elif model_name == "w0waCDM":
        x0 = [0.32, 1.00, -0.7, -1.0]
        bounds = [(0.05, 0.90), (0.70, 1.30), (-2.5, 0.5), (-4.0, 2.0)]
        k = 4
        def unpack(theta):
            return theta[0], theta[1] * 10000.0, theta[2], theta[3]
    else:
        raise ValueError(model_name)

    def chi2(theta):
        for val, (lo, hi) in zip(theta, bounds):
            if val < lo or val > hi:
                return 1e12
        om, hrd, w0, wa = unpack(theta)
        preds = bao_predictions(bao.z, bao.quantities, om, hrd, w0, wa)
        if np.any(~np.isfinite(preds)):
            return 1e12
        diff = bao.values - preds
        return float(diff @ bao.inv_cov @ diff)

    res = minimize(chi2, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000})
    res = minimize(chi2, res.x, method="Powell", bounds=bounds, options={"xtol": 1e-8, "ftol": 1e-8})
    om, hrd, w0, wa = unpack(res.x)
    c2 = float(res.fun)
    aic = c2 + 2 * k
    bic = c2 + k * np.log(n_obs)

    return {
        "model": model_name,
        "k_params": k,
        "n_obs": n_obs,
        "chi2": round(c2, 4),
        "dof": n_obs - k,
        "reduced_chi2": round(c2 / (n_obs - k), 4),
        "AIC": round(aic, 4),
        "BIC": round(bic, 4),
        "best_fit": {
            "Omega_m": round(float(om), 5),
            "H0_rd_km_s": round(float(hrd), 2),
            "w0": round(float(w0), 4),
            "wa": round(float(wa), 4),
        },
    }


def main():
    bao = load_desi_dr2_bao(ROOT)
    out_dir = ROOT / "results" / "exp01_baseline_arena"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [fit_model(bao, m) for m in ["LCDM", "wCDM", "w0waCDM"]]
    lcdm_chi2 = results[0]["chi2"]
    for r in results:
        r["delta_chi2_vs_LCDM"] = round(r["chi2"] - lcdm_chi2, 4)

    summary = {
        "dataset": bao.name,
        "n_measurements": len(bao.values),
        "redshift_range": [float(bao.z.min()), float(bao.z.max())],
        "models": results,
    }

    with open(out_dir / "scorecard.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EXP 01: DESI DR2 BAO BASELINE ARENA ===")
    for r in results:
        bf = r["best_fit"]
        print(
            f"{r['model']:8s} | chi2={r['chi2']:6.2f} (dChi2={r['delta_chi2_vs_LCDM']:+6.2f}) "
            f"| AIC={r['AIC']:6.2f} | BIC={r['BIC']:6.2f} "
            f"| Om={bf['Omega_m']:.3f}, w0={bf['w0']:+.2f}, wa={bf['wa']:+.2f}"
        )


if __name__ == "__main__":
    main()
