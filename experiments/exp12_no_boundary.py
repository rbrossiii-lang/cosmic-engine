"""
Experiment 12 (Cycle 11 / Cosmic Origin Mission Spine — Stage 3: Hawking's "No-Boundary").

Directly attacks Stage 3 of `MISSION_SPINE.md`:
  "How does time mathematically rotate into a spatial dimension near the start
   (imaginary/Euclidean time), turning the beginning into a smooth 'South Pole'
   with no edge and no 'before'?"

Four Scientific Parts:
  Part A — Smooth Euclidean Cap vs. Sharp Singular Cone & 4D Tensor Verification:
    - Verifies S^4 Euclidean cap, dS_4 Lorentzian flare, sharp conical tips
      (alpha != 1 -> K ~ tau^-4), and classical FLRW radiation cones to < 1e-6
      against brute-force 4D Christoffel-Riemann contraction.
    - Verifies exact Israel-Darmois seam continuity at equator tau = pi/(2H) and
      Euclidean action matching Gibbons-Hawking entropy S_dS = 24 pi^2 M_Pl^4 / V.
  Part B — Complex "Fuzzy Instantons" & Minisuperspace Wheeler-DeWitt Wavefunction:
    - Solves coupled complex Euclidean -> Lorentzian Einstein-Klein-Gordon ODEs
      across 6 CMB-calibrated potentials (`Starobinsky_R2`, `AlphaAttractor_T_a1`,
      `PolyAlphaAttractor_k2`, `Hilltop_Quartic`, `SYM0_Arctan2`, `Monomial_Phi2`),
      locating each model's Hartle-Hawking-Hertog classicality threshold.
    - Solves the 1D Wheeler-DeWitt ODE across barrier a < 1/H -> oscillatory a > 1/H,
      verified to < 1e-9 against exact Airy functions Ai(z)/Bi(z) at p = -1.
  Part C — Real Telescope Data Confrontation (`SPA_BK18_DESI2`, `Planck18`, `P_ACT`):
    - Pins minimum South Pole cap radius R_cap >= 2.64e5 l_P (~4.26e-30 m) and
      Gibbons-Hawking entropy S_dS >= 2.18e11 from real BK18 r < 0.0349, plus
      tests Bare HH vs. DESI2+Planck flatness threshold N_tot >= 58.45.
  Part D — 4-Pronged Adversarial Red-Team Skeptic Battery:
    - D1: Feldbrugge-Lehners-Turok (2017) Lorentzian Picard-Lefschetz instability
          vs. Euclidean HH Gaussian perturbation stability across ell in [2..16].
    - D2: Empty-Universe Crisis (why Bare HH pulls toward N -> 0 by +2e10 log-prob
          in CMB window & exact eternal-volume crossover N_crit ~ sqrt(S_dS)).
    - D3: Multi-Archive CMB+BAO sensitivity (`SPA_BK18_DESI2`, `Planck18`, `P_ACT`).
    - D4: Wheeler-DeWitt operator ordering (p in {-1, 0, +1, +2}) & Planck-foam
          breakdown when H / M_Pl approaches 1.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.inflation_arena import InflationArchive
from src.no_boundary import (
    _build_complex_potentials,
    analyze_picard_lefschetz_and_perturbations,
    build_geometric_gluing_profile,
    confront_no_boundary_with_real_data,
    export_stage3_toy_payload,
    scan_fuzzy_instanton_family,
    solve_fuzzy_instanton,
    solve_wheeler_dewitt_1d,
    verify_no_boundary_geometry,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "exp12_no_boundary"


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_clean(data), indent=2), encoding="utf-8")


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 7.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


# =============================================================================
# Part A: Smooth Euclidean Cap vs. Sharp Singularity Cone
# =============================================================================

def run_part_a() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART A: Smooth Euclidean Cap vs. Sharp Cone & 4D Tensor Verification")
    print("=" * 72)

    tensor_audit = verify_no_boundary_geometry(H_val=0.5)
    geom = build_geometric_gluing_profile(H_val=0.5, t_lor_max=1.6)

    print(f"  Brute-force 4D Riemann/Kretschmann max rel err: {tensor_audit['max_kretschmann_rel_err']:.2e}")
    for c in tensor_audit["checks"]:
        print(
            f"    {c['name']:32s} | {c['signature']:18s} | "
            f"K_num={c['K_num']:9.3e} | K_exact={c['K_exact']:9.3e} | rel_err={c['K_rel_err']:.2e}"
        )

    print(
        f"\n  Israel-Darmois seam at equator (tau_eq={geom['tau_equator']:.4f}): "
        f"|a_E - a_L| = {geom['junction_a_gap']:.2e}, "
        f"da/dtau={geom['junction_extrinsic_K_euc']:.2e}, da/dt={geom['junction_extrinsic_K_lor']:.2e}"
    )
    print(
        f"  Euclidean Action S_E^(1/2) = {geom['S_E_half_num']:.6f} "
        f"(exact {geom['S_E_half_exact']:.6f}, rel_err={geom['S_E_rel_err']:.2e})"
    )
    print(
        f"  Gibbons-Hawking de Sitter Entropy S_dS = {geom['gibbons_hawking_entropy']:.4f} "
        f"(HH logP = +{geom['log_P_HH']:.4f} vs Vilenkin logP = {geom['log_P_Vilenkin']:.4f})"
    )

    part_a = {
        "tensor_audit_summary": {
            "H_test": tensor_audit["H_test"],
            "max_kretschmann_rel_err": tensor_audit["max_kretschmann_rel_err"],
            "checks": tensor_audit["checks"],
        },
        "gluing_and_action": {
            "R_equator": geom["R_equator"],
            "tau_equator": geom["tau_equator"],
            "junction_a_gap": geom["junction_a_gap"],
            "junction_extrinsic_K_euc": geom["junction_extrinsic_K_euc"],
            "junction_extrinsic_K_lor": geom["junction_extrinsic_K_lor"],
            "S_E_half_num": geom["S_E_half_num"],
            "S_E_half_exact": geom["S_E_half_exact"],
            "S_E_rel_err": geom["S_E_rel_err"],
            "gibbons_hawking_entropy": geom["gibbons_hawking_entropy"],
        },
    }
    return part_a, tensor_audit, geom


# =============================================================================
# Part B: Complex Fuzzy Instantons & Wheeler-DeWitt Wavefunction
# =============================================================================

def run_part_b(quick: bool = False) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any, dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART B: Complex Fuzzy Instantons & 1D Wheeler-DeWitt Wavefunction")
    print("=" * 72)

    pots = _build_complex_potentials()
    # Full detailed trajectory on Starobinsky_R2 at N* = 55 pivot
    st_spec = pots["Starobinsky_R2"]
    fuzzy_staro_55 = solve_fuzzy_instanton(st_spec, st_spec.phi_ref_55, t_lor_max=5.5, capture_traj=True)
    print(
        f"  Starobinsky_R2 Fuzzy Instanton (phi_R0={fuzzy_staro_55.phi_R0:.3f}): "
        f"phi_I0={fuzzy_staro_55.phi_I0:+.6f}, tau_m={fuzzy_staro_55.tau_m:.5f}, "
        f"Im(phi_end)={fuzzy_staro_55.Im_phi_end:.2e}, Im(a)/|a|={fuzzy_staro_55.Im_a_rel_end:.2e}"
    )
    traj = fuzzy_staro_55.trajectory
    s_r_lor = np.array(traj["lor_S_R"])
    s_r_drift = float(np.max(np.abs(s_r_lor - s_r_lor[0])))
    s_i_span = float(abs(traj["lor_S_I"][-1] - traj["lor_S_I"][0]))
    print(
        f"  Lorentzian Classicality Check: max |Delta Re(S_E)| = {s_r_drift:.2e} (frozen!), "
        f"|Delta Im(S_E)| = {s_i_span:.2f} (WKB phase oscillates!)"
    )

    n_scan = 16 if quick else 26
    fuzzy_scans = {}
    classicality_table = []
    for name, cspec in pots.items():
        sc = scan_fuzzy_instanton_family(cspec, n_points=n_scan)
        fuzzy_scans[name] = sc
        classicality_table.append({
            "model_name": name,
            "phi_ref_55": sc["phi_ref_55"],
            "classicality_wall_phi0": sc["classicality_wall_phi0"],
            "classicality_wall_N_efolds": sc["classicality_wall_N_efolds"],
            "n_classical_pts": sum(1 for r in sc["scan"] if r["classical_exists"]),
            "n_total_pts": len(sc["scan"]),
        })
        print(
            f"    {name:22s}: classicality wall phi0={sc['classicality_wall_phi0']}, "
            f"N_min_classical={sc['classicality_wall_N_efolds']}"
        )

    # Exact 1D Wheeler-DeWitt ODE + Airy verification
    wdw_p_neg1 = solve_wheeler_dewitt_1d(H_val=0.85, ordering_p=-1, n_pts=500)
    print(
        f"\n  1D Wheeler-DeWitt (H=0.85 M_Pl, p=-1): "
        f"Airy max rel err = {wdw_p_neg1['airy_max_rel_err']:.2e}, "
        f"HH tunneling amp = 10^{wdw_p_neg1['log10_HH_amplification_to_equator']:.2f}"
    )

    part_b = {
        "starobinsky_N55_fuzzy": {
            "phi_R0": fuzzy_staro_55.phi_R0,
            "phi_I0": fuzzy_staro_55.phi_I0,
            "tau_m": fuzzy_staro_55.tau_m,
            "Im_phi_end": fuzzy_staro_55.Im_phi_end,
            "Im_a_rel_end": fuzzy_staro_55.Im_a_rel_end,
            "S_E_tilde_real": fuzzy_staro_55.S_E_tilde_real,
            "S_E_tilde_static_approx": fuzzy_staro_55.S_E_tilde_static_approx,
            "lorentzian_Re_S_drift": s_r_drift,
            "lorentzian_Im_S_span": s_i_span,
        },
        "classicality_thresholds": classicality_table,
        "wdw_p_neg1_summary": {
            "H": wdw_p_neg1["H"],
            "a_equator": wdw_p_neg1["a_equator"],
            "barrier_tunnel_exponent": wdw_p_neg1["barrier_tunnel_exponent"],
            "log10_HH_amplification_to_equator": wdw_p_neg1["log10_HH_amplification_to_equator"],
            "airy_max_rel_err": wdw_p_neg1["airy_max_rel_err"],
        },
    }
    return part_b, pots, fuzzy_scans, fuzzy_staro_55, wdw_p_neg1


# =============================================================================
# Part C: Real Telescope Data Confrontation (SPA+BK18+DESI2 + Flatness)
# =============================================================================

def run_part_c(pots: dict[str, Any]) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("PART C: Real Telescope Confrontation (SPA+BK18+DESI2 & DESI2 Flatness)")
    print("=" * 72)

    rd = confront_no_boundary_with_real_data(ROOT, pots)
    ceil = rd["real_bk18_ceiling"]
    print(
        f"  Real SPA+BK18+DESI2 (r < {ceil['r005_upper_95']:.5f}): "
        f"R_cap >= {ceil['R_cap_min_lP']:.3e} l_P ({ceil['R_cap_min_m']:.2e} m), "
        f"S_dS >= {ceil['S_dS_min_exponent']:.3e}, "
        f"K_E / K_Planck <= {ceil['K_E_max_over_K_planck']:.2e}"
    )
    print(f"  DESI2+Planck flatness cliff (|Omega_k| < 0.0010): requires N_tot >= {rd['N_min_flatness_DESI2']:.2f} e-folds")
    for m in rd["models"]:
        print(
            f"    {m['model_name']:22s} | ns={m['n_s']:.4f} r={m['r_005']:.4f} | "
            f"R_cap={m['R_cap_lP']:.2e} l_P | dchi2_SPA={m['dchi2_SPA_BK18_DESI2']:6.2f} | "
            f"dlogP_HH(55 vs 85)={m['delta_logP_HH_N55_vs_N85']:+.2e}"
        )
    return rd


# =============================================================================
# Part D: 4-Pronged Adversarial Red-Team Skeptic Battery
# =============================================================================

def run_part_d(real_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 72)
    print("PART D: 4-Pronged Adversarial Red-Team Skeptic Battery")
    print("=" * 72)

    # D1: Picard-Lefschetz Complex Lapse & FLT Perturbation Runaway
    flt = analyze_picard_lefschetz_and_perturbations(H_val=0.5, q1_over_qeq=2.5, ells=(2, 4, 6, 10, 16))
    print("  D1 (Feldbrugge-Lehners-Turok vs HH Perturbation Stability):")
    for row in flt["perturbation_stability"]:
        print(
            f"    ell={row['ell']:2d}: HH Re(iS2/h^2)={row['HH_Re_iS2_over_h2']:+10.4f} (stable={row['HH_is_stable']}) | "
            f"FLT Re(iS2/h^2)={row['FLT_Re_iS2_over_h2']:+10.4f} (UNSTABLE={row['FLT_is_unstable']})"
        )

    # D2: Empty-Universe & Eternal-Volume Crossover N_crit
    # On Starobinsky R^2: V(phi) = V0*(1 - e^{-c*phi})^2; S_dS(phi) = S_plat / (1 - e^{-c*phi})^2;
    # N(phi) ~ (3/4)*e^{c*phi} - (3/4)*e^{c*phi_end}.
    # Compute exact log P_HH(N) and log P_Vol(N) across N in [10 .. 1e7] using asymptotic exact Starobinsky map!
    m_st = next(m for m in real_data["models"] if m["model_name"] == "Starobinsky_R2")
    s_plat = m_st["log_P_HH_S_dS"] * ((1.0 - math.exp(-math.sqrt(2.0 / 3.0) * 5.35)) ** 2)
    n_grid_vol = np.geomspace(10.0, 5.0e6, 200)
    # Approximate exact relation: N ~ 0.75 * exp(c * phi) => exp(-c*phi) ~ 0.75 / N
    eps_exp = 0.75 / n_grid_vol
    u_approx = (1.0 - eps_exp) ** 2
    s_ds_arr = s_plat / u_approx
    delta_s_arr = s_ds_arr - s_plat
    vol_arr = 3.0 * n_grid_vol
    net_gain_over_plat = vol_arr - delta_s_arr  # > 0 when Volume beats Gibbons-Hawking penalty!
    # Find N_crit where d(3N - S_dS)/dN = 0 -> 3 = 1.5 * s_plat / N^2 -> N_crit = sqrt(0.5 * s_plat)
    n_crit_analytic = math.sqrt(0.5 * s_plat)
    idx_min = int(np.argmin(net_gain_over_plat))
    d2_empty = {
        "starobinsky_S_plateau": float(s_plat),
        "N_crit_volume_turnover": float(n_crit_analytic),
        "delta_logP_HH_at_N55_vs_N85": m_st["delta_logP_HH_N55_vs_N85"],
        "volume_term_3dN_for_30_efolds": 90.0,
        "ratio_HH_pull_to_volume_in_CMB_window": float(abs(m_st["delta_logP_HH_N55_vs_N85"]) / 90.0),
        "N_grid": n_grid_vol.tolist(),
        "delta_S_dS_above_plateau": delta_s_arr.tolist(),
        "volume_3N": vol_arr.tolist(),
        "net_logP_vol_minus_plateau": net_gain_over_plat.tolist(),
        "min_valley_N": float(n_grid_vol[idx_min]),
    }
    print(
        f"\n  D2 (Empty-Universe & Volume Crossover on Starobinsky R^2):\n"
        f"    CMB window (N=55 vs 85): HH pull = +{m_st['delta_logP_HH_N55_vs_N85']:.2e} vs Volume +90.0 "
        f"({d2_empty['ratio_HH_pull_to_volume_in_CMB_window']:.2e}x stronger!)\n"
        f"    Volume 3N overtakes S_dS penalty ONLY above N_crit = {n_crit_analytic:.2e} e-folds (Eternal Inflation!)"
    )

    # D3: Multi-Archive CMB+BAO Sensitivity Summary
    d3_multi = [
        {
            "model": m["model_name"],
            "dchi2_SPA_BK18_DESI2": m["dchi2_SPA_BK18_DESI2"],
            "dchi2_Planck18_BK18": m["dchi2_Planck18_BK18"],
            "dchi2_P_ACT_LB_BK18": m["dchi2_P_ACT_LB_BK18"],
            "R_cap_lP": m["R_cap_lP"],
        }
        for m in real_data["models"]
    ]
    print("\n  D3 (Multi-Archive Robustness: SPA+DESI2 vs Planck18 vs P-ACT-LB):")
    for r in d3_multi:
        print(
            f"    {r['model']:22s} | SPA+DESI2={r['dchi2_SPA_BK18_DESI2']:6.2f} | "
            f"Planck18={r['dchi2_Planck18_BK18']:6.2f} | P-ACT-LB={r['dchi2_P_ACT_LB_BK18']:6.2f}"
        )

    # D4: WdW Operator Ordering Ambiguity & Semiclassical Planck-Foam Limit
    d4_ordering = []
    for p_ord in (-1, 0, 1, 2):
        w_p = solve_wheeler_dewitt_1d(H_val=0.85, ordering_p=p_ord, n_pts=400)
        a_arr = np.array(w_p["a_over_a_eq"])
        psi_arr = np.array(w_p["psi_HH_norm"])
        # Peak amplitude just after horizon exit a in [1.0, 1.5]
        m_class = (a_arr >= 1.0) & (a_arr <= 1.8)
        d4_ordering.append({
            "ordering_p": p_ord,
            "psi_at_a0_over_psi_eq": float(psi_arr[0]),
            "first_classical_peak_ratio": float(np.max(np.abs(psi_arr[m_class]))),
            "log10_amp": w_p["log10_HH_amplification_to_equator"],
        })

    d4_semiclassical = []
    for h_mpl in [0.05, 0.15, 0.35, 0.65, 1.0, 1.5]:
        s_ds = 8.0 * (math.pi ** 2) / (h_mpl ** 2)
        r_cap_lp = math.sqrt(8.0 * math.pi) / h_mpl
        k_ratio = 24.0 / (r_cap_lp ** 4)
        d4_semiclassical.append({
            "H_over_MPl_red": h_mpl,
            "R_cap_lP": r_cap_lp,
            "S_dS_Gibbons_Hawking": s_ds,
            "K_E_over_K_planck": k_ratio,
            "semiclassical_safe": bool(s_ds >= 100.0 and k_ratio < 0.1),
        })
    print("\n  D4 (WdW Factor Ordering & Planck-Foam Breakdown):")
    for r in d4_ordering:
        print(f"    Ordering p={r['ordering_p']:+d}: log10(Psi_eq/Psi_0)={r['log10_amp']:.3f}, peak_class={r['first_classical_peak_ratio']:.4f}")
    for r in d4_semiclassical:
        print(f"    H/M_Pl={r['H_over_MPl_red']:.2f}: R_cap={r['R_cap_lP']:6.2f} l_P, S_dS={r['S_dS_Gibbons_Hawking']:8.2f}, safe={r['semiclassical_safe']}")

    part_d = {
        "d1_flt_picard_lefschetz": {
            "saddles": flt["saddles"],
            "perturbation_stability": flt["perturbation_stability"],
            "wick_contour_scan": flt["wick_contour_scan"],
        },
        "d2_empty_universe_and_volume_crossover": d2_empty,
        "d3_multi_archive_matrix": d3_multi,
        "d4_wdw_ordering_and_planck_foam": {
            "ordering_sweep": d4_ordering,
            "semiclassical_H_sweep": d4_semiclassical,
        },
    }
    return part_d, flt


# =============================================================================
# Publication-Grade Figures
# =============================================================================

def generate_figures(
    geom: dict[str, Any],
    tensor_audit: dict[str, Any],
    fuzzy_staro: Any,
    fuzzy_scans: dict[str, Any],
    wdw: dict[str, Any],
    real_data: dict[str, Any],
    part_d: dict[str, Any],
    flt_full: dict[str, Any],
) -> list[str]:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = []

    # --- Figure 1: Smooth Euclidean S^4 Cap vs. Sharp Singularity Cone & 4D Curvature ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Stage 3 Geometry: Rotating Time to Imaginary Space Rounds the Sharp Singularity Into a Smooth South Pole",
        fontsize=11.8, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    a_e = np.array(geom["euclidean_cap"]["a"])
    z_e = np.array(geom["euclidean_cap"]["Z_emb"])
    a_l = np.array(geom["lorentzian_flare"]["a"])
    t_l = np.array(geom["lorentzian_flare"]["T_emb"])
    # Draw smooth Euclidean hemisphere (Z < 0) + Lorentzian flare (T >= 0)
    ax.plot(a_e, z_e, color="#0ea5e9", lw=2.6, label=r"Euclidean $S^4$ Cap ($a = H^{-1}\sin H\tau$)")
    ax.plot(-a_e, z_e, color="#0ea5e9", lw=2.6)
    ax.fill_betweenx(z_e, -a_e, a_e, color="#0ea5e9", alpha=0.14)
    ax.plot(a_l, t_l, color="#f59e0b", lw=2.6, label=r"Lorentzian $dS_4$ Flare ($a = H^{-1}\cosh Ht$)")
    ax.plot(-a_l, t_l, color="#f59e0b", lw=2.6)
    ax.fill_betweenx(t_l, -a_l, a_l, color="#f59e0b", alpha=0.10)
    # Equator seam
    r_eq = geom["R_equator"]
    ax.plot([-r_eq, r_eq], [0.0, 0.0], color="#eab308", lw=2.2, ls="--", label=r"Smooth Equator Seam ($K_{ij}=0, t=0$)")
    # Classical sharp radiation cone starting at tip Z = -2.0
    t_c = np.array(geom["classical_rad_cone"]["t"])
    a_c = np.array(geom["classical_rad_cone"]["a"])
    z_c = t_c - 1.0 / geom["H"]
    ax.plot(a_c * 0.72, z_c, color="#ef4444", lw=2.0, ls=":", label=r"Classical Sharp Cone ($a \propto t^{1/2} \to 0$)")
    ax.plot(-a_c * 0.72, z_c, color="#ef4444", lw=2.0, ls=":")
    ax.scatter([0.0], [-r_eq], color="#0284c7", s=55, zorder=6)
    ax.annotate("Smooth South Pole\n(No Edge, No 'Before'!)", (0.0, -r_eq), xytext=(1.35, -r_eq * 0.92),
                fontsize=7.8, fontweight="bold", color="#0369a1",
                arrowprops=dict(arrowstyle="->", color="#0284c7"))
    ax.set_xlabel("Universe Radius  a  [1/H units]")
    ax.set_ylabel(r"Imaginary ($\tau < 0$) $\rightarrow$ Real Time ($t > 0$)")
    ax.set_title("5D Isometric Embedding: Rounded Bowl vs. Tip")
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-2.4, 3.2)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    ax = axes[1]
    tau_g = np.array(tensor_audit["tau_grid"])
    ax.loglog(tau_g, tensor_audit["K_classical_rad"], color="#ef4444", lw=2.3, ls=":", label=r"Classical FLRW Radiation ($K \propto t^{-4} \to \infty$)")
    ax.loglog(tau_g, tensor_audit["K_conical_alpha07"], color="#f97316", lw=2.2, ls="--", label=r"Sharp Conical Tip $\alpha=0.7$ ($K \propto \tau^{-4}$)")
    ax.loglog(tau_g, tensor_audit["K_smooth_S4"], color="#0ea5e9", lw=2.8, label=r"Smooth $S^4$ Cap $\alpha=1$ ($K = 24H^4$, Finite!)")
    # Overlay our 4D brute-force numerical Riemann check points!
    pts_tau = [c["coord_time"] for c in tensor_audit["checks"] if "S4_" in c["name"]]
    pts_k = [c["K_num"] for c in tensor_audit["checks"] if "S4_" in c["name"]]
    ax.scatter(pts_tau, pts_k, color="#1d4ed8", s=45, zorder=6, label=f"4D Riemann Audit (err {tensor_audit['max_kretschmann_rel_err']:.1e})")
    ax.set_xlabel(r"Proper Coordinate Distance From Pole $\tau$ or $t$")
    ax.set_ylabel(r"4D Kretschmann Curvature $K = R_{abcd}R^{abcd}$")
    ax.set_title(r"Why $\dot{a}_E(0)=1$ Kills the Singularity")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)

    ax = axes[2]
    # Wick angle stability & Gibbons-Hawking action comparison
    H_grid = np.linspace(0.25, 1.2, 60)
    log_p_hh = 8.0 * (math.pi ** 2) / (H_grid ** 2)
    ax.plot(H_grid, log_p_hh, color="#0ea5e9", lw=2.4, label=r"Hawking-Hartle: $\ln |\Psi_{\rm HH}|^2 = +S_{\rm dS} = +8\pi^2/H^2$")
    ax.plot(H_grid, -log_p_hh, color="#dc2626", lw=2.4, ls="--", label=r"Vilenkin Tunneling: $\ln |\Psi_T|^2 = -8\pi^2/H^2$")
    ax.axhline(0.0, color="#6b7280", lw=1.0)
    ax.fill_between(H_grid, 0.0, log_p_hh, color="#0ea5e9", alpha=0.08)
    ax.set_xlabel(r"Inflation Hubble Scale $H / M_{\rm Pl}$")
    ax.set_ylabel(r"Quantum Log-Probability Exponent $\ln P$")
    ax.set_title("The Sign Flip: HH Loves Low Energy, Tunneling High")
    ax.legend(loc="lower right", fontsize=7.1, frameon=True)

    fig.tight_layout()
    p1 = OUT_DIR / "fig1_smooth_cap_vs_singular_cone.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p1.relative_to(ROOT)))

    # --- Figure 2: Fuzzy Instantons, Classicality Wall & Wheeler-DeWitt Wavefunction ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Complex 'Fuzzy Instantons' & Minisuperspace Wheeler-DeWitt Tunneling Across the Quantum Barrier",
        fontsize=11.6, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    tr = fuzzy_staro.trajectory
    # Plot Euclidean tau -> Lorentzian t along unified contour parameter
    e_tau = np.array(tr["euc_tau"])
    l_t = np.array(tr["lor_t"])
    u_e = e_tau
    u_l = e_tau[-1] + l_t
    ax.plot(u_e, tr["euc_phi_I"], color="#0ea5e9", lw=2.4, label=r"Euclidean Leg $\mathrm{Im}(\phi)$ (Complex!)")
    ax.plot(u_l, tr["lor_phi_I"], color="#f59e0b", lw=2.4, label=r"Lorentzian Leg $\mathrm{Im}(\phi) \to 0$ (Real!)")
    ax2 = ax.twinx()
    s_all_u = np.concatenate([u_e, u_l])
    s_all_r = np.concatenate([tr["euc_S_R"], tr["lor_S_R"]])
    ax2.plot(s_all_u, s_all_r, color="#7c3aed", lw=2.0, ls="--", label=r"$\mathrm{Re}(\tilde{S}_E)$ (Freezes!)")
    ax2.set_ylabel(r"Euclidean Action $\mathrm{Re}(\tilde{S}_E)$", color="#7c3aed")
    l_line1, = ax.plot([], [], color="#7c3aed", lw=2.0, ls="--", label=r"$\mathrm{Re}(\tilde{S}_E)$ (Freezes!)")
    ax.axvline(e_tau[-1], color="#eab308", ls=":", lw=1.6, label="Contour Turn (90°)")
    ax.axhline(0.0, color="#6b7280", lw=0.9)
    ax.set_xlabel(r"Complex Time Contour Progress ($H_0 \tau \rightarrow \tau_m + i H_0 t$)")
    ax.set_ylabel(r"Imaginary Scalar Field $\mathrm{Im}(\phi) \ [M_{\rm Pl}]$")
    ax.set_title(r"Starobinsky $R^2$ Fuzzy Instanton ($N_*=55$)")
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.50), fontsize=7.0, frameon=True)

    ax = axes[1]
    colors = {
        "Starobinsky_R2": "#2563eb",
        "PolyAlphaAttractor_k2": "#10b981",
        "SYM0_Arctan2": "#f59e0b",
        "Hilltop_Quartic": "#7c3aed",
        "Monomial_Phi2": "#ef4444",
    }
    for m_k, col in colors.items():
        sc = fuzzy_scans[m_k]["scan"]
        ok_pts = [r for r in sc if r["classical_exists"] and r["N_total"] > 0.5]
        ns_p = [r["N_total"] for r in ok_pts]
        se_p = [-r["S_E_tilde_real"] for r in ok_pts]
        ax.plot(ns_p, se_p, "o-", color=col, lw=1.9, ms=4, label=fuzzy_scans[m_k]["label"])
    ax.axvline(58.45, color="#111827", ls="--", lw=1.3, label=r"DESI2 Flatness $N_{\min}=58.5$")
    ax.set_xscale("log")
    ax.set_xlim(1.0, 200.0)
    ax.set_xlabel(r"Total Classical Inflation E-Folds $N_{\rm tot}$")
    ax.set_ylabel(r"Normalized HH Exponent $-\mathrm{Re}(\tilde{S}_E)$")
    ax.set_title("Classicality Wall (Dots Stop!) & Low-N Pull")
    ax.legend(loc="upper right", fontsize=6.6, frameon=True)

    ax = axes[2]
    a_r = np.array(wdw["a_over_a_eq"])
    ax.plot(a_r, wdw["psi_HH_norm"], color="#0ea5e9", lw=2.3, label=r"Hartle-Hawking $\Psi_{\rm HH}(a)$ (ODE)")
    ax.plot(a_r, wdw["psi_HH_airy_norm"], color="#1d4ed8", lw=1.8, ls=":", label=f"Exact Airy Ai(z) (err {wdw['airy_max_rel_err']:.1e})")
    ax.plot(a_r, np.clip(wdw["psi_T_real_eq_norm"], -2.2, 2.2), color="#ef4444", lw=1.6, ls="--", alpha=0.8, label=r"Vilenkin Tunneling $\mathrm{Re}(\Psi_T)$")
    ax.axvspan(0.0, 1.0, color="#0ea5e9", alpha=0.09, label="Euclidean Barrier (a < 1/H)")
    ax.axvline(1.0, color="#eab308", lw=1.5, ls="-.")
    ax.set_xlabel(r"Universe Scale Factor $a / a_{\rm eq} = H a$")
    ax.set_ylabel(r"Normalized Wavefunction $\Psi(a) / \Psi(a_{\rm eq})$")
    ax.set_title("Wheeler-DeWitt: Tunneling vs. Classical Waves")
    ax.set_xlim(0.0, 1.95)
    ax.set_ylim(-1.6, 1.6)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True)

    fig.tight_layout()
    p2 = OUT_DIR / "fig2_fuzzy_instanton_and_wdw_wavefunction.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p2.relative_to(ROOT)))

    # --- Figure 3: Real Telescope SPA+BK18+DESI2 Confrontation & Empty-Universe Crisis ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Confronting Real CMB+BAO Data: Huge Semi-Classical Caps (R > 2.6e5 l_P) vs. The Empty-Universe Crisis",
        fontsize=11.5, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    arc = InflationArchive(ROOT)
    for key, col, lbl in [("SPA_BK18_DESI2", "#0ea5e9", "SPA + BK18 + DESI DR2 (Real)"), ("Planck18_BK18_r002_conv", "#94a3b8", "Planck18 + BK18")]:
        grid = arc._r2d_interps[key].values
        dchi2 = -2.0 * (grid - np.nanmax(grid))
        ax.contour(arc.ns_grid_r, arc.r_grid, dchi2.T, levels=[2.30, 6.18], colors=[col], linewidths=[2.0, 1.2], linestyles=["-", "--"])
        ax.plot([], [], color=col, lw=2.0, label=lbl)

    m_cols = {"Starobinsky_R2": "#2563eb", "AlphaAttractor_T_a1": "#0891b2", "PolyAlphaAttractor_k2": "#10b981",
              "Hilltop_Quartic": "#7c3aed", "SYM0_Arctan2": "#f59e0b", "Monomial_Phi2": "#ef4444"}
    for m in real_data["models"]:
        rv = min(m["r_005"], 0.049)
        mk = "^" if m["r_005"] > 0.049 else "o"
        lbl_m = f"{m['model_name']} (r={m['r_005']:.3f})" if m["r_005"] > 0.049 else m["model_name"]
        ax.scatter([m["n_s"]], [rv], color=m_cols[m["model_name"]], marker=mk, s=75, zorder=6, label=lbl_m)
    ax.axhline(real_data["real_bk18_ceiling"]["r005_upper_95"], color="#ef4444", ls=":", lw=1.3, label=r"Real BK18 Ceiling ($r<0.035$)")
    ax.set_xlabel(r"Primordial Spectral Tilt $n_s$")
    ax.set_ylabel(r"Tensor-to-Scalar Ratio $r_{0.05}$")
    ax.set_title("Real CMB+BAO Plane & Candidate Potentials")
    ax.set_xlim(0.953, 0.985)
    ax.set_ylim(-0.002, 0.072)
    ax.legend(loc="upper left", fontsize=6.2, frameon=True)

    ax = axes[1]
    ms_ok = [m for m in real_data["models"]]
    names_s = [m["model_name"].replace("PolyAlphaAttractor_k2", "PolyAlpha\nk2").replace("AlphaAttractor_T_a1", "AlphaT\na=1").replace("_", "\n") for m in ms_ok]
    rcaps = [m["R_cap_lP"] for m in ms_ok]
    cols_bar = [m_cols[m["model_name"]] for m in ms_ok]
    bars = ax.bar(names_s, rcaps, color=cols_bar)
    ax.axhline(real_data["real_bk18_ceiling"]["R_cap_min_lP"], color="#dc2626", ls="--", lw=1.6, label=f"BK18 Floor ({real_data['real_bk18_ceiling']['R_cap_min_lP']:.1e} l_P)")
    ax.set_yscale("log")
    ax.set_ylabel(r"South-Pole Cap Radius $R_{\rm cap}$ [$\ell_{\rm Planck}$]")
    ax.set_title("Real-Scale Cap Radius (Safe From Planck Foam!)")
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_ylim(5e4, 4e6)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)

    ax = axes[2]
    d2 = part_d["d2_empty_universe_and_volume_crossover"]
    ng = np.array(d2["N_grid"])
    ax.loglog(ng, d2["delta_S_dS_above_plateau"], color="#ef4444", lw=2.3, label=r"HH Empty-Pull Penalty $\Delta S_{\rm dS}(N)$")
    ax.loglog(ng, d2["volume_3N"], color="#10b981", lw=2.3, ls="--", label=r"Volume Growth Bonus $3 N$")
    ax.axvline(58.45, color="#111827", ls=":", lw=1.3, label=r"DESI2 Flatness $N_{\min}=58.5$")
    ax.axvline(d2["N_crit_volume_turnover"], color="#7c3aed", ls="-.", lw=1.5, label=f"Eternal Crossover $N_{{\\rm crit}}={d2['N_crit_volume_turnover']:.1e}$")
    ax.set_xlabel(r"Total Inflation E-Folds $N_{\rm tot}$ (Starobinsky $R^2$)")
    ax.set_ylabel("Log-Probability Terms")
    ax.set_title(r"Why $+3N$ Loses by $10^8\times$ Near $N=55$!")
    ax.legend(loc="lower left", fontsize=6.7, frameon=True)

    fig.tight_layout()
    p3 = OUT_DIR / "fig3_real_cmb_cap_and_empty_crisis.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p3.relative_to(ROOT)))

    # --- Figure 4: Red-Team Audit (Picard-Lefschetz Saddles, Perturbation Runaway, Ordering & Planck Foam) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle(
        "Adversarial Red-Team: Feldbrugge-Lehners-Turok Perturbation Runaway, Complex Lapse Saddles & Factor Ordering",
        fontsize=11.4, fontweight="bold", y=1.02,
    )

    ax = axes[0]
    cp = flt_full["complex_plane"]
    n_re = np.array(cp["n_re"])
    n_im = np.array(cp["n_im"])
    w_grid = np.array(cp["Re_iS_L_grid"])
    cf = ax.contourf(n_re, n_im, w_grid, levels=np.linspace(-260, 260, 27), cmap="RdBu_r", extend="both")
    plt.colorbar(cf, ax=ax, label=r"Weight Exponent $\mathrm{Re}(i S_L)$")
    ax.axhline(0.0, color="#111827", lw=1.3, ls="-", label="Real Lorentzian Axis (Im N = 0)")
    for sk, sv in flt_full["saddles"].items():
        col_s = "#0284c7" if "HH" in sk else "#dc2626"
        mk_s = "o" if "HH" in sk else "X"
        ax.scatter([sv["N_real"]], [sv["N_imag"]], color=col_s, edgecolor="white", s=85, marker=mk_s, zorder=7)
    ax.text(0.0, -7.2, "Hartle-Hawking Saddles (Im N < 0)\n+4π²/H² (Stable Fluctuations)", color="#0369a1", ha="center", fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.90))
    ax.text(0.0, +6.6, "FLT Lorentzian Saddles (Im N > 0)\n-4π²/H² (Perturbation Runaway!)", color="#b91c1c", ha="center", fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.90))
    ax.set_xlabel(r"$\mathrm{Re}(N)$ (Complex Lapse)")
    ax.set_ylabel(r"$\mathrm{Im}(N)$")
    ax.set_title("D1: Complex Lapse Plane & 4 Saddle Points")

    ax = axes[1]
    prows = flt_full["perturbation_stability"]
    ells = [r["ell"] for r in prows]
    hh_c = [r["HH_Re_iS2_over_h2"] for r in prows]
    flt_c = [r["FLT_Re_iS2_over_h2"] for r in prows]
    ax.plot(ells, hh_c, "o-", color="#0ea5e9", lw=2.3, ms=6, label=r"Euclidean HH Saddle: $\mathrm{Re}(i S_2/h^2) < 0$ (Damped!)")
    ax.plot(ells, flt_c, "X--", color="#dc2626", lw=2.3, ms=7, label=r"Lorentzian FLT Saddle: $\mathrm{Re}(i S_2/h^2) > 0$ (Blows Up!)")
    ax.axhline(0.0, color="#111827", lw=1.2)
    ax.fill_between(ells, hh_c, 0.0, color="#0ea5e9", alpha=0.12)
    ax.fill_between(ells, 0.0, flt_c, color="#dc2626", alpha=0.12)
    ax.set_xlabel(r"Perturbation Multipole $\ell$ on $S^3$")
    ax.set_ylabel(r"Fluctuation Exponent $\mathrm{Re}(i S^{(2)}_\ell / h_\ell^2)$")
    ax.set_title("D1: Gaussian Stability vs. FLT Runaway")
    ax.legend(loc="center left", fontsize=7.0, frameon=True)

    ax = axes[2]
    # Show D4 Semiclassical H/M_Pl vs Entropy S_dS and Factor-Ordering stability
    sc_h = part_d["d4_wdw_ordering_and_planck_foam"]["semiclassical_H_sweep"]
    hs = [r["H_over_MPl_red"] for r in sc_h]
    sds = [r["S_dS_Gibbons_Hawking"] for r in sc_h]
    ax.loglog(hs, sds, "o-", color="#7c3aed", lw=2.3, ms=6, label=r"$S_{\rm dS} = 8\pi^2 M_{\rm Pl}^2 / H^2$")
    ax.axhline(100.0, color="#ef4444", ls="--", lw=1.3, label=r"Planck-Foam Breakdown ($S_{\rm dS} \lesssim 100$)")
    ax.fill_between(hs, 1.0, 100.0, color="#ef4444", alpha=0.12, label="Quantum Gravity Foam")
    # Annotate real BK18 ceiling arrow off-scale to the left
    ax.annotate(f"Real BK18 Cosmos:\n$H/M_{{\\rm Pl}} \\leq {real_data['real_bk18_ceiling']['H_max_over_MPl_red']:.1e}$\n($S_{{\\rm dS}} \\geq 2.2\\times 10^{{11}}$)",
                xy=(0.05, 3.16e4), xytext=(0.12, 1.2e4),
                fontsize=7.3, fontweight="bold", color="#0369a1",
                arrowprops=dict(arrowstyle="->", color="#0284c7"))
    ax.set_xlabel(r"Hubble Scale $H / M_{\rm Pl,red}$")
    ax.set_ylabel(r"Gibbons-Hawking Entropy $S_{\rm dS}$")
    ax.set_title("D4: When Does Semiclassical No-Boundary Fail?")
    ax.set_ylim(10.0, 1e5)
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)

    fig.tight_layout(w_pad=1.6)
    p4 = OUT_DIR / "fig4_redteam_picard_lefschetz_and_ordering.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    figs.append(str(p4.relative_to(ROOT)))

    return figs


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Hawking's No-Boundary")
    parser.add_argument("--quick", action="store_true", help="Faster scan grid")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 72)
    print("COSMIC ENGINE — STAGE 3: HAWKING'S NO-BOUNDARY (exp12)")
    print("=" * 72)

    part_a, tensor_audit, geom = run_part_a()
    part_b, pots, fuzzy_scans, fuzzy_staro_55, wdw_p_neg1 = run_part_b(quick=args.quick)
    real_data = run_part_c(pots)
    part_d, flt_full = run_part_d(real_data)

    figs = generate_figures(geom, tensor_audit, fuzzy_staro_55, fuzzy_scans, wdw_p_neg1, real_data, part_d, flt_full)

    toy_payload = export_stage3_toy_payload(geom, tensor_audit, wdw_p_neg1, flt_full, fuzzy_scans, real_data)
    _save_json(OUT_DIR / "toy_payload.json", toy_payload)

    runtime_s = time.perf_counter() - t_start
    scorecard = {
        "experiment": "exp12_no_boundary",
        "mission_stage": "Stage 3 — Theory A: Hawking's No-Boundary",
        "quick_mode": bool(args.quick),
        "runtime_sec": round(runtime_s, 2),
        "figures": figs,
        "part_a_geometry_and_4d_riemann": part_a,
        "part_b_fuzzy_instantons_and_wdw": part_b,
        "part_c_real_telescope_confrontation": real_data,
        "part_d_red_team_battery": part_d,
    }
    _save_json(OUT_DIR / "scorecard.json", scorecard)
    print(f"\nCompleted exp12 in {runtime_s:.2f} s. Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
