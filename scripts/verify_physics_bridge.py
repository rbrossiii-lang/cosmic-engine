#!/usr/bin/env python3
"""
End-to-End Verification & Context-Graph Audit for `src/physics_bridge.py` and `ARCHITECTURE.md`.

Checks:
  1. Full 6-engine Planck18 baseline run (`evaluate_universe`) + fast vs CAMB agreement.
  2. Counterfactual sensitivity tests across BBN (ombh2 -> eta0b), Dark Energy (w0wa PPF + Colossus),
     Stellar Hoyle resonance (+0.05 MeV), and Quantum Chemistry (+5% alpha_em).
  3. PRyMordial global-state isolation (re-running Planck18 BBN after counterfactual matches to < 1e-10).
  4. Programmatic ARCHITECTURE.md file-path & AST symbol integrity audit.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.physics_bridge import (  # noqa: E402
    KB_MEV_PER_K,
    SM_ALPHA_EM,
    UniverseState,
    evaluate_universe,
    run_bbn,
    run_chemistry,
    run_cmb_and_background,
    run_halos,
    run_stellar_nuclear,
)


def test_planck18_full_stack():
    print("\n=== [Test 1/3] End-to-End Planck18 Full-Stack Run (6 Engines) ===")
    state = UniverseState.planck18()
    report = evaluate_universe(state, stages=("inflation", "bbn", "cmb", "halos", "stellar", "chemistry"))
    print(report.summary_table())

    assert report.inflation is not None and report.inflation.is_valid
    assert 0.960 < report.inflation.n_s < 0.970, f"Unexpected n_s={report.inflation.n_s}"
    assert 0.002 < report.inflation.r_005 < 0.006, f"Unexpected r_005={report.inflation.r_005}"

    assert report.bbn is not None
    assert abs(report.bbn.n_eff - 3.0444) < 0.005, f"Unexpected Neff={report.bbn.n_eff}"
    assert 0.240 < report.bbn.yp_bbn < 0.252, f"Unexpected Yp_BBN={report.bbn.yp_bbn}"
    assert 2.2e-5 < report.bbn.d_over_h < 2.8e-5, f"Unexpected D/H={report.bbn.d_over_h}"

    assert report.cmb is not None and report.cmb.used_camb
    assert report.cmb.r_drag_rel_diff_pct is not None
    assert abs(report.cmb.r_drag_rel_diff_pct) < 0.5, f"r_drag diff={report.cmb.r_drag_rel_diff_pct}%"
    assert report.cmb.sigma8_rel_diff_pct is not None
    assert abs(report.cmb.sigma8_rel_diff_pct) < 1.0, f"sigma8 diff={report.cmb.sigma8_rel_diff_pct}%"

    assert report.halos is not None
    assert 1.35 < report.halos.r_lagrangian_mpc_h < 1.45
    assert 1.9 < report.halos.sigma_m[0.0] < 2.3
    assert math.isfinite(report.halos.dn_dlnm[0.0]) and report.halos.dn_dlnm[0.0] > 0.0
    assert 0.0 < report.halos.f_coll_ps[0.0] < 1.0

    assert report.stellar is not None
    assert abs(report.stellar.binding_c12_mev_per_nucleon - 7.680) < 0.02
    assert math.isfinite(report.stellar.rate_3alpha_sm) and report.stellar.rate_3alpha_sm > 0.0
    assert math.isfinite(report.stellar.rate_c12_ag) and report.stellar.rate_c12_ag > 0.0

    assert report.chemistry is not None
    assert abs(report.chemistry.h2o_e_tot_ha - (-75.9834)) < 0.02
    assert 2.4 < report.chemistry.h2o_dipole_debye_sm < 2.9
    assert report.chemistry.h2o_atomization_ev_sm > 5.0

    # Ensure JSON serialization works cleanly
    payload = report.to_dict()
    assert payload["state"]["name"] == "Planck18"
    return report


def test_counterfactual_sensitivity_and_isolation(baseline_report):
    print("\n=== [Test 2/3] Counterfactual Sensitivity & Zero-State-Leak Checks ===")

    # 1. BBN baryon shift (verifies PRyMini.eta0b synchronization!)
    low_baryon = UniverseState.counterfactual(name="LowBaryon", ombh2=0.018)
    bbn_low = run_bbn(low_baryon)
    print(f"  Low-baryon BBN (ombh2=0.018): eta10={bbn_low.eta10:.3f}, D/H={bbn_low.d_over_h:.4e} (baseline {baseline_report.bbn.d_over_h:.4e})")
    assert bbn_low.d_over_h > 3.0e-5, f"Expected D/H > 3.0e-5 at low ombh2, got {bbn_low.d_over_h}"

    # 1b. BBN nuclear-rate library switch (PRIMAT vs NACRE II)
    bbn_nacre = run_bbn(UniverseState.planck18(), nuclear_rates="nacreii")
    print(f"  NACRE II BBN (Planck18): Yp_BBN={bbn_nacre.yp_bbn:.5f}, D/H={bbn_nacre.d_over_h:.4e} (vs PRIMAT {baseline_report.bbn.d_over_h:.4e})")
    assert abs(bbn_nacre.d_over_h - baseline_report.bbn.d_over_h) > 1e-8

    # 2. State isolation: re-run Planck18 BBN after counterfactual + NACRE II
    bbn_repeat = run_bbn(UniverseState.planck18())
    dh_diff = abs(bbn_repeat.d_over_h - baseline_report.bbn.d_over_h)
    yp_diff = abs(bbn_repeat.yp_bbn - baseline_report.bbn.yp_bbn)
    print(f"  BBN state isolation check: |d(D/H)|={dh_diff:.2e}, |d(Yp)|={yp_diff:.2e}")
    assert dh_diff < 1e-10 and yp_diff < 1e-10, f"PRyMordial state bleed detected: dh_diff={dh_diff}, yp_diff={yp_diff}"

    # 3. Dark Energy phantom crossing (DESI DR2 w0=-0.84, wa=-0.64)
    desi_state = UniverseState.desi_dr2_w0wa()
    cmb_desi = run_cmb_and_background(desi_state, use_camb=True)
    halos_desi = run_halos(desi_state, sigma8_override=cmb_desi.sigma8_camb)
    print(
        f"  DESI DR2 w0waCDM: CAMB sigma8={cmb_desi.sigma8_camb:.4f} (vs Planck18 {baseline_report.cmb.sigma8_camb:.4f}), "
        f"Halo dn/dlnM(z=0)={halos_desi.dn_dlnm[0.0]:.3e}"
    )
    assert cmb_desi.sigma8_camb is not None and math.isfinite(cmb_desi.sigma8_camb)
    assert abs(cmb_desi.sigma8_camb - baseline_report.cmb.sigma8_camb) > 1e-3
    assert math.isfinite(halos_desi.dn_dlnm[0.0]) and halos_desi.dn_dlnm[0.0] > 0.0

    # 4. Stellar Hoyle resonance shift (+0.05 MeV)
    hoyle_shift = 0.05
    temp_k = 1.5e8
    hoyle_state = UniverseState.counterfactual(name="HoyleShift", hoyle_energy_shift_mev=hoyle_shift)
    st_hoyle = run_stellar_nuclear(hoyle_state, temp_k=temp_k)
    expected_factor = math.exp(-hoyle_shift / (KB_MEV_PER_K * temp_k))
    actual_factor = st_hoyle.rate_3alpha_effective / baseline_report.stellar.rate_3alpha_sm
    rel_err = abs(actual_factor - expected_factor) / expected_factor
    print(f"  Hoyle +0.05 MeV factor: actual={actual_factor:.6e}, expected={expected_factor:.6e}, rel_err={rel_err:.2e}")
    assert rel_err < 1e-6

    # 5. Fine-structure constant shift (+5% alpha_em)
    alpha_high = UniverseState.counterfactual(name="HighAlpha", alpha_em=SM_ALPHA_EM * 1.05)
    ch_high = run_chemistry(alpha_high)
    d0_ratio = ch_high.h2o_atomization_ev_scaled / baseline_report.chemistry.h2o_atomization_ev_sm
    bond_ratio = ch_high.oh_bond_angstrom_scaled / baseline_report.chemistry.oh_bond_angstrom_sm
    print(f"  Chemistry +5% alpha_em: D0 ratio={d0_ratio:.6f} (expect {1.05**2:.6f}), r_OH ratio={bond_ratio:.6f} (expect {1.0/1.05:.6f})")
    assert abs(d0_ratio - 1.05 ** 2) < 1e-9
    assert abs(bond_ratio - 1.0 / 1.05) < 1e-9


def test_architecture_integrity():
    print("\n=== [Test 3/3] Context-Graph (`ARCHITECTURE.md`) Integrity Audit ===")
    arch_path = REPO_ROOT / "ARCHITECTURE.md"
    arch_text = arch_path.read_text(encoding="utf-8")

    # 1. Verify backticked repo file/directory paths exist on disk
    # Extract tokens like `src/foo.py`, `scripts/bar.sh`, `data/x/`, `.agents/skills/.../SKILL.md`
    path_pattern = re.compile(
        r"`((?:\.agents/skills|src|experiments|scripts|data|results|docs|external)/[A-Za-z0-9_.\-/]+)`"
    )
    missing_paths = []
    checked_paths = set()
    for match in path_pattern.finditer(arch_text):
        rel = match.group(1)
        # Skip future Phase 7/8 planned targets or wildcards/placeholders
        if "*" in rel or rel in ("src/", "data/", "results/", "docs/", "experiments/"):
            continue
        if "exp07" in rel or "exp08" in rel:
            continue
        # Handle inline descriptions like `data/growth_rsd/` etc.
        clean_rel = rel.rstrip("/")
        checked_paths.add(clean_rel)
        if not (REPO_ROOT / clean_rel).exists():
            missing_paths.append(clean_rel)

    assert not missing_paths, f"Broken repo paths in ARCHITECTURE.md: {missing_paths}"
    print(f"  Verified {len(checked_paths)} repo paths in ARCHITECTURE.md exist on disk.")

    # 2. Verify src/*.py symbols referenced in Section 2 Ownership Matrix exist in AST
    section2_match = re.search(r"## 2\. Engine & Module Ownership Matrix(.*?)### Workspace Skills", arch_text, re.S)
    assert section2_match is not None, "Could not locate Section 2 table in ARCHITECTURE.md"
    section2 = section2_match.group(1)

    checked_symbols = 0
    missing_symbols = []
    for line in section2.splitlines():
        if not line.strip().startswith("|"):
            continue
        m_mod = re.search(r"`(src/[a-zA-Z0-9_]+\.py)`", line)
        if not m_mod:
            continue
        mod_rel = m_mod.group(1)
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 4:
            continue
        sym_col = cols[3]
        syms = re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", sym_col)
        tree = ast.parse((REPO_ROOT / mod_rel).read_text(encoding="utf-8"), mod_rel)
        defined = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for sym in syms:
            checked_symbols += 1
            if sym not in defined:
                missing_symbols.append((mod_rel, sym))

    assert not missing_symbols, f"Missing AST symbols referenced in ARCHITECTURE.md: {missing_symbols}"
    print(f"  Verified {checked_symbols} public symbols across src/*.py match AST definitions.")


def main():
    baseline = test_planck18_full_stack()
    test_counterfactual_sensitivity_and_isolation(baseline)
    test_architecture_integrity()
    print("\nALL PHYSICS BRIDGE & CONTEXT-GRAPH CHECKS PASSED!")


if __name__ == "__main__":
    main()
