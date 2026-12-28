"""Unit tests for src/quantum_core.py (shared Mission Spine II quantum/aqueous primitives)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src import quantum_core as qc


class TestBasisAndWaterPhysics(unittest.TestCase):
    def test_choose_basis_requires_diffuse_for_anions(self) -> None:
        self.assertEqual(qc.choose_basis_for_charge(0), ("def2-SVP", "def2-TZVP"))
        self.assertEqual(qc.choose_basis_for_charge(+1), ("def2-SVP", "def2-TZVP"))
        self.assertEqual(qc.choose_basis_for_charge(-1), ("def2-SVPD", "def2-TZVPD"))
        self.assertEqual(qc.choose_basis_for_charge(-2), ("def2-SVPD", "def2-TZVPD"))
        self.assertEqual(qc.choose_basis_for_charge(0, force_diffuse=True), ("def2-SVPD", "def2-TZVPD"))

    def test_basis_pair_for_tier(self) -> None:
        self.assertEqual(qc.basis_pair_for_tier("svp_tzvp"), ("def2-SVP", "def2-TZVP"))
        self.assertEqual(qc.basis_pair_for_tier("svpd_tzvpd"), ("def2-SVPD", "def2-TZVPD"))
        with self.assertRaises(ValueError):
            qc.basis_pair_for_tier("unknown_tier")

    def test_water_pkw_and_dielectric_across_liquid_range(self) -> None:
        self.assertAlmostEqual(qc.water_pkw(298.15), 14.00, places=2)
        self.assertAlmostEqual(qc.water_pkw(353.15), 12.60, places=2)
        self.assertGreater(qc.water_pkw(273.15), qc.water_pkw(298.15))
        self.assertGreater(qc.water_pkw(298.15), qc.water_pkw(353.15))
        self.assertGreater(qc.water_pkw(353.15), qc.water_pkw(373.15))

        self.assertAlmostEqual(qc.water_dielectric_ref(298.15), 78.4, delta=0.2)
        self.assertAlmostEqual(qc.water_dielectric_ref(353.15), 60.9, delta=0.4)

        # Hot neutral water has ~25x higher [OH-] than 25 C water (BUG-R4-01 guard)
        oh_298 = qc.oh_molarity_from_ph(7.0, 298.15)
        oh_353 = qc.oh_molarity_from_ph(7.0, 353.15)
        self.assertAlmostEqual(oh_298, 1.0e-7, delta=5e-9)
        self.assertAlmostEqual(oh_353, 10.0 ** (7.0 - 12.60), delta=2e-7)

        with self.assertRaises(ValueError):
            qc.water_pkw(250.0)
        with self.assertRaises(ValueError):
            qc.water_pkw(400.0)

    def test_diffusion_capped_rate_respects_molecularity(self) -> None:
        k_fast = 1.0e13
        # Unimolecular reaction is NOT capped by bimolecular encounter diffusion
        self.assertEqual(qc.diffusion_capped_rate(k_fast, 298.15, molecularity=1), k_fast)

        # Bimolecular and termolecular steps are harmonically capped by k_diff(T)
        k_diff_298 = qc.water_diffusion_k_bimol(298.15)
        k_eff_2 = qc.diffusion_capped_rate(k_fast, 298.15, molecularity=2)
        k_eff_3 = qc.diffusion_capped_rate(k_fast, 298.15, molecularity=3)
        self.assertAlmostEqual(k_eff_2, k_diff_298, delta=k_diff_298 * 1e-3)
        self.assertEqual(k_eff_2, k_eff_3)

        k_slow = 1.5e-2
        self.assertAlmostEqual(qc.diffusion_capped_rate(k_slow, 298.15, molecularity=2), k_slow, places=8)

        with self.assertRaises(ValueError):
            qc.diffusion_capped_rate(-1.0, 298.15, molecularity=2)


class TestHessianSpinAndTunneling(unittest.TestCase):
    def test_hess_2d_to_4d_uses_exact_transpose_not_naive_reshape(self) -> None:
        n_at = 3
        h2d = np.zeros((3 * n_at, 3 * n_at), dtype=float)
        for i in range(n_at):
            for a in range(3):
                for j in range(n_at):
                    for b in range(3):
                        h2d[3 * i + a, 3 * j + b] = 1000 * i + 100 * j + 10 * a + b

        h4d = qc.hess_2d_to_4d(h2d, n_at)
        self.assertEqual(h4d.shape, (n_at, n_at, 3, 3))
        for i in range(n_at):
            for j in range(n_at):
                for a in range(3):
                    for b in range(3):
                        self.assertEqual(h4d[i, j, a, b], 1000 * i + 100 * j + 10 * a + b)

        # Round-trip back to 2D
        np.testing.assert_array_equal(qc.hess_4d_to_2d(h4d), h2d)

        with self.assertRaises(ValueError):
            qc.hess_2d_to_4d(np.zeros((5, 5)), n_at)

    def test_filter_positive_real_freqs_au_strips_imaginary_and_nonpositive(self) -> None:
        raw = np.array([0.0 + 0.002j, -0.0005 + 0.0j, 0.0 + 0.0j, 0.004 + 0.0j, 0.015 + 1e-15j])
        pos, n_filtered = qc.filter_positive_real_freqs_au(raw)
        self.assertEqual(n_filtered, 3)
        np.testing.assert_allclose(pos, [0.004, 0.015])

    def test_verify_reaction_spin_balance_exact_clebsch_gordan(self) -> None:
        # All closed-shell singlets
        res_singlet = qc.verify_reaction_spin_balance([0, 0], 0, [0])
        self.assertTrue(res_singlet["spin_ok"])
        self.assertTrue(res_singlet["all_closed_shell_singlets"])

        # Two doublets (2S=1, 1) can couple to a singlet TS (2S=0) and singlet product
        res_rad = qc.verify_reaction_spin_balance([1, 1], 0, [0])
        self.assertTrue(res_rad["spin_ok"])
        self.assertEqual(res_rad["reactant_reachable_2S"], [0, 2])

        # Quartet + singlet (2S=3, 0) CANNOT reach doublet TS (2S=1) even though parity matches!
        res_bad = qc.verify_reaction_spin_balance([3, 0], 1, [1, 0])
        self.assertFalse(res_bad["spin_ok"])

        with self.assertRaises(ValueError):
            qc.verify_reaction_spin_balance([-1], 0, [0])

    def test_choose_primary_tunneling_unified_switch(self) -> None:
        method, kappa, broken, note = qc.choose_primary_tunneling(-650.0, 1.41, 1.62)
        self.assertEqual(method, "Eckart_asymmetric_1D")
        self.assertAlmostEqual(kappa, 1.62)
        self.assertFalse(broken)
        self.assertIsNone(note)

        # Triggers breakdown on |nu*| > 1800 cm^-1
        method2, kappa2, broken2, note2 = qc.choose_primary_tunneling(-1950.0, 4.7, 50.0)
        self.assertEqual(method2, "Wigner_conservative")
        self.assertAlmostEqual(kappa2, 4.7)
        self.assertTrue(broken2)
        self.assertIn("1800", note2 or "")

        # Triggers breakdown on kappa_eckart > 1000 or non-finite
        method3, kappa3, broken3, note3 = qc.choose_primary_tunneling(-1200.0, 2.4, 2500.0)
        self.assertEqual(method3, "Wigner_conservative")
        self.assertAlmostEqual(kappa3, 2.4)
        self.assertTrue(broken3)
        self.assertIn("1000", note3 or "")

        method4, kappa4, broken4, _ = qc.choose_primary_tunneling(-1200.0, 2.4, math.inf)
        self.assertEqual(method4, "Wigner_conservative")
        self.assertTrue(broken4)


class TestPySCFCoreIntegration(unittest.TestCase):
    def test_df_solvent_scf_and_origin_independent_com_dipole_on_oh_minus(self) -> None:
        symbols = ["O", "H"]
        coords_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.968]], dtype=float)
        shift = np.array([5.25, -3.10, 2.40], dtype=float)
        coords_b = coords_a + shift

        opt_basis, _ = qc.choose_basis_for_charge(-1)
        self.assertEqual(opt_basis, "def2-SVPD")

        mf_a = qc.build_df_solvent_mf(
            symbols, coords_a, basis=opt_basis, charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, grid_level=1, lebedev_order=11,
        )
        mf_b = qc.build_df_solvent_mf(
            symbols, coords_b, basis=opt_basis, charge=-1, spin=0,
            solvent_model="IEF-PCM", eps=78.4, grid_level=1, lebedev_order=11,
        )

        self.assertTrue(mf_a.converged)
        self.assertTrue(mf_b.converged)
        self.assertFalse(mf_a.mol.symmetry)
        self.assertEqual(mf_a.with_df.auxbasis, qc.DF_AUXBASIS)

        dip_a, _ = qc.com_dipole_debye(mf_a, symbols, coords_a)
        dip_b, _ = qc.com_dipole_debye(mf_b, symbols, coords_b)
        self.assertAlmostEqual(dip_a, dip_b, delta=1e-3)
        self.assertGreater(dip_a, 0.5)

    def test_native_pyscf_thermo_summary_on_h2_2d_hessian(self) -> None:
        symbols = ["H", "H"]
        coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.745]], dtype=float)
        mf = qc.build_df_solvent_mf(
            symbols, coords, basis="def2-SVP", charge=0, spin=0,
            solvent_model=None, grid_level=1,
        )
        self.assertTrue(mf.converged)
        h4d = mf.Hessian().kernel()
        h2d = qc.hess_4d_to_2d(h4d)
        th = qc.native_pyscf_thermo_summary(
            symbols, coords, float(mf.e_tot), h2d, basis="def2-SVP", charge=0, spin=0
        )
        self.assertEqual(th["n_positive_modes"], 1)
        self.assertEqual(th["n_imag_or_nonpos_filtered"], 0)
        self.assertGreater(th["ZPE_ha"], 0.005)
        self.assertLess(th["G_tot_ha"], float(mf.e_tot) + 0.02)


class TestSharedKineticsAndStructureHelpers(unittest.TestCase):
    def test_formaldehyde_hydration_free_fractions(self) -> None:
        self.assertAlmostEqual(qc.FREE_CH2O_FRAC_298K, 0.000929352, places=8)
        self.assertAlmostEqual(qc.FREE_CH2O_FRAC_353K, 0.006264723, places=8)
        self.assertAlmostEqual(qc.free_ch2o_fraction(298.15), qc.FREE_CH2O_FRAC_298K, places=8)
        self.assertAlmostEqual(qc.free_ch2o_fraction(353.15), qc.FREE_CH2O_FRAC_353K, places=8)
        self.assertGreater(qc.free_ch2o_fraction(353.15), qc.free_ch2o_fraction(298.15) * 6.5)

        with self.assertRaises(ValueError):
            qc.free_ch2o_fraction(250.0)
        with self.assertRaises(ValueError):
            qc.free_ch2o_fraction(400.0)

    def test_std_1atm_to_1m_kcal_thermodynamics(self) -> None:
        dG_298 = qc.std_1atm_to_1m_kcal(298.15)
        dG_353 = qc.std_1atm_to_1m_kcal(353.15)
        # 1 atm -> 1 M ideal compression is +1.89 kcal/mol at 298.15 K
        self.assertAlmostEqual(dG_298, 1.894, delta=0.01)
        self.assertAlmostEqual(dG_353, 2.361, delta=0.02)
        self.assertGreater(dG_353, dG_298)

        with self.assertRaises(ValueError):
            qc.std_1atm_to_1m_kcal(-10.0)

    def test_formula_counts_and_formula_str(self) -> None:
        syms_glycolaldehyde = ["C", "H", "O", "C", "H", "H", "H", "O"]
        counts = qc.formula_counts(syms_glycolaldehyde)
        self.assertEqual(counts, {"C": 2, "H": 4, "O": 2})

        self.assertEqual(qc.formula_str(syms_glycolaldehyde), "C2H4O2")
        self.assertEqual(qc.formula_str(syms_glycolaldehyde, charge=-1), "C2H4O2-")
        self.assertEqual(qc.formula_str(syms_glycolaldehyde, charge=-2), "C2H4O22-")
        self.assertEqual(qc.formula_str(syms_glycolaldehyde, charge=+1), "C2H4O2+")
        self.assertEqual(qc.formula_str(["H", "H", "O"]), "H2O")

    def test_format_xyz_structure(self) -> None:
        symbols = ["O", "H", "H"]
        coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]], dtype=float)
        xyz_str = qc.format_xyz(symbols, coords, comment="water molecule")
        lines = xyz_str.strip().splitlines()
        self.assertEqual(lines[0], "3")
        self.assertEqual(lines[1], "water molecule")
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[2].startswith("O"))
        self.assertTrue(lines[3].startswith("H"))


if __name__ == "__main__":
    unittest.main()

