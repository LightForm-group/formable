"""Tests for the TensileTest class."""

import unittest

import numpy as np

from formable.tensile_test import TensileTest


class PlasticStrainTestCase(unittest.TestCase):

    def setUp(self):
        # Linear hardening in Pa, E = 70 GPa:
        self.youngs_modulus = 70
        plastic = np.linspace(0, 0.3, 301)
        self.stress = 100e6 + 500e6 * plastic
        self.strain = plastic + self.stress / (self.youngs_modulus * 1e9)
        self.test = TensileTest(true_stress=self.stress, true_strain=self.strain,
                                youngs_modulus=self.youngs_modulus,
                                taylor_factor=3, plastic_range=[0.02, 0.25])

    def test_plastic_strain_removes_elastic_strain_in_pa(self):
        expected = self.strain - self.stress / 70e9
        plastic_strain = self.test.plastic_strain  # sets the plastic range indices
        idx = slice(*self.test._plastic_range_idx)
        np.testing.assert_allclose(plastic_strain, expected[idx])
        np.testing.assert_allclose(self.test.plastic_stress, self.stress[idx])
        self.assertTrue(np.all(self.test.plastic_strain > 0))

    def test_shear_stress_strain_use_taylor_factor(self):
        shear_stress, shear_strain = self.test.get_shear_stress_strain(3)
        np.testing.assert_allclose(shear_strain, 3 * self.test.plastic_strain)
        np.testing.assert_allclose(shear_stress, self.test.plastic_stress / 3)


class ValidationTestCase(unittest.TestCase):

    def test_true_stress_strain_lengths_must_match(self):
        with self.assertRaisesRegex(ValueError, 'same length'):
            TensileTest(true_stress=[1e8, 2e8, 3e8], true_strain=[0.01, 0.02])

    def test_eng_stress_strain_lengths_must_match(self):
        with self.assertRaisesRegex(ValueError, 'same length'):
            TensileTest(eng_stress=[1e8, 2e8, 3e8], eng_strain=[0.01, 0.02])


if __name__ == '__main__':
    unittest.main()
