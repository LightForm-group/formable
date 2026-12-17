"""Tests for the Taylor-factor fitting process."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from formable.levenberg_marquardt import FittingParameter, LMFitterOptimisation
from formable.tensile_test import TensileTest
from formable.taylor_factor_fitting import (
    TaylorFactorFitter,
    get_matched_stress_error,
    hardening_curve,
    solve_taylor_factor,
)

YOUNGS_MODULUS = 70  # GPa
TRUE_LAW = {'h_0_sl-sl': 450e6, 'xi_0_sl': 27e6, 'xi_inf_sl': 140e6, 'a_sl': 2.25}


def law_args(law):
    return {'h_0': law['h_0_sl-sl'], 'xi_0': law['xi_0_sl'],
            'xi_inf': law['xi_inf_sl'], 'a': law['a_sl']}


def fake_simulation(law, strain, latent=1.3):
    """Polycrystal-like response: a strain-dependent Taylor factor and a latent
    hardening factor that the single-system law does not include."""
    plastic_strain = np.linspace(0, strain, 400)[1:]
    taylor_factor = 2.2 + 0.35 * (1 - np.exp(-plastic_strain / 0.01))
    stress = taylor_factor * hardening_curve(
        latent * taylor_factor * plastic_strain, **law_args(law))
    true_strain = plastic_strain + stress / (YOUNGS_MODULUS * 1e9)
    return TensileTest(true_stress=stress, true_strain=true_strain,
                       youngs_modulus=YOUNGS_MODULUS, plastic_range=[0.02, 0.2])


def make_params(law):
    return {'Al': {'h_0_sl-sl': law['h_0_sl-sl'], 'xi_0_sl': [law['xi_0_sl']],
                   'xi_inf_sl': [law['xi_inf_sl']], 'a_sl': law['a_sl']}}


def make_fitting_params(law, bounds=None):
    bounds = bounds or {}
    return [
        FittingParameter('Al__h_0_sl-sl', [law['h_0_sl-sl']], ['Al', 'h_0_sl-sl'], 0.05,
                         bounds=bounds.get('h_0_sl-sl')),
        FittingParameter('Al__xi_0_sl__0', [law['xi_0_sl']], ['Al', 'xi_0_sl', 0], 0.05,
                         bounds=bounds.get('xi_0_sl')),
        FittingParameter('Al__xi_inf_sl__0', [law['xi_inf_sl']], ['Al', 'xi_inf_sl', 0],
                         0.05, bounds=bounds.get('xi_inf_sl')),
    ]


class HardeningCurveTestCase(unittest.TestCase):

    def _numerical(self, gamma, h_0, xi_0, xi_inf, a):
        def rhs(_, xi):
            u = 1 - xi / xi_inf
            return h_0 * np.abs(u) ** a * np.sign(u)
        sol = solve_ivp(rhs, (0, gamma[-1]), [xi_0], t_eval=gamma, rtol=1e-10,
                        atol=1e-3)
        return sol.y[0]

    def test_matches_numerical_integration(self):
        gamma = np.linspace(0, 0.6, 50)
        for a in (2.25, 1.0, 1.5):
            for xi_0 in (27e6, 200e6):  # hardening and softening
                with self.subTest(a=a, xi_0=xi_0):
                    args = {'h_0': 450e6, 'xi_0': xi_0, 'xi_inf': 140e6, 'a': a}
                    np.testing.assert_allclose(
                        hardening_curve(gamma, **args), self._numerical(gamma, **args),
                        rtol=1e-6)

    def test_starts_at_initial_and_tends_to_saturation(self):
        xi = hardening_curve([0, 1e6], h_0=450e6, xi_0=27e6, xi_inf=140e6, a=2.25)
        self.assertAlmostEqual(xi[0], 27e6)
        self.assertAlmostEqual(xi[1] / 140e6, 1, places=3)

    def test_saturates_at_finite_slip_for_a_below_one(self):
        xi = hardening_curve([0.0, 5.0], h_0=450e6, xi_0=27e6, xi_inf=140e6, a=0.5)
        self.assertEqual(xi[1], 140e6)


class SolveTaylorFactorTestCase(unittest.TestCase):

    def test_recovers_known_taylor_factor(self):
        plastic_strain = np.linspace(1e-3, 0.2, 30)
        taylor_factor = 2.2 + 0.4 * plastic_strain
        stress = taylor_factor * hardening_curve(
            taylor_factor * plastic_strain, **law_args(TRUE_LAW))
        np.testing.assert_allclose(
            solve_taylor_factor(stress, plastic_strain, TRUE_LAW), taylor_factor,
            rtol=1e-9)

    def test_stress_in_wrong_units_raises(self):
        with self.assertRaises(ValueError):
            solve_taylor_factor([300.0], [0.05], TRUE_LAW)  # MPa, not Pa


class TaylorFactorFitterTestCase(unittest.TestCase):

    def setUp(self):
        self.exp = fake_simulation(TRUE_LAW, 0.25)
        self.start = {'h_0_sl-sl': 400e6, 'xi_0_sl': 30e6, 'xi_inf_sl': 95e6,
                      'a_sl': 2.25}

    def _fitter(self, start=None, bounds=None):
        start = start or self.start
        return TaylorFactorFitter(self.exp, make_params(start),
                                  make_fitting_params(start, bounds))

    def _run(self, fitter, num_iterations):
        for _ in range(num_iterations):
            law = fitter.get_hardening_parameters(-1)
            fitter.add_simulated_tensile_tests(fake_simulation(law, 0.25))

    def test_converges_to_true_parameters(self):
        fitter = self._fitter()
        self._run(fitter, 6)
        found = fitter.get_hardening_parameters(-1)
        for name in ('h_0_sl-sl', 'xi_0_sl', 'xi_inf_sl'):
            self.assertAlmostEqual(found[name] / TRUE_LAW[name], 1, places=3, msg=name)
        self.assertLess(fitter.iterations[-1].error, 1e-3 * fitter.iterations[0].error)

    def test_true_parameters_are_a_fixed_point(self):
        fitter = self._fitter(start=TRUE_LAW)
        self._run(fitter, 1)
        self.assertLess(fitter.get_parameter_change(), 1e-6)
        self.assertTrue(fitter.is_converged(parameter_change_tolerance=1e-4))

    def test_convergence_tests(self):
        fitter = self._fitter()
        self.assertFalse(fitter.is_converged(error_tolerance=1e9))
        self._run(fitter, 1)
        self.assertFalse(fitter.is_converged())
        self.assertFalse(fitter.is_converged(error_tolerance=1e6,
                                             parameter_change_tolerance=1e-3))
        self.assertTrue(fitter.is_converged(error_tolerance=1e9))

    def test_bounds_respected(self):
        fitter = self._fitter(bounds={'xi_inf_sl': (50e6, 120e6)})
        self._run(fitter, 2)
        values = fitter.fitting_params[2].values * fitter.fitting_params[2].scale
        self.assertTrue(np.all(values <= 120e6 * (1 + 1e-12)))
        self.assertAlmostEqual(values[-1], 120e6)

    def test_fixed_parameters_unchanged(self):
        fitter = TaylorFactorFitter(
            self.exp, make_params(self.start), make_fitting_params(self.start)[:2])
        self._run(fitter, 2)
        params = fitter.get_new_single_crystal_params(-1)
        self.assertEqual(params['Al']['xi_inf_sl'], [95e6])
        self.assertEqual(params['Al']['a_sl'], 2.25)

    def test_list_of_tests_uses_first(self):
        fitter_a, fitter_b = self._fitter(), self._fitter()
        sim = fake_simulation(self.start, 0.25)
        other = fake_simulation(TRUE_LAW, 0.25)
        fitter_a.add_simulated_tensile_tests(sim)
        fitter_b.add_simulated_tensile_tests([sim, other, other, other])
        self.assertEqual(fitter_a.get_hardening_parameters(-1),
                         fitter_b.get_hardening_parameters(-1))

    def test_missing_hardening_parameter_raises(self):
        params = make_params(self.start)
        del params['Al']['a_sl']
        with self.assertRaises(ValueError):
            TaylorFactorFitter(self.exp, params, make_fitting_params(self.start))

    def test_non_hardening_parameter_raises(self):
        param = FittingParameter('Al__n_sl', [20], ['Al', 'n_sl'], 0.05)
        with self.assertRaises(ValueError):
            TaylorFactorFitter(self.exp, make_params(self.start), [param])

    def test_json_round_trip(self):
        fitter = self._fitter(bounds={'xi_inf_sl': (50e6, 300e6)})
        self._run(fitter, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = fitter.to_json_file(Path(tmp) / 'fitter.json')
            json.loads(path.read_text())
            restored = TaylorFactorFitter.from_json_file(path)
        self.assertEqual(restored.get_hardening_parameters(-1),
                         fitter.get_hardening_parameters(-1))
        self.assertEqual([i.error for i in restored.iterations],
                         [i.error for i in fitter.iterations])
        # A restored fitter continues the fitting the same way:
        self._run(fitter, 1)
        self._run(restored, 1)
        self.assertEqual(restored.get_hardening_parameters(-1),
                         fitter.get_hardening_parameters(-1))

    def test_error_matches_levenberg_marquardt(self):
        sim = fake_simulation(self.start, 0.25)
        error, _, _ = get_matched_stress_error(self.exp, sim)
        lm_fitter = type('LM', (), {'exp_tensile_test': self.exp})()
        opt = LMFitterOptimisation(None, [sim], _delay_validation=True)
        opt.lm_fitter = lm_fitter
        exp_idx, sim_idx = opt._get_strain_idx()
        opt.exp_strain_idx, opt.sim_strain_idx = exp_idx, sim_idx
        lm_error = np.mean(np.abs(opt.get_exp_stress() - opt.get_sim_stress(0)))
        self.assertEqual(error, lm_error)


if __name__ == '__main__':
    unittest.main()
