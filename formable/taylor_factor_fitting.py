"""`formable.taylor_factor_fitting.py`

Fit crystal plasticity hardening parameters to a uniaxial tensile test with an iterated
Taylor-factor scaling, as an alternative to the Levenberg-Marquardt fitter in
`formable.levenberg_marquardt`.

Each iteration needs one simulated tensile test, run with the current parameters `p_k`.
At each matched strain the Taylor factor `M` linking the simulated polycrystal stress to
the single-crystal hardening curve of `p_k` is found from

    sigma_sim(eps_p) = M * xi_k(M * eps_p),

where `eps_p` is the plastic strain and `xi_k(gamma)` the slip resistance after a slip
`gamma`. The experimental stress is then scaled by the same `M(eps_p)` and the hardening
law is fitted to `(gamma = M * eps_p, xi = sigma_exp / M)` to give `p_{k+1}`. `M(eps_p)`
absorbs what the single-system law leaves out (texture, latent hardening, grain
interaction, rate sensitivity). If the simulation matches the experiment, the fit returns
`p_k`: the parameters that reproduce the experiment are a fixed point.

The hardening law is DAMASK's phenopowerlaw for one slip family,

    d xi / d gamma = h_0 * |1 - xi / xi_inf|^a * sign(1 - xi / xi_inf),

which is integrated in closed form. Parameters are recognised by their DAMASK names
(`h_0_sl-sl`, `xi_0_sl`, `xi_inf_sl`, `a_sl`); all four must be present in the
single-crystal parameters, and those not being fitted are held fixed.

Stresses are in Pa (SI), as in the simulated tensile tests.

"""

import copy
import json
from pathlib import Path

import numpy as np
from plotly import graph_objects
from plotly.subplots import make_subplots
from scipy.optimize import brentq, least_squares

from formable.levenberg_marquardt import FittingParameter
from formable.tensile_test import TensileTest
from formable.utils import find_nearest_index

HARDENING_PARAMETER_NAMES = ('h_0_sl-sl', 'xi_0_sl', 'xi_inf_sl', 'a_sl')


def hardening_curve(gamma, h_0, xi_0, xi_inf, a):
    """Slip resistance after slip `gamma` for the phenopowerlaw hardening law.

    Closed-form solution of
    `d xi / d gamma = h_0 * |1 - xi / xi_inf|^a * sign(1 - xi / xi_inf)`,
    with `xi(0) = xi_0`. `xi` approaches `xi_inf` from below (hardening) or above
    (softening); for `a < 1` it reaches `xi_inf` at a finite slip and stays there.

    Parameters
    ----------
    gamma : float or ndarray
        Accumulated slip (non-negative).
    h_0, xi_0, xi_inf, a : float
        Initial hardening rate, initial and saturation slip resistance, and exponent.

    Returns
    -------
    ndarray
        Slip resistance, same shape as `gamma`.

    """
    gamma = np.asarray(gamma, dtype=float)
    u_0 = 1.0 - xi_0 / xi_inf
    if u_0 == 0:
        return np.full_like(gamma, float(xi_0))
    rate = h_0 / xi_inf
    if np.isclose(a, 1.0):
        u = u_0 * np.exp(-rate * gamma)
    else:
        base = abs(u_0) ** (1.0 - a) + (a - 1.0) * rate * gamma
        u = np.sign(u_0) * np.clip(base, 0.0, None) ** (1.0 / (1.0 - a))
    return xi_inf * (1.0 - u)


def solve_taylor_factor(stress, plastic_strain, hardening_parameters, bounds=(0.5, 10.0)):
    """Find `M` with `stress = M * xi(M * plastic_strain)` at each point.

    Parameters
    ----------
    stress, plastic_strain : ndarray of shape (N,)
        Polycrystal stress and plastic strain (plastic strain positive).
    hardening_parameters : dict
        Values of `h_0_sl-sl`, `xi_0_sl`, `xi_inf_sl` and `a_sl`.
    bounds : tuple of float
        Interval searched for `M`.

    Returns
    -------
    ndarray of shape (N,)

    """
    law = _law_arguments(hardening_parameters)
    out = []
    for sigma, eps_p in zip(stress, plastic_strain):
        def func(taylor_factor):
            return taylor_factor * hardening_curve(taylor_factor * eps_p, **law) - sigma
        if func(bounds[0]) > 0 or func(bounds[1]) < 0:
            raise ValueError(
                f'No Taylor factor in {bounds} gives stress {sigma:.4g} at plastic '
                f'strain {eps_p:.4g}: check the stress units (Pa) and the parameters.'
            )
        out.append(brentq(func, *bounds, xtol=1e-12))
    return np.array(out)


def get_matched_stress_error(exp_tensile_test, sim_tensile_test):
    """Mean absolute stress difference between an experiment and a simulation.

    Strains are matched as in `LMFitterOptimisation`: every simulated increment up to
    the end of the experimental plastic range is paired with the nearest experimental
    strain.

    Returns
    -------
    tuple of (error, exp_strain_idx, sim_strain_idx)

    """
    max_idx = find_nearest_index(
        sim_tensile_test.true_strain, exp_tensile_test.plastic_range[1]
    )
    sim_strain_idx = np.arange(max_idx)
    exp_strain_idx = np.array([
        find_nearest_index(exp_tensile_test.true_strain, strain)
        for strain in sim_tensile_test.true_strain[:max_idx]
    ], dtype=int)
    error = float(np.mean(np.abs(
        exp_tensile_test.true_stress[exp_strain_idx] -
        sim_tensile_test.true_stress[sim_strain_idx]
    )))
    return error, exp_strain_idx, sim_strain_idx


class TaylorFactorIteration(object):
    'One simulated tensile test and the parameter update derived from it.'

    def __init__(self, sim_tensile_test, error, plastic_strain, taylor_factor,
                 fit_residual):
        self.sim_tensile_test = sim_tensile_test
        self.error = float(error)
        self.plastic_strain = np.asarray(plastic_strain, dtype=float)
        self.taylor_factor = np.asarray(taylor_factor, dtype=float)
        self.fit_residual = float(fit_residual)

    def to_dict(self):
        'Represent as a JSON-compatible dict.'
        return {
            'sim_tensile_test': self.sim_tensile_test.to_dict(),
            'error': self.error,
            'plastic_strain': self.plastic_strain.tolist(),
            'taylor_factor': self.taylor_factor.tolist(),
            'fit_residual': self.fit_residual,
        }

    @classmethod
    def from_dict(cls, dct):
        dct = copy.deepcopy(dct)
        dct['sim_tensile_test'] = TensileTest(**dct['sim_tensile_test'])
        return cls(**dct)

    def __repr__(self):
        return '{}(error={!r}, taylor_factor=[{:.3f} .. {:.3f}])'.format(
            self.__class__.__name__,
            self.error,
            self.taylor_factor[0] if self.taylor_factor.size else np.nan,
            self.taylor_factor[-1] if self.taylor_factor.size else np.nan,
        )


class TaylorFactorFitter(object):
    """Find crystal plasticity hardening parameters by iterated Taylor-factor scaling.

    Used like `LMFitter`: add the simulated tensile test run with the current
    parameters, then simulate the parameters it proposes
    (`get_new_single_crystal_params(-1)`), until `is_converged`.

    """

    FIG_WIDTH = 760
    FIG_HEIGHT = 380
    FIG_MARG = {'t': 80, 'l': 60, 'r': 50, 'b': 80}

    def __init__(self, exp_tensile_test, single_crystal_parameters, fitting_params,
                 iterations=None, min_plastic_strain=2e-4, taylor_factor_bounds=(0.5, 10.0)):
        """
        Parameters
        ----------
        exp_tensile_test : TensileTest
            The experimental data to which the parameters should be fit; its
            `youngs_modulus` (GPa) is used to take the elastic strain off both curves.
        single_crystal_parameters : dict or list
            Material parameters, arbitrarily nested and JSON-compatible. The dict that
            holds the hardening parameters must contain all of `h_0_sl-sl`, `xi_0_sl`,
            `xi_inf_sl` and `a_sl`.
        fitting_params : list of FittingParameter
            The parameters to fit, each with an `address` within
            `single_crystal_parameters` (e.g. `['Al', 'xi_0_sl', 0]`). Their `bounds`
            are respected; `perturbation` is not used.
        iterations : list of TaylorFactorIteration, optional
            Earlier iterations, when restoring a fitter.
        min_plastic_strain : float
            Matched points with less plastic strain are not used in the fit.
        taylor_factor_bounds : tuple of float
            Interval searched for the Taylor factor.

        """
        self.exp_tensile_test = exp_tensile_test
        self.single_crystal_parameters = single_crystal_parameters
        self.iterations = iterations or []
        self.min_plastic_strain = min_plastic_strain
        self.taylor_factor_bounds = tuple(taylor_factor_bounds)

        self.fitting_params = self._validate_fitting_params(fitting_params)
        self._law_address = self._get_law_address()
        self._visual = None

    def _validate_fitting_params(self, fitting_params):
        if not fitting_params:
            raise ValueError('At least one fitting parameter is required.')
        for param in fitting_params:
            if len(param.values) != len(self.iterations) + 1:
                raise ValueError('If there are N iterations, each fitting parameter '
                                 'must have N + 1 values.')
            if not any(i in HARDENING_PARAMETER_NAMES for i in param.address):
                raise ValueError(
                    f'Fitting parameter {param.name!r} (address {param.address}) is not '
                    f'one of the hardening parameters {HARDENING_PARAMETER_NAMES}.'
                )
        return fitting_params

    def _get_law_address(self):
        'Address of the dict holding the hardening parameters.'
        addresses = set()
        for param in self.fitting_params:
            idx = next(i for i, key in enumerate(param.address)
                       if key in HARDENING_PARAMETER_NAMES)
            addresses.add(tuple(param.address[:idx]))
        if len(addresses) != 1:
            raise ValueError('All fitting parameters must belong to the same hardening '
                             'law (one phase).')
        address = list(addresses.pop())
        law = _get_by_address(self.single_crystal_parameters, address)
        missing = [i for i in HARDENING_PARAMETER_NAMES if i not in law]
        if missing:
            raise ValueError(
                f'single_crystal_parameters at {address} lacks {missing}; all of '
                f'{HARDENING_PARAMETER_NAMES} are needed (fixed ones included).'
            )
        return address

    def to_dict(self):
        'Represent as a JSON-compatible dict.'
        return {
            'exp_tensile_test': self.exp_tensile_test.to_dict(),
            'single_crystal_parameters': self.single_crystal_parameters,
            'fitting_params': [i.to_dict() for i in self.fitting_params],
            'iterations': [i.to_dict() for i in self.iterations],
            'min_plastic_strain': self.min_plastic_strain,
            'taylor_factor_bounds': list(self.taylor_factor_bounds),
        }

    def to_json_file(self, json_path):
        'Save the fitter to a JSON file, to continue the fitting later.'
        json_path = Path(json_path)
        with json_path.open('w') as handle:
            json.dump(self.to_dict(), handle, sort_keys=True, indent=4)
        return json_path

    @classmethod
    def from_dict(cls, fitter_dict):
        'Load a TaylorFactorFitter from a JSON-compatible dict.'
        fitter_dict = copy.deepcopy(fitter_dict)
        fitter_dict['exp_tensile_test'] = TensileTest(**fitter_dict['exp_tensile_test'])
        fitter_dict['fitting_params'] = [
            FittingParameter(**i) for i in fitter_dict['fitting_params']
        ]
        fitter_dict['iterations'] = [
            TaylorFactorIteration.from_dict(i) for i in fitter_dict['iterations']
        ]
        return cls(**fitter_dict)

    @classmethod
    def from_json_file(cls, json_path):
        'Load a TaylorFactorFitter from a JSON file.'
        with Path(json_path).open() as handle:
            return cls.from_dict(json.load(handle))

    def __repr__(self):
        return '{}(fitting_params={!r}, iterations={})'.format(
            self.__class__.__name__, self.fitting_params, len(self.iterations))

    @property
    def num_params(self):
        return len(self.fitting_params)

    @property
    def sims_per_iteration(self):
        return 1

    @property
    def best_index(self):
        'Index of the iteration (and parameter values) with the smallest error.'
        if not self.iterations:
            return None
        return int(np.argmin([i.error for i in self.iterations]))

    def get_hardening_parameters(self, fitting_idx=-1):
        'Values of all four hardening parameters at a given fitting index.'
        law = _get_by_address(self.get_new_single_crystal_params(fitting_idx),
                              self._law_address)
        return {name: float(np.ravel(law[name])[0]) for name in HARDENING_PARAMETER_NAMES}

    def get_new_single_crystal_params(self, fitting_idx):
        'Single-crystal parameters with the fitted values at a given index.'
        new_params = copy.deepcopy(self.single_crystal_parameters)
        for param in self.fitting_params:
            parent = _get_by_address(new_params, param.address[:-1])
            parent[param.address[-1]] = float(param.values[fitting_idx]) * param.scale
        return new_params

    def get_parameter_change(self, iteration_idx=-1):
        """Largest relative change of a fitted parameter proposed by an iteration
        (between the values it simulated and the values it proposes)."""
        if not self.iterations:
            return None
        idx = range(len(self.iterations))[iteration_idx]
        return max(
            abs(param.values[idx + 1] - param.values[idx]) / abs(param.values[idx])
            for param in self.fitting_params
        )

    def is_converged(self, error_tolerance=None, parameter_change_tolerance=None):
        """True if the best measured error is at most `error_tolerance` (in the units
        of stress), or the last proposed relative parameter change is at most
        `parameter_change_tolerance`. A tolerance of None is not checked."""
        if not self.iterations:
            return False
        error_ok = (error_tolerance is not None and
                    self.iterations[self.best_index].error <= error_tolerance)
        change_ok = (parameter_change_tolerance is not None and
                     self.get_parameter_change() <= parameter_change_tolerance)
        return bool(error_ok or change_ok)

    def add_simulated_tensile_tests(self, tensile_tests):
        """Add the simulated tensile test run with the latest parameters, and propose new
        parameters (`get_new_single_crystal_params(-1)`).

        Parameters
        ----------
        tensile_tests : TensileTest or list of TensileTest
            The simulation with the latest parameter values. If a list is given (as for
            `LMFitter`), the first, unperturbed, test is used and the rest are ignored.

        Returns
        -------
        bool
            Always True (there is no rejection step).

        """
        if isinstance(tensile_tests, (list, tuple)):
            sim_tensile_test = tensile_tests[0]
        else:
            sim_tensile_test = tensile_tests

        exp_tt = self.exp_tensile_test
        law = self.get_hardening_parameters(-1)
        error, exp_idx, sim_idx = get_matched_stress_error(exp_tt, sim_tensile_test)

        youngs_modulus = exp_tt.youngs_modulus_SI
        sim_stress = sim_tensile_test.true_stress[sim_idx]
        plastic_strain = sim_tensile_test.true_strain[sim_idx] - sim_stress / youngs_modulus
        exp_stress = exp_tt.true_stress[exp_idx]

        use = ((plastic_strain > self.min_plastic_strain) &
               np.isfinite(sim_stress) & np.isfinite(exp_stress))
        if np.count_nonzero(use) < self.num_params + 1:
            raise ValueError('Too few matched points with plastic strain above '
                             f'{self.min_plastic_strain} to fit {self.num_params} '
                             'parameters.')
        plastic_strain, sim_stress, exp_stress = (
            plastic_strain[use], sim_stress[use], exp_stress[use])

        taylor_factor = solve_taylor_factor(
            sim_stress, plastic_strain, law, self.taylor_factor_bounds)
        new_values, residual = self._fit_law(
            slip=taylor_factor * plastic_strain,
            slip_resistance=exp_stress / taylor_factor,
            law=law,
        )
        for param, value in zip(self.fitting_params, new_values):
            param.values = np.append(param.values, value)

        self.iterations.append(TaylorFactorIteration(
            sim_tensile_test=sim_tensile_test,
            error=error,
            plastic_strain=plastic_strain,
            taylor_factor=taylor_factor,
            fit_residual=residual,
        ))
        self._visual = None
        return True

    def _fit_law(self, slip, slip_resistance, law):
        'Least-squares fit of the fitted parameters (normalised values) to the curve.'
        names = [_law_name(param) for param in self.fitting_params]
        scales = np.array([param.scale for param in self.fitting_params], dtype=float)
        start = np.array([param.values[-1] for param in self.fitting_params], dtype=float)
        lower = np.array([-np.inf if p.bounds is None or p.bounds[0] is None
                          else p.bounds[0] for p in self.fitting_params]) / scales
        upper = np.array([np.inf if p.bounds is None or p.bounds[1] is None
                          else p.bounds[1] for p in self.fitting_params]) / scales
        norm = np.max(np.abs(slip_resistance))

        def residuals(values):
            trial = dict(law, **dict(zip(names, values * scales)))
            return (hardening_curve(slip, **_law_arguments(trial)) - slip_resistance) / norm

        solution = least_squares(residuals, np.clip(start, lower, upper),
                                 bounds=(lower, upper), x_scale='jac')
        rms = float(np.sqrt(np.mean(solution.fun ** 2)) * norm)
        return solution.x, rms

    def _generate_visual(self):
        fig = make_subplots(rows=1, cols=2, subplot_titles=(
            'Stress-strain', 'Taylor factor'))
        exp_tt = self.exp_tensile_test
        fig.add_trace(graph_objects.Scatter(
            x=exp_tt.true_strain, y=exp_tt.true_stress / 1e6, mode='lines',
            name='Exp.', line={'dash': 'dash'}), row=1, col=1)
        for idx, iteration in enumerate(self.iterations, 1):
            sim_tt = iteration.sim_tensile_test
            fig.add_trace(graph_objects.Scatter(
                x=sim_tt.true_strain, y=sim_tt.true_stress / 1e6, mode='lines',
                name=f'Iter. {idx}', legendgroup=str(idx)), row=1, col=1)
            fig.add_trace(graph_objects.Scatter(
                x=iteration.plastic_strain, y=iteration.taylor_factor, mode='lines',
                name=f'Iter. {idx}', legendgroup=str(idx), showlegend=False),
                row=1, col=2)
        fig.update_xaxes(title_text='True strain, ε', row=1, col=1)
        fig.update_yaxes(title_text='True stress σ / MPa', row=1, col=1)
        fig.update_xaxes(title_text='Plastic strain', row=1, col=2)
        fig.update_yaxes(title_text='M', row=1, col=2)
        fig.update_layout(title='Taylor-factor fitting', width=self.FIG_WIDTH,
                          height=self.FIG_HEIGHT, margin=self.FIG_MARG)
        return graph_objects.FigureWidget(fig)

    @property
    def visual(self):
        if not self._visual:
            self._visual = self._generate_visual()
        return self._visual

    def show(self, layout_args=None):
        viz = self.visual
        if layout_args:
            viz.layout.update(**layout_args)
        return viz


def _get_by_address(root, address):
    for key in address:
        root = root[key]
    return root


def _law_name(param):
    return next(i for i in param.address if i in HARDENING_PARAMETER_NAMES)


def _law_arguments(hardening_parameters):
    return {
        'h_0': hardening_parameters['h_0_sl-sl'],
        'xi_0': hardening_parameters['xi_0_sl'],
        'xi_inf': hardening_parameters['xi_inf_sl'],
        'a': hardening_parameters['a_sl'],
    }
