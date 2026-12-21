[![PyPI version](https://badge.fury.io/py/formable.svg)](https://badge.fury.io/py/formable)

`formable` provides tools for formability analysis in materials science.

## Installation

`pip install formable`

This also installs the Jupyter notebook and widget dependencies needed to show
interactive Plotly visualisations within a notebook.

## Releasing

Maintainers can run the `release` workflow from the GitHub Actions tab on `master`.
Before the first release, configure the `FORMABLE_PYPI` repository secret with a
PyPI API token scoped to `formable`, and ensure branch protection allows the
workflow's `GITHUB_TOKEN` to push release commits to `master`.

The workflow uses Conventional Commits (`fix:`, `feat:`, or `BREAKING CHANGE:` in
the commit body) to determine the next version. It updates the package version
and incrementally updates `CHANGELOG.md`, preserving existing release history.
If there are no releasable commits since the current version tag, it stops
without publishing. Keep `.cz.toml` and `formable/_version.py` in sync if editing
the version manually.

The workflow first runs the `test` workflow (which also runs on pushes to
`master` and on pull requests). After building and checking the source
distribution and wheel, it pushes the release commit and `v`-prefixed tag,
creates a GitHub release with release notes and distributions, and uploads the
distributions to PyPI.

## Getting Started

### `LoadResponse` and `LoadResponseSet`

The response of a material to a load is represented by the `LoadResponse` class. Use the following code snippet create a `LoadResponse`, where the arguments passed represent incremental data (i.e. data for each of the "steps" in the loading):

```python
from formable import LoadResponse

load_response = LoadResponse(true_stress=true_stress, equivalent_strain=equivalent_strain)

```

`true_stress` and `equivalent_strain` are Numpy arrays of shapes `(N, 3, 3)` and `(N,)`, respectively, for `N` increments within the load response.

A collection of load responses that contain the same incremental data are represented by the `LoadResponseSet` class:

```python
from formable import LoadResponse, LoadResponseSet

all_responses = [LoadResponse(...), LoadResponse(...), ...]
load_set = LoadResponseSet(all_responses)

```

### Yield functions

A number of yield functions as defined in the literature can be fitted and visualised. As an example, let's visualise the difference between the Von Mises and the Tresca yield criteria:

```python
from formable.yielding.yield_functions import YieldFunction, VonMises, Tresca

von_mises = VonMises(equivalent_stress=70e6)
tresca = Tresca(equivalent_stress=70e6)

YieldFunction.compare_3D([von_mises, tresca])

```

If run within a Jupyter environment, this code snippet will generated a 3D visualisation of the yield surfaces in principal stress space:

![yield_function_3D_viz](https://raw.githubusercontent.com/LightForm-group/formable/master/img/yield_function_3D_viz.gif)

To look at a single plane within principal stress space, we can do this:

```python

YieldFunction.compare_2D([von_mises, tresca], plane=[0, 0, 1])

```

which generates a figure like this:

![yield_function_2D_viz](https://raw.githubusercontent.com/LightForm-group/formable/master/img/yield_function_2D_viz.png)

We can choose any plane that intercepts the origin. For instance, we can also look at the π-plane (σ<sub>1</sub> = σ<sub>2</sub> = σ<sub>3</sub>):

```python

YieldFunction.compare_2D([von_mises, tresca], plane=[1, 1, 1])

```

which generates a figure like this:

![yield_function_2D_viz](https://raw.githubusercontent.com/LightForm-group/formable/master/img/yield_function_2D_viz_pi_plane.png)

### Yield function fitting

Using experimental or simulated yielding tests, we can fit yield functions to the results. Consider a `LoadResponseSet` object that has a sufficiently large number of increments of `true_stress` and `equivalent_strain` data to enable such a fit. Using the Barlat "Yld2000-2D" anisotropic yield function as an example, we can perform a fit:

```python

from formable import LoadResponse, LoadResponseSet
from formable.yielding import YieldPointCriteria

# First generate a LoadResponseSet, using the results from experiment/simulation:
all_responses = [LoadResponse(...), LoadResponse(...), ...]
load_set = LoadResponseSet(all_responses)

# Then define a yield point criterion:
yield_point = YieldPointCriteria('equivalent_strain', 1e-3)

# Now calculate yield stresses according to the yield point criteria:
load_set.calculate_yield_stresses(yield_point)

# Now we can fit to the resulting yield stresses:
load_set.fit_yield_function('Barlat_Yld2000_2D', equivalent_stress=70e6)

```

#### Choosing the fitting parameters and initial guesses

We can specify which of the yield function parameters we would like to fit, and which should remain fixed. We can also pass initial values to the fitting procedure. A least squares fit is employed to fit yield functions in `formable`.

To fix a parameter during the fit, just pass it as a keyword argument to the `fit_yield_function` method, as we did in the above example, where we fixed the `equivalent_stress` parameter. To pass initial values for some of the parameters, we can pass a `initial_params` dictionary:

```python
load_set.fit_yield_function('Barlat_Yld2000_2D', initial_params={'a1': 1.4})
```

We can see the available parameters of a given yield function by using the `PARAMETERS` attribute of a `YieldFunction` class:

```python

from formable.yielding.yield_functions import Barlat_Yld2000_2D

print(Barlat_Yld2000_2D.PARAMETERS)

```

which prints:

```
['a1',
 'a2',
 'a3',
 'a4',
 'a5',
 'a6',
 'a7',
 'a8',
 'equivalent_stress',
 'exponent']
 ```

 Alternatively, if we have created a yield function object (from a fitting procedure, or directly), we can use the `get_parameters` method to get the parameters and their values:

 ```python
 print(von_mises.get_parameters())
 ```

 which prints:

 ```
 {'equivalent_stress': 70000000.0}
 ```

#### Visualising the fit

Once a yield function has been fit to a load set, we can visualise the fitted yield function like this:

```python
load_set.show_yield_functions_3D()
```

or, in a similar way to above, we can visualise the fitted yield functions in a given principal stress plane, using:

```python
load_set.show_yield_functions_2D(plane=[0, 0, 1])
```

### Fitting single-crystal hardening parameters

`formable` has two fitters for crystal plasticity hardening parameters, fitted to an
experimental uniaxial tensile test with simulated volume-element tensile tests:

- `LMFitter` (`formable.levenberg_marquardt`): Levenberg-Marquardt with a finite-difference
  Jacobian. Each iteration needs one simulation with the current parameters and one with
  each parameter perturbed. Any parameter of any model can be fitted.
- `TaylorFactorFitter` (`formable.taylor_factor_fitting`): iterated Taylor-factor scaling.
  Each iteration needs one simulation. From it, the Taylor factor `M` linking the
  polycrystal stress to the single-crystal hardening curve is found at each strain, and
  DAMASK's phenopowerlaw hardening law (`h_0_sl-sl`, `xi_0_sl`, `xi_inf_sl`, `a_sl`) is
  refitted to the experimental curve scaled by the same `M`.

Both take the same arguments and are used in the same way:

```python
from formable.levenberg_marquardt import FittingParameter
from formable.taylor_factor_fitting import TaylorFactorFitter

single_crystal_parameters = {
    'Al': {'h_0_sl-sl': 400e6, 'xi_0_sl': [30e6], 'xi_inf_sl': [95e6], 'a_sl': 2.25},
}
fitting_params = [
    FittingParameter('h_0', [400e6], ['Al', 'h_0_sl-sl'], 0.05, bounds=[100e6, 1000e6]),
    FittingParameter('xi_0', [30e6], ['Al', 'xi_0_sl', 0], 0.05, bounds=[10e6, 100e6]),
    FittingParameter('xi_inf', [95e6], ['Al', 'xi_inf_sl', 0], 0.05, bounds=[50e6, 300e6]),
]
fitter = TaylorFactorFitter(exp_tensile_test, single_crystal_parameters, fitting_params)

# Simulate with fitter.get_new_single_crystal_params(-1), then:
fitter.add_simulated_tensile_tests(sim_tensile_test)
fitter.is_converged(error_tolerance=2e6, parameter_change_tolerance=0.005)
fitter.show()
```

Stresses are in Pa. Parameters that are not fitted (here `a_sl`) are held fixed, but all
four hardening parameters must be given.
