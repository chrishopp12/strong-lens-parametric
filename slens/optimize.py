"""Scipy optimizer wrappers for lens model fitting.

Provides global optimizers (differential evolution, dual annealing,
basin-hopping) and local optimizers (Nelder-Mead, Powell, L-BFGS-B)
with a unified interface that operates on LensModel + LensSystem pairs.

All optimizers mutate the model in-place via ``model.set_free_values()``,
so after fitting, the model contains the best-fit parameters.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import (differential_evolution, minimize,
                             dual_annealing, basinhopping, OptimizeResult)

from .costfn import make_cost_function

if TYPE_CHECKING:
    from .lensmodel import LensModel
    from .data import LensSystem


def fit_de(
    model: LensModel,
    system: LensSystem,
    seeds: tuple[int, ...] | list[int] = (42, 7),
    verbose: bool = True,
    **de_kwargs: object,
) -> tuple[np.ndarray, float, list[OptimizeResult]]:
    """Multi-seed differential evolution global optimization.

    Runs DE with multiple random seeds and keeps the best result.
    More seeds = better coverage of parameter space at the cost of
    more wall-clock time.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    seeds : sequence of int
        Random seeds to try. Typical: 3--10 seeds.
    verbose : bool
        Print per-seed results.
    **de_kwargs
        Passed to ``scipy.optimize.differential_evolution``.
        Defaults: maxiter=300, tol=1e-7, popsize=20, polish=True,
                  mutation=(0.5, 1.5), recombination=0.9

    Returns
    -------
    best_params : ndarray
        Best-fit parameter vector.
    best_cost : float
        Lowest cost achieved.
    all_results : list of OptimizeResult
        Full results from each seed (for diagnostics).
    """
    cost_fn = make_cost_function(model, system)
    bounds = model.get_bounds()

    defaults = dict(maxiter=300, tol=1e-7, popsize=20, polish=True,
                    mutation=(0.5, 1.5), recombination=0.9)
    defaults.update(de_kwargs)

    best_cost = np.inf
    best_params = None
    all_results: list[OptimizeResult] = []
    t0 = time.time()

    for seed in seeds:
        res = differential_evolution(cost_fn, bounds, seed=seed, **defaults)
        all_results.append(res)
        if verbose:
            print(f"  DE seed={seed}: cost={res.fun:.2f}")
        if res.fun < best_cost:
            best_cost = res.fun
            best_params = res.x.copy()

    if verbose:
        print(f"  Best cost: {best_cost:.2f} ({time.time()-t0:.0f}s)")

    model.set_free_values(best_params)
    return best_params, best_cost, all_results


def fit_local(
    model: LensModel,
    system: LensSystem,
    method: str = 'Nelder-Mead',
    verbose: bool = True,
    respect_bounds: bool = True,
    **kwargs: object,
) -> OptimizeResult:
    """Local optimization (polish step).

    Best used after a global optimizer to refine the solution. For
    methods that don't natively support bounds (e.g., Nelder-Mead),
    the cost function returns 1e30 outside bounds.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    method : str
        Scipy minimize method: 'Nelder-Mead', 'Powell', 'L-BFGS-B', etc.
    respect_bounds : bool
        If True and method doesn't natively support bounds, wraps the cost
        function to return inf outside bounds.
    **kwargs
        Passed to ``scipy.optimize.minimize``.

    Returns
    -------
    result : OptimizeResult
    """
    cost_fn = make_cost_function(model, system)
    x0 = model.get_free_values()
    bounds = model.get_bounds()

    native_bounds_methods = ('L-BFGS-B', 'TNC', 'SLSQP')
    if method in native_bounds_methods:
        pass  # scipy handles bounds natively
    elif respect_bounds:
        raw_cost = cost_fn
        _bounds = list(bounds)
        def cost_fn(params: np.ndarray) -> float:
            for val, (lo, hi) in zip(params, _bounds):
                if val < lo or val > hi:
                    return 1e30
            return raw_cost(params)
        bounds = None
    else:
        bounds = None

    result = minimize(cost_fn, x0, method=method, bounds=bounds, **kwargs)
    if verbose:
        print(f"  Local ({method}): cost {cost_fn(x0):.2f} -> {result.fun:.2f}")

    model.set_free_values(result.x)
    return result


def fit_dual_annealing(
    model: LensModel,
    system: LensSystem,
    verbose: bool = True,
    **kwargs: object,
) -> OptimizeResult:
    """Dual annealing global optimization.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    **kwargs
        Passed to ``scipy.optimize.dual_annealing``.

    Returns
    -------
    result : OptimizeResult
    """
    cost_fn = make_cost_function(model, system)
    bounds = model.get_bounds()

    defaults = dict(maxiter=1000)
    defaults.update(kwargs)

    t0 = time.time()
    result = dual_annealing(cost_fn, bounds, **defaults)
    if verbose:
        print(f"  Dual annealing: cost={result.fun:.2f} ({time.time()-t0:.0f}s)")

    model.set_free_values(result.x)
    return result


def fit_basinhopping(
    model: LensModel,
    system: LensSystem,
    verbose: bool = True,
    **kwargs: object,
) -> OptimizeResult:
    """Basin-hopping global optimization.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    **kwargs
        Passed to ``scipy.optimize.basinhopping``.

    Returns
    -------
    result : OptimizeResult
    """
    cost_fn = make_cost_function(model, system)
    x0 = model.get_free_values()

    defaults = dict(niter=200, T=1.0, stepsize=0.5)
    defaults.update(kwargs)

    t0 = time.time()
    result = basinhopping(cost_fn, x0, **defaults)
    if verbose:
        print(f"  Basin-hopping: cost={result.fun:.2f} ({time.time()-t0:.0f}s)")

    model.set_free_values(result.x)
    return result


def fit_model(
    model: LensModel,
    system: LensSystem,
    seeds: tuple[int, ...] | list[int] = (42, 7),
    polish_method: str | None = 'Nelder-Mead',
    verbose: bool = True,
    **de_kwargs: object,
) -> tuple[np.ndarray, float]:
    """Convenience: global DE search + local polish in one call.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    seeds : sequence of int
        DE random seeds.
    polish_method : str or None
        Local optimizer for polishing. None to skip.
    **de_kwargs
        Passed to ``fit_de`` (and then to ``differential_evolution``).

    Returns
    -------
    best_params : ndarray
        Best-fit parameter vector.
    best_cost : float
        Lowest cost achieved.
    """
    if verbose:
        print(f"Fitting {model.n_free} free parameters to {system}")

    de_kwargs.setdefault('polish', False)
    best_params, best_cost, _ = fit_de(
        model, system, seeds=seeds, verbose=verbose, **de_kwargs
    )

    if polish_method is not None:
        result = fit_local(model, system, method=polish_method,
                           verbose=verbose)
        best_params = result.x
        best_cost = result.fun

    return best_params, best_cost
