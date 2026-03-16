"""MCMC sampling with emcee, convergence diagnostics, and plotting.

Provides a thin wrapper around emcee's EnsembleSampler with:
- Automatic walker initialization near the current best-fit
- Uniform priors within parameter bounds
- Convergence diagnostics (autocorrelation time, effective sample size)
- Corner plots and trace plots
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .costfn import make_cost_function

if TYPE_CHECKING:
    import emcee
    from .lensmodel import LensModel
    from .data import LensSystem


def _log_prob(
    params: np.ndarray,
    cost_fn: object,
    bounds: list[tuple[float, float]],
) -> float:
    """Log-probability for emcee: uniform prior within bounds, -inf outside."""
    for val, (lo, hi) in zip(params, bounds):
        if val < lo or val > hi:
            return -np.inf
    return -0.5 * cost_fn(params)


def fit_mcmc(
    model: LensModel,
    system: LensSystem,
    nwalkers: int = 32,
    nsteps: int = 2000,
    p0: np.ndarray | None = None,
    verbose: bool = True,
    **kwargs: object,
) -> emcee.EnsembleSampler:
    """Run emcee MCMC sampling.

    Initializes walkers as a small Gaussian ball around the current
    model parameters (typically the optimizer best-fit).

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    nwalkers : int
        Number of walkers (must be >= 2 * n_free).
    nsteps : int
        Number of MCMC steps per walker.
    p0 : ndarray, optional
        Initial walker positions, shape (nwalkers, n_free).
        If None, initializes as small ball around current model params.
    verbose : bool
        Print progress.
    **kwargs
        Passed to ``emcee.EnsembleSampler.run_mcmc``.

    Returns
    -------
    sampler : emcee.EnsembleSampler
        Full sampler with chain, log_prob, etc.
    """
    import emcee as _emcee

    cost_fn = make_cost_function(model, system)
    bounds = model.get_bounds()
    ndim = model.n_free

    if nwalkers < 2 * ndim:
        nwalkers = 2 * ndim
        if verbose:
            print(f"  Increased nwalkers to {nwalkers} (>= 2*ndim)")

    if p0 is None:
        center = model.get_free_values()
        # Small perturbation within bounds
        p0 = np.zeros((nwalkers, ndim))
        for i in range(nwalkers):
            for j in range(ndim):
                lo, hi = bounds[j]
                scale = (hi - lo) * 1e-3
                p0[i, j] = center[j] + np.random.randn() * scale
                p0[i, j] = np.clip(p0[i, j], lo, hi)

    sampler = _emcee.EnsembleSampler(nwalkers, ndim, _log_prob,
                                     args=(cost_fn, bounds))

    if verbose:
        print(f"  Running emcee: {nwalkers} walkers, {nsteps} steps, {ndim} params")

    kwargs.setdefault('progress', verbose)
    sampler.run_mcmc(p0, nsteps, **kwargs)

    if verbose:
        print(f"  Mean acceptance fraction: {np.mean(sampler.acceptance_fraction):.3f}")

    return sampler


def check_convergence(
    sampler: emcee.EnsembleSampler,
    model: LensModel | None = None,
    discard: int | None = None,
) -> None:
    """Print convergence diagnostics: autocorrelation times and parameter summary.

    Parameters
    ----------
    sampler : emcee.EnsembleSampler
    model : LensModel, optional
        For parameter labels. Falls back to p0, p1, ... if not given.
    discard : int, optional
        Burn-in steps to discard. If None, uses 2x max autocorrelation time.
    """
    names = model.get_free_param_names() if model else [f'p{i}' for i in range(sampler.ndim)]

    print("\nMCMC Convergence Diagnostics")
    print("=" * 50)
    print(f"  Walkers: {sampler.nwalkers}, Steps: {sampler.iteration}")
    print(f"  Mean acceptance: {np.mean(sampler.acceptance_fraction):.3f}")

    try:
        tau = sampler.get_autocorr_time(quiet=True)
        print(f"\n  {'Param':<20} {'tau':>8} {'N_eff':>8}")
        print(f"  {'-'*36}")
        for i, name in enumerate(names):
            neff = sampler.iteration / tau[i]
            flag = " !" if neff < 50 else ""
            print(f"  {name:<20} {tau[i]:8.1f} {neff:8.0f}{flag}")

        max_tau = np.max(tau)
        if discard is None:
            discard = int(2 * max_tau)
        converged = sampler.iteration > 50 * max_tau
        print(f"\n  Max tau: {max_tau:.1f}")
        print(f"  Suggested burn-in: {discard}")
        print(f"  Converged (N > 50*tau): {'Yes' if converged else 'NO'}")
    except Exception:
        print("  Could not estimate autocorrelation times (chain too short?)")
        if discard is None:
            discard = sampler.iteration // 5

    # Parameter summary (median + 68% credible interval)
    flat = sampler.get_chain(discard=discard, flat=True)
    print(f"\n  {'Param':<20} {'Median':>10} {'16%':>10} {'84%':>10}")
    print(f"  {'-'*50}")
    for i, name in enumerate(names):
        q = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {name:<20} {q[1]:10.4f} {q[0]:10.4f} {q[2]:10.4f}")


def plot_corner(
    sampler: emcee.EnsembleSampler,
    model: LensModel | None = None,
    discard: int = 100,
    thin: int = 1,
    **kwargs: object,
) -> object:
    """Corner plot of MCMC posterior samples.

    Parameters
    ----------
    sampler : emcee.EnsembleSampler
    model : LensModel, optional
        For parameter labels.
    discard : int
        Burn-in steps to discard.
    thin : int
        Thinning factor.
    **kwargs
        Passed to ``corner.corner()``.

    Returns
    -------
    fig : matplotlib Figure
    """
    import corner

    labels = model.get_free_param_names() if model else None
    flat = sampler.get_chain(discard=discard, thin=thin, flat=True)

    defaults = dict(
        labels=labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 10},
    )
    defaults.update(kwargs)

    fig = corner.corner(flat, **defaults)
    return fig


def plot_chains(
    sampler: emcee.EnsembleSampler,
    model: LensModel | None = None,
    discard: int = 0,
) -> object:
    """Trace plots for visual burn-in assessment.

    Each panel shows all walkers for one parameter, with an optional
    vertical line marking the burn-in cutoff.

    Parameters
    ----------
    sampler : emcee.EnsembleSampler
    model : LensModel, optional
        For parameter labels.
    discard : int
        Steps to shade as burn-in (vertical red line).

    Returns
    -------
    fig : matplotlib Figure
    """
    import matplotlib.pyplot as plt

    labels = model.get_free_param_names() if model else [f'p{i}' for i in range(sampler.ndim)]
    chain = sampler.get_chain()  # shape (nsteps, nwalkers, ndim)
    ndim = chain.shape[2]

    fig, axes = plt.subplots(ndim, 1, figsize=(10, 2 * ndim), sharex=True)
    if ndim == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(chain[:, :, i], alpha=0.3, lw=0.5)
        ax.set_ylabel(labels[i], fontsize=9)
        if discard > 0:
            ax.axvline(discard, color='red', ls='--', alpha=0.5)

    axes[-1].set_xlabel("Step")
    fig.tight_layout()
    return fig
