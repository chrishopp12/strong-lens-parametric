#!/usr/bin/env python
"""Driver script for strong lens model fitting.

Usage:
    python fit.py examples/example_quad.py                # DE + Nelder-Mead polish
    python fit.py examples/example_quad.py --mcmc          # also run MCMC
    python fit.py examples/example_quad.py --no-plot        # skip plotting
    python fit.py examples/example_quad.py --seeds 42 7 314 # custom DE seeds
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import os


def load_system_file(path: str) -> tuple:
    """Import system and model from a Python system-definition file."""
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location("system_module", path)
    mod = importlib.util.module_from_spec(spec)
    # Ensure slens is importable from the project root
    project_root = os.path.dirname(os.path.abspath(__file__))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    spec.loader.exec_module(mod)
    return mod.system, mod.model


def main() -> None:
    parser = argparse.ArgumentParser(description='Fit a strong lens model')
    parser.add_argument('system_file', help='Path to system definition (e.g., examples/example_quad.py)')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 7],
                        help='DE random seeds (default: 42 7)')
    parser.add_argument('--polish', default='Nelder-Mead',
                        help='Local polish method (default: Nelder-Mead, "none" to skip)')
    parser.add_argument('--mcmc', action='store_true', help='Run MCMC after optimization')
    parser.add_argument('--nwalkers', type=int, default=32, help='MCMC walkers (default: 32)')
    parser.add_argument('--nsteps', type=int, default=2000, help='MCMC steps (default: 2000)')
    parser.add_argument('--no-plot', action='store_true', help='Skip plotting')
    parser.add_argument('--savefig', default=None, help='Output figure filename')
    args = parser.parse_args()

    # Load system
    system, model = load_system_file(args.system_file)
    print(f"\nSystem: {system}")
    print(f"Model: {' + '.join(p.__class__.__name__ for p in model.profiles)}")
    print(f"Free parameters: {model.n_free}")
    print(f"  {model.get_free_param_names()}")

    # Fit
    from slens.optimize import fit_model
    polish = args.polish if args.polish.lower() != 'none' else None
    best_params, best_cost = fit_model(model, system, seeds=args.seeds,
                                        polish_method=polish)
    print(f"\nBest cost: {best_cost:.4f}")

    # Summary
    model.print_summary(system)

    # MCMC
    if args.mcmc:
        from slens.mcmc import fit_mcmc, check_convergence, plot_corner, plot_chains
        sampler = fit_mcmc(model, system, nwalkers=args.nwalkers, nsteps=args.nsteps)
        check_convergence(sampler, model)

        if not args.no_plot:
            fig_corner = plot_corner(sampler, model)
            fig_corner.savefig('corner.png', dpi=150, bbox_inches='tight')
            print("Saved: corner.png")

            fig_chains = plot_chains(sampler, model, discard=100)
            fig_chains.savefig('chains.png', dpi=150, bbox_inches='tight')
            print("Saved: chains.png")

    # Diagnostic plot
    if not args.no_plot:
        from slens.plotting import plot_model
        savefig = args.savefig or 'lens_model.png'
        plot_model(model, system, savefig=savefig)


if __name__ == '__main__':
    main()
