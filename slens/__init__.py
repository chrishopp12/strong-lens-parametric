"""slens: Strong Lensing Modeling Package.

Quick start::

    from slens import SIE, NFW, ExternalShear, LensModel, LensSystem, LensCosmology
    from slens import fit_model, fit_de, fit_local, fit_mcmc
"""

from __future__ import annotations

from .profiles import SIS, SIE, PIEMD, NFW, EllipticalNFW, ExternalShear
from .lensmodel import LensModel
from .data import LensSystem
from .cosmology import LensCosmology
from .optimize import fit_model, fit_de, fit_local, fit_dual_annealing, fit_basinhopping


# MCMC imported on demand (emcee/corner may not be installed)
def fit_mcmc(*args, **kwargs):
    """Lazy wrapper — imports emcee only when called."""
    from .mcmc import fit_mcmc as _fit_mcmc
    return _fit_mcmc(*args, **kwargs)


__all__ = [
    'SIS', 'SIE', 'PIEMD', 'NFW', 'EllipticalNFW', 'ExternalShear',
    'LensModel', 'LensSystem', 'LensCosmology',
    'fit_model', 'fit_de', 'fit_local', 'fit_dual_annealing', 'fit_basinhopping',
    'fit_mcmc',
]
