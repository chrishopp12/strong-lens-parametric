"""Example system definition: quad-image lens with SIE + external shear.

Demonstrates how to define a LensSystem and LensModel from scratch,
estimate the source position with the Wynne-Witt formalism, and run
the optimizer.

This is synthetic data generated from a known truth model (SIE + shear).
Run via:
    python fit.py examples/example_quad.py
"""

from __future__ import annotations

from astropy.coordinates import SkyCoord

from slens import SIE, ExternalShear, LensModel, LensSystem, LensCosmology
from slens.wynne_witt import estimate_source_position
from slens.utils import offsets_to_skycoord

# ============================================================================
# Observational data
# ============================================================================

system = LensSystem(
    name='Example Quad Lens',
    z_lens=0.35,
    z_source=1.8,

    images={
        'A': {'ra': 149.9994729, 'dec': 34.9998934, 'uncertainty': 0.3,
              'pa': 156.6, 'axis_ratio': 2.59, 'parity': -1},
        'B': {'ra': 149.9996625, 'dec': 35.0005426, 'uncertainty': 0.3,
              'pa': 68.4, 'axis_ratio': 3.17, 'parity': +1},
        'C': {'ra': 150.0004307, 'dec': 34.9993478, 'uncertainty': 0.3,
              'pa': 55.5, 'axis_ratio': 2.67, 'parity': +1},
        'D': {'ra': 150.0004835, 'dec': 35.0003089, 'uncertainty': 0.3,
              'pa': 145.7, 'axis_ratio': 2.11, 'parity': -1},
    },

    pa_uncertainty=15.,
    axis_ratio_uncertainty=0.5,

    flux_ratios=[
        {'images': ('A', 'B'), 'ratio': 0.5},
        {'images': ('C', 'B'), 'ratio': 0.8},
    ],
)

# ============================================================================
# Source position estimate (Wynne-Witt formalism)
# ============================================================================

source_xy, ww_offset = estimate_source_position(system.image_positions)
source_coord = offsets_to_skycoord(source_xy[0], source_xy[1], system._ref_coord)

# ============================================================================
# Lens model
# ============================================================================

# Lens galaxy position
bcg = SkyCoord(ra=150.0, dec=35.0, unit='deg')

# Einstein radius seed from a typical velocity dispersion
cosmo = LensCosmology(system.z_lens, system.z_source)
tE_seed = float(cosmo.tE_from_sigma(250.).value)  # ~1.3"

model = LensModel(
    profiles=[
        # Galaxy as SIE — tE, e, pa free
        SIE(tE=tE_seed, e=0.3, pa=90.,
            center=bcg,
            free=('tE', 'e', 'pa'),
            bounds={'tE': (0.5, 5.0), 'e': (0.0, 0.9), 'pa': (0., 180.)}),

        # External shear
        ExternalShear(gamma=0.05, phi=90.,
                      free=('gamma', 'phi'),
                      bounds={'gamma': (0.01, 0.5), 'phi': (0., 180.)}),
    ],
    system=system,

    source_guess=source_coord,
    source_search_radius=10.,

    enforce_parity=True,
    flux_ratio_weights={'A/B': 2.0, 'C/B': 2.0},
)
