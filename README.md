# slens -- Strong Lensing Modeling Package

A modular Python toolkit for parametric strong gravitational lens modeling. Define lens components (SIE, NFW, shear, etc.), compose them into a model, and fit to observed image positions, shapes, flux ratios, and parities using global optimization or MCMC sampling.

Built for research on galaxy cluster lensing.

## Installation

Requires Python 3.8+ and the following packages:

```bash
pip install numpy scipy astropy matplotlib
pip install emcee corner   # optional, for MCMC sampling
```

No package installation needed for `slens` itself -- just clone the repository and run from the project root.

## Architecture

```
strong_lensing_parametric/
    slens/                  # the library
        __init__.py         # public API
        profiles.py         # SIS, SIE, PIEMD, NFW, EllipticalNFW, ExternalShear
        lensmodel.py        # LensModel (composite model + parameter marshalling)
        cosmology.py        # LensCosmology (astropy distances + conversions)
        data.py             # LensSystem (observational data container)
        costfn.py           # chi-squared cost function factory
        optimize.py         # scipy optimizer wrappers (DE, basin-hopping, etc.)
        mcmc.py             # emcee MCMC + convergence diagnostics + corner plots
        wynne_witt.py       # Witt's Hyperbola + Wynne's Ellipse analytic tools
        plotting.py         # critical curves, image shapes, diagnostic plots
        utils.py            # NFW g(x), delta_pa, coordinate helpers
    examples/               # example system definitions
        example_quad.py     # SIE + shear quad (synthetic data)
        example_quad.json   # same system, serialized
    tests/                  # test suite
        test_mock.py        # mock observation parameter recovery tests
    fit.py                  # command-line driver
```

**Design principle:** `LensSystem` is pure observational data (what you measured). `LensModel` holds all modeling choices (which profiles to use, what to fit, how to weight constraints). This separation keeps data reusable across different model hypotheses.

## Quick Start

### 1. Define your lens system

A `LensSystem` holds all observational data. Images are specified as a dict keyed by name, with RA/Dec in decimal degrees:

```python
from slens import LensSystem

system = LensSystem(
    name='My Lens System',
    z_lens=0.35, z_source=1.8,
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
    pa_uncertainty=15.,            # degrees (global)
    axis_ratio_uncertainty=0.5,    # (global)
    flux_ratios=[                  # optional
        {'images': ('A', 'B'), 'ratio': 0.5},
        {'images': ('C', 'B'), 'ratio': 0.8},
    ],
)
```

Each image requires `ra`, `dec` (decimal degrees), and `uncertainty` (arcsec). Optional per-image fields: `pa` (degrees E of N), `axis_ratio` (a/b >= 1), `parity` (+1 minimum, -1 saddle). Flux ratios reference images by name.

### 2. Load from JSON

Systems can be saved to and loaded from JSON for reproducibility:

```python
# Save
system.to_json('my_system.json')

# Load
system = LensSystem.from_json('my_system.json')
```

See `examples/example_quad.json` for the format.

### 3. Define your model

A `LensModel` combines lens profiles with fitting configuration:

```python
from astropy.coordinates import SkyCoord
from slens import SIE, ExternalShear, LensModel

# Lens galaxy position
bcg = SkyCoord(ra=150.0, dec=35.0, unit='deg')

model = LensModel(
    profiles=[
        SIE(tE=2.0, e=0.3, pa=45., center=bcg,
            free=('tE', 'e', 'pa'),
            bounds={'tE': (0.5, 5.0), 'e': (0.0, 0.9), 'pa': (0., 180.)}),
        ExternalShear(gamma=0.05, phi=90.,
                      free=('gamma', 'phi'),
                      bounds={'gamma': (0.01, 0.5), 'phi': (0., 180.)}),
    ],
    system=system,
    source_guess=SkyCoord(ra=150.0001, dec=34.9999, unit='deg'),
    source_search_radius=10.,      # arcsec around source_guess
    enforce_parity=True,
    flux_ratio_weights={'A/B': 2.0, 'C/B': 2.0},
)
```

For cluster-scale models, add NFW or EllipticalNFW profiles:

```python
from slens import EllipticalNFW

model = LensModel(
    profiles=[
        SIE(tE=2.0, e=0.3, pa=45., center=bcg,
            free=('tE',), bounds={'tE': (0.5, 5.0)}),
        EllipticalNFW(ks=0.2, rs=80., e_nfw=0., pa_nfw=90., center=bcg,
                      free=('ks', 'center', 'e_nfw', 'pa_nfw'),
                      bounds={'ks': (0.01, 0.8), 'center': 15.,
                              'e_nfw': (0., 0.5), 'pa_nfw': (0., 180.)}),
        ExternalShear(gamma=0.1, phi=45.,
                      free=('gamma', 'phi'),
                      bounds={'gamma': (0.01, 0.5), 'phi': (0., 180.)}),
    ],
    system=system,
    source_search_radius=10.,
)
```

### 4. Run the fit

```bash
python3 fit.py examples/example_quad.py                # DE + Nelder-Mead polish
python3 fit.py examples/example_quad.py --mcmc          # also run MCMC
python3 fit.py examples/example_quad.py --seeds 42 7 314  # custom DE seeds
python3 fit.py examples/example_quad.py --no-plot       # skip diagnostic plot
```

Or use the Python API:

```python
from slens import fit_model

best_params, best_cost = fit_model(model, system, seeds=[42, 7])
model.print_summary(system)
```

## Lens Profiles

All profiles inherit from `LensProfile` and implement `alpha(x, y)` (deflection angle in arcsec). Each works with both scalar and numpy array inputs.

### SIS -- Singular Isothermal Sphere

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `tE` | Einstein radius | arcsec | 0.5 -- 5.0 |
| `center` | SkyCoord position | -- | -- |

### SIE -- Singular Isothermal Ellipsoid

Kormann, Schneider & Bartelmann (1994).

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `tE` | Einstein radius of equivalent circular model | arcsec | 0.5 -- 5.0 |
| `e` | Ellipticity (1 - b/a) | dimensionless | 0.0 -- 0.9 |
| `pa` | Position angle of major axis, E of N | degrees | 0 -- 180 |
| `center` | SkyCoord position | -- | -- |

### PIEMD -- Pseudo-Isothermal Elliptical Mass Distribution

Kassiola & Kovner (1993), Eliasdottir+ (2007). Isothermal profile with finite core and truncation radii. Common in LENSTOOL-style cluster modeling.

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `tE` | Einstein radius (equivalent circular) | arcsec | 0.5 -- 5.0 |
| `e` | Ellipticity (1 - b/a) | dimensionless | 0.0 -- 0.9 |
| `pa` | Position angle, E of N | degrees | 0 -- 180 |
| `r_core` | Core radius | arcsec | 0.1 -- 50 |
| `r_cut` | Truncation radius | arcsec | 10 -- 1000 |
| `center` | SkyCoord position | -- | -- |

### NFW -- Navarro-Frenk-White (circular)

Wright & Brainerd (2000). Standard dark matter halo profile.

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `ks` | Convergence normalization (kappa_s = rho_s * r_s / Sigma_cr) | dimensionless | 0.01 -- 1.0 |
| `rs` | Scale radius | arcsec | 10 -- 200 |
| `center` | SkyCoord position | -- | -- |

Use `LensCosmology.ks_from_M200_c200()` to convert from physical halo parameters.

### EllipticalNFW -- Pseudo-elliptical NFW

Golse & Kneib (2002). Introduces ellipticity in the lensing potential (not the mass distribution).

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `ks` | Convergence normalization | dimensionless | 0.01 -- 1.0 |
| `rs` | Scale radius | arcsec | 10 -- 200 |
| `e_nfw` | Potential ellipticity | dimensionless | 0.0 -- 0.5 |
| `pa_nfw` | Position angle, E of N | degrees | 0 -- 180 |
| `center` | SkyCoord position | -- | -- |

### ExternalShear

External tidal shear from nearby structures. No center (applied uniformly).

| Parameter | Description | Units | Typical range |
|-----------|-------------|-------|---------------|
| `gamma` | Shear strength | dimensionless | 0.01 -- 0.5 |
| `phi` | Shear angle, E of N | degrees | 0 -- 180 |

### Free parameters and bounds

Specify which parameters the optimizer varies with `free`, and search ranges with `bounds`:

```python
SIE(tE=2.0, e=0.3, pa=60., center=bcg,
    free=('tE',),                       # only tE is optimized; e, pa fixed
    bounds={'tE': (0.5, 5.0)})

# 'center' is a synthetic parameter that expands to (cx, cy) internally.
# A scalar bound = search radius in arcsec around the initial position:
EllipticalNFW(ks=0.2, rs=80., center=bcg,
              free=('ks', 'center'),
              bounds={'ks': (0.01, 0.8), 'center': 15.})
```

## Cost Function

The chi-squared cost function is built automatically from the model and system. It includes only the terms for which data exists:

| Term | Formula | When included |
|------|---------|---------------|
| Position | `(rx / sigma)^2 + (ry / sigma)^2` per image | Always |
| PA | `(delta_PA / pa_uncertainty)^2` per image | `pa` in image dict |
| Axis ratio | `((ab_pred - ab_obs) / axis_ratio_uncertainty)^2` per image | `axis_ratio` in image dict |
| Parity | `+1000` per sign violation | `parity` in image dict + `enforce_parity=True` on model |
| Flux ratio | `weight * (ratio_pred - ratio_obs)^2` per constraint | `flux_ratios` in system |

**Parity enforcement:** When enabled, each parity violation adds 1000 to chi-squared. This dominates typical position residuals (~10--50), effectively enforcing parity as a hard constraint while keeping the landscape navigable for global optimizers (they can distinguish 1 violation from 3).

**Flux ratio weights** are specified on the model (not the system), since they're a modeling choice:
```python
LensModel(..., flux_ratio_weights={'A/B': 2.0, 'C/B': 2.0})
```
Unspecified ratios default to weight 1.0.

## Optimization

### Global optimizers

```python
from slens.optimize import fit_de, fit_dual_annealing, fit_basinhopping

# Multi-seed differential evolution (recommended starting point)
params, cost, results = fit_de(model, system, seeds=[42, 7, 314])

# Alternatives
result = fit_dual_annealing(model, system, maxiter=2000)
result = fit_basinhopping(model, system, niter=500)
```

### Local optimizers

```python
from slens.optimize import fit_local

result = fit_local(model, system, method='Nelder-Mead')
result = fit_local(model, system, method='L-BFGS-B')
result = fit_local(model, system, method='Powell')
```

All local optimizers respect parameter bounds by default (even Nelder-Mead, which doesn't natively support them in scipy -- the cost function returns `1e30` outside bounds).

### Convenience (global + polish)

```python
from slens import fit_model

best_params, best_cost = fit_model(model, system, seeds=[42, 7],
                                    polish_method='Nelder-Mead')
```

## MCMC Sampling

Requires `emcee` and (optionally) `corner`:

```python
from slens.mcmc import fit_mcmc, check_convergence, plot_corner, plot_chains

# Run MCMC (initializes walkers near current best-fit)
sampler = fit_mcmc(model, system, nwalkers=32, nsteps=5000)

# Diagnostics: autocorrelation times, acceptance fraction, parameter summary
check_convergence(sampler, model)

# Plots
fig = plot_corner(sampler, model, discard=200)
fig = plot_chains(sampler, model, discard=200)
```

The log-probability is `-0.5 * chi2` with uniform priors within bounds (returns `-inf` outside bounds).

## Wynne-Witt Analytic Tools

Based on [Hanna, Schechter, McDonald & Limousin (2025)](https://arxiv.org/abs/2510.11356). For any quad-image system:

```python
from slens.wynne_witt import (witts_hyperbola, wynnes_ellipse,
                               estimate_source_position, wynne_witt_offset)

imgs = system.image_positions

# Source position estimate (valid for ~isothermal potentials)
source_xy, offset = estimate_source_position(imgs)

# Wynne-Witt offset: quality indicator (small = isothermal)
offset, center, coeffs = wynne_witt_offset(imgs)

# For clusters with multiple quads:
from slens.wynne_witt import estimate_lens_center
center, offsets = estimate_lens_center([quad1, quad2, quad3])
```

**Witt's Hyperbola:** For any elliptical potential + shear, the gravitational center lies on a rectangular hyperbola determined by the four image positions.

**Wynne's Ellipse:** For an isothermal elliptical potential, the source position coincides with the center of an ellipse fitted through the four images with axes aligned to the hyperbola's asymptotes.

**Wynne-Witt Offset:** The distance from the ellipse center to the hyperbola quantifies how well the system matches an isothermal model. Useful for quality-checking individual quads before combining.

## Cosmology Utilities

```python
from slens import LensCosmology

cosmo = LensCosmology(z_l=0.35, z_s=1.8)

# Einstein radius from velocity dispersion
tE = cosmo.tE_from_sigma(250.)  # km/s -> arcsec (Quantity)

# NFW parameters from halo mass
ks, rs_arcsec = cosmo.ks_from_M200_c200(1e15, c200=4.0)

# Distances and plate scale
print(cosmo.D_l, cosmo.D_s, cosmo.D_ls)
print(cosmo.Sigma_cr)          # critical surface density
print(cosmo.kpc_per_arcsec)    # plate scale at z_l
```

## Coordinate Handling

### How it works

You specify positions as **sky coordinates** -- RA/Dec in decimal degrees (for images and JSON) or as `SkyCoord` objects (for profile centers and source guesses). The package converts everything to an internal arcsec-offset frame automatically, centered on the image centroid. You never need to define or think about a reference position.

### Profile centers

Give the sky position of each lens component as a `SkyCoord`:

```python
bcg = SkyCoord(ra=150.0, dec=35.0, unit='deg')
SIE(tE=2.0, center=bcg, ...)
```

### Source position

The source position is always specified as a sky coordinate. If omitted, it defaults to the image centroid:

```python
# Explicit source guess as SkyCoord
LensModel(..., source_guess=SkyCoord(ra=150.0001, dec=34.9999, unit='deg'))

# Or as a parseable string
LensModel(..., source_guess='10h00m00.1s +34d59m58s')

# Default: image centroid (no source_guess needed)
LensModel(profiles=[...], system=system)
```

The Wynne-Witt tools can provide an initial source estimate for quad systems:

```python
from slens.wynne_witt import estimate_source_position
from slens.utils import offsets_to_skycoord

source_xy, offset = estimate_source_position(system.image_positions)
source_coord = offsets_to_skycoord(source_xy[0], source_xy[1], system._ref_coord)
LensModel(..., source_guess=source_coord)
```

### Conventions

- **+x = East** (RA increasing), **+y = North** (Dec increasing)
- **PA** = position angle in degrees East of North
- Plots use inverted x-axis (RA convention)
- Internal computations use arcsec offsets (no unit overhead in hot loops)

## Dependencies

| Package | Required | Used for |
|---------|----------|----------|
| `numpy` | Yes | Array math |
| `scipy` | Yes | Optimization (DE, Nelder-Mead, etc.) |
| `astropy` | Yes | Cosmology, units, SkyCoord |
| `matplotlib` | Yes | Plotting |
| `emcee` | Optional | MCMC sampling |
| `corner` | Optional | Corner plots |
