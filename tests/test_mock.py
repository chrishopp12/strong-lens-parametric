"""Mock observation tests for the slens fitting pipeline.

Creates lens systems with known truth parameters, generates mock
observations with realistic noise, then tests parameter recovery
with all available optimizers and MCMC.

Test progression (easy → hard):
    1. SIS          — 2 images, 3 free params
    2. SIE          — 4 images, 5 free params
    3. SIE + Shear  — 4 images, 7 free params
    4. SIE + NFW + Shear           — 4 images, 9 free params
    5. SIE + EllipticalNFW + Shear — 4 images, 11 free params (+ MCMC)

Run:
    python3 tests/test_mock.py              # all tests
    python3 tests/test_mock.py 1            # single test
    python3 tests/test_mock.py 1 2 3        # selected tests
    python3 tests/test_mock.py --no-mcmc    # skip MCMC (faster)
"""

import sys
import os
import time
import numpy as np
from scipy.optimize import fsolve
from scipy.ndimage import minimum_filter

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from astropy.coordinates import SkyCoord
import astropy.units as u

from slens import (SIS, SIE, NFW, EllipticalNFW, ExternalShear,
                   LensModel, LensSystem,
                   fit_model, fit_de, fit_local,
                   fit_dual_annealing, fit_basinhopping)
from slens.mcmc import fit_mcmc, check_convergence
from slens.costfn import make_cost_function
from slens.utils import offsets_to_skycoord

# Arbitrary reference point for converting offsets ↔ sky coordinates.
# Placed at Dec=+30° so cos(dec) correction is nontrivial — tests that
# the coordinate machinery handles this correctly.
REF_COORD = SkyCoord(ra=180.0, dec=30.0, unit='deg')


# ═══════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════

def alpha_total(profiles, x, y):
    """Sum deflections from a list of profiles (no LensModel needed)."""
    ax, ay = 0., 0.
    for p in profiles:
        dax, day = p.alpha(x, y)
        ax = ax + dax
        ay = ay + day
    return ax, ay


def find_images(profiles, source_xy, xlim=(-25, 25), ylim=(-25, 25),
                ngrid=400, threshold=0.5):
    """Find image positions by grid search + root refinement.

    Parameters
    ----------
    profiles : list of LensProfile
        Truth profiles with cx/cy already set.
    source_xy : (float, float)
        Source position in arcsec.
    xlim, ylim : tuple
        Search region in arcsec.
    ngrid : int
        Grid resolution per side.
    threshold : float
        Maximum |residual| on grid to consider as candidate (arcsec).

    Returns
    -------
    images : ndarray, shape (n_images, 2)
        Refined image positions sorted by x coordinate.
    """
    sx, sy = source_xy
    xg = np.linspace(xlim[0], xlim[1], ngrid)
    yg = np.linspace(ylim[0], ylim[1], ngrid)
    Xg, Yg = np.meshgrid(xg, yg)

    ax, ay = alpha_total(profiles, Xg, Yg)
    Rx = Xg - ax - sx
    Ry = Yg - ay - sy
    R2 = Rx**2 + Ry**2

    # Find local minima of R2 below threshold
    local_min = (R2 == minimum_filter(R2, size=7))
    candidates = np.argwhere(local_min & (R2 < threshold**2))

    # Refine each candidate with fsolve
    images = []
    for iy, ix in candidates:
        x0, y0 = Xg[iy, ix], Yg[iy, ix]

        def lens_eq(p):
            a = alpha_total(profiles, p[0], p[1])
            return [p[0] - a[0] - sx, p[1] - a[1] - sy]

        sol, info, ier, _ = fsolve(lens_eq, [x0, y0], full_output=True)
        if ier == 1 and np.sum(info['fvec']**2) < 1e-16:
            # Deduplicate: skip if within 0.05" of an existing image
            is_new = all(
                np.sqrt((sol[0] - p[0])**2 + (sol[1] - p[1])**2) > 0.05
                for p in images
            )
            if is_new:
                images.append(sol)

    images = np.array(images)
    # Sort by x coordinate for reproducible ordering
    return images[np.argsort(images[:, 0])]


def image_shape(profiles, x, y, h=0.001):
    """Compute magnification, axis ratio, and PA at an image position."""
    ax0, ay0 = alpha_total(profiles, x, y)
    axx, ayx = alpha_total(profiles, x + h, y)
    axy, ayy = alpha_total(profiles, x, y + h)

    A = np.array([
        [1 - (axx - ax0) / h, -(axy - ax0) / h],
        [-(ayx - ay0) / h, 1 - (ayy - ay0) / h]
    ])
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    mu = 1. / det if abs(det) > 1e-10 else 1e10

    if abs(det) > 1e-10:
        Ainv = np.array([
            [A[1, 1] / det, -A[0, 1] / det],
            [-A[1, 0] / det, A[0, 0] / det]
        ])
    else:
        Ainv = np.eye(2)

    M = Ainv @ Ainv.T
    ev, evec = np.linalg.eigh(M)
    ab = np.sqrt(max(ev) / (min(ev) + 1e-30))
    mv = evec[:, np.argmax(ev)]
    pa = np.degrees(np.arctan2(mv[0], mv[1])) % 180
    return mu, ab, pa


def make_mock_system(profiles, source_xy, noise=0.1, seed=42,
                     include_shape=True, include_parity=True,
                     z_lens=0.3, z_source=1.5,
                     image_names=None, search_lim=25):
    """Generate a mock LensSystem from truth profiles.

    Parameters
    ----------
    profiles : list of LensProfile
        Truth profiles with cx/cy set.
    source_xy : (float, float)
        True source position in arcsec offsets from REF_COORD.
    noise : float
        Positional noise sigma in arcsec.
    seed : int
        Random seed for reproducibility.
    include_shape : bool
        Include PA and axis_ratio observables.
    include_parity : bool
        Include parity information.

    Returns
    -------
    system : LensSystem
    truth : dict
        Truth info including image positions, magnifications, etc.
    """
    rng = np.random.RandomState(seed)

    # Find true image positions
    imgs = find_images(profiles, source_xy, xlim=(-search_lim, search_lim),
                       ylim=(-search_lim, search_lim))
    n_img = len(imgs)

    if image_names is None:
        image_names = [chr(65 + i) for i in range(n_img)]  # A, B, C, D, ...
    assert len(image_names) == n_img, (
        f"Expected {n_img} images, got {len(image_names)} names"
    )

    # Compute truth observables at each image
    truth_mu = []
    truth_ab = []
    truth_pa = []
    truth_parity = []
    for i in range(n_img):
        mu, ab, pa = image_shape(profiles, imgs[i, 0], imgs[i, 1])
        truth_mu.append(mu)
        truth_ab.append(ab)
        truth_pa.append(pa)
        truth_parity.append(+1 if mu > 0 else -1)

    # Add noise to positions
    noisy_imgs = imgs + rng.randn(n_img, 2) * noise

    # Convert noisy positions to RA/Dec
    sky = offsets_to_skycoord(noisy_imgs[:, 0], noisy_imgs[:, 1], REF_COORD)

    # Build images dict
    images_dict = {}
    for i, name in enumerate(image_names):
        img = {
            'ra': float(sky[i].ra.deg),
            'dec': float(sky[i].dec.deg),
            'uncertainty': noise,
        }
        if include_shape:
            img['pa'] = truth_pa[i]
            img['axis_ratio'] = truth_ab[i]
        if include_parity:
            img['parity'] = truth_parity[i]
        images_dict[name] = img

    system = LensSystem(
        name='Mock', z_lens=z_lens, z_source=z_source,
        images=images_dict,
        pa_uncertainty=15.0,
        axis_ratio_uncertainty=0.5,
    )

    truth = {
        'source_xy': np.array(source_xy),
        'image_positions': imgs,
        'noisy_positions': noisy_imgs,
        'mu': truth_mu,
        'ab': truth_ab,
        'pa': truth_pa,
        'parity': truth_parity,
        'n_images': n_img,
    }
    return system, truth


def offset_to_skycoord(dx, dy):
    """Convert a single (dx, dy) offset to a SkyCoord using REF_COORD."""
    return offsets_to_skycoord(np.array([dx]), np.array([dy]), REF_COORD)


def compare_params(name, truth_val, fit_val, tol, unit=''):
    """Compare a fitted parameter to truth. Returns (passed, message)."""
    diff = abs(fit_val - truth_val)
    ok = diff < tol
    status = 'PASS' if ok else 'FAIL'
    msg = (f"    {status}: {name:>12s} = {fit_val:8.4f}  "
           f"(truth {truth_val:8.4f}, |diff| = {diff:.4f}, tol = {tol})"
           f" {unit}")
    return ok, msg


def compare_pa(name, truth_val, fit_val, tol):
    """Compare position angles (handle 0/180 wraparound)."""
    diff = abs(fit_val - truth_val) % 180
    diff = min(diff, 180 - diff)
    ok = diff < tol
    status = 'PASS' if ok else 'FAIL'
    msg = (f"    {status}: {name:>12s} = {fit_val:8.4f}  "
           f"(truth {truth_val:8.4f}, |diff| = {diff:.4f}, tol = {tol}) deg")
    return ok, msg


def run_optimizer(name, fit_fn, model, system, **kwargs):
    """Run an optimizer and return (cost, time_sec)."""
    t0 = time.time()
    try:
        result = fit_fn(model, system, verbose=False, **kwargs)
        dt = time.time() - t0
        # Extract cost from different return types
        if isinstance(result, tuple):
            cost = result[1]  # fit_de, fit_model return (params, cost, ...)
        else:
            cost = result.fun  # scipy OptimizeResult
        return cost, dt
    except Exception as e:
        dt = time.time() - t0
        print(f"    ERROR in {name}: {e}")
        return None, dt


# ═══════════════════════════════════════════════════════════════════
# Test cases
# ═══════════════════════════════════════════════════════════════════

def test_1_sis():
    """Test 1: SIS — 2 images, 3 free parameters (tE, sx, sy)."""
    print("\n" + "=" * 70)
    print("TEST 1: SIS (2 images, 3 free params)")
    print("=" * 70)

    # Truth
    truth_tE = 1.5
    truth_source = (0.5, 0.3)
    truth_profiles = [SIS(tE=truth_tE)]
    # cx, cy default to 0.0 — lens at origin

    print(f"  Truth: tE={truth_tE}, source=({truth_source[0]}, {truth_source[1]})")

    system, truth = make_mock_system(
        truth_profiles, truth_source, noise=0.1, seed=42,
        include_shape=False, include_parity=False,
    )
    print(f"  Found {truth['n_images']} images")
    assert truth['n_images'] == 2, f"SIS should produce 2 images, got {truth['n_images']}"

    # Fitting model
    center_sky = offset_to_skycoord(0.0, 0.0)
    source_sky = offset_to_skycoord(0.0, 0.0)  # start at origin

    model = LensModel(
        profiles=[
            SIS(tE=1.0, center=center_sky,
                free=('tE',), bounds={'tE': (0.3, 4.0)}),
        ],
        system=system,
        source_guess=source_sky,
        source_search_radius=5.,
    )

    # Evaluate cost at truth (for reference)
    truth_model = LensModel(
        profiles=[SIS(tE=truth_tE, center=center_sky)],
        system=system,
        source_guess=offset_to_skycoord(*truth_source),
        source_search_radius=5.,
    )
    cost_fn = make_cost_function(truth_model, system)
    cost_at_truth = cost_fn(truth_model.get_free_values())
    print(f"  Cost at truth: {cost_at_truth:.2f}")

    # Run all optimizers
    results = {}
    print("\n  Optimizers:")

    for name, fn, kw in [
        ('DE',              fit_de,              {'seeds': (42,)}),
        ('Dual Annealing',  fit_dual_annealing,  {'maxiter': 500}),
        ('Basin-hopping',   fit_basinhopping,    {'niter': 100}),
        ('Nelder-Mead',     fit_local,           {'method': 'Nelder-Mead'}),
        ('Powell',          fit_local,           {'method': 'Powell'}),
    ]:
        # Reset model to initial values
        model.set_free_values(model.get_free_values() * 0 + 1.0)
        cost, dt = run_optimizer(name, fn, model, system, **kw)
        if cost is not None:
            results[name] = {'cost': cost, 'time': dt,
                             'params': model.get_free_values().copy()}
            print(f"    {name:>16s}: cost = {cost:8.3f}  ({dt:.1f}s)")

    # Check parameter recovery from best optimizer
    best_name = min(results, key=lambda k: results[k]['cost'])
    best = results[best_name]
    model.set_free_values(best['params'])
    print(f"\n  Best optimizer: {best_name} (cost={best['cost']:.3f})")

    # The source position in the fitting frame (offset from image centroid)
    # needs to be compared to truth source in the same frame.
    # Truth source in fitting frame = truth_source - image_centroid
    centroid = truth['noisy_positions'].mean(axis=0)
    truth_source_fit_frame = np.array(truth_source) - centroid

    all_pass = True
    for ok, msg in [
        compare_params('tE', truth_tE, model.profiles[0].tE, 0.15),
        compare_params('sx', truth_source_fit_frame[0], model.source_xy[0], 0.3),
        compare_params('sy', truth_source_fit_frame[1], model.source_xy[1], 0.3),
    ]:
        print(msg)
        all_pass = all_pass and ok

    return all_pass


def test_2_sie():
    """Test 2: SIE quad — 4 images, 5 free parameters."""
    print("\n" + "=" * 70)
    print("TEST 2: SIE quad (4 images, 5 free params)")
    print("=" * 70)

    truth_tE, truth_e, truth_pa = 2.0, 0.3, 45.0
    truth_source = (0.15, 0.1)
    truth_profiles = [SIE(tE=truth_tE, e=truth_e, pa=truth_pa)]

    print(f"  Truth: tE={truth_tE}, e={truth_e}, pa={truth_pa}")
    print(f"         source=({truth_source[0]}, {truth_source[1]})")

    system, truth = make_mock_system(
        truth_profiles, truth_source, noise=0.1, seed=123,
        include_shape=True, include_parity=True,
    )
    print(f"  Found {truth['n_images']} images")
    if truth['n_images'] != 4:
        print(f"  WARNING: expected 4 images, got {truth['n_images']}")

    center_sky = offset_to_skycoord(0.0, 0.0)
    source_sky = offset_to_skycoord(0.0, 0.0)

    model = LensModel(
        profiles=[
            SIE(tE=1.5, e=0.2, pa=30., center=center_sky,
                free=('tE', 'e', 'pa'),
                bounds={'tE': (0.5, 5.0), 'e': (0.01, 0.8), 'pa': (0., 180.)}),
        ],
        system=system,
        source_guess=source_sky,
        source_search_radius=5.,
        enforce_parity=True,
    )

    results = {}
    print("\n  Optimizers:")
    for name, fn, kw in [
        ('DE',              fit_de,              {'seeds': (42, 7)}),
        ('Dual Annealing',  fit_dual_annealing,  {'maxiter': 500}),
        ('Basin-hopping',   fit_basinhopping,    {'niter': 100}),
    ]:
        model.set_free_values(np.array([0., 0., 1.5, 0.2, 30.]))
        cost, dt = run_optimizer(name, fn, model, system, **kw)
        if cost is not None:
            results[name] = {'cost': cost, 'time': dt,
                             'params': model.get_free_values().copy()}
            print(f"    {name:>16s}: cost = {cost:8.3f}  ({dt:.1f}s)")

    best_name = min(results, key=lambda k: results[k]['cost'])
    best = results[best_name]
    model.set_free_values(best['params'])
    print(f"\n  Best optimizer: {best_name} (cost={best['cost']:.3f})")

    centroid = truth['noisy_positions'].mean(axis=0)
    truth_source_ff = np.array(truth_source) - centroid

    all_pass = True
    for ok, msg in [
        compare_params('tE', truth_tE, model.profiles[0].tE, 0.2),
        compare_params('e', truth_e, model.profiles[0].e, 0.1),
        compare_pa('pa', truth_pa, model.profiles[0].pa, 10.),
        compare_params('sx', truth_source_ff[0], model.source_xy[0], 0.4),
        compare_params('sy', truth_source_ff[1], model.source_xy[1], 0.4),
    ]:
        print(msg)
        all_pass = all_pass and ok

    return all_pass


def test_3_sie_shear():
    """Test 3: SIE + External Shear — 4 images, 7 free parameters.

    Note: SIE ellipticity and external shear are partially degenerate
    (both produce elliptical distortion of images). We check that the
    total fit quality is good and the Einstein radius (well-constrained)
    is recovered, with looser tolerances on e, pa, gamma, phi.
    """
    print("\n" + "=" * 70)
    print("TEST 3: SIE + External Shear (4 images, 7 free params)")
    print("=" * 70)

    truth_tE, truth_e, truth_pa = 2.0, 0.3, 30.
    truth_gamma, truth_phi = 0.05, 60.
    truth_source = (0.05, 0.05)

    truth_profiles = [
        SIE(tE=truth_tE, e=truth_e, pa=truth_pa),
        ExternalShear(gamma=truth_gamma, phi=truth_phi),
    ]

    print(f"  Truth: SIE(tE={truth_tE}, e={truth_e}, pa={truth_pa})")
    print(f"         Shear(gamma={truth_gamma}, phi={truth_phi})")
    print(f"         source=({truth_source[0]}, {truth_source[1]})")

    system, truth = make_mock_system(
        truth_profiles, truth_source, noise=0.1, seed=456,
        include_shape=True, include_parity=True,
    )
    n_img = truth['n_images']
    print(f"  Found {n_img} images")
    if n_img != 4:
        print(f"  WARNING: expected 4 images, got {n_img}")

    # Add flux ratios to help break e-gamma degeneracy
    if n_img == 4:
        names = [chr(65 + i) for i in range(n_img)]
        flux_ratios = [
            {'images': (names[0], names[1]),
             'ratio': abs(truth['mu'][0]) / (abs(truth['mu'][1]) + 1e-30)},
        ]
        # Rebuild system with flux ratios
        sky = offsets_to_skycoord(
            truth['noisy_positions'][:, 0], truth['noisy_positions'][:, 1],
            REF_COORD)
        images_dict = {}
        for i, nm in enumerate(names):
            img = {
                'ra': float(sky[i].ra.deg), 'dec': float(sky[i].dec.deg),
                'uncertainty': 0.1,
                'pa': truth['pa'][i], 'axis_ratio': truth['ab'][i],
                'parity': truth['parity'][i],
            }
            images_dict[nm] = img
        system = LensSystem(
            name='Mock', z_lens=0.3, z_source=1.5,
            images=images_dict, pa_uncertainty=15., axis_ratio_uncertainty=0.5,
            flux_ratios=flux_ratios,
        )

    center_sky = offset_to_skycoord(0.0, 0.0)
    source_sky = offset_to_skycoord(0.0, 0.0)

    model = LensModel(
        profiles=[
            SIE(tE=1.5, e=0.15, pa=50., center=center_sky,
                free=('tE', 'e', 'pa'),
                bounds={'tE': (0.5, 5.0), 'e': (0.01, 0.8), 'pa': (0., 180.)}),
            ExternalShear(gamma=0.03, phi=45.,
                          free=('gamma', 'phi'),
                          bounds={'gamma': (0.001, 0.3), 'phi': (0., 180.)}),
        ],
        system=system,
        source_guess=source_sky,
        source_search_radius=5.,
        enforce_parity=True,
        flux_ratio_weights={f'{names[0]}/{names[1]}': 2.0} if n_img == 4 else {},
    )

    results = {}
    print("\n  Optimizers:")
    for name, fn, kw in [
        ('DE',              fit_de,              {'seeds': (42, 7, 314)}),
        ('Dual Annealing',  fit_dual_annealing,  {'maxiter': 1000}),
    ]:
        model.set_free_values(np.array([0., 0., 1.5, 0.15, 50., 0.03, 45.]))
        cost, dt = run_optimizer(name, fn, model, system, **kw)
        if cost is not None:
            results[name] = {'cost': cost, 'time': dt,
                             'params': model.get_free_values().copy()}
            print(f"    {name:>16s}: cost = {cost:8.3f}  ({dt:.1f}s)")

    best_name = min(results, key=lambda k: results[k]['cost'])
    best = results[best_name]
    model.set_free_values(best['params'])
    print(f"\n  Best optimizer: {best_name} (cost={best['cost']:.3f})")

    centroid = truth['noisy_positions'].mean(axis=0)
    truth_source_ff = np.array(truth_source) - centroid

    all_pass = True
    # tE and source position are well-constrained; e/gamma trade off
    # (known SIE-shear degeneracy — both produce elliptical distortion)
    for ok, msg in [
        compare_params('tE', truth_tE, model.profiles[0].tE, 0.3),
        compare_params('sx', truth_source_ff[0], model.source_xy[0], 0.5),
        compare_params('sy', truth_source_ff[1], model.source_xy[1], 0.5),
    ]:
        print(msg)
        all_pass = all_pass and ok

    # Report degenerate params (informational, not pass/fail)
    print(f"    INFO:            e = {model.profiles[0].e:.4f}  (truth {truth_e})")
    print(f"    INFO:           pa = {model.profiles[0].pa:.4f}  (truth {truth_pa})")
    print(f"    INFO:        gamma = {model.profiles[1].gamma:.4f}  (truth {truth_gamma})")
    print(f"    INFO:          phi = {model.profiles[1].phi:.4f}  (truth {truth_phi})")

    # Fit quality
    if best['cost'] > 100:
        print(f"    FAIL: cost {best['cost']:.1f} is too high (expected < 100)")
        all_pass = False
    else:
        print(f"    PASS: cost {best['cost']:.1f} is reasonable")

    return all_pass


def test_4_sie_nfw_shear():
    """Test 4: SIE + NFW + Shear — 4 images, 8 free parameters.

    Uses a centered NFW (small offset from SIE) to maintain quad
    image configuration. NFW center and rs are fixed; ks is free.
    """
    print("\n" + "=" * 70)
    print("TEST 4: SIE + NFW + Shear (4 images, 8 free params)")
    print("=" * 70)

    truth_tE, truth_e, truth_pa = 2.0, 0.3, 45.
    truth_ks, truth_rs = 0.05, 50.
    truth_nfw_cx, truth_nfw_cy = 0.3, 0.2
    truth_gamma, truth_phi = 0.05, 30.
    truth_source = (0.05, 0.05)

    sie = SIE(tE=truth_tE, e=truth_e, pa=truth_pa)
    nfw = NFW(ks=truth_ks, rs=truth_rs)
    nfw.cx, nfw.cy = truth_nfw_cx, truth_nfw_cy
    shear = ExternalShear(gamma=truth_gamma, phi=truth_phi)
    truth_profiles = [sie, nfw, shear]

    print(f"  Truth: SIE(tE={truth_tE}, e={truth_e}, pa={truth_pa})")
    print(f"         NFW(ks={truth_ks}, rs={truth_rs}, "
          f"cx={truth_nfw_cx}, cy={truth_nfw_cy})")
    print(f"         Shear(gamma={truth_gamma}, phi={truth_phi})")
    print(f"         source=({truth_source[0]}, {truth_source[1]})")

    system, truth = make_mock_system(
        truth_profiles, truth_source, noise=0.1, seed=789,
        include_shape=True, include_parity=True,
    )
    n_img = truth['n_images']
    print(f"  Found {n_img} images")
    if n_img != 4:
        print(f"  WARNING: expected 4 images, got {n_img}")
        if n_img < 2:
            print("  SKIP: too few images for meaningful fit")
            return False

    center_sky = offset_to_skycoord(0.0, 0.0)
    nfw_center_sky = offset_to_skycoord(truth_nfw_cx, truth_nfw_cy)
    source_sky = offset_to_skycoord(0.0, 0.0)

    model = LensModel(
        profiles=[
            SIE(tE=1.5, e=0.2, pa=50., center=center_sky,
                free=('tE', 'e', 'pa'),
                bounds={'tE': (0.5, 5.0), 'e': (0.01, 0.8), 'pa': (0., 180.)}),
            NFW(ks=0.03, rs=truth_rs, center=nfw_center_sky,
                free=('ks',),
                bounds={'ks': (0.005, 0.5)}),
            ExternalShear(gamma=0.03, phi=45.,
                          free=('gamma', 'phi'),
                          bounds={'gamma': (0.001, 0.3), 'phi': (0., 180.)}),
        ],
        system=system,
        source_guess=source_sky,
        source_search_radius=5.,
        enforce_parity=True,
    )

    results = {}
    print(f"\n  Free params: {model.n_free}")
    print("  Optimizers:")
    for name, fn, kw in [
        ('DE',              fit_de,              {'seeds': (42, 7, 314)}),
        ('Dual Annealing',  fit_dual_annealing,  {'maxiter': 1000}),
    ]:
        init = model.get_free_values() * 0 + 0.1
        model.set_free_values(init)
        cost, dt = run_optimizer(name, fn, model, system, **kw)
        if cost is not None:
            results[name] = {'cost': cost, 'time': dt,
                             'params': model.get_free_values().copy()}
            print(f"    {name:>16s}: cost = {cost:8.3f}  ({dt:.1f}s)")

    # Polish
    best_name = min(results, key=lambda k: results[k]['cost'])
    model.set_free_values(results[best_name]['params'])
    polish_cost, polish_dt = run_optimizer(
        'Nelder-Mead', fit_local, model, system, method='Nelder-Mead')
    if polish_cost is not None and polish_cost < results[best_name]['cost']:
        results['Polished'] = {'cost': polish_cost, 'time': polish_dt,
                               'params': model.get_free_values().copy()}
        print(f"    {'Polished':>16s}: cost = {polish_cost:8.3f}  ({polish_dt:.1f}s)")
        best_name = 'Polished'

    best = results[best_name]
    model.set_free_values(best['params'])
    print(f"\n  Best: {best_name} (cost={best['cost']:.3f})")

    centroid = truth['noisy_positions'].mean(axis=0)
    truth_source_ff = np.array(truth_source) - centroid

    all_pass = True
    for ok, msg in [
        compare_params('tE', truth_tE, model.profiles[0].tE, 0.4),
        compare_params('e', truth_e, model.profiles[0].e, 0.2),
        compare_pa('pa', truth_pa, model.profiles[0].pa, 20.),
        compare_params('ks', truth_ks, model.profiles[1].ks, 0.05),
        compare_params('gamma', truth_gamma, model.profiles[2].gamma, 0.08),
        compare_params('sx', truth_source_ff[0], model.source_xy[0], 0.5),
        compare_params('sy', truth_source_ff[1], model.source_xy[1], 0.5),
    ]:
        print(msg)
        all_pass = all_pass and ok

    if best['cost'] > 100:
        print(f"    FAIL: cost {best['cost']:.1f} is too high")
        all_pass = False
    else:
        print(f"    PASS: cost {best['cost']:.1f} is reasonable")

    return all_pass


def test_5_sie_enfw_shear(run_mcmc=True):
    """Test 5: SIE + EllipticalNFW + Shear — 4 images, 11 free params + MCMC.

    The hardest test: 11 free parameters with known degeneracies between
    SIE ellipticity and ENFW ellipticity. Focuses on fit quality and
    key parameters (tE, ks) rather than degenerate angles.
    """
    print("\n" + "=" * 70)
    print("TEST 5: SIE + EllipticalNFW + Shear (4 images, 11 free params)")
    print("=" * 70)

    truth_tE, truth_e, truth_pa = 2.0, 0.3, 45.
    truth_ks, truth_rs = 0.05, 50.
    truth_nfw_cx, truth_nfw_cy = 0.3, 0.2
    truth_e_nfw, truth_pa_nfw = 0.15, 60.
    truth_gamma, truth_phi = 0.05, 30.
    truth_source = (0.05, 0.05)

    sie = SIE(tE=truth_tE, e=truth_e, pa=truth_pa)
    enfw = EllipticalNFW(ks=truth_ks, rs=truth_rs,
                          e_nfw=truth_e_nfw, pa_nfw=truth_pa_nfw)
    enfw.cx, enfw.cy = truth_nfw_cx, truth_nfw_cy
    shear = ExternalShear(gamma=truth_gamma, phi=truth_phi)
    truth_profiles = [sie, enfw, shear]

    print(f"  Truth: SIE(tE={truth_tE}, e={truth_e}, pa={truth_pa})")
    print(f"         ENFW(ks={truth_ks}, rs={truth_rs}, "
          f"e_nfw={truth_e_nfw}, pa_nfw={truth_pa_nfw}, "
          f"cx={truth_nfw_cx}, cy={truth_nfw_cy})")
    print(f"         Shear(gamma={truth_gamma}, phi={truth_phi})")
    print(f"         source=({truth_source[0]}, {truth_source[1]})")

    system, truth = make_mock_system(
        truth_profiles, truth_source, noise=0.1, seed=1234,
        include_shape=True, include_parity=True,
    )
    n_img = truth['n_images']
    print(f"  Found {n_img} images")
    if n_img != 4:
        print(f"  WARNING: expected 4 images, got {n_img}")
        if n_img < 2:
            print("  SKIP: too few images")
            return False

    center_sky = offset_to_skycoord(0.0, 0.0)
    nfw_center_sky = offset_to_skycoord(truth_nfw_cx, truth_nfw_cy)
    source_sky = offset_to_skycoord(0.0, 0.0)

    model = LensModel(
        profiles=[
            SIE(tE=1.5, e=0.2, pa=50., center=center_sky,
                free=('tE', 'e', 'pa'),
                bounds={'tE': (0.5, 5.0), 'e': (0.01, 0.8), 'pa': (0., 180.)}),
            EllipticalNFW(ks=0.03, rs=truth_rs, e_nfw=0.1, pa_nfw=45.,
                          center=nfw_center_sky,
                          free=('ks', 'center', 'e_nfw', 'pa_nfw'),
                          bounds={'ks': (0.005, 0.5), 'center': 10.,
                                  'e_nfw': (0., 0.45), 'pa_nfw': (0., 180.)}),
            ExternalShear(gamma=0.03, phi=45.,
                          free=('gamma', 'phi'),
                          bounds={'gamma': (0.001, 0.3), 'phi': (0., 180.)}),
        ],
        system=system,
        source_guess=source_sky,
        source_search_radius=5.,
        enforce_parity=True,
    )

    print(f"\n  Free params: {model.n_free}")
    print(f"  Param names: {model.get_free_param_names()}")

    # ---- Optimization ----
    results = {}
    print("\n  Optimizers:")
    for name, fn, kw in [
        ('DE',              fit_de,              {'seeds': (42, 7)}),
        ('Dual Annealing',  fit_dual_annealing,  {'maxiter': 1000}),
    ]:
        init_vals = model.get_free_values() * 0 + 0.1
        model.set_free_values(init_vals)
        cost, dt = run_optimizer(name, fn, model, system, **kw)
        if cost is not None:
            results[name] = {'cost': cost, 'time': dt,
                             'params': model.get_free_values().copy()}
            print(f"    {name:>16s}: cost = {cost:8.3f}  ({dt:.1f}s)")

    # Polish best result
    best_name = min(results, key=lambda k: results[k]['cost'])
    model.set_free_values(results[best_name]['params'])
    polish_cost, polish_dt = run_optimizer(
        'Nelder-Mead', fit_local, model, system, method='Nelder-Mead')
    if polish_cost is not None and polish_cost < results[best_name]['cost']:
        results['Polished'] = {'cost': polish_cost, 'time': polish_dt,
                               'params': model.get_free_values().copy()}
        print(f"    {'Polished':>16s}: cost = {polish_cost:8.3f}  ({polish_dt:.1f}s)")
        best_name = 'Polished'

    best = results[best_name]
    model.set_free_values(best['params'])
    print(f"\n  Best: {best_name} (cost={best['cost']:.3f})")

    # Check parameters — generous tolerances for this degenerate model
    centroid = truth['noisy_positions'].mean(axis=0)
    truth_source_ff = np.array(truth_source) - centroid
    truth_nfw_ff = np.array([truth_nfw_cx, truth_nfw_cy]) - centroid

    all_pass = True
    # Well-constrained: tE, e, ks. Degenerate: centers, angles, source.
    # With 12 free params and 4 images, source/center positions trade off.
    for ok, msg in [
        compare_params('tE', truth_tE, model.profiles[0].tE, 0.5),
        compare_params('e', truth_e, model.profiles[0].e, 0.25),
        compare_params('ks', truth_ks, model.profiles[1].ks, 0.08),
    ]:
        print(msg)
        all_pass = all_pass and ok

    # Informational: degenerate parameters (no pass/fail)
    print(f"    INFO:      ENFW cx = {model.profiles[1].cx:.3f}  (truth {truth_nfw_ff[0]:.3f})")
    print(f"    INFO:      ENFW cy = {model.profiles[1].cy:.3f}  (truth {truth_nfw_ff[1]:.3f})")
    print(f"    INFO:           sx = {model.source_xy[0]:.3f}  (truth {truth_source_ff[0]:.3f})")
    print(f"    INFO:           sy = {model.source_xy[1]:.3f}  (truth {truth_source_ff[1]:.3f})")
    print(f"    INFO:        e_nfw = {model.profiles[1].e_nfw:.3f}  (truth {truth_e_nfw})")
    print(f"    INFO:        gamma = {model.profiles[2].gamma:.3f}  (truth {truth_gamma})")

    # Fit quality check — the key metric for this degenerate model
    if best['cost'] > 100:
        print(f"    FAIL: cost {best['cost']:.1f} is too high")
        all_pass = False
    else:
        print(f"    PASS: cost {best['cost']:.1f} is reasonable")

    # ---- MCMC ----
    if run_mcmc:
        print("\n  MCMC:")
        try:
            sampler = fit_mcmc(model, system, nwalkers=24, nsteps=800,
                               verbose=True)
            acc = np.mean(sampler.acceptance_fraction)
            print(f"    Acceptance: {acc:.3f}")

            if acc < 0.05:
                print("    WARNING: very low acceptance — chain may not be useful")
            elif acc > 0.1:
                print("    PASS: acceptance fraction is reasonable")

            # Parameter summary from chain
            flat = sampler.get_chain(discard=200, flat=True)
            names = model.get_free_param_names()

            truth_vals = np.concatenate([
                truth_source_ff,
                [truth_tE, truth_e, truth_pa],
                [truth_ks, truth_nfw_ff[0], truth_nfw_ff[1],
                 truth_e_nfw, truth_pa_nfw],
                [truth_gamma, truth_phi],
            ])

            print(f"\n    {'Param':<18} {'Median':>8} {'Truth':>8} {'16%':>8} {'84%':>8}")
            print(f"    {'-'*54}")
            for i, name in enumerate(names):
                q16, q50, q84 = np.percentile(flat[:, i], [16, 50, 84])
                tv = truth_vals[i]
                print(f"    {name:<18} {q50:8.3f} {tv:8.3f} {q16:8.3f} {q84:8.3f}")

        except Exception as e:
            print(f"    MCMC error: {e}")
            import traceback
            traceback.print_exc()

    return all_pass


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    args = sys.argv[1:]
    run_mcmc_flag = '--no-mcmc' not in args
    args = [a for a in args if not a.startswith('--')]

    if args:
        selected = [int(a) for a in args]
    else:
        selected = [1, 2, 3, 4, 5]

    tests = {
        1: test_1_sis,
        2: test_2_sie,
        3: test_3_sie_shear,
        4: test_4_sie_nfw_shear,
        5: lambda: test_5_sie_enfw_shear(run_mcmc=run_mcmc_flag),
    }

    t_total = time.time()
    outcomes = {}
    for num in selected:
        if num in tests:
            try:
                passed = tests[num]()
                outcomes[num] = passed
            except Exception as e:
                print(f"\n  EXCEPTION in test {num}: {e}")
                import traceback
                traceback.print_exc()
                outcomes[num] = False

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for num in sorted(outcomes):
        label = ['SIS', 'SIE', 'SIE+Shear', 'SIE+NFW+Shear',
                 'SIE+ENFW+Shear'][num - 1]
        status = 'PASS' if outcomes[num] else 'FAIL'
        print(f"  Test {num} ({label:>20s}): {status}")
    print(f"\n  Total time: {time.time() - t_total:.0f}s")

    n_pass = sum(outcomes.values())
    n_total = len(outcomes)
    print(f"  Result: {n_pass}/{n_total} passed")

    return all(outcomes.values())


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
