"""LensModel: composite lens model combining profiles with fitting configuration.

LensModel holds the physical hypothesis (what profiles describe the lens)
and the fitting choices (how to weight constraints, where to search for
the source). Observational data belongs in LensSystem.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from astropy.coordinates import SkyCoord

from .utils import delta_pa, skycoord_to_offsets, offsets_to_skycoord, parse_skycoord

if TYPE_CHECKING:
    from .profiles import LensProfile
    from .data import LensSystem
    from .cosmology import LensCosmology as LensCosmoType


class LensModel:
    """Composite gravitational lens model.

    Combines multiple LensProfile instances with fitting configuration.
    All internal coordinates are arcsec offsets from the system's image
    centroid (computed automatically).

    Parameters
    ----------
    profiles : list of LensProfile
        Deflection components (e.g., SIE, NFW, ExternalShear).
    system : LensSystem
        The observational system. Provides the reference coordinate for
        resolving SkyCoord positions and redshifts for auto-creating
        cosmology.
    source_guess : SkyCoord or str
        Initial source position as a sky coordinate. Accepts a SkyCoord
        or a parseable string (e.g., '00h19m39.1s +03d35m55s'). If not
        given, defaults to the image centroid.
    source_search_radius : float
        Search radius around source_guess in arcsec. The optimizer will
        explore within this radius. Default 15.
    cosmology : LensCosmology, optional
        Cosmological distances. If not given, auto-created from system
        redshifts.
    enforce_parity : bool
        If True, solutions that violate observed image parities are
        strongly penalized. Default True.
    flux_ratio_weights : dict, optional
        How much to weight each flux ratio constraint. Keys are
        'numerator/denominator' strings (e.g., 'East/West'). Values
        are floats. Unspecified ratios default to weight 1.0.

    Examples
    --------
    >>> model = LensModel(
    ...     profiles=[
    ...         SIE(tE=2.0, e=0.3, pa=45., center=bcg,
    ...             free=('tE',), bounds={'tE': (0.5, 4.5)}),
    ...         ExternalShear(gamma=0.1, phi=45.,
    ...             free=('gamma', 'phi'),
    ...             bounds={'gamma': (0.01, 0.5), 'phi': (0., 180.)}),
    ...     ],
    ...     system=system,
    ...     source_guess=SkyCoord('0h19m38.35s', '+3d35m54.93s'),
    ...     source_search_radius=10.,
    ... )
    """

    def __init__(
        self,
        profiles: list[LensProfile],
        system: LensSystem,
        source_guess: SkyCoord | str | None = None,
        source_search_radius: float = 15.,
        cosmology: LensCosmoType | None = None,
        enforce_parity: bool = True,
        flux_ratio_weights: dict[str, float] | None = None,
    ):
        self.profiles = list(profiles)

        # Reference coordinate from the system's image centroid
        self._ref_coord: SkyCoord = system._ref_coord

        # Resolve any pending SkyCoord centers in profiles
        for prof in self.profiles:
            prof._resolve_center(self._ref_coord)

        # Cosmology: explicit > auto from system redshifts
        if cosmology is not None:
            self.cosmology = cosmology
        else:
            from .cosmology import LensCosmology
            self.cosmology = LensCosmology(system.z_lens, system.z_source)

        # Parse source position (always a sky coordinate)
        if source_guess is None:
            # Default: image centroid (origin of internal frame)
            self.source_xy: np.ndarray = np.array([0., 0.])
        else:
            sc = parse_skycoord(source_guess)
            dx, dy = skycoord_to_offsets(sc, self._ref_coord)
            self.source_xy = np.array([float(dx), float(dy)])

        # Source search bounds (square region around initial guess)
        sx0, sy0 = self.source_xy
        self.source_bounds: list[tuple[float, float]] = [
            (sx0 - source_search_radius, sx0 + source_search_radius),
            (sy0 - source_search_radius, sy0 + source_search_radius),
        ]

        # Modeling choices
        self.enforce_parity = enforce_parity
        self.flux_ratio_weights: dict[str, float] = dict(flux_ratio_weights or {})

    @property
    def source_skycoord(self) -> SkyCoord:
        """Current source position as a SkyCoord."""
        sc = offsets_to_skycoord(
            self.source_xy[0], self.source_xy[1], self._ref_coord,
        )
        return sc[0] if sc.isscalar is False else sc

    def alpha_total(
        self, x: float | np.ndarray, y: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Total deflection from all profiles at position(s) (x, y).

        Parameters
        ----------
        x, y : float or array
            Position(s) in arcsec (internal offset frame).

        Returns
        -------
        ax, ay : float or array
            Total deflection angle components in arcsec.
        """
        ax, ay = 0., 0.
        for prof in self.profiles:
            dax, day = prof.alpha(x, y)
            ax = ax + dax
            ay = ay + day
        return ax, ay

    def image_shape(
        self, x: float, y: float, h: float = 0.001,
    ) -> tuple[float, float, float]:
        """Magnification, axis ratio, and PA at an image position.

        Computes the lensing Jacobian via finite differences, then
        extracts observable image shape properties.

        Parameters
        ----------
        x, y : float
            Image position in arcsec (internal frame).
        h : float
            Step size for numerical Jacobian in arcsec. Default 0.001.

        Returns
        -------
        mu : float
            Signed magnification (negative = saddle point).
        ab : float
            Axis ratio a/b >= 1.
        pa : float
            Position angle in degrees E of N, range [0, 180).
        """
        ax0, ay0 = self.alpha_total(x, y)
        axx, ayx = self.alpha_total(x + h, y)
        axy, ayy = self.alpha_total(x, y + h)

        # Lensing Jacobian A = I - (d alpha / d theta)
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

        # Image shape from the inverse magnification tensor
        M = Ainv @ Ainv.T
        ev, evec = np.linalg.eigh(M)
        ab = np.sqrt(max(ev) / (min(ev) + 1e-30))
        mv = evec[:, np.argmax(ev)]
        pa = np.degrees(np.arctan2(mv[0], mv[1])) % 180
        return mu, ab, pa

    # ---- Parameter marshalling for optimizer ----

    def get_free_param_names(self) -> list[str]:
        """All free parameter names: [sx, sy, Profile.param, ...]."""
        names = ['sx', 'sy']
        for prof in self.profiles:
            label = prof.__class__.__name__
            for pn in prof.free_param_names:
                names.append(f'{label}.{pn}')
        return names

    def get_free_values(self) -> np.ndarray:
        """Flat array of all free parameter values."""
        vals = list(self.source_xy)
        for prof in self.profiles:
            vals.extend(prof.get_free_values())
        return np.array(vals)

    def set_free_values(self, values: np.ndarray) -> None:
        """Set all free parameters from a flat array."""
        values = np.asarray(values)
        self.source_xy[:] = values[:2]
        idx = 2
        for prof in self.profiles:
            n = prof.n_free
            prof.set_free_values(values[idx:idx + n])
            idx += n

    def get_bounds(self) -> list[tuple[float, float]]:
        """Flat list of (lo, hi) bounds for all free parameters."""
        bounds = list(self.source_bounds)
        for prof in self.profiles:
            bounds.extend(prof.get_bounds())
        return bounds

    @property
    def n_free(self) -> int:
        """Total number of free parameters (source + all profiles)."""
        return 2 + sum(p.n_free for p in self.profiles)

    def get_flux_weight(self, num_name: str, den_name: str) -> float:
        """Get the weight for a flux ratio constraint.

        Looks up 'num_name/den_name' in flux_ratio_weights.
        Returns 1.0 if not specified.
        """
        key = f'{num_name}/{den_name}'
        return self.flux_ratio_weights.get(key, 1.0)

    def print_summary(self, system: LensSystem) -> None:
        """Print formatted results table comparing model to observations.

        Shows lens equation residuals, magnification, image shapes,
        parity, and flux ratios for each image.
        """
        sx, sy = self.source_xy
        src_sky = self.source_skycoord
        print(f"\n{'='*65}")
        print(f"Model: {' + '.join(p.__class__.__name__ for p in self.profiles)}")
        print(f"Free parameters: {self.n_free}")
        print(f"{'='*65}")
        print(f"  Source: {src_sky.ra.to_string(unit='hourangle', sep='hms', precision=3)} "
              f"{src_sky.dec.to_string(unit='deg', sep='dms', precision=2)}")
        for prof in self.profiles:
            print(f"  {prof}")

        print(f"\n{'Image':>8} {'rx':>7} {'ry':>7} {'mu':>8} {'a/b':>5}", end='')
        has_pa = system.obs_pa is not None
        has_ab = system.obs_ab is not None
        if has_ab:
            print(f"[obs]", end='')
        if has_pa:
            print(f" {'PA':>5}[obs] {'dPA':>4}", end='')
        print()
        print("-" * 65)

        rms = 0.
        mu_list: list[float] = []
        for i, nm in enumerate(system.image_names):
            xi, yi = system.image_positions[i]
            ax, ay = self.alpha_total(xi, yi)
            rx = xi - ax - sx
            ry = yi - ay - sy
            mu, ab, pa = self.image_shape(xi, yi)
            mu_list.append(mu)
            rms += rx**2 + ry**2

            par = '+' if mu > 0 else '-'
            line = f"{nm:>8} {rx:+7.3f} {ry:+7.3f} {mu:+8.1f} {ab:4.1f}"
            if has_ab:
                line += f"[{system.obs_ab[i]:.1f}]"
            if has_pa:
                dpa = delta_pa(pa, system.obs_pa[i])
                line += f" {pa:5.0f}°[{system.obs_pa[i]:.0f}°] {dpa:3.0f}°"
            line += f"({par})"
            print(line)

        rms = np.sqrt(rms / (2 * system.n_images))
        print(f"\nRMS = {rms:.3f}\"")

        for fr in system.flux_ratios:
            ratio = abs(mu_list[fr['num_idx']]) / (
                abs(mu_list[fr['den_idx']]) + 1e-30)
            print(f"{fr['num_name']}/{fr['den_name']} = {ratio:.3f}"
                  f"  (target {fr['ratio']:.1f})")
