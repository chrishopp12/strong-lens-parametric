"""Lens profile classes for strong gravitational lensing.

Available profiles:

    SIS — Singular Isothermal Sphere
    SIE — Singular Isothermal Ellipsoid (Kormann+ 1994)
    PIEMD — Pseudo-Isothermal Elliptical Mass Distribution (Kassiola & Kovner 1993)
    NFW — Spherical NFW profile (Wright & Brainerd 2000)
    EllipticalNFW — Pseudo-elliptical NFW (Golse & Kneib 2002)
    ExternalShear — External tidal shear field

Coordinate convention:
    +x = East (RA increasing), +y = North (Dec increasing)
    PA = position angle in degrees East of North

Profile centers are specified as sky coordinates via ``center=SkyCoord(...)``.
The conversion to internal offsets happens automatically when the profile
is added to a LensModel with a system.

To let the optimizer vary the center position, include ``'center'`` in
the ``free`` tuple and set ``bounds={'center': radius_arcsec}`` to define
the search region around the initial position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .utils import nfw_g, skycoord_to_offsets, parse_skycoord

if TYPE_CHECKING:
    from astropy.coordinates import SkyCoord


class LensProfile:
    """Base class for a gravitational lens deflection component.

    Subclasses define ``_param_names`` (all physical parameters) and
    implement ``alpha(x, y) -> (ax, ay)`` for deflection angles in arcsec.

    Parameters
    ----------
    center : SkyCoord or parseable position, optional
        Sky position of the profile center. Required for positioned
        profiles (SIS, SIE, PIEMD, NFW, EllipticalNFW). Not used for
        ExternalShear.
    free : tuple of str
        Parameter names to optimize. Use ``'center'`` to free both
        the x and y position simultaneously.
    bounds : dict, optional
        Bounds for free parameters. Format depends on the parameter:

        - Scalar parameters: ``{'tE': (0.5, 4.5)}`` — (lower, upper)
        - ``'center'``: ``{'center': 15.0}`` — search radius in arcsec
          around the initial position.

    **kwargs
        Profile-specific parameter values (e.g., ``tE=2.0``, ``e=0.3``).
    """

    _param_names: tuple[str, ...] = ()
    _has_center: bool = False

    def __init__(
        self,
        free: tuple[str, ...] = (),
        bounds: dict[str, object] | None = None,
        center: SkyCoord | str | tuple | None = None,
        **kwargs: float,
    ):
        # Set all parameters to defaults or provided values
        for name in self._param_names:
            setattr(self, name, kwargs.get(name, 0.0))

        # Handle SkyCoord center (resolved when added to a LensModel)
        self._pending_center: SkyCoord | None = None
        self._initial_cx: float = 0.0
        self._initial_cy: float = 0.0
        if center is not None:
            self._pending_center = parse_skycoord(center)

        # Store user-specified bounds before expansion
        self._user_bounds: dict[str, object] = dict(bounds) if bounds else {}

        # Expand 'center' in free tuple to internal 'cx', 'cy'
        expanded: list[str] = []
        for f in free:
            if f == 'center':
                if not self._has_center:
                    raise ValueError(
                        f"{self.__class__.__name__} has no spatial center. "
                        f"Cannot free 'center'."
                    )
                expanded.extend(['cx', 'cy'])
            else:
                expanded.append(f)
        self._free = tuple(expanded)

    def _resolve_center(self, ref_coord: SkyCoord) -> None:
        """Resolve a pending SkyCoord center to arcsec offsets.

        Called automatically by LensModel when a system is provided.
        Converts the sky coordinate to (cx, cy) offsets relative to
        the system's image centroid.
        """
        if self._pending_center is not None:
            dx, dy = skycoord_to_offsets(self._pending_center, ref_coord)
            self.cx = float(dx)
            self.cy = float(dy)
            self._pending_center = None
        # Save resolved position for search-radius bounds
        if self._has_center:
            self._initial_cx = self.cx
            self._initial_cy = self.cy

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute deflection angle at position(s) (x, y).

        Parameters
        ----------
        x, y : float or array
            Position(s) in arcsec (internal offset frame).

        Returns
        -------
        ax, ay : float or array
            Deflection angle components in arcsec.
        """
        raise NotImplementedError

    @property
    def free_param_names(self) -> tuple[str, ...]:
        """Names of free parameters in optimizer order."""
        return self._free

    @property
    def n_free(self) -> int:
        """Number of free parameters."""
        return len(self._free)

    def get_free_values(self) -> np.ndarray:
        """Return array of current free parameter values."""
        return np.array([getattr(self, n) for n in self._free])

    def set_free_values(self, values: np.ndarray) -> None:
        """Set free parameters from array (same order as free_param_names)."""
        for n, v in zip(self._free, values):
            setattr(self, n, float(v))

    def get_bounds(self) -> list[tuple[float, float]]:
        """Return list of (lo, hi) bounds for all free parameters.

        For 'center' bounds specified as a search radius, expands to
        (initial - radius, initial + radius) for both cx and cy.
        """
        bounds: list[tuple[float, float]] = []
        for name in self._free:
            if name in ('cx', 'cy') and 'center' in self._user_bounds:
                radius = self._user_bounds['center']
                if isinstance(radius, (int, float)):
                    initial = (self._initial_cx if name == 'cx'
                               else self._initial_cy)
                    bounds.append((initial - radius, initial + radius))
                else:
                    bounds.append(radius)
            elif name in self._user_bounds:
                bounds.append(self._user_bounds[name])
            else:
                bounds.append((-np.inf, np.inf))
        return bounds

    def __repr__(self) -> str:
        parts: list[str] = []
        for n in self._param_names:
            if n in ('cx', 'cy'):
                continue
            parts.append(f'{n}={getattr(self, n):.4g}')
        if self._has_center:
            parts.append(f'cx={self.cx:.3f}')
            parts.append(f'cy={self.cy:.3f}')
        # Show user-facing free names (collapse cx/cy back to 'center')
        free_display: list[str] = []
        skip_cy = False
        for f in self._free:
            if f == 'cx':
                free_display.append('center')
                skip_cy = True
            elif f == 'cy' and skip_cy:
                skip_cy = False
                continue
            else:
                free_display.append(f)
        free_str = ', '.join(free_display) if free_display else 'none'
        return f"{self.__class__.__name__}({', '.join(parts)}, free=[{free_str}])"


class SIS(LensProfile):
    """Singular Isothermal Sphere.

    Simplest mass model: circularly symmetric with a flat rotation curve.
    Produces a constant deflection magnitude equal to the Einstein radius.

    Parameters
    ----------
    tE : float
        Einstein radius in arcsec. Compute from velocity dispersion via
        ``LensCosmology.tE_from_sigma(sigma_km_s)``.
    center : SkyCoord
        Sky position of the lens center.

    Physical model
    --------------
    Deflection at distance R from center:
        alpha = tE * (dx, dy) / R

    References: Schneider, Ehlers & Falco (1992).
    """

    _param_names = ('tE', 'cx', 'cy')
    _has_center = True

    def __init__(self, tE: float = 1.0, **kwargs: object):
        super().__init__(tE=tE, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        dx, dy = x - self.cx, y - self.cy
        R = np.sqrt(dx**2 + dy**2 + 1e-30)
        return self.tE * dx / R, self.tE * dy / R


class SIE(LensProfile):
    """Singular Isothermal Ellipsoid.

    Elliptical generalization of SIS. The standard model for individual
    galaxy lenses and BCGs in cluster lensing.

    Parameters
    ----------
    tE : float
        Einstein radius in arcsec (circular equivalent).
    e : float
        Ellipticity, defined as e = 1 - b/a. Range [0, 1).
    pa : float
        Position angle of the major axis in degrees East of North.
    center : SkyCoord
        Sky position of the lens center (e.g., BCG position).

    Physical model
    --------------
    Deflection from Kormann, Schneider & Bartelmann (1994), with
    ellipticity introduced in the mass distribution.

    References: Kormann, Schneider & Bartelmann (1994).
    """

    _param_names = ('tE', 'e', 'pa', 'cx', 'cy')
    _has_center = True

    def __init__(self, tE: float = 1.0, e: float = 0.0, pa: float = 0.0, **kwargs: object):
        super().__init__(tE=tE, e=e, pa=pa, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        dx, dy = x - self.cx, y - self.cy
        # Rotate to profile-aligned frame
        phi = np.radians(90. - self.pa)
        cp, sp = np.cos(phi), np.sin(phi)
        x1 = cp * dx + sp * dy
        y1 = -sp * dx + cp * dy

        q = np.maximum(1. - self.e, 0.02)  # axis ratio, clamped for stability
        psi = np.sqrt(q**2 * x1**2 + y1**2 + 1e-30)
        f = np.sqrt(np.abs(1. - q**2))

        # Near-circular limit: fall back to SIS
        if np.isscalar(f) and f < 1e-10:
            R = np.sqrt(dx**2 + dy**2 + 1e-30)
            return self.tE * dx / R, self.tE * dy / R

        a1 = self.tE * np.sqrt(q) / f * np.arctan(f * x1 / (psi + 1e-30))
        a2 = self.tE * np.sqrt(q) / f * np.arctanh(
            np.clip(f * y1 / (psi + 1e-30), -0.999, 0.999)
        )
        # Rotate back to sky frame
        return cp * a1 - sp * a2, sp * a1 + cp * a2


class PIEMD(LensProfile):
    """Pseudo-Isothermal Elliptical Mass Distribution.

    Isothermal profile with a core radius and truncation radius. Common
    in LENSTOOL-style cluster modeling. Reduces to SIE when r_core -> 0
    and r_cut -> infinity.

    Parameters
    ----------
    tE : float
        Einstein radius in arcsec (normalization strength).
    e : float
        Ellipticity e = 1 - b/a. Range [0, 1).
    pa : float
        Position angle in degrees East of North.
    r_core : float
        Core radius in arcsec. Softens the central density cusp.
    r_cut : float
        Truncation radius in arcsec. Controls the outer mass falloff.
    center : SkyCoord
        Sky position of the profile center.

    References: Kassiola & Kovner (1993), Eliasdottir+ (2007).
    """

    _param_names = ('tE', 'e', 'pa', 'r_core', 'r_cut', 'cx', 'cy')
    _has_center = True

    def __init__(
        self,
        tE: float = 1.0,
        e: float = 0.0,
        pa: float = 0.0,
        r_core: float = 0.1,
        r_cut: float = 100.0,
        **kwargs: object,
    ):
        super().__init__(tE=tE, e=e, pa=pa, r_core=r_core, r_cut=r_cut, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        dx, dy = x - self.cx, y - self.cy
        phi = np.radians(90. - self.pa)
        cp, sp = np.cos(phi), np.sin(phi)
        x1 = cp * dx + sp * dy
        y1 = -sp * dx + cp * dy

        q = np.maximum(1. - self.e, 0.02)
        f = np.sqrt(np.abs(1. - q**2))

        # Near-circular limit
        if np.isscalar(f) and f < 1e-10:
            R = np.sqrt(dx**2 + dy**2 + 1e-30)
            rc, rt = self.r_core, self.r_cut
            scale = self.tE * rt / (rt - rc + 1e-30)
            mag = scale * (np.sqrt(rc**2 + R**2)
                           - np.sqrt(rt**2 + R**2) + rt - rc) / R
            return mag * dx, mag * dy

        rc, rt = self.r_core, self.r_cut
        w_core = np.sqrt(q**2 * (x1**2 + rc**2) + y1**2 + 1e-30)
        w_cut = np.sqrt(q**2 * (x1**2 + rt**2) + y1**2 + 1e-30)

        scale = self.tE * np.sqrt(q) / f * rt / (rt - rc + 1e-30)
        a1 = scale * (
            np.arctan(f * x1 / (w_core + 1e-30))
            - np.arctan(f * x1 / (w_cut + 1e-30))
        )
        a2 = scale * (
            np.arctanh(np.clip(f * y1 / (w_core + 1e-30), -0.999, 0.999))
            - np.arctanh(np.clip(f * y1 / (w_cut + 1e-30), -0.999, 0.999))
        )
        return cp * a1 - sp * a2, sp * a1 + cp * a2


class NFW(LensProfile):
    """Spherical NFW profile.

    Universal dark matter halo profile. The lensing deflection depends on
    the dimensionless convergence ks and the angular scale radius rs.

    Parameters
    ----------
    ks : float
        Dimensionless convergence kappa_s = rho_s * r_s / Sigma_cr.
        Compute from halo mass via ``LensCosmology.ks_from_M200_c200()``.
    rs : float
        Angular scale radius in arcsec (= r_s / D_l on the sky).
    center : SkyCoord
        Sky position of the halo center.

    References: Navarro, Frenk & White (1997); Wright & Brainerd (2000).
    """

    _param_names = ('ks', 'rs', 'cx', 'cy')
    _has_center = True

    def __init__(self, ks: float = 0.1, rs: float = 80.0, **kwargs: object):
        super().__init__(ks=ks, rs=rs, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        dx, dy = x - self.cx, y - self.cy
        R = np.sqrt(dx**2 + dy**2 + 1e-30)
        xi = R / self.rs
        gval = nfw_g(xi)
        if np.isscalar(R):
            gval = float(gval)
        elif hasattr(R, 'shape') and R.shape != gval.shape:
            gval = gval.reshape(R.shape)
        amag = 4. * self.ks * self.rs * gval / xi
        return amag * dx / R, amag * dy / R


class EllipticalNFW(LensProfile):
    """Pseudo-elliptical NFW profile.

    Elliptical generalization using the pseudo-elliptical potential
    approximation. Accurate for e_nfw < 0.5; becomes unphysical
    (negative surface density) at higher ellipticities.

    Parameters
    ----------
    ks : float
        Dimensionless convergence kappa_s.
    rs : float
        Angular scale radius in arcsec.
    e_nfw : float
        Potential ellipticity, e = 1 - b/a. Range [0, 0.5).
    pa_nfw : float
        Position angle of the major axis in degrees East of North.
    center : SkyCoord
        Sky position of the halo center.

    References: Golse & Kneib (2002); Navarro, Frenk & White (1997).
    """

    _param_names = ('ks', 'rs', 'cx', 'cy', 'e_nfw', 'pa_nfw')
    _has_center = True

    def __init__(
        self,
        ks: float = 0.1,
        rs: float = 80.0,
        e_nfw: float = 0.0,
        pa_nfw: float = 0.0,
        **kwargs: object,
    ):
        super().__init__(ks=ks, rs=rs, e_nfw=e_nfw, pa_nfw=pa_nfw, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        dx, dy = x - self.cx, y - self.cy
        # Rotate to profile-aligned frame
        phi = np.radians(90. - self.pa_nfw)
        cp, sp = np.cos(phi), np.sin(phi)
        x1 = cp * dx + sp * dy
        y1 = -sp * dx + cp * dy

        # Pseudo-elliptical radius: epsilon = (1-q)/(1+q)
        q_nfw = np.maximum(1. - self.e_nfw, 0.05)
        eps = (1. - q_nfw) / (1. + q_nfw)

        zeta = np.sqrt(x1**2 * (1. - eps) + y1**2 * (1. + eps) + 1e-30)
        xi = zeta / self.rs
        gval = nfw_g(xi)
        if np.isscalar(zeta):
            gval = float(gval)
        elif hasattr(zeta, 'shape') and zeta.shape != gval.shape:
            gval = gval.reshape(zeta.shape)

        amag = 4. * self.ks * self.rs * gval / xi
        a1 = amag * x1 * (1. - eps) / zeta
        a2 = amag * y1 * (1. + eps) / zeta

        # Rotate back to sky frame
        return cp * a1 - sp * a2, sp * a1 + cp * a2


class ExternalShear(LensProfile):
    """External shear (tidal field).

    Models the tidal gravitational influence from mass outside the
    primary lens system (e.g., a neighboring galaxy cluster or large-scale
    structure). Has no spatial center — it acts uniformly across the
    lens plane.

    Parameters
    ----------
    gamma : float
        Shear strength (dimensionless). Typical values: 0.01--0.3.
    phi : float
        Shear orientation in degrees East of North. Range [0, 180).

    Physical model
    --------------
    The shear deflection is linear in position:
        alpha_x = gamma1 * x + gamma2 * y
        alpha_y = gamma2 * x - gamma1 * y
    where gamma1 = gamma * cos(2*phi), gamma2 = gamma * sin(2*phi).
    """

    _param_names = ('gamma', 'phi')
    _has_center = False

    def __init__(self, gamma: float = 0.0, phi: float = 0.0, **kwargs: object):
        super().__init__(gamma=gamma, phi=phi, **kwargs)

    def alpha(self, x: float | np.ndarray, y: float | np.ndarray) -> tuple:
        phi2 = np.radians(2. * self.phi)
        g1 = self.gamma * np.cos(phi2)
        g2 = self.gamma * np.sin(phi2)
        return g1 * x + g2 * y, g2 * x - g1 * y
