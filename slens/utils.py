"""Utility functions: NFW lensing function, PA arithmetic, coordinate helpers.

All coordinate helpers use the convention:
    +x = East (RA increasing), +y = North (Dec increasing)
    Offsets are in arcsec from a reference SkyCoord.
"""

from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u


def nfw_g(x: float | np.ndarray) -> np.ndarray:
    """NFW lensing function g(x) from Wright & Brainerd (2000).

    Piecewise function with different branches for x < 1, x ~ 1, and x > 1,
    joined continuously at the boundaries.

    Parameters
    ----------
    x : float or array
        Dimensionless radius r / r_s.

    Returns
    -------
    g : ndarray
        The NFW lensing function, same shape as input.
    """
    x = np.atleast_1d(np.float64(x))
    g = np.zeros_like(x)

    m1 = x < 0.999
    if np.any(m1):
        g[m1] = (np.log(x[m1] / 2.)
                 + np.arccosh(1. / x[m1]) / np.sqrt(1. - x[m1]**2))

    m2 = x > 1.001
    if np.any(m2):
        g[m2] = (np.log(x[m2] / 2.)
                 + np.arccos(1. / x[m2]) / np.sqrt(x[m2]**2 - 1.))

    m3 = ~m1 & ~m2
    if np.any(m3):
        g[m3] = 1. + np.log(0.5)

    return g


def delta_pa(pa1: float, pa2: float) -> float:
    """Minimum angular difference between two position angles.

    Handles the 180-degree wrapping inherent to PA measurements.

    Parameters
    ----------
    pa1, pa2 : float
        Position angles in degrees (0--180 range).

    Returns
    -------
    d : float
        Angular difference in degrees, always in [0, 90].
    """
    d = abs(pa1 - pa2) % 180
    return min(d, 180 - d)


def parse_skycoord(position: SkyCoord | str | tuple) -> SkyCoord:
    """Parse a position into an astropy SkyCoord.

    Accepts:
        - SkyCoord: returned as-is
        - str: parsed as sexagesimal (e.g., '00h19m38.7s +03d35m57.3s')
        - (ra_str, dec_str): two-element string tuple
        - (ra_deg, dec_deg): two-element float tuple (decimal degrees)

    Parameters
    ----------
    position : SkyCoord, str, or tuple
        Sky position in any common format.

    Returns
    -------
    SkyCoord
    """
    if isinstance(position, SkyCoord):
        return position
    if isinstance(position, str):
        return SkyCoord(position, unit=(u.hourangle, u.deg))
    if isinstance(position, (tuple, list)) and len(position) == 2:
        ra, dec = position
        if isinstance(ra, str) and isinstance(dec, str):
            return SkyCoord(ra, dec)
        if isinstance(ra, (int, float)) and isinstance(dec, (int, float)):
            return SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    raise ValueError(
        f"Cannot parse position: {position!r}. Expected SkyCoord, string, "
        f"(ra_str, dec_str), or (ra_deg, dec_deg)."
    )


def offsets_to_skycoord(
    dx: float | np.ndarray,
    dy: float | np.ndarray,
    ref_coord: SkyCoord,
) -> SkyCoord:
    """Convert arcsec offsets to sky coordinates.

    Uses the flat-sky (tangent plane) approximation, which is accurate
    to < 0.01" for offsets up to ~1 degree from the reference.

    Parameters
    ----------
    dx, dy : float or array
        Offsets in arcsec. +x = East, +y = North.
    ref_coord : SkyCoord
        Reference (origin) position on the sky.

    Returns
    -------
    SkyCoord
        Sky position(s) corresponding to the offsets.
    """
    dx = np.atleast_1d(np.float64(dx))
    dy = np.atleast_1d(np.float64(dy))
    dec = ref_coord.dec + dy * u.arcsec
    cos_dec = np.cos(ref_coord.dec.rad)
    ra = ref_coord.ra + (dx / cos_dec) * u.arcsec
    return SkyCoord(ra=ra, dec=dec)


def skycoord_to_offsets(
    coord: SkyCoord,
    ref_coord: SkyCoord,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert sky coordinates to arcsec offsets from a reference.

    Inverse of ``offsets_to_skycoord``. Uses the same flat-sky approximation.

    Parameters
    ----------
    coord : SkyCoord
        Position(s) to convert.
    ref_coord : SkyCoord
        Reference (origin) position on the sky.

    Returns
    -------
    dx, dy : float or array
        Offsets in arcsec. +x = East, +y = North.
    """
    cos_dec = np.cos(ref_coord.dec.rad)
    dx = (coord.ra - ref_coord.ra).arcsec * cos_dec
    dy = (coord.dec - ref_coord.dec).arcsec
    return dx, dy
