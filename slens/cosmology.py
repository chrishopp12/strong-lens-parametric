"""Lens cosmology: angular diameter distances, unit conversions, reference quantities.

Wraps astropy's cosmology to provide the specific distance ratios and
conversions needed for strong lensing calculations. All distances are
computed once at construction and cached as attributes.
"""

from __future__ import annotations

import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from astropy.constants import c as c_light, G


class LensCosmology:
    """Cosmological distances and conversions for a lens-source pair.

    Computes angular diameter distances (D_l, D_s, D_ls), the critical
    surface density Sigma_cr, and the plate scale at the lens redshift.

    Parameters
    ----------
    z_l : float
        Lens (deflector) redshift.
    z_s : float
        Source redshift.
    cosmo : astropy.cosmology instance, optional
        Background cosmology. Defaults to FlatLambdaCDM(H0=70, Om0=0.3).
    """

    def __init__(self, z_l: float, z_s: float, cosmo: object | None = None):
        if cosmo is None:
            cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
        self.cosmo = cosmo
        self.z_l = z_l
        self.z_s = z_s

        self.D_l = cosmo.angular_diameter_distance(z_l)
        self.D_s = cosmo.angular_diameter_distance(z_s)
        self.D_ls = cosmo.angular_diameter_distance_z1z2(z_l, z_s)

        # Critical surface density: Sigma_cr = (c^2 / 4piG) * (D_s / D_l D_ls)
        self.Sigma_cr = (
            c_light**2 / (4 * np.pi * G) * self.D_s / (self.D_l * self.D_ls)
        ).to(u.M_sun / u.kpc**2)

        # Plate scale at the lens redshift
        self.kpc_per_arcsec = cosmo.kpc_proper_per_arcmin(z_l).to(u.kpc / u.arcsec)
        self.arcsec_per_kpc = (1.0 / self.kpc_per_arcsec).to(u.arcsec / u.kpc)

    def tE_from_sigma(self, sigma_v: float) -> u.Quantity:
        """SIS Einstein radius from velocity dispersion.

        Uses the standard relation:
            theta_E = 4 pi (sigma/c)^2 (D_ls / D_s)

        Parameters
        ----------
        sigma_v : Quantity or float
            Velocity dispersion. If float, assumed km/s.

        Returns
        -------
        tE : Quantity
            Einstein radius in arcsec.
        """
        if not hasattr(sigma_v, 'unit'):
            sigma_v = sigma_v * u.km / u.s
        tE = (
            4 * np.pi * (sigma_v / c_light)**2
            * (self.D_ls / self.D_s)
        ).decompose() * u.rad
        return tE.to(u.arcsec)

    def ks_from_M200_c200(self, M200: float, c200: float) -> tuple[float, float]:
        """NFW convergence parameter kappa_s from halo mass and concentration.

        Computes the dimensionless convergence kappa_s = rho_s * r_s / Sigma_cr
        and the angular scale radius, given M200 and concentration c200.

        Parameters
        ----------
        M200 : Quantity or float
            Halo mass within r200. If float, assumed solar masses.
        c200 : float
            NFW concentration parameter (r200 / r_s).

        Returns
        -------
        ks : float
            Dimensionless NFW convergence kappa_s.
        rs_arcsec : float
            NFW scale radius in arcsec on the sky.
        """
        if not hasattr(M200, 'unit'):
            M200 = M200 * u.M_sun

        # r200 from spherical overdensity: M200 = (4/3) pi r200^3 * 200 * rho_crit
        rho_crit = self.cosmo.critical_density(self.z_l).to(u.M_sun / u.kpc**3)
        r200 = ((3 * M200 / (4 * np.pi * 200 * rho_crit))**(1./3)).to(u.kpc)
        rs = (r200 / c200).to(u.kpc)

        # NFW characteristic overdensity
        delta_c = (200. / 3) * c200**3 / (np.log(1 + c200) - c200 / (1 + c200))
        rho_s = (delta_c * rho_crit).to(u.M_sun / u.kpc**3)

        ks = float((rho_s * rs / self.Sigma_cr).decompose())
        rs_arcsec = float((rs * self.arcsec_per_kpc).to(u.arcsec).value)
        return ks, rs_arcsec

    def __repr__(self) -> str:
        return (f"LensCosmology(z_l={self.z_l}, z_s={self.z_s}, "
                f"D_l={self.D_l:.1f}, D_s={self.D_s:.1f}, D_ls={self.D_ls:.1f})")
