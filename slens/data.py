"""LensSystem: pure observational data for a strong lens system.

LensSystem is a data container — it holds what you measured from the sky
and nothing else. All modeling choices (constraint weights, parity
enforcement, source position, profile selection) belong in LensModel.

Coordinate handling
-------------------
Users specify image positions as sky coordinates (RA/Dec in decimal
degrees). Internally, all positions are stored as arcsec offsets from
the image centroid (+x=East, +y=North). This conversion is automatic
and invisible to the user.

Serialization
-------------
Systems can be saved to and loaded from JSON files for reproducibility::

    system.to_json('my_system.json')
    system = LensSystem.from_json('my_system.json')
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import json
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from .utils import offsets_to_skycoord, skycoord_to_offsets, parse_skycoord

if TYPE_CHECKING:
    from pathlib import Path


class LensSystem:
    """Observational data for a strong lens system.

    This class holds only measured quantities — no modeling choices.
    Constraint weights, parity enforcement, and other fitting decisions
    belong in LensModel.

    Parameters
    ----------
    name : str
        System identifier (e.g., 'RM J001938.7+033557.3').
    z_lens : float
        Lens (deflector) redshift.
    z_source : float
        Source redshift.
    images : dict
        Image data keyed by name. Each value is a dict with:

        Required:
            ``ra`` : float — Right ascension in decimal degrees.
            ``dec`` : float — Declination in decimal degrees.
            ``uncertainty`` : float — Positional uncertainty in arcsec.

        Optional:
            ``pa`` : float — Position angle in degrees East of North.
            ``axis_ratio`` : float — Observed axis ratio a/b >= 1.
            ``parity`` : int — +1 (minimum), -1 (saddle). Omit if unknown.

    pa_uncertainty : float, optional
        Uncertainty on PA measurements in degrees. Default 15.
    axis_ratio_uncertainty : float, optional
        Uncertainty on axis ratio measurements. Default 0.5.
    flux_ratios : list of dict, optional
        Observed flux ratios between image pairs. Each entry:
            ``images`` : tuple of (numerator_name, denominator_name)
            ``ratio`` : float — observed |flux_num| / |flux_denom|

    Examples
    --------
    >>> system = LensSystem(
    ...     name='My System', z_lens=0.3, z_source=1.5,
    ...     images={
    ...         'A': {'ra': 180.002, 'dec': 30.001, 'uncertainty': 0.3},
    ...         'B': {'ra': 179.998, 'dec': 29.999, 'uncertainty': 0.3},
    ...     })
    """

    def __init__(
        self,
        name: str,
        z_lens: float,
        z_source: float,
        images: dict[str, dict],
        pa_uncertainty: float = 15.0,
        axis_ratio_uncertainty: float = 0.5,
        flux_ratios: list[dict] | None = None,
    ):
        self.name = name
        self.z_lens = z_lens
        self.z_source = z_source
        self.pa_uncertainty = pa_uncertainty
        self.axis_ratio_uncertainty = axis_ratio_uncertainty

        # Parse images dict into internal arrays
        self.image_names: list[str] = list(images.keys())
        n = len(self.image_names)
        if n == 0:
            raise ValueError("images dict must contain at least one image")

        ra_list: list[float] = []
        dec_list: list[float] = []
        unc_list: list[float] = []
        pa_list: list[float | None] = []
        ab_list: list[float | None] = []
        parity_list: list[int | None] = []
        has_pa = False
        has_ab = False
        has_parity = False

        for img_name, img_data in images.items():
            for field in ('ra', 'dec', 'uncertainty'):
                if field not in img_data:
                    raise ValueError(
                        f"Image '{img_name}' missing required field '{field}'. "
                        f"Each image needs: ra (deg), dec (deg), uncertainty (arcsec)."
                    )
            ra_list.append(img_data['ra'])
            dec_list.append(img_data['dec'])
            unc_list.append(img_data['uncertainty'])

            pa_val = img_data.get('pa')
            ab_val = img_data.get('axis_ratio')
            par_val = img_data.get('parity')
            pa_list.append(pa_val)
            ab_list.append(ab_val)
            parity_list.append(par_val)

            if pa_val is not None:
                has_pa = True
            if ab_val is not None:
                has_ab = True
            if par_val is not None:
                has_parity = True

        # Convert sky coordinates to internal arcsec offsets from centroid
        skycoords = SkyCoord(ra=ra_list, dec=dec_list, unit='deg')
        self._ref_coord: SkyCoord = SkyCoord(
            ra=skycoords.ra.mean(), dec=skycoords.dec.mean(),
        )
        dx, dy = skycoord_to_offsets(skycoords, self._ref_coord)
        self.image_positions: np.ndarray = np.column_stack([dx, dy])

        self.pos_uncertainties: np.ndarray = np.array(unc_list)
        self.obs_pa: np.ndarray | None = np.array(
            [v if v is not None else np.nan for v in pa_list]
        ) if has_pa else None
        self.obs_ab: np.ndarray | None = np.array(
            [v if v is not None else np.nan for v in ab_list]
        ) if has_ab else None
        self.obs_parity: np.ndarray | None = np.array(
            [v if v is not None else 0 for v in parity_list]
        ) if has_parity else None

        # Resolve flux ratio image names to indices
        self.flux_ratios: list[dict] = []
        if flux_ratios:
            name_to_idx = {name: i for i, name in enumerate(self.image_names)}
            for fr in flux_ratios:
                num_name, den_name = fr['images']
                if num_name not in name_to_idx:
                    raise ValueError(
                        f"Flux ratio numerator '{num_name}' not found in "
                        f"image names: {self.image_names}"
                    )
                if den_name not in name_to_idx:
                    raise ValueError(
                        f"Flux ratio denominator '{den_name}' not found in "
                        f"image names: {self.image_names}"
                    )
                self.flux_ratios.append({
                    'num_idx': name_to_idx[num_name],
                    'den_idx': name_to_idx[den_name],
                    'ratio': fr['ratio'],
                    'num_name': num_name,
                    'den_name': den_name,
                })

        # Store raw images dict for serialization
        self._images = dict(images)

    @property
    def n_images(self) -> int:
        """Number of images in the system."""
        return len(self.image_positions)

    @property
    def skycoords(self) -> SkyCoord:
        """Image positions as a SkyCoord array."""
        return offsets_to_skycoord(
            self.image_positions[:, 0], self.image_positions[:, 1],
            self._ref_coord,
        )

    def image_index(self, name: str) -> int:
        """Get the index of an image by name.

        Raises ValueError if the name is not found.
        """
        try:
            return self.image_names.index(name)
        except ValueError:
            raise ValueError(
                f"Image '{name}' not found. "
                f"Available: {self.image_names}"
            )

    # ---- Serialization ----

    def to_dict(self) -> dict:
        """Convert to a plain dict suitable for JSON serialization.

        All positions are stored as decimal degrees (RA/Dec). The dict
        contains only observational data — no modeling choices.
        """
        sky = self.skycoords
        images: dict[str, dict] = {}
        for i, name in enumerate(self.image_names):
            img: dict[str, object] = {
                'ra': round(float(sky[i].ra.deg), 7),
                'dec': round(float(sky[i].dec.deg), 7),
                'uncertainty': round(float(self.pos_uncertainties[i]), 4),
            }
            if self.obs_pa is not None and not np.isnan(self.obs_pa[i]):
                img['pa'] = round(float(self.obs_pa[i]), 2)
            if self.obs_ab is not None and not np.isnan(self.obs_ab[i]):
                img['axis_ratio'] = round(float(self.obs_ab[i]), 2)
            if self.obs_parity is not None and self.obs_parity[i] != 0:
                img['parity'] = int(self.obs_parity[i])
            images[name] = img

        d: dict = {
            'name': self.name,
            'z_lens': self.z_lens,
            'z_source': self.z_source,
            'images': images,
            'pa_uncertainty': self.pa_uncertainty,
            'axis_ratio_uncertainty': self.axis_ratio_uncertainty,
        }

        if self.flux_ratios:
            d['flux_ratios'] = [
                {'images': [fr['num_name'], fr['den_name']],
                 'ratio': fr['ratio']}
                for fr in self.flux_ratios
            ]

        return d

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str | None:
        """Serialize to JSON.

        Parameters
        ----------
        path : str or Path, optional
            File path to write. If None, returns the JSON string.
        indent : int
            JSON indentation. Default 2.

        Returns
        -------
        str or None
            JSON string if path is None; otherwise writes to file.
        """
        d = self.to_dict()
        s = json.dumps(d, indent=indent)
        if path is None:
            return s
        with open(path, 'w') as f:
            f.write(s)
            f.write('\n')
        return None

    @classmethod
    def from_json(cls, path: str | Path) -> LensSystem:
        """Load a LensSystem from a JSON file.

        Parameters
        ----------
        path : str or Path
            Path to JSON file.

        Returns
        -------
        LensSystem
        """
        with open(path) as f:
            d = json.load(f)
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict) -> LensSystem:
        """Create a LensSystem from a plain dict (e.g., parsed JSON).

        Parameters
        ----------
        d : dict
            Dictionary with keys: name, z_lens, z_source, images, and
            optionally pa_uncertainty, axis_ratio_uncertainty, flux_ratios.

        Returns
        -------
        LensSystem
        """
        return cls(
            name=d['name'],
            z_lens=d['z_lens'],
            z_source=d['z_source'],
            images=d['images'],
            pa_uncertainty=d.get('pa_uncertainty', 15.0),
            axis_ratio_uncertainty=d.get('axis_ratio_uncertainty', 0.5),
            flux_ratios=d.get('flux_ratios'),
        )

    def __repr__(self) -> str:
        return (f"LensSystem('{self.name}', z_lens={self.z_lens}, "
                f"z_source={self.z_source}, {self.n_images} images)")
