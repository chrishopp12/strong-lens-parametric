"""Cost function factory for lens model optimization.

The cost function computes a chi-squared statistic comparing the model
predictions to observational constraints:

    chi2 = position_residuals + shape_residuals + parity + flux_ratios

Components
----------
Position residuals (always included):
    Sum over images of ((rx / sigma_pos)^2 + (ry / sigma_pos)^2)
    where rx, ry are the lens equation residuals and sigma_pos is the
    per-image positional uncertainty in arcsec.

Shape residuals (included if obs_pa or obs_ab are provided):
    PA: (delta_PA / pa_uncertainty)^2 per image
    Axis ratio: ((ab_pred - ab_obs) / axis_ratio_uncertainty)^2 per image

Parity (if enforce_parity=True on model and obs_parity in system):
    Adds 1000 per parity violation. This dominates typical position
    chi-squared (~10--50), effectively enforcing parity while keeping
    the landscape navigable for global optimizers.

Flux ratios (if flux_ratios in system):
    weight * (ratio_pred - ratio_obs)^2 per constraint.
    Weights come from model.flux_ratio_weights (default 1.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from .utils import delta_pa

if TYPE_CHECKING:
    from .lensmodel import LensModel
    from .data import LensSystem


def make_cost_function(model: LensModel, system: LensSystem) -> Callable[[np.ndarray], float]:
    """Build a chi-squared cost function from the model and system.

    The returned callable accepts a flat parameter array (matching
    ``model.get_free_values()`` ordering) and returns a scalar cost.
    Constraint weights come from the model; observational data from
    the system.

    Parameters
    ----------
    model : LensModel
        Composite lens model with fitting configuration.
    system : LensSystem
        Observational data.

    Returns
    -------
    cost : callable
        cost(params) -> float.
    """
    imgs = system.image_positions
    unc = system.pos_uncertainties
    n_img = system.n_images
    has_pa = system.obs_pa is not None
    has_ab = system.obs_ab is not None
    has_parity = (system.obs_parity is not None and model.enforce_parity)

    # Pre-compute flux ratio metadata
    flux_info: list[tuple[int, int, float, float]] = []
    for fr in system.flux_ratios:
        weight = model.get_flux_weight(fr['num_name'], fr['den_name'])
        flux_info.append((fr['num_idx'], fr['den_idx'], fr['ratio'], weight))

    def cost(params: np.ndarray) -> float:
        model.set_free_values(params)
        sx, sy = model.source_xy
        chi2 = 0.
        mu_list: list[float] = []
        h = 0.005  # Jacobian finite-difference step (arcsec)

        for i in range(n_img):
            xi, yi = imgs[i, 0], imgs[i, 1]

            # Deflection + Jacobian (3 alpha evaluations per image)
            ax0, ay0 = model.alpha_total(xi, yi)
            axx, ayx = model.alpha_total(xi + h, yi)
            axy, ayy = model.alpha_total(xi, yi + h)

            # Lens equation residuals
            rx = xi - ax0 - sx
            ry = yi - ay0 - sy
            chi2 += (rx / unc[i])**2 + (ry / unc[i])**2

            # Lensing Jacobian -> magnification
            A = np.array([
                [1 - (axx - ax0) / h, -(axy - ax0) / h],
                [-(ayx - ay0) / h, 1 - (ayy - ay0) / h]
            ])
            det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
            mu = 1. / det if abs(det) > 1e-10 else 1e10
            mu_list.append(mu)

            # Image shape from inverse magnification tensor
            if abs(det) > 1e-10:
                Ainv = np.array([
                    [A[1, 1] / det, -A[0, 1] / det],
                    [-A[1, 0] / det, A[0, 0] / det]
                ])
            else:
                Ainv = np.eye(2)

            if has_pa or has_ab:
                M = Ainv @ Ainv.T
                ev, evec = np.linalg.eigh(M)
                ab = np.sqrt(max(ev) / (min(ev) + 1e-30))

                if has_pa and not np.isnan(system.obs_pa[i]):
                    mv = evec[:, np.argmax(ev)]
                    pa_pred = np.degrees(np.arctan2(mv[0], mv[1])) % 180
                    dpa = delta_pa(pa_pred, system.obs_pa[i])
                    chi2 += (dpa / system.pa_uncertainty)**2

                if has_ab and not np.isnan(system.obs_ab[i]):
                    chi2 += ((ab - system.obs_ab[i])
                             / system.axis_ratio_uncertainty)**2

        # Parity penalty: 1000 per violation (hard constraint that
        # preserves gradient information for global optimizers)
        if has_parity:
            for i in range(n_img):
                if system.obs_parity[i] != 0:
                    if np.sign(mu_list[i]) != system.obs_parity[i]:
                        chi2 += 1000.

        # Flux ratio constraints
        for idx_n, idx_d, target, weight in flux_info:
            ratio = abs(mu_list[idx_n]) / (abs(mu_list[idx_d]) + 1e-30)
            chi2 += weight * (ratio - target)**2

        return chi2

    return cost
