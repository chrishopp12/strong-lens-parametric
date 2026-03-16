"""Plotting utilities for lens models: critical curves, image shapes, residuals."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from .utils import delta_pa

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from .lensmodel import LensModel
    from .data import LensSystem


def plot_critical_curves(
    ax: Axes,
    model: LensModel,
    xlim: tuple[float, float] = (-28, 16),
    ylim: tuple[float, float] = (-12, 16),
    ngrid: int = 400,
    color: str = 'gray',
    linewidth: float = 2.5,
) -> None:
    """Plot critical curves (det(A) = 0) on an axes.

    Critical curves are the loci in the image plane where the
    magnification diverges (determinant of the Jacobian = 0).

    Parameters
    ----------
    ax : matplotlib Axes
    model : LensModel
    xlim, ylim : tuple
        Plot range in arcsec.
    ngrid : int
        Grid resolution.
    color : str
    linewidth : float
    """
    xg = np.linspace(min(xlim), max(xlim), ngrid)
    yg = np.linspace(min(ylim), max(ylim), int(ngrid * 0.75))
    Xg, Yg = np.meshgrid(xg, yg)

    h = 0.01
    ax0g, ay0g = model.alpha_total(Xg, Yg)
    ax1g, ay1g = model.alpha_total(Xg + h, Yg)
    ax2g, ay2g = model.alpha_total(Xg, Yg + h)

    dA = ((1 - (ax1g - ax0g) / h) * (1 - (ay2g - ay0g) / h)
          - ((ax2g - ax0g) / h) * ((ay1g - ay0g) / h))

    ax.contour(Xg, Yg, dA, levels=[0], colors=color, linewidths=linewidth, zorder=3)


def plot_images(
    ax: Axes,
    model: LensModel,
    system: LensSystem,
    colors: list[str] | None = None,
    show_residuals: bool = True,
    show_observed: bool = True,
    residual_scale: float = 2.5,
) -> None:
    """Plot image positions with model/observed shape ellipses and residuals.

    Parameters
    ----------
    ax : matplotlib Axes
    model : LensModel
    system : LensSystem
    colors : list of str, optional
        Per-image colors.
    show_residuals : bool
        Show residual arrows.
    show_observed : bool
        Show observed shape ellipses (dashed).
    residual_scale : float
        Arrow scaling factor.
    """
    if colors is None:
        colors = ['green', 'purple', 'orange', 'brown', 'blue', 'red', 'cyan', 'magenta']

    sx, sy = model.source_xy

    for i, nm in enumerate(system.image_names):
        xi, yi = system.image_positions[i]
        clr = colors[i % len(colors)]

        mu, ab, pa = model.image_shape(xi, yi)
        ax_d, ay_d = model.alpha_total(xi, yi)
        rx = xi - ax_d - sx
        ry = yi - ay_d - sy

        # Model shape ellipse (scaled by magnification)
        sc = min(np.sqrt(abs(mu)) * 0.35, 3.5)
        sc = max(sc, 0.3)
        b_ax = sc / ab if ab > 1 else sc
        # angle = -PA because inverted x-axis flips handedness
        ell = Ellipse((xi, yi), width=2 * b_ax, height=2 * sc, angle=-pa,
                      facecolor=clr, alpha=0.25, edgecolor=clr, lw=1.5)
        ax.add_patch(ell)

        # Observed shape ellipse (dashed outline)
        if show_observed and system.obs_ab is not None:
            sc_obs = sc
            b_obs = sc_obs / system.obs_ab[i] if system.obs_ab[i] > 1 else sc_obs
            obs_pa_i = system.obs_pa[i] if system.obs_pa is not None else 0
            ell_obs = Ellipse((xi, yi), width=2 * b_obs, height=2 * sc_obs,
                              angle=-obs_pa_i, facecolor='none',
                              edgecolor='darkred', lw=2, linestyle='--')
            ax.add_patch(ell_obs)

        # Lens equation residual arrow
        if show_residuals:
            ax.annotate('', xy=(xi + rx * residual_scale, yi + ry * residual_scale),
                        xytext=(xi, yi),
                        arrowprops=dict(arrowstyle='->', color=clr, lw=1.5, alpha=0.7))

        ax.plot(xi, yi, '+', color=clr, ms=10, mew=1.5, zorder=5)

        # Label with magnification, shape, and parity
        parity = '+' if mu > 0 else '-'
        label = f'{nm}\nμ={mu:+.1f}({parity})\na/b={ab:.1f}'
        if system.obs_ab is not None:
            label += f'[{system.obs_ab[i]:.1f}]'
        if system.obs_pa is not None:
            dpa = delta_pa(pa, system.obs_pa[i])
            label += f'\nPA={pa:.0f}°[{system.obs_pa[i]:.0f}°]'

        ax.annotate(label, (xi, yi), textcoords="offset points",
                    xytext=(10 if i != 1 else -10, 10), fontsize=8,
                    ha='left' if i != 1 else 'right', color=clr, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.85))


def plot_model(
    model: LensModel,
    system: LensSystem,
    xlim: tuple[float, float] = (16, -28),
    ylim: tuple[float, float] = (-12, 16),
    figsize: tuple[float, float] = (12, 10),
    savefig: str | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Complete diagnostic plot: critical curves + images + model components.

    Parameters
    ----------
    model : LensModel
    system : LensSystem
    xlim, ylim : tuple
        Axis limits (xlim reversed for RA convention).
    figsize : tuple
    savefig : str, optional
        Filename to save figure.
    title : str, optional

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    plot_critical_curves(ax, model, xlim=xlim, ylim=ylim)
    plot_images(ax, model, system)

    sx, sy = model.source_xy
    ax.plot(0, 0, 'X', color='black', ms=12, mew=2, zorder=10, label='BCG')
    ax.plot(sx, sy, '*', color='gold', ms=16, mec='black', mew=0.8, zorder=10,
            label=f'Source ({sx:.2f},{sy:.2f})')

    # Mark profile centers
    profile_markers = {'NFW': 'D', 'EllipticalNFW': 'D', 'SIS': 's', 'SIE': 's',
                       'PIEMD': 's'}
    for prof in model.profiles:
        name = prof.__class__.__name__
        if hasattr(prof, 'cx') and (prof.cx != 0 or prof.cy != 0):
            marker = profile_markers.get(name, 'o')
            ax.plot(prof.cx, prof.cy, marker, color='cyan', ms=10, mec='black',
                    zorder=10, label=str(prof))

    # Shear arrow
    for prof in model.profiles:
        if prof.__class__.__name__ == 'ExternalShear':
            sh_len = 5
            phi_rad = np.radians(prof.phi)
            ax.annotate('', xy=(sh_len * np.sin(phi_rad), sh_len * np.cos(phi_rad)),
                        xytext=(-sh_len * np.sin(phi_rad), -sh_len * np.cos(phi_rad)),
                        arrowprops=dict(arrowstyle='<->', color='red', lw=2.5, alpha=0.6))
            ax.plot([], [], '-', color='red', lw=2.5, alpha=0.6,
                    label=f'Shear γ={prof.gamma:.3f}, φ={prof.phi:.0f}°')

    ax.plot([], [], '--', color='darkred', lw=2, label='Observed shape')

    if title is None:
        profiles_str = ' + '.join(p.__class__.__name__ for p in model.profiles)
        title = f'{profiles_str} ({model.n_free} params)'

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel('Δx (")', fontsize=11)
    ax.set_ylabel('Δy (")', fontsize=11)
    ax.legend(loc='lower left', fontsize=8)
    fig.tight_layout()

    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches='tight')
        print(f"Saved: {savefig}")

    return fig, ax
