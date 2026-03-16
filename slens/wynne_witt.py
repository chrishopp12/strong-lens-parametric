"""Wynne-Witt analytic tools for quad-lens systems.

Based on Hanna, Schechter, McDonald & Limousin (2025, arXiv:2510.11356).

For any elliptical potential + external shear:
  - Witt's Hyperbola: the gravitational center lies on a rectangular
    hyperbola determined by the four image positions.
  - Wynne's Ellipse: for an isothermal elliptical potential, the source
    position coincides with the center of an ellipse through the four
    images, with axes aligned to the hyperbola's asymptotes.
  - The Wynne-Witt offset (distance from ellipse center to hyperbola)
    quantifies how well the system is described by an isothermal potential.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.ndimage import minimum_filter


def witts_hyperbola(image_positions: np.ndarray) -> dict[str, float]:
    """Fit Witt's rectangular hyperbola through 4 image positions.

    The hyperbola has the form:
        Q_H(x,y) = A(x^2 - y^2) + B*x*y + D*x + E*y + 1 = 0

    Parameters
    ----------
    image_positions : ndarray, shape (4, 2)
        Image positions (x, y) in arcsec.

    Returns
    -------
    coeffs : dict
        Keys: 'A', 'B', 'D', 'E' (hyperbola coefficients).
    """
    pts = np.asarray(image_positions)
    if pts.shape != (4, 2):
        raise ValueError("Need exactly 4 image positions, shape (4,2)")

    x, y = pts[:, 0], pts[:, 1]

    # 4x4 system: each row is [x^2-y^2, xy, x, y], RHS = -1
    M = np.column_stack([x**2 - y**2, x * y, x, y])
    rhs = -np.ones(4)

    coeffs_vec = np.linalg.solve(M, rhs)
    return {'A': coeffs_vec[0], 'B': coeffs_vec[1],
            'D': coeffs_vec[2], 'E': coeffs_vec[3]}


def _hyperbola_value(
    x: float | np.ndarray,
    y: float | np.ndarray,
    coeffs: dict[str, float],
) -> float | np.ndarray:
    """Evaluate Q_H(x, y)."""
    return (coeffs['A'] * (x**2 - y**2) + coeffs['B'] * x * y
            + coeffs['D'] * x + coeffs['E'] * y + 1)


def _asymptote_slopes(coeffs: dict[str, float]) -> tuple[float, float]:
    """Compute asymptote slopes of the rectangular hyperbola.

    For Q_H = A(x^2 - y^2) + Bxy + ..., the asymptotic directions satisfy
    A(x^2 - y^2) + Bxy = 0. Setting y = mx gives Am^2 - Bm - A = 0.

    Returns
    -------
    m1, m2 : float
        The two asymptote slopes.
    """
    A, B = coeffs['A'], coeffs['B']
    disc = B**2 + 4 * A**2
    if disc < 0:
        raise ValueError("Negative discriminant; hyperbola coefficients may be degenerate")
    sq = np.sqrt(disc)
    m1 = (B + sq) / (2 * A + 1e-30)
    m2 = (B - sq) / (2 * A + 1e-30)
    return m1, m2


def wynnes_ellipse(
    image_positions: np.ndarray,
    coeffs: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit Wynne's ellipse through 4 image positions.

    The ellipse axes are aligned with Witt's hyperbola asymptotes.
    For an isothermal potential, the ellipse center equals the source
    position.

    Parameters
    ----------
    image_positions : ndarray, shape (4, 2)
    coeffs : dict, optional
        Hyperbola coefficients from ``witts_hyperbola()``. Computed if
        not given.

    Returns
    -------
    center : ndarray, shape (2,)
        Ellipse center (x_e, y_e) — estimated source position.
    ellipse_coeffs : dict
        Keys: 'A', 'B', 'C', 'D', 'E', 'F' for the general conic
        Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0.
    """
    pts = np.asarray(image_positions)
    if coeffs is None:
        coeffs = witts_hyperbola(pts)

    m1, m2 = _asymptote_slopes(coeffs)

    x, y = pts[:, 0], pts[:, 1]

    # Fit general conic with orientation aligned to hyperbola asymptotes.
    # Constraint: B_E = k * (A_E - C_E) where k = 2m / (1 - m^2).
    # With F_E = 1, 4 point equations + 1 orientation = 5 constraints
    # for 5 unknowns (A, C, D, E, and B derived from constraint).
    m = m1
    k = 2 * m / (1 - m**2 + 1e-30)

    # Substituting B = k(A-C): A*(x^2 + kxy) + C*(y^2 - kxy) + Dx + Ey = -1
    M = np.column_stack([
        x**2 + k * x * y,
        y**2 - k * x * y,
        x,
        y
    ])
    rhs = -np.ones(4)

    sol = np.linalg.solve(M, rhs)
    A_E, C_E, D_E, E_E = sol
    B_E = k * (A_E - C_E)
    F_E = 1.0

    # Ellipse center from setting the gradient to zero
    M_center = np.array([[2 * A_E, B_E], [B_E, 2 * C_E]])
    rhs_center = np.array([-D_E, -E_E])
    center = np.linalg.solve(M_center, rhs_center)

    ell_coeffs = {'A': A_E, 'B': B_E, 'C': C_E, 'D': D_E, 'E': E_E, 'F': F_E}
    return center, ell_coeffs


def _dist_to_hyperbola(
    x0: float,
    y0: float,
    coeffs: dict[str, float],
    n_grid: int = 200,
    refine: bool = True,
) -> tuple[float, np.ndarray]:
    """Distance from point (x0, y0) to nearest point on Witt's hyperbola.

    Uses parametric sampling along asymptote directions + Newton
    projection onto the curve, with optional scipy refinement.

    Parameters
    ----------
    x0, y0 : float
        Query point.
    coeffs : dict
        Hyperbola coefficients.
    n_grid : int
        Initial sampling density.
    refine : bool
        Whether to refine with scipy minimize.

    Returns
    -------
    dist : float
        Distance in same units as input.
    nearest : ndarray, shape (2,)
        Nearest point on the hyperbola.
    """
    A, B, D, E = coeffs['A'], coeffs['B'], coeffs['D'], coeffs['E']

    # Hyperbola center: solve dQ/dx = 0, dQ/dy = 0
    M_h = np.array([[2*A, B], [B, -2*A]])
    rhs_h = np.array([-D, -E])
    try:
        hcenter = np.linalg.solve(M_h, rhs_h)
    except np.linalg.LinAlgError:
        hcenter = np.array([0., 0.])

    best_dist = np.inf
    best_pt = hcenter.copy()

    # Sample along asymptote directions and project onto curve
    for t in np.linspace(-5, 5, n_grid):
        m1, m2 = _asymptote_slopes(coeffs)
        for m in [m1, m2]:
            for sign in [1, -1]:
                xp = hcenter[0] + sign * t
                yp = hcenter[1] + sign * t * m
                # Newton projection onto hyperbola
                for _ in range(5):
                    Q = _hyperbola_value(xp, yp, coeffs)
                    dQdx = 2*A*xp + B*yp + D
                    dQdy = -2*A*yp + B*xp + E
                    grad_sq = dQdx**2 + dQdy**2 + 1e-30
                    xp -= Q * dQdx / grad_sq
                    yp -= Q * dQdy / grad_sq

                d = np.sqrt((xp - x0)**2 + (yp - y0)**2)
                if d < best_dist:
                    best_dist = d
                    best_pt = np.array([xp, yp])

    if refine:
        def obj(t: float) -> float:
            xp = hcenter[0] + t * (best_pt[0] - hcenter[0] + 1e-10)
            yp = hcenter[1] + t * (best_pt[1] - hcenter[1] + 1e-10)
            for _ in range(10):
                Q = _hyperbola_value(xp, yp, coeffs)
                dQdx = 2*A*xp + B*yp + D
                dQdy = -2*A*yp + B*xp + E
                grad_sq = dQdx**2 + dQdy**2 + 1e-30
                xp -= Q * dQdx / grad_sq
                yp -= Q * dQdy / grad_sq
            return (xp - x0)**2 + (yp - y0)**2

        res = minimize_scalar(obj, bounds=(0.5, 2.0), method='bounded')
        t_opt = res.x
        xp = hcenter[0] + t_opt * (best_pt[0] - hcenter[0] + 1e-10)
        yp = hcenter[1] + t_opt * (best_pt[1] - hcenter[1] + 1e-10)
        for _ in range(10):
            Q = _hyperbola_value(xp, yp, coeffs)
            dQdx = 2*A*xp + B*yp + D
            dQdy = -2*A*yp + B*xp + E
            grad_sq = dQdx**2 + dQdy**2 + 1e-30
            xp -= Q * dQdx / grad_sq
            yp -= Q * dQdy / grad_sq
        d = np.sqrt((xp - x0)**2 + (yp - y0)**2)
        if d < best_dist:
            best_dist = d
            best_pt = np.array([xp, yp])

    return best_dist, best_pt


def wynne_witt_offset(
    image_positions: np.ndarray,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Compute the Wynne-Witt figure of merit.

    Distance from Wynne's ellipse center to the nearest point on
    Witt's hyperbola. A small offset means the system is well-described
    by an isothermal potential.

    Parameters
    ----------
    image_positions : ndarray, shape (4, 2)

    Returns
    -------
    offset : float
        Offset in arcsec.
    ellipse_center : ndarray, shape (2,)
        Wynne's ellipse center (estimated source position).
    hyperbola_coeffs : dict
        Witt's hyperbola coefficients.
    """
    pts = np.asarray(image_positions)
    h_coeffs = witts_hyperbola(pts)
    e_center, _ = wynnes_ellipse(pts, h_coeffs)
    offset, _ = _dist_to_hyperbola(e_center[0], e_center[1], h_coeffs)
    return offset, e_center, h_coeffs


def estimate_source_position(
    image_positions: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Estimate source position from Wynne's ellipse center.

    Valid for approximately isothermal potentials. Returns offsets
    in the same frame as the input image positions (typically arcsec
    from the image centroid).

    Parameters
    ----------
    image_positions : ndarray, shape (4, 2)

    Returns
    -------
    source_xy : ndarray, shape (2,)
        Estimated source position (same frame as input).
    offset : float
        Wynne-Witt offset (quality indicator; smaller = more isothermal).
    """
    offset, center, _ = wynne_witt_offset(image_positions)
    return center, offset


def estimate_lens_center(
    quad_list: list[np.ndarray],
    threshold: float | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Estimate gravitational center from multiple quad systems.

    For clusters with multiple sets of quad images, fits Witt's
    hyperbola to each and finds the weighted mean of pairwise
    hyperbola intersections.

    Parameters
    ----------
    quad_list : list of ndarray
        Each element is shape (4, 2) image positions for one quad.
    threshold : float, optional
        Maximum Wynne-Witt offset to accept a quad. If None, uses
        median offset * 2 as threshold.

    Returns
    -------
    center : ndarray, shape (2,)
        Estimated gravitational center.
    offsets : list of float
        Wynne-Witt offset for each quad (quality indicator).
    """
    n_quads = len(quad_list)
    if n_quads < 2:
        raise ValueError("Need at least 2 quads to estimate center")

    hyperbolae: list[dict[str, float]] = []
    offsets: list[float] = []
    for pts in quad_list:
        h = witts_hyperbola(pts)
        offset, _, _ = wynne_witt_offset(pts)
        hyperbolae.append(h)
        offsets.append(offset)

    if threshold is None:
        threshold = 2 * np.median(offsets)

    # Keep only quads with small Wynne-Witt offset
    good = [i for i, o in enumerate(offsets) if o <= threshold]
    if len(good) < 2:
        raise ValueError(f"Only {len(good)} quads pass threshold {threshold:.2f}\"")

    # Weighted mean of pairwise hyperbola intersections
    intersections: list[np.ndarray] = []
    weights: list[float] = []
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            ci, cj = hyperbolae[good[i]], hyperbolae[good[j]]
            pts_ij = _intersect_hyperbolae(ci, cj)
            for pt in pts_ij:
                intersections.append(pt)
                w = 1. / (offsets[good[i]] + offsets[good[j]] + 1e-10)
                weights.append(w)

    if not intersections:
        raise ValueError("No intersections found")

    arr = np.array(intersections)
    w_arr = np.array(weights)
    center = np.average(arr, axis=0, weights=w_arr)
    return center, offsets


def _intersect_hyperbolae(
    c1: dict[str, float],
    c2: dict[str, float],
    n_grid: int = 500,
) -> list[np.ndarray]:
    """Find intersection points of two rectangular hyperbolae.

    Uses grid search on Q1^2 + Q2^2, finding local minima, then
    Newton refinement to converge on exact intersections.

    Returns
    -------
    points : list of ndarray
        Intersection points found (typically 0--4).
    """
    # Estimate search region from hyperbola centers
    pts: list[np.ndarray] = []
    for c in [c1, c2]:
        A, B, D, E = c['A'], c['B'], c['D'], c['E']
        M = np.array([[2*A, B], [B, -2*A]])
        rhs = np.array([-D, -E])
        try:
            hc = np.linalg.solve(M, rhs)
            pts.append(hc)
        except np.linalg.LinAlgError:
            pass

    if len(pts) == 0:
        return []

    center = np.mean(pts, axis=0)
    xg = np.linspace(center[0] - 30, center[0] + 30, n_grid)
    yg = np.linspace(center[1] - 30, center[1] + 30, n_grid)
    Xg, Yg = np.meshgrid(xg, yg)

    Q1 = _hyperbola_value(Xg, Yg, c1)
    Q2 = _hyperbola_value(Xg, Yg, c2)
    combined = Q1**2 + Q2**2

    # Local minima of combined residual
    local_min = minimum_filter(combined, size=5)
    candidates = (combined == local_min) & (combined < 1.0)

    results: list[np.ndarray] = []
    yi_arr, xi_arr = np.where(candidates)
    for yi, xi in zip(yi_arr, xi_arr):
        xp, yp = Xg[yi, xi], Yg[yi, xi]
        # Newton refinement on the 2D system Q1=0, Q2=0
        for _ in range(20):
            q1 = _hyperbola_value(xp, yp, c1)
            q2 = _hyperbola_value(xp, yp, c2)
            dq1dx = 2*c1['A']*xp + c1['B']*yp + c1['D']
            dq1dy = -2*c1['A']*yp + c1['B']*xp + c1['E']
            dq2dx = 2*c2['A']*xp + c2['B']*yp + c2['D']
            dq2dy = -2*c2['A']*yp + c2['B']*xp + c2['E']
            J = np.array([[dq1dx, dq1dy], [dq2dx, dq2dy]])
            try:
                delta = np.linalg.solve(J, np.array([q1, q2]))
                xp -= delta[0]
                yp -= delta[1]
            except np.linalg.LinAlgError:
                break

        # Accept if converged and not a duplicate
        if abs(_hyperbola_value(xp, yp, c1)) < 0.01 and abs(_hyperbola_value(xp, yp, c2)) < 0.01:
            is_dup = any(
                np.sqrt((xp - prev[0])**2 + (yp - prev[1])**2) < 0.5
                for prev in results
            )
            if not is_dup:
                results.append(np.array([xp, yp]))

    return results
