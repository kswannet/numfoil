"""Prototype of the perpendicular camber line (numfoil/docs, not part of the numfoil package).

Used by camber_line_experiments.ipynb; the same code as the prototype cells of
camber_line_demo.ipynb, plus the results of the experiments (camber_line_notes.md):

- `Contour` and the `airfoil.contour` property: the airfoil outline as one curve C(u),
  u in [-1, 1], leading edge at u = 0 (adds to `airfoil.surface`, does not replace it);
- `perpendicular_camber_line`: the exact inversion of the perpendicular (NACA) construction
  from a given start point (convergence threshold 1e-7, experiment E8);
- start rules: rule (a) = start 0, rule (b) `smoothest_camber_line`, rule (c)
  `medial_axis_camber_line` (experiments E9, E11), rule (d) `self_consistent_camber_line` (E14);
- `solve_with_retries` / `solve_by_continuation`: robust solves (E15);
- `resampled_contour` / `best_contour`: B-spline contour without the leading-edge corner (E8);
- `fit_camber_thickness`: the least-squares alternative (section 7 of the demo notebook).
"""
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree

from numfoil.geometry.airfoil import AirfoilBase
from numfoil.geometry.spline import Bezier, BSpline2D, CSTCurve, Curve, ExplicitCurve
from numfoil.util import cosine_spacing

ArrayLike = Union[float, np.ndarray]
# A surface as a function of its side parameter s in [0, 1]: s [M] -> (points [M, 2], dP/ds [M, 2])
SideFunction = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def surface_side(curve: Curve) -> SideFunction:
    """One surface curve of a numfoil airfoil as a function of its side parameter s.

    s runs from 0 at the nose to 1 at the trailing edge. y(x) curves (CST, Kulfan,
    PARSEC) are evaluated at x = s^2, which removes the infinite slope of their sqrt(x)
    nose; parametric curves (Bezier, B-spline) use their own parameter.

    Math:
        y(x) curves:   P(s) = (s^2, y(s^2)),   dP/ds = (2 s, 2 s y'(s^2))
        parametric:    P(s) = curve(s),        dP/ds = curve'(s)

    2 s y'(s^2) is finite at the nose although y' ~ 1/sqrt(x) is not; it is evaluated
    at s >= 1e-7 (x >= 1e-14) to avoid 0 * infinity at s = 0.

    Args:
        curve (Curve): A numfoil surface curve (`airfoil.upper_surface` or
            `airfoil.lower_surface`): an ExplicitCurve, Bezier or BSpline2D.

    Returns:
        SideFunction: s [M] -> (points P(s) [M, 2], derivatives dP/ds [M, 2]).
    """
    if isinstance(curve, ExplicitCurve):
        def side(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            s = np.clip(s, 0.0, 1.0)
            x = s**2
            s_d = np.maximum(s, 1e-7)
            return (np.column_stack([x, curve.ordinate_at(x)]),
                    np.column_stack([2 * s, 2 * s_d * curve.first_deriv_at(s_d**2)]))
    else:
        def side(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            s = np.clip(s, 0.0, 1.0)
            return (np.asarray(curve.evaluate_at(s)).reshape(-1, 2),
                    np.asarray(curve.first_deriv_at(s)).reshape(-1, 2))
    return side


def point_function_side(points_at: Callable[[np.ndarray], np.ndarray], h: float = 1e-5) -> SideFunction:
    """A surface given only as a point function P(s), with dP/ds by finite differences.

    Used for the exact NACA 4-digit shapes, which numfoil evaluates as points only.

    Math:
        dP/ds ~ (P(s + h) - P(s - h)) / (2 h)                    (inside)
        dP/ds ~ (-3 P(s) + 4 P(s + h) - P(s + 2 h)) / (2 h)      (near s = 0; mirrored near s = 1)

    Args:
        points_at (Callable[[np.ndarray], np.ndarray]): s [M] -> points [M, 2], with s = 0
            at the nose and s = 1 at the trailing edge.
        h (float): Finite-difference step in s. Defaults to 1e-5.

    Returns:
        SideFunction: s [M] -> (points [M, 2], derivatives dP/ds [M, 2]).
    """
    def side(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = np.clip(np.atleast_1d(s), 0.0, 1.0)
        P = points_at(s)
        dP = (points_at(np.minimum(s + h, 1)) - points_at(np.maximum(s - h, 0))) / (2 * h)
        lo, hi = s < h, s > 1 - h
        if lo.any():
            dP[lo] = (-3 * P[lo] + 4 * points_at(s[lo] + h) - points_at(s[lo] + 2 * h)) / (2 * h)
        if hi.any():
            dP[hi] = (3 * P[hi] - 4 * points_at(s[hi] - h) + points_at(s[hi] - 2 * h)) / (2 * h)
        return P, dP
    return side


class Contour:
    """The closed outline of an airfoil as one parametric curve C(u), u in [-1, 1].

    u = -1 is the upper trailing edge, u = 0 the normalized leading edge (the joint, where
    the upper and lower surface curves of every numfoil airfoil meet) and u = 1 the lower
    trailing edge; walking u from -1 to 1 goes over the upper surface, around the nose and
    back over the lower surface. It complements `airfoil.surface` (numfoil's single curve
    through all points) with a parameter that is the same for every parameterization:
    0 at the leading edge, -1 and 1 at the trailing edges, upper side negative.

    Each side is evaluated through its side parameter s (0 at the nose, 1 at the trailing
    edge, see `surface_side`), remapped as s = phi(|u|) = r (lambda + (1 - lambda) r),
    r = |u|, so that the speed |dC/du| is the same on both sides of the joint (the fits
    generally have different nose speeds on the two sides, e.g. |a_u,0| and |a_l,0| for
    CST). phi(0) = 0 and phi(1) = 1, so the leading and trailing edges stay at u = 0 and
    u = +-1, and the shape is unchanged.

    Math:
        C(u) = P_upper(phi_u(-u)),  C'(u) = -P_upper'(phi_u(-u)) phi_u'(-u)    for u < 0
        C(u) = P_lower(phi_l(u)),   C'(u) =  P_lower'(phi_l(u)) phi_l'(u)      for u >= 0
        lambda_side = sqrt(v_upper v_lower) / v_side,   v_side = |P_side'(0)|

    Attributes:
        upper (SideFunction): The upper surface as a function of its side parameter.
        lower (SideFunction): The lower surface as a function of its side parameter.
        lambdas (Tuple[float, float]): Speed factors (upper, lower) of the remapping.

    Example:
        contour = Contour.from_airfoil(airfoil)    # or airfoil.contour in this notebook
        points = contour.evaluate_at(np.linspace(-1, 1, 201))
    """

    def __init__(self, upper_side: SideFunction, lower_side: SideFunction) -> None:
        """Build the contour from its two sides.

        Args:
            upper_side (SideFunction): Upper surface, s [M] -> (points, dP/ds), s = 0 at the nose.
            lower_side (SideFunction): Lower surface, same convention.
        """
        self.upper, self.lower = upper_side, lower_side
        v_upper = float(np.linalg.norm(upper_side(np.zeros(1))[1]))
        v_lower = float(np.linalg.norm(lower_side(np.zeros(1))[1]))
        # phi is monotone (s increases with r) for 0 < lambda < 2; beyond that the speeds stay unmatched
        self.lambdas = tuple(float(np.clip(np.sqrt(v_upper * v_lower) / v, 0.2, 1.8)) for v in (v_upper, v_lower))

    @classmethod
    def from_airfoil(cls, airfoil: AirfoilBase) -> "Contour":
        """The contour of a numfoil airfoil, from its `upper_surface` and `lower_surface`.

        Args:
            airfoil (AirfoilBase): Any numfoil airfoil (B-spline, CST, Kulfan, Bezier, PARSEC).

        Returns:
            Contour: Its contour.
        """
        return cls(surface_side(airfoil.upper_surface), surface_side(airfoil.lower_surface))

    def __call__(self, u: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
        """Points and tangent vectors in one evaluation (what the solvers use).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            Tuple[np.ndarray, np.ndarray]: Points C(u) [M, 2] and derivatives dC/du [M, 2].
        """
        u = np.atleast_1d(np.asarray(u, dtype=float))
        points, derivatives = np.empty((len(u), 2)), np.empty((len(u), 2))
        for side, lam, mask, sign in ((self.upper, self.lambdas[0], u < 0, -1.0),
                                      (self.lower, self.lambdas[1], u >= 0, 1.0)):
            if mask.any():
                r = sign * u[mask]                                   # r = |u|
                points[mask], d = side(r * (lam + (1 - lam) * r))     # s = phi(r)
                derivatives[mask] = sign * d * (lam + 2 * (1 - lam) * r)[:, None]  # dC/du = sign dP/ds phi'(r)
        return points, derivatives

    def evaluate_at(self, u: ArrayLike) -> np.ndarray:
        """Contour points C(u).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            np.ndarray: Points [M, 2].
        """
        return self(u)[0]

    def first_deriv_at(self, u: ArrayLike) -> np.ndarray:
        """Tangent vectors dC/du (not normalized; their length is the speed).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            np.ndarray: Derivatives [M, 2].
        """
        return self(u)[1]

    def tangent_at(self, u: ArrayLike) -> np.ndarray:
        """Unit tangent vectors, pointing in the direction of increasing u (from the upper
        trailing edge over the nose to the lower trailing edge).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            np.ndarray: Unit vectors [M, 2].
        """
        d = self.first_deriv_at(u)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def inward_normal_at(self, u: ArrayLike) -> np.ndarray:
        """Unit normal vectors pointing into the airfoil (the tangent turned by +90 degrees).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            np.ndarray: Unit vectors [M, 2].
        """
        t = self.tangent_at(u)
        return np.column_stack([-t[:, 1], t[:, 0]])

    def inward_normal_angle(self, u: ArrayLike) -> np.ndarray:
        """Direction of the inward normal in degrees from the x-axis (positive upward). This
        is the leading-edge angle of a perpendicular camber line that starts at C(u).

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1].

        Returns:
            np.ndarray: Angles [M] in degrees.
        """
        n = self.inward_normal_at(u)
        return np.degrees(np.arctan2(n[:, 1], n[:, 0]))


# the contour as a property of every numfoil airfoil (in this notebook only; it does not
# replace `airfoil.surface`)
AirfoilBase.contour = property(Contour.from_airfoil, doc="The airfoil outline as a Contour C(u), u in [-1, 1] (prototype, camber_line_prototype.py).")


def stencil_matrix(eta: np.ndarray, width: int = 5) -> np.ndarray:
    """Finite-difference matrix D for d/d(eta) on the nodes eta.

    Row i holds Fornberg's weights: the derivative at eta_i of the polynomial through the
    `width` nodes around eta_i (shifted inward at the ends), so D f is exact for
    polynomials of degree < width.

    Math:
        (D f)_i = sum_k w_ik f_k,   sum_k w_ik (eta_k - eta_i)^p = p 0^(p-1),  p = 0..width-1

    Args:
        eta (np.ndarray): Nodes [n], increasing.
        width (int): Number of nodes per row (odd). Defaults to 5.

    Returns:
        np.ndarray: D [n, n].
    """
    n = len(eta)
    D = np.zeros((n, n))
    for i in range(n):
        lo = min(max(i - width // 2, 0), n - width)
        nodes = eta[lo:lo + width] - eta[i]
        V = np.vander(nodes, width, increasing=True).T
        rhs = np.zeros(width)
        rhs[1] = 1.0
        D[i, lo:lo + width] = np.linalg.solve(V, rhs)
    return D


@dataclass
class CamberLine:
    """Result of `perpendicular_camber_line` (and `smoothest_camber_line`).

    Attributes:
        camber (np.ndarray): Camber points c_i [N+1, 2].
        thickness (np.ndarray): Perpendicular thickness t_i = |d_i| [N+1].
        segments (np.ndarray): Thickness segments d_i = C(a_i) - C(b_i) [N+1, 2].
        pairs (Tuple[np.ndarray, np.ndarray]): Contour parameters (a_i, b_i) of the pairs.
        eta (np.ndarray): Fractions eta_i of the half-width [N+1].
        D (np.ndarray): Finite-difference matrix used for the tangents [N+1, N+1].
        start (float): u_start, contour parameter of the start point.
        start_point (np.ndarray): Start point (x, y).
        end (str): "upper" or "lower" (the trailing edge the last pair holds), or "front"
            (only the front part was solved, no trailing-edge condition).
        length (float): L, half-width of the last pair.
        end_point (np.ndarray): Last camber point (x, y).
        leading_edge_angle (float): Leading-edge angle in radians.
        trailing_edge_angle (float): Direction of the camber line at its last point, radians.
        nose_radius (float): Radius of curvature of the contour at the start point.
        residual (float): Largest |cos| of the angle between thickness segment and camber tangent.
        worst_x (float): x of the camber point with the largest residual (where a failed solve
            stalls).
        converged (bool): Whether the solve converged (residual below the tolerance, 1e-7).
        iterations (int): Newton iterations.
        time (float): Computing time in seconds.
        energy (float): Bending energy (set by `smoothest_camber_line`, else NaN).
        scan (Tuple[np.ndarray, np.ndarray] | None): Start points and their bending energies
            in the rule (b) scan (inf = the solve did not converge).
        failed_starts (int): Number of start points in the scan whose solve did not converge.
        width (int): Width of the finite-difference tangent stencil used.
    """
    camber: np.ndarray
    thickness: np.ndarray
    segments: np.ndarray
    pairs: Tuple[np.ndarray, np.ndarray]
    eta: np.ndarray
    D: np.ndarray
    start: float
    start_point: np.ndarray
    end: str
    length: float
    end_point: np.ndarray
    leading_edge_angle: float
    trailing_edge_angle: float
    nose_radius: float
    residual: float
    worst_x: float
    converged: bool
    iterations: int
    time: float
    energy: float = np.nan
    scan: Optional[Tuple[np.ndarray, np.ndarray]] = None
    failed_starts: int = 0
    width: int = 5


def perpendicular_camber_line(
    contour: Contour,
    start: float = 0.0,
    n_stations: int = 200,
    width: int = 5,
    end: Optional[str] = None,
    half_width: Optional[float] = None,
    tol: float = 1e-7,
    max_iter: int = 40,
    initial: Optional[Tuple[np.ndarray, float]] = None,
) -> CamberLine:
    """The camber line that starts at the contour point C(start), with the thickness measured
    perpendicular to it (Newton's method on all camber stations at once).

    Math:
        a_i = m_i - sigma_i,  b_i = m_i + sigma_i,  sigma_i = L eta_i,  eta_i = (1 - cos(pi i / N)) / 2
        c_i = (C(a_i) + C(b_i)) / 2,   d_i = C(a_i) - C(b_i)
        m_0 = start;   d_i . (D c)_i = 0 (i = 1..N);   a_N = -1 or b_N = 1 (unknown L)
        with half_width: L = half_width fixed and no trailing-edge equation

    Args:
        contour (Contour): The airfoil contour.
        start (float): u_start, contour parameter of the start point (0 = the normalized
            leading edge = rule (a); negative = upper side of the nose, positive = lower side).
            Defaults to 0.
        n_stations (int): N; the camber line has N + 1 camber stations. Defaults to 200.
        width (int): Number of neighbouring stations in the finite-difference tangent.
            Defaults to 5.
        end (str, optional): "upper" (the last pair holds the upper trailing edge), "lower",
            or None (try "upper", then "lower"). Ignored with `half_width`.
        half_width (float, optional): Solve only the front part of the camber line: the pairs
            with half-widths 0..half_width, without a trailing-edge condition. None (default)
            solves the whole camber line.
        tol (float): Convergence tolerance on the largest |cos| between thickness segment and
            camber tangent. Newton iterates until a full step is below 1e-13, the residual is
            below 1e-13, or three iterations did not halve the residual (it levels off at
            1e-11 - 1e-10 on the fitted contours, their evaluation accuracy); the solve has
            converged if the residual is then below `tol`.
            Defaults to 1e-7 (1e-7 rad = 6e-6 degrees; genuine failures stay at 1e-4 or more).
        max_iter (int): Maximum number of Newton iterations. Defaults to 40.
        initial (Tuple[np.ndarray, float], optional): First guess (m, L) for Newton: the pair
            centres m_i [N+1] and the half-width L (ignored with `half_width`). Defaults to None:
            m_i = start (1 - L eta_i), L = 1 (see `solve_by_continuation` for a better one).

    Returns:
        CamberLine: The camber line and its properties.
    """
    if half_width is None and end is None:
        line = perpendicular_camber_line(contour, start, n_stations, width, "upper", None, tol, max_iter, initial)
        if line.converged:
            return line
        other = perpendicular_camber_line(contour, start, n_stations, width, "lower", None, tol, max_iter, initial)
        return other if other.converged or other.residual < line.residual else line
    t0 = time.perf_counter()
    N = n_stations
    eta = 0.5 * (1 - np.cos(np.pi * np.arange(N + 1) / N))  # fixed fractions of the half-width
    D = stencil_matrix(eta, width)
    free_end = half_width is None              # whole camber line: L is an unknown
    n_unknowns = N + 2 if free_end else N + 1
    k = -1.0 if end == "upper" else 1.0        # end equation m_N + k (sigma_N - 1) = 0

    def evaluate(m: np.ndarray, L: float):
        """Residuals and the quantities the Jacobian needs."""
        sigma = L * eta                       # half-widths
        Pa, dPa = contour(m - sigma)          # upper points C(a_i), C'(a_i)
        Pb, dPb = contour(m + sigma)          # lower points C(b_i), C'(b_i)
        c, d = (Pa + Pb) / 2, Pa - Pb         # camber points, thickness segments
        tau = D @ c                           # camber tangent vectors (D c)_i (not normalized)
        R = np.empty(n_unknowns)
        R[0] = m[0] - start                                   # start
        R[1:N + 1] = np.einsum("ij,ij->i", d[1:], tau[1:])    # perpendicularity
        if free_end:
            R[N + 1] = m[N] + k * (sigma[N] - 1.0)            # end
        return R, (dPa, dPb, c, d, tau)

    def angle_residual(d: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """|cos| of the angle between thickness segment and camber tangent at stations 1..N;
        undefined (set to 0) where the segment has zero length (closed trailing edge)."""
        t = np.linalg.norm(d[1:], axis=1)
        r = np.abs(np.einsum("ij,ij->i", d[1:], tau[1:])) / np.maximum(t * np.linalg.norm(tau[1:], axis=1), 1e-300)
        r[t < 1e-12] = 0.0
        return r

    def feasible(m: np.ndarray, L: float) -> bool:
        # both points of every pair on the contour: |m_i| <= 1 - sigma_i
        return 0 < L <= 1 + 1e-15 and np.all(np.abs(m) <= 1 - L * eta + 1e-15)

    L = 1.0 if free_end else float(half_width)
    m = start * (1 - eta * L)  # first guess: the centre moves linearly towards 0 at the trailing edge
    if initial is not None:
        m = np.array(initial[0], dtype=float)
        L = float(initial[1]) if free_end else L
    R, parts = evaluate(m, L)
    history = [angle_residual(parts[3], parts[4]).max()]  # residual after every iteration
    for iteration in range(1, max_iter + 1):
        dPa, dPb, c, d, tau = parts
        g, e = (dPa + dPb) / 2, dPa - dPb     # d c_j / d m_j and d d_j / d m_j
        J = np.zeros((n_unknowns, n_unknowns))
        J[0, 0] = 1.0
        J[1:N + 1, :N + 1] = D[1:] * np.einsum("ik,jk->ij", d[1:], g)          # d_i . D_ij g_j
        J[1:N + 1, 1:N + 1] += np.diag(np.einsum("ij,ij->i", e[1:], tau[1:]))  # + delta_ij e_i . (D c)_i
        if free_end:
            # d/dL (sigma_j = L eta_j): d c_j / dL = -eta_j e_j / 2, d d_i / dL = -2 eta_i g_i
            J[1:N + 1, N + 1] = (np.einsum("ij,ij->i", -2 * eta[1:, None] * g[1:], tau[1:])
                                 + np.einsum("ij,ij->i", d[1:], (D @ (-eta[:, None] * e / 2))[1:]))
            J[N + 1, N], J[N + 1, N + 1] = 1.0, k
        try:
            step = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:  # singular Jacobian: stop, the residual decides
            break
        # backtracking: halve the step until the pairs stay on the contour and |R| decreases
        alpha, accepted = 1.0, False
        while alpha > 1e-8:
            m_trial = m + alpha * step[:N + 1]
            L_trial = L + alpha * step[N + 1] if free_end else L
            if feasible(m_trial, L_trial):
                R_trial, parts_trial = evaluate(m_trial, L_trial)
                if np.linalg.norm(R_trial) < np.linalg.norm(R) or alpha < 1e-4:
                    accepted = True
                    break
            alpha /= 2
        if not accepted:
            break
        m, L, R, parts = m_trial, L_trial, R_trial, parts_trial
        history.append(angle_residual(parts[3], parts[4]).max())
        # stop at the numerical floor: a full Newton step below 1e-13, a residual below 1e-13,
        # or three iterations that did not halve the residual
        if (alpha == 1.0 and np.max(np.abs(step)) < 1e-13) or history[-1] < 1e-13 \
                or (len(history) > 4 and history[-1] > 0.5 * history[-4]):
            break

    dPa, dPb, c, d, tau = parts
    residual = angle_residual(d, tau)
    converged = bool(residual.max() < tol)
    start_point, start_tangent = contour(m[:1])
    c2 = (D @ (D @ c))[0] / L**2  # second derivative of the camber points at the start, d^2 c / d sigma^2
    return CamberLine(
        camber=c, thickness=np.linalg.norm(d, axis=1), segments=d, pairs=(m - L * eta, m + L * eta), eta=eta, D=D,
        start=float(m[0]), start_point=start_point[0], end=end if free_end else "front", length=float(L), end_point=c[N],
        leading_edge_angle=float(np.radians(contour.inward_normal_angle(m[:1])[0])),
        trailing_edge_angle=float(np.arctan2(tau[N, 1], tau[N, 0])),
        nose_radius=float(start_tangent[0] @ start_tangent[0] / np.linalg.norm(c2)),
        residual=float(residual.max()), worst_x=float(c[1 + int(np.argmax(residual)), 0]), converged=converged,
        iterations=iteration, time=time.perf_counter() - t0, width=width,
    )


def bending_energy(line: CamberLine, skip: int = 2) -> float:
    """Bending energy E = int kappa^2 dl of a camber line, summed over its stations.

    The first `skip` stations are left out: the camber line starts like sigma^2, so its
    first stations carry no curvature information.

    Math:
        kappa_i = (x' y'' - y' x'') / |c'|^3,   dl_i = |c'| d(eta),   ' = d/d(eta) via D
        E = sum_{i >= skip} kappa_i^2 dl_i

    Args:
        line (CamberLine): The camber line.
        skip (int): Number of leading stations left out. Defaults to 2.

    Returns:
        float: E.
    """
    d1, d2 = line.D @ line.camber, line.D @ (line.D @ line.camber)
    speed = np.linalg.norm(d1, axis=1)
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(speed, 1e-300) ** 3
    return float(np.sum((kappa**2 * np.gradient(line.eta) * speed)[skip:]))


def nose_window(contour: Contour, max_angle: float = 70.0, max_arc: float = 1.5) -> Tuple[float, float]:
    """The range of contour parameters around the joint where rule (b) searches start points.

    Inside the window the inward contour normal is within `max_angle` degrees of the airfoil
    chord direction and the arc length from the joint is below `max_arc` nose radii (on a
    circle, 70 degrees is 1.22 radii; the arc limit keeps the window on the nose of thin
    airfoils, whose upper surface stays steep for several percent chord).

    Math:
        arc(u) = int_0^u |C'(v)| dv,   rho = 1 / kappa(u -> 0)  (mean curvature of both sides)

    Args:
        contour (Contour): The airfoil contour.
        max_angle (float): Largest angle between inward normal and chord direction, degrees.
            Defaults to 70.
        max_arc (float): Largest arc length from the joint, in nose radii. Defaults to 1.5.

    Returns:
        Tuple[float, float]: (u_lo, u_hi).
    """
    u = np.linspace(-0.5, 0.5, 8001)
    speed = np.linalg.norm(contour.first_deriv_at(u), axis=1)
    angle = contour.inward_normal_angle(u)
    i0 = int(np.argmin(np.abs(u)))
    arc = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(u))])
    arc -= arc[i0]
    # curvature = rate of turning of the normal per arc length, next to the joint on both sides
    kappa = np.abs(np.gradient(np.unwrap(np.radians(angle)), arc, edge_order=2))
    rho = 2.0 / (kappa[i0 - 3] + kappa[i0 + 3])
    inside = (np.abs(angle) < max_angle) & (np.abs(arc) < max_arc * rho)
    lo = hi = i0
    while lo > 0 and inside[lo - 1]:
        lo -= 1
    while hi < len(u) - 1 and inside[hi + 1]:
        hi += 1
    return float(u[lo]), float(u[hi])


def front_half_width(contour: Contour, x_front: float) -> float:
    """Half-width L at which the pair centred on the joint (m = 0) has its camber point at x_front.

    Args:
        contour (Contour): The airfoil contour.
        x_front (float): Chordwise extent of the front part, e.g. 0.3.

    Returns:
        float: L.
    """
    camber_x = lambda L: 0.5 * (contour.evaluate_at(-L)[0, 0] + contour.evaluate_at(L)[0, 0]) - x_front
    return float(brentq(camber_x, 1e-9, 1.0 - 1e-9))


def smoothest_camber_line(
    contour: Contour,
    n_stations: int = 200,
    width: int = 5,
    x_front: Optional[float] = None,
    max_angle: float = 70.0,
    n_scan: int = 33,
) -> CamberLine:
    """Rule (b): the perpendicular camber line whose start point gives the least bending energy.

    Start points in `nose_window` are scanned (`n_scan` points); the best one is refined with
    Brent's method between its neighbours, and the whole camber line is solved from it.
    With `x_front`, the start points are compared by the bending energy of the front part of
    their camber lines only (solved up to x_front, without a trailing-edge condition), so a
    problem further aft cannot affect the choice.

    Args:
        contour (Contour): The airfoil contour.
        n_stations (int): Camber stations of the final (whole) camber line. Defaults to 200.
        width (int): Finite-difference stencil width. Defaults to 5.
        x_front (float, optional): Compare start points over the camber line up to this x.
            None (default): compare whole camber lines.
        max_angle (float): Nose window angle limit, degrees (`nose_window`). Defaults to 70.
        n_scan (int): Number of start points in the scan. Defaults to 33.

    Returns:
        CamberLine: The camber line from the best start point, with `energy`, `scan` and
            `failed_starts` (start points in the scan whose solve did not converge) set.
    """
    t0 = time.perf_counter()
    if x_front is None:
        solve = lambda start: perpendicular_camber_line(contour, start, n_stations, width)
    else:
        L = front_half_width(contour, x_front)
        solve = lambda start: perpendicular_camber_line(contour, start, 120, width, half_width=L)

    def energy(start: float) -> float:
        line = solve(start)
        return bending_energy(line) if line.converged else np.inf

    grid = np.linspace(*nose_window(contour, max_angle), n_scan)
    values = np.array([energy(g) for g in grid])
    i = int(np.argmin(values))
    best = minimize_scalar(energy, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]),
                           method="bounded", options=dict(xatol=1e-7))
    start = best.x if best.fun <= values[i] else grid[i]
    line = perpendicular_camber_line(contour, start, n_stations, width)
    line.energy, line.scan = float(min(best.fun, values[i])), (grid, values)
    line.failed_starts, line.time = int(np.sum(~np.isfinite(values))), time.perf_counter() - t0
    return line


def resampled_contour(airfoil: AirfoilBase, n: int = 101) -> Contour:
    """Contour of a B-spline airfoil without the corner at its leading edge.

    numfoil's `BsplineAirfoil.upper_surface` and `lower_surface` are two B-splines, each
    interpolated through 100 samples of the data spline `surface_curve` and snapped to (0, 0) at
    the leading edge; they meet there at a small corner (UIUC: median 1.4 degrees, up to 36
    degrees). This contour is ONE B-spline (numfoil `BSpline2D`) through the same 2n - 1 samples,
    so it is smooth through the leading edge and as smooth as the separate curves elsewhere.

    Args:
        airfoil (AirfoilBase): A numfoil airfoil with a data spline (`surface_curve`), e.g. a
            `BsplineAirfoil`.
        n (int): Samples per side, including the leading edge. Defaults to 101.

    Returns:
        Contour: The contour, with u = 0 at the leading edge.
    """
    curve = airfoil.surface_curve
    t_le0 = float(curve.u_leading_edge)
    points = np.vstack([curve.evaluate_at(cosine_spacing(0, t_le0, n)), curve.evaluate_at(cosine_spacing(t_le0, 1, n))[1:]])
    points = points - points[n - 1]                      # leading edge exactly at (0, 0)
    spline = BSpline2D(points)
    chord = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    t_le = chord[n - 1] / chord[-1]                       # splprep's chord-length parameter of the leading edge

    def upper(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = np.clip(np.atleast_1d(s), 0, 1)
        t = t_le * (1 - s)
        return np.asarray(spline.evaluate_at(t)).reshape(-1, 2), -t_le * np.asarray(spline.first_deriv_at(t)).reshape(-1, 2)

    def lower(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = np.clip(np.atleast_1d(s), 0, 1)
        t = t_le + (1 - t_le) * s
        return np.asarray(spline.evaluate_at(t)).reshape(-1, 2), (1 - t_le) * np.asarray(spline.first_deriv_at(t)).reshape(-1, 2)

    return Contour(upper, lower)


def best_contour(airfoil: AirfoilBase) -> Contour:
    """The contour used for the camber line: `resampled_contour` for B-spline airfoils (no corner
    at the leading edge), `airfoil.contour` for all other parameterizations.

    Args:
        airfoil (AirfoilBase): Any numfoil airfoil.

    Returns:
        Contour: Its contour.
    """
    return resampled_contour(airfoil) if type(airfoil).__name__ == "BsplineAirfoil" else airfoil.contour


def inscribed_circles(contour: Contour, side: int = -1, u_range: Tuple[float, float] = (0.004, 0.3), n: int = 80) -> np.ndarray:
    """Points of the medial axis near the nose: circles inside the airfoil that touch both surfaces.

    For n contour points of one side (geometrically spaced in |u| over u_range, so dense near the
    nose), the circle that touches the contour at that point (centre on its inward normal) and is
    tangent to the other side: its radius r solves dist(p + r n, other side) = r (Brent's method;
    the distance to 10001 points of the other side, by a k-d tree).

    Math:
        centre = p + r n,   r: min_q |q - (p + r n)| = r,  q on the other side

    Args:
        contour (Contour): The airfoil contour.
        side (int): -1 for points on the upper side, +1 for the lower side. Defaults to -1.
        u_range (Tuple[float, float]): Range of |u| of the touching points. Defaults to (0.004, 0.3).
        n (int): Number of circles. Defaults to 80.

    Returns:
        np.ndarray: [M, 3] rows (centre x, centre y, radius); points without a solution are left out.
    """
    other = cKDTree(contour.evaluate_at(-side * np.linspace(0.0, 1.0, 10001)))  # the other side, 10001 points
    out = []
    for r_u in np.geomspace(*u_range, n):
        u = side * r_u
        p, normal = contour.evaluate_at(u)[0], contour.inward_normal_at(u)[0]
        gap = lambda r: other.query(p + r * normal)[0] - r  # distance of the centre to the other side, minus r
        if gap(1e-7) <= 0 or gap(0.4) >= 0:  # a small circle must fit, a large one must cross the other side
            continue
        r = brentq(gap, 1e-7, 0.4, xtol=1e-10)
        out.append(np.r_[p + r * normal, r])
    return np.array(out).reshape(-1, 3)


def medial_axis_fit(
    contour: Contour, degree: int = 2, span: float = 0.1, axis_points: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """The medial axis near the nose and the polynomial y(x) fitted to its front part.

    The medial-axis points of both sides (`inscribed_circles`) are sorted by x; a polynomial
    y(x) of the given degree is fitted (least squares, `np.polyfit`) to those within `span` of
    the frontmost one, x_E. The polynomial is the "extended medial axis" of rule (c).

    Math:
        y(x) = p_0 x^degree + ... + p_degree,  fitted to the points with x_E <= x <= x_E + span

    Args:
        contour (Contour): The airfoil contour.
        degree (int): Degree of the polynomial. Defaults to 2.
        span (float): Chordwise extent of the medial axis used for the fit. Defaults to 0.1.
        axis_points (np.ndarray, optional): Medial-axis points [M, 3] from `inscribed_circles`
            (both sides), if already computed. Defaults to None (computed here).

    Returns:
        Tuple[np.ndarray, np.ndarray]: The medial-axis points [M, 3] sorted by x, and the
            polynomial coefficients (highest power first; empty if there are too few points).
    """
    if axis_points is None:
        axis_points = np.vstack([inscribed_circles(contour, -1), inscribed_circles(contour, +1)])
    points = axis_points[np.argsort(axis_points[:, 0])]
    if len(points) < degree + 3:
        return points, np.array([])
    front = points[points[:, 0] <= points[0, 0] + span]
    if len(front) < degree + 3:  # too few points within the span: use the frontmost degree + 3
        front = points[:degree + 3]
    return points, np.polyfit(front[:, 0], front[:, 1], degree)


def medial_axis_start(contour: Contour, degree: int = 2, span: float = 0.1, axis_points: Optional[np.ndarray] = None) -> float:
    """Rule (c): the start point where the medial axis, continued forward, meets the nose.

    The polynomial of `medial_axis_fit` is extended forward; the start point is the frontmost
    contour point in the nose window where the contour crosses it (sign change of the vertical
    gap between contour and polynomial on 4001 points, refined by linear interpolation). If it
    does not cross, the contour point closest to it (vertically) is taken.

    Why: in the perpendicular construction the centre of the leading-edge circle lies on the
    camber tangent at the start point, and the medial axis follows the camber line closely
    (to ~1e-4) near the nose, so the camber line leaves the nose along the medial axis.

    Args:
        contour (Contour): The airfoil contour.
        degree (int): Degree of the fitted polynomial. Defaults to 2.
        span (float): Chordwise extent of the medial axis used for the fit. Defaults to 0.1.
        axis_points (np.ndarray, optional): Precomputed medial-axis points (see
            `medial_axis_fit`). Defaults to None.

    Returns:
        float: u_start, the contour parameter of the start point (0, the normalized leading
            edge, if the medial axis has too few points).
    """
    _, coeff = medial_axis_fit(contour, degree, span, axis_points)
    if len(coeff) == 0:
        return 0.0
    lo, hi = nose_window(contour)
    u = np.linspace(lo, hi, 4001)
    c = contour.evaluate_at(u)
    gap = c[:, 1] - np.polyval(coeff, c[:, 0])  # contour point above (+) or below (-) the extended axis
    crossings = np.where(np.sign(gap[:-1]) != np.sign(gap[1:]))[0]
    if len(crossings) == 0:
        return float(u[np.argmin(np.abs(gap))])
    i = crossings[np.argmin(c[crossings, 0])]
    return float(u[i] - gap[i] * (u[i + 1] - u[i]) / (gap[i + 1] - gap[i]))


def medial_axis_camber_line(contour: Contour, n_stations: int = 200, degree: int = 2, span: float = 0.1) -> CamberLine:
    """The perpendicular camber line starting at the extended medial axis (rule c).

    Args:
        contour (Contour): The airfoil contour.
        n_stations (int): Camber stations N. Defaults to 200.
        degree (int): Polynomial degree of the medial-axis fit (`medial_axis_start`). Defaults to 2.
        span (float): Chordwise extent of the medial-axis fit. Defaults to 0.1.

    Returns:
        CamberLine: The camber line (one solve from the medial-axis start; retried by
            `solve_with_retries` if it does not converge).
    """
    t0 = time.perf_counter()
    line = solve_with_retries(contour, medial_axis_start(contour, degree, span), n_stations)
    line.time = time.perf_counter() - t0
    return line


def extension_gap(contour: Contour, start: float, x_lo: float, degree: int = 3, span: float = 0.1) -> Tuple[float, np.ndarray]:
    """The quantity rule (d) drives to zero, for one start point.

    The camber line from `start` is solved (`solve_with_retries`), a polynomial of the given degree is fitted to its
    points with x_lo <= x <= x_lo + span, and the vertical gap between the start point and that
    polynomial (extended forward) is returned.

    Math:
        g(u_0) = y_C(u_0) - P(x_C(u_0)),   P = polyfit({c_i : x_lo <= x_i <= x_lo + span}, degree)

    Args:
        contour (Contour): The airfoil contour.
        start (float): u_0, the contour parameter of the start point.
        x_lo (float): Front of the fit window (rule (d): the front end of the medial axis).
        degree (int): Degree of the polynomial. Defaults to 3.
        span (float): Chordwise extent of the fit window. Defaults to 0.1.

    Returns:
        Tuple[float, np.ndarray]: g (NaN if the solve failed or the window holds too few camber
            points) and the polynomial coefficients (highest power first; empty if none).
    """
    line = solve_with_retries(contour, start)
    if not line.converged:
        return np.nan, np.array([])
    x, y = line.camber.T
    window = (x >= x_lo) & (x <= x_lo + span)
    if window.sum() < degree + 3:
        return np.nan, np.array([])
    coeff = np.polyfit(x[window], y[window], degree)
    return float(line.start_point[1] - np.polyval(coeff, line.start_point[0])), coeff


def self_consistent_start(
    contour: Contour, degree: int = 3, span: float = 0.1, n_scan: int = 25, max_angle_change: float = 15.0
) -> float:
    """Rule (d): the start point whose own camber line, extended forward, passes through it.

    For a start point u_0, the camber line c_{u_0} is solved and a polynomial y(x) of the given
    degree is fitted to its points with x_E <= x <= x_E + span, where x_E is the front end of
    the medial axis (`medial_axis_fit`; about one nose radius behind the nose). The rule asks
    that this polynomial, extended forward, passes through the start point C(u_0) itself:

        g(u_0) = y_C(u_0) - P_{u_0}(x_C(u_0)) = 0,   P_{u_0} = polyfit of c_{u_0} on [x_E, x_E + span]

    g (`extension_gap`) is evaluated on `n_scan` start points spread over the nose window
    (`nose_window`). Every sign change between neighbouring *valid* values (start points whose
    solve failed are skipped) and every exact zero is a root candidate; it is refined by
    bisection (start points whose solve fails are stepped over). The root whose LE angle is
    closest to that of the rule (c) start (`medial_axis_start`) is taken, if it lies within
    `max_angle_change` degrees of it; otherwise the self-consistency has no solution near the
    nose (very thick airfoils, where x_E lies far behind the nose) and the rule (c) start is
    returned.

    Why: all exact decompositions coincide behind the nose; the one that continues smoothly to
    its start point is the one whose camber line has no extra bend near the nose. Rule (c) asks
    the same of the medial axis, which lies ~1e-4 off the camber line near x_E and so tilts the
    extension by roughly 1e-4 / x_E (~0.4 degrees); here the camber line itself is extended (E14).

    Args:
        contour (Contour): The airfoil contour.
        degree (int): Degree of the polynomial. Defaults to 3 (E14: exact on NACA 4- and 5-digit
            and circular-arc camber lines, robust to tabulated data with 5 decimals).
        span (float): Chordwise extent of the fit window behind x_E. Defaults to 0.1.
        n_scan (int): Number of start points in the scan. Defaults to 25.
        max_angle_change (float): Largest accepted difference (degrees) between the LE angles of
            the root and of the rule (c) start. Defaults to 15 (E21: |rule d - rule c| has a
            90th percentile of 6 degrees on UIUC; larger differences were all spurious roots at
            the ends of the nose window).

    Returns:
        float: u_start, the contour parameter of the start point.
    """
    axis, _ = medial_axis_fit(contour)
    if len(axis) == 0:
        return medial_axis_start(contour)
    x_lo = float(axis[0, 0])
    guess = medial_axis_start(contour, axis_points=axis)
    g = lambda u0: extension_gap(contour, u0, x_lo, degree, span)[0]
    grid = np.linspace(*nose_window(contour), n_scan)
    values = np.array([g(u) for u in grid])
    valid = np.where(np.isfinite(values))[0]
    roots = [float(grid[i]) for i in valid if values[i] == 0.0]
    for i, j in zip(valid[:-1], valid[1:]):
        if values[i] * values[j] >= 0:
            continue
        a, b, ga = grid[i], grid[j], values[i]
        for _ in range(40):  # bisection, stepping over start points whose solve fails
            m = 0.5 * (a + b)
            gm = g(m)
            if not np.isfinite(gm):
                for shift in (0.25, 0.75):
                    m = a + shift * (b - a)
                    gm = g(m)
                    if np.isfinite(gm):
                        break
            if not np.isfinite(gm):
                break
            if gm * ga > 0:
                a, ga = m, gm
            else:
                b = m
            if b - a < 1e-8:
                break
        roots.append(0.5 * (a + b))
    if not roots:
        return guess
    angle = lambda u: float(contour.inward_normal_angle(np.array([u]))[0])
    best = min(roots, key=lambda u: abs(angle(u) - angle(guess)))
    return best if abs(angle(best) - angle(guess)) <= max_angle_change else guess


def self_consistent_camber_line(contour: Contour, n_stations: int = 200, degree: int = 3, span: float = 0.1) -> CamberLine:
    """The perpendicular camber line of rule (d) (`self_consistent_start`).

    Args:
        contour (Contour): The airfoil contour.
        n_stations (int): Camber stations N. Defaults to 200.
        degree (int): Polynomial degree of the extension. Defaults to 3.
        span (float): Chordwise extent of the fit window. Defaults to 0.1.

    Returns:
        CamberLine: The camber line (solved with `solve_with_retries`).
    """
    t0 = time.perf_counter()
    line = solve_with_retries(contour, self_consistent_start(contour, degree, span), n_stations)
    line.time = time.perf_counter() - t0
    return line


def solve_with_retries(contour: Contour, start: float, n_stations: int = 200) -> CamberLine:
    """`perpendicular_camber_line` from a given start point, retried if it does not converge.

    Retries, in this order: the 3-point tangent stencil (width 3) with the same stations, then
    width 5 with 300, 150, 400 and 250 stations, and finally `solve_by_continuation`. The 5-point stencil can oscillate where the
    camber line meets the trailing edge of a fit with an open trailing edge and a small hook
    (E15: the Bezier fits of arad20, goe155, ls421, sp4721bs, dfvlrr4 stall at the last two
    stations with width 5 and converge with width 3). Width 3 is nearly as accurate: NACA 4412,
    N = 200: camber error 1.2e-6 instead of 7e-7.

    Args:
        contour (Contour): The airfoil contour.
        start (float): u_start, the contour parameter of the start point.
        n_stations (int): N of the first attempt. Defaults to 200.

    Returns:
        CamberLine: The first converged solve, or the one with the smallest residual.
    """
    attempts = [(n_stations, 5), (n_stations, 3), (300, 5), (150, 5), (400, 5), (250, 5)]
    best = None
    for n, width in attempts:
        line = perpendicular_camber_line(contour, start, n, width)
        if line.converged:
            return line
        if best is None or line.residual < best.residual:
            best = line
    line = solve_by_continuation(contour, start, n_stations)
    return line if line.converged or line.residual < best.residual else best


def solve_by_continuation(
    contour: Contour, start: float, n_stations: int = 200, steps: Tuple[float, ...] = (0.3, 0.6, 0.8, 0.9, 0.95, 0.98)
) -> CamberLine:
    """`perpendicular_camber_line` with a first guess built up from the nose (continuation).

    Newton's first guess for the whole camber line (pair centres moving linearly from the start
    to the trailing edge) can be too far off on very thick or cusped airfoils, and the solve then
    diverges everywhere (E15). The front part, however, converges: this function solves the front
    parts with half-widths `steps` one after the other, each from the previous solution, and then
    the whole camber line from the last one. A first guess on a longer part is the previous
    solution m(sigma) (cubic interpolation in sigma), continued linearly from its last pair to
    m = 0 at sigma = 1 (the trailing edge); a front part that does not converge is skipped.

    Math:
        sigma_i = L eta_i;   m_new(sigma) = spline of the converged m_i(sigma_i) for sigma <= L_prev,
        linear from m(L_prev) to 0 at sigma = 1 beyond it

    Args:
        contour (Contour): The airfoil contour.
        start (float): u_start, the contour parameter of the start point.
        n_stations (int): Camber stations N. Defaults to 200.
        steps (Tuple[float, ...]): Half-widths of the front parts, increasing.

    Returns:
        CamberLine: The whole camber line (converged or not).
    """
    eta = 0.5 * (1 - np.cos(np.pi * np.arange(n_stations + 1) / n_stations))

    def guess(previous: Optional[CamberLine], L: float) -> Optional[Tuple[np.ndarray, float]]:
        if previous is None:
            return None
        sigma_prev = previous.length * previous.eta
        m_prev = 0.5 * (previous.pairs[0] + previous.pairs[1])
        sigma = L * eta
        inside = sigma <= sigma_prev[-1]
        m = np.empty_like(sigma)
        m[inside] = CubicSpline(sigma_prev, m_prev)(sigma[inside])
        frac = (sigma[~inside] - sigma_prev[-1]) / max(1.0 - sigma_prev[-1], 1e-12)
        m[~inside] = m_prev[-1] * (1.0 - frac)
        return m, L

    previous = None
    for half_width in steps:
        line = perpendicular_camber_line(contour, start, n_stations, half_width=half_width, initial=guess(previous, half_width))
        if line.converged:
            previous = line
    return perpendicular_camber_line(contour, start, n_stations, initial=guess(previous, 1.0))


@dataclass
class CamberThicknessFit:
    """Result of `fit_camber_thickness`: a camber line and a thickness distribution whose
    perpendicular construction approximates the airfoil.

    Attributes:
        camber_curve (Bezier): The camber line c(xi), xi in [0, 1] (numfoil Bezier).
        thickness_curve (CSTCurve): The thickness t(xi) (numfoil CSTCurve, class
            sqrt(xi) (1 - xi), plus the trailing-edge thickness as its trailing-edge offset).
        start_point (np.ndarray): c(0), where the camber line starts.
        leading_edge_angle (float): Direction of the camber line at its start, radians.
        trailing_edge_angle (float): Direction of the camber line at its end, radians.
        rms_error (float): Root mean square distance of the target points to the
            reconstructed surfaces.
        max_error (float): Largest distance of a target point to the reconstructed surfaces.
        n_evaluations (int): Residual evaluations used by the least-squares solver.
        success (bool): Whether the solver reported convergence.
        time (float): Computing time in seconds.
    """
    camber_curve: Bezier
    thickness_curve: CSTCurve
    start_point: np.ndarray
    leading_edge_angle: float
    trailing_edge_angle: float
    rms_error: float
    max_error: float
    n_evaluations: int
    success: bool
    time: float

    def surfaces_at(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Upper and lower surface points of the perpendicular construction.

        Math:
            P_upper,lower(xi) = c(xi) +- t(xi) / 2 n(xi),   n = unit normal of c (rotated tangent)

        Args:
            xi (np.ndarray): Camber parameters [M] in [0, 1].

        Returns:
            Tuple[np.ndarray, np.ndarray]: Upper and lower points, each [M, 2].
        """
        return construct_surfaces(self.camber_curve, self.thickness_curve, np.asarray(xi, dtype=float))


def construct_surfaces(camber: Bezier, thickness: CSTCurve, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Perpendicular construction: P = c(xi) +- t(xi) / 2 n(xi).

    Args:
        camber (Bezier): Camber line c(xi).
        thickness (CSTCurve): Thickness t(xi).
        xi (np.ndarray): Camber parameters [M] in [0, 1].

    Returns:
        Tuple[np.ndarray, np.ndarray]: Upper and lower points, each [M, 2].
    """
    c = np.asarray(camber.evaluate_at(xi)).reshape(-1, 2)
    tangent = np.asarray(camber.first_deriv_at(xi)).reshape(-1, 2)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]]) / np.linalg.norm(tangent, axis=1, keepdims=True)
    half = 0.5 * thickness.ordinate_at(np.clip(xi, 0.0, 1.0))[:, None]
    return c + half * normal, c - half * normal


def fit_camber_thickness(
    upper_points: np.ndarray,
    lower_points: np.ndarray,
    initial: AirfoilBase,
    n_camber: int = 8,
    n_thickness: int = 8,
) -> CamberThicknessFit:
    """Least-squares fit of a camber line and a thickness distribution to airfoil points.

    The camber line is a Bezier curve whose n_camber + 1 control points have x evenly
    spaced between a free start x_0 and a free end x_1 (so its parameter xi is the
    normalized camber x) and free y. The thickness is a CST curve in xi with n_thickness
    coefficients and a free trailing-edge thickness. The surfaces are built by the
    perpendicular construction (`construct_surfaces`). Every target point k gets its own
    camber parameter xi_k (its foot point), and all unknowns are fitted together by
    minimizing the distances between the target points and their foot points
    (scipy `least_squares`, trust-region reflective, finite-difference Jacobian with its
    sparsity pattern: each xi_k only moves its own point).

    Math:
        X_j = x_0 + (x_1 - x_0) j / n_camber,  Y_j free           (camber control points)
        t(xi) = sqrt(xi) (1 - xi) sum_k b_k B_k(xi) + xi t_te       (thickness, CSTCurve)
        min over (x_0, x_1, Y, b, t_te, xi_k):  sum_k |P_side(xi_k) - p_k|^2

    The last point of each side is its trailing-edge point; both are tied to the end of
    the camber line (xi = 1). Without that, the reconstructed surfaces could run past the
    trailing edge at no cost (only the distances from the target points to the surfaces
    are measured), and the end of the camber line would be free.

    The first guess is numfoil's midpoint camber and vertical thickness of `initial`
    (fitted with `Bezier.fit` and `CSTCurve.fit`), with xi_k = x_k.

    Args:
        upper_points (np.ndarray): Target points on the upper surface [M_u, 2], from the nose
            to the trailing edge (the last point is the upper trailing-edge point).
        lower_points (np.ndarray): Target points on the lower surface [M_l, 2], same order.
        initial (AirfoilBase): The airfoil whose midpoint camber and vertical thickness give
            the first guess.
        n_camber (int): Degree of the camber Bezier curve. Defaults to 8.
        n_thickness (int): Number of CST coefficients of the thickness. Defaults to 8.

    Returns:
        CamberThicknessFit: The fitted camber line, thickness and fit errors.
    """
    t0 = time.perf_counter()
    upper_points, lower_points = np.asarray(upper_points, float), np.asarray(lower_points, float)
    M_u, M_l = len(upper_points), len(lower_points)
    fractions = np.linspace(0.0, 1.0, n_camber + 1)

    # first guess: midpoint camber (Bezier with control points at x = fractions) and vertical thickness (CST)
    x = cosine_spacing(0, 1, 201)
    camber0 = Bezier.fit(np.column_stack([x, initial.camber_at(x)]), fractions)
    thickness = np.asarray(initial.thickness_at(x), dtype=float)
    t_te = float(thickness[-1])
    thickness0 = CSTCurve.fit(np.column_stack([x, thickness - x * t_te]), num_coefficients=n_thickness)
    n_shape = 2 + (n_camber + 1) + n_thickness + 1

    def unpack(z: np.ndarray):
        x0, x1 = z[0], z[1]
        Y = z[2:3 + n_camber]
        b = z[3 + n_camber:3 + n_camber + n_thickness]
        camber = Bezier(np.column_stack([x0 + (x1 - x0) * fractions, Y]))
        thickness_curve = CSTCurve(b, n1=0.5, n2=1.0, trailing_edge_offset=z[n_shape - 1])
        # the trailing-edge points (last of each side) are tied to the end of the camber line, xi = 1
        xi_u = np.append(z[n_shape:n_shape + M_u - 1], 1.0)
        xi_l = np.append(z[n_shape + M_u - 1:], 1.0)
        return camber, thickness_curve, xi_u, xi_l

    def residuals(z: np.ndarray) -> np.ndarray:
        camber, thickness_curve, xi_u, xi_l = unpack(z)
        upper, _ = construct_surfaces(camber, thickness_curve, xi_u)
        _, lower = construct_surfaces(camber, thickness_curve, xi_l)
        return np.concatenate([(upper - upper_points).ravel(), (lower - lower_points).ravel()])

    z0 = np.concatenate([[0.0, 1.0], camber0.control_points[:, 1], thickness0.coefficients, [t_te],
                         np.clip(upper_points[:-1, 0], 0, 1), np.clip(lower_points[:-1, 0], 0, 1)])
    lower_bound = np.full(len(z0), -np.inf)
    upper_bound = np.full(len(z0), np.inf)
    lower_bound[0], upper_bound[0] = -0.1, 0.1           # x_0 near the leading edge
    lower_bound[1], upper_bound[1] = 0.9, 1.1            # x_1 near the trailing edge
    lower_bound[n_shape:], upper_bound[n_shape:] = 0.0, 1.0
    # sparsity: every residual depends on all shape unknowns and on its own xi_k only
    sparsity = lil_matrix((2 * (M_u + M_l), len(z0)), dtype=int)
    sparsity[:, :n_shape] = 1
    for k in range(M_u - 1):                                   # upper points (without the trailing edge)
        sparsity[2 * k:2 * k + 2, n_shape + k] = 1
    for j in range(M_l - 1):                                   # lower points (without the trailing edge)
        sparsity[2 * (M_u + j):2 * (M_u + j) + 2, n_shape + M_u - 1 + j] = 1
    result = least_squares(residuals, z0, jac_sparsity=sparsity, bounds=(lower_bound, upper_bound), method="trf",
                           x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=500)
    camber, thickness_curve, xi_u, xi_l = unpack(result.x)

    # independent check of the fit: numfoil distance_to on B-splines through the reconstructed surfaces
    xi = cosine_spacing(0, 1, 801)
    upper, lower = construct_surfaces(camber, thickness_curve, xi)
    distances = np.concatenate([BSpline2D(upper).distance_to(upper_points), BSpline2D(lower).distance_to(lower_points)])
    d0 = np.asarray(camber.first_deriv_at(np.array([0.0, 1.0]))).reshape(-1, 2)
    return CamberThicknessFit(
        camber_curve=camber, thickness_curve=thickness_curve,
        start_point=np.asarray(camber.evaluate_at(np.array([0.0]))).reshape(-1, 2)[0],
        leading_edge_angle=float(np.arctan2(d0[0, 1], d0[0, 0])), trailing_edge_angle=float(np.arctan2(d0[1, 1], d0[1, 0])),
        rms_error=float(np.sqrt(np.mean(distances**2))), max_error=float(distances.max()),
        n_evaluations=int(result.nfev), success=bool(result.success), time=time.perf_counter() - t0,
    )
