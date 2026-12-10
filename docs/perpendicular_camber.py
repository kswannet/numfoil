"""Perpendicular (NACA) camber line and thickness for every numfoil airfoil, compact version.

What a numfoil implementation could look like: one mixin class that `AirfoilBase` would inherit
from, so that every airfoil class (NACA 4-digit, B-spline, Bezier, CST, Kulfan, PARSEC) gets the
same methods. It uses only `upper_surface` and `lower_surface`, which every airfoil has.

    perpendicular_camber_at(x)     camber line ordinate at x
    perpendicular_thickness_at(x)  thickness measured perpendicular to the camber line, at the
                                   camber point with abscissa x
    perpendicular_camber           (camber points, thickness) at all stations
    perpendicular_leading_edge_angle

Explained step by step in camber_line_rule_d.ipynb. This is the compact form of rule (d) of
camber_line_prototype.py: the medial axis is replaced by the nose radius (the fit window starts
one nose radius behind the nose), the 5-point tangent stencil by np.gradient, the contour
derivative by central differences, and the retries (other stencils, continuation) are left out.
"""
from functools import cached_property
from typing import Tuple, Union

import numpy as np
from scipy.optimize import brentq

from numfoil.geometry.spline import ExplicitCurve


class PerpendicularCamberMixin:
    """The perpendicular camber line and thickness of an airfoil (start point by rule (d)).

    The airfoil is assumed to be built like a NACA airfoil: upper and lower surface are

        P_upper = c + t/2 n,   P_lower = c - t/2 n,

    with c the camber line, n its unit normal and t the thickness, measured perpendicular to
    the camber line. Given only the surfaces, c and t are found in two steps:

    1. For a trial start point on the nose, the whole camber line follows from the
       perpendicularity condition (`camber_line_from`).
    2. Of all trial start points, rule (d) takes the one whose camber line, fitted by a cubic
       just behind the nose and continued forward, passes through that start point itself
       (`rule_d_start`).
    """

    n_stations: int = 200  # camber stations N (the camber line has N + 1 points)

    @staticmethod
    def surface_points(curve, s: np.ndarray) -> np.ndarray:
        """Points of one surface curve at its side parameter s (0 = nose, 1 = trailing edge).

        y(x) curves (CST, Kulfan, PARSEC) are evaluated at x = s^2, which removes the infinite
        slope of their sqrt(x) nose; parametric curves (B-spline, Bezier, NACA) use their own
        parameter.

        Args:
            curve: `upper_surface` or `lower_surface` of a numfoil airfoil.
            s (np.ndarray): Side parameters in [0, 1] (slightly beyond 1: extrapolated).

        Returns:
            np.ndarray: Points [M, 2].
        """
        if isinstance(curve, ExplicitCurve):
            inside = np.minimum(s, 1.0) ** 2
            points = np.column_stack([inside, curve.ordinate_at(inside)])
            beyond = s > 1  # past the trailing edge: continue along the end tangent
            if beyond.any():
                end, before = 1.0, 1.0 - 1e-6
                slope = (curve.ordinate_at(np.array([end])) - curve.ordinate_at(np.array([before**2]))) / (end - before**2)
                dx = s[beyond] ** 2 - 1.0
                points[beyond] = np.column_stack([1.0 + dx, curve.ordinate_at(np.array([end])) + slope * dx])
            return points
        return np.asarray(curve.evaluate_at(s)).reshape(-1, 2)

    @cached_property
    def contour_speed_factors(self) -> Tuple[float, float]:
        """Factors lambda (upper, lower) that make the contour equally fast on both sides of the nose.

        The two surface curves are separate curves; at the nose they generally move at different
        speeds |dP/ds| (different nose radii, different curve lengths). The contour therefore
        uses s = |u| (lambda + (1 - lambda) |u|), whose slope at the nose is lambda: with
        lambda_side = v / v_side (v = geometric mean of the two nose speeds v_side) both sides
        leave the nose at speed v, so C(u) has no kink at u = 0.
        """
        speeds = [np.linalg.norm(np.diff(self.surface_points(curve, np.array([0.0, 1e-6])), axis=0)) / 1e-6
                  for curve in (self.upper_surface, self.lower_surface)]
        mean = np.sqrt(speeds[0] * speeds[1])
        return mean / speeds[0], mean / speeds[1]

    def contour_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """The airfoil outline as one curve C(u): u = -1 upper trailing edge, 0 leading edge,
        1 lower trailing edge.

        Math:
            C(u) = P_upper(s) for u < 0, P_lower(s) for u >= 0,  s = |u| (lambda + (1 - lambda) |u|)

        Args:
            u (float | np.ndarray): Contour parameter(s) in [-1, 1]. Slightly beyond is allowed
                (the surface curves are extrapolated): the solver's finite differences step
                over the trailing edge, and a clipped contour would show them a zero slope there.

        Returns:
            np.ndarray: Contour points [M, 2].
        """
        u = np.clip(np.atleast_1d(np.asarray(u, dtype=float)), -1.1, 1.1)
        points = np.empty((len(u), 2))
        for curve, side, lam in ((self.upper_surface, u < 0, self.contour_speed_factors[0]),
                                 (self.lower_surface, u >= 0, self.contour_speed_factors[1])):
            r = np.abs(u[side])
            if len(r):
                points[side] = self.surface_points(curve, r * (lam + (1 - lam) * r))
        return points

    def camber_line_from(self, start: float) -> Tuple[np.ndarray, np.ndarray, bool]:
        """The perpendicular camber line that begins at the contour point C(start).

        Each camber station i is the midpoint of a pair of contour points, one on each side:

            a_i = m_i - L eta_i  (upper side),   b_i = m_i + L eta_i  (lower side),
            c_i = (C(a_i) + C(b_i)) / 2,         d_i = C(a_i) - C(b_i)  (thickness segment),

        with fixed fractions eta_i = (1 - cos(pi i / N)) / 2 from 0 (start) to 1 (trailing
        edge). m_0 = start (a pair of zero width at the nose); the unknowns m_1 ... m_N and L
        follow from N + 1 equations:

            R_i = d_i . tau_i = 0   (i = 1 ... N)    the segment is perpendicular to the camber line
            R_N+1 = a_N + 1 = 0  or  b_N - 1 = 0     the last pair reaches a trailing edge

        with tau = D c the camber tangents (D: np.gradient along eta as a matrix). They are
        solved by Newton's method with the exact Jacobian, using C' (central differences):

            dR_i/dm_j = d_i . D_ij g_j + delta_ij e_i . tau_i,   g = (C'(a) + C'(b)) / 2,  e = C'(a) - C'(b)
            dR_i/dL   = sum_j d_i . D_ij (-eta_j e_j / 2) - 2 eta_i g_i . tau_i

        Each step is halved until all pairs stay on the contour and |R| decreases.

        Args:
            start (float): Contour parameter of the start point (0 = normalized leading edge).

        Returns:
            Tuple[np.ndarray, np.ndarray, bool]: Camber points c_i [N+1, 2], thickness segments d_i
                [N+1, 2] (the thickness is their length; the pair points are c_i +- d_i / 2) and
                whether the solve converged (all |cos| between segment and tangent
                below 1e-4, i.e. perpendicular to within 0.006 degrees; genuine failures are far
                above, while surfaces with a curvature jump, such as numfoil's NACA 4-digit
                B-splines at x = p, cannot get below ~2e-5).
        """
        N = self.n_stations
        eta = 0.5 * (1 - np.cos(np.pi * np.arange(N + 1) / N))
        D = np.gradient(np.eye(N + 1), eta, axis=0, edge_order=2)  # tau = D @ c

        def evaluate(m: np.ndarray, L: float, side: float):
            h = 1e-7
            Pa, Pb = self.contour_at(m - L * eta), self.contour_at(m + L * eta)
            dPa = (self.contour_at(m - L * eta + h) - self.contour_at(m - L * eta - h)) / (2 * h)
            dPb = (self.contour_at(m + L * eta + h) - self.contour_at(m + L * eta - h)) / (2 * h)
            c, d = 0.5 * (Pa + Pb), Pa - Pb
            tau = D @ c
            R = np.r_[np.sum(d * tau, axis=1)[1:], m[-1] - side * (1 - L)]  # side -1: a_N = -1, side +1: b_N = 1
            return R, c, d, tau, 0.5 * (dPa + dPb), dPa - dPb

        def cosine(d: np.ndarray, tau: np.ndarray) -> np.ndarray:
            length = np.linalg.norm(d[1:], axis=1)
            cos = np.abs(np.sum(d[1:] * tau[1:], axis=1)) / np.maximum(length * np.linalg.norm(tau[1:], axis=1), 1e-300)
            return np.where(length < 1e-12, 0.0, cos)  # closed trailing edge: no direction

        best = None
        for side in (-1.0, 1.0):  # the camber line ends at the upper trailing edge, else at the lower one
            m, L = start * (1 - eta), 1.0
            R, c, d, tau, g, e = evaluate(m, L, side)
            for _ in range(40):
                J = np.zeros((N + 1, N + 1))  # unknowns (m_1 ... m_N, L)
                J[:N, :N] = D[1:, 1:] * np.einsum("ik,jk->ij", d[1:], g[1:]) + np.diag(np.sum(e[1:] * tau[1:], axis=1))
                J[:N, N] = np.einsum("ijk,ik->i", D[1:, :, None] * (-0.5 * eta[:, None] * e)[None], d[1:]) \
                    - 2 * eta[1:] * np.sum(g[1:] * tau[1:], axis=1)
                J[N, N - 1], J[N, N] = 1.0, side
                step = np.linalg.solve(J, -R)
                for alpha in 0.5 ** np.arange(20):  # backtracking
                    m_new, L_new = np.r_[start, m[1:] + alpha * step[:N]], L + alpha * step[N]
                    if 0 < L_new <= 1 + 1e-12 and np.all(np.abs(m_new) <= 1 - L_new * eta + 1e-12):
                        trial = evaluate(m_new, L_new, side)
                        if np.linalg.norm(trial[0]) < np.linalg.norm(R):
                            break
                else:
                    break  # no step improves: stop
                m, L, (R, c, d, tau, g, e) = m_new, L_new, trial
                if cosine(d, tau).max() < 1e-12:
                    break
            error = cosine(d, tau).max()
            if best is None or error < best[2]:
                best = (c, d, error)
            if error < 1e-4:
                break
        return best[0], best[1], bool(best[2] < 1e-4)

    def normal_angle_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Direction of the inward normal of the contour at u, radians from the chord.

        A camber line that starts at C(u) leaves the nose along this normal (its first thickness
        segment is tangent to the contour), so this is the leading-edge angle of that camber line.

        Args:
            u (float | np.ndarray): Contour parameter(s).

        Returns:
            np.ndarray: Angle(s) in radians (positive: the camber line rises from the start).
        """
        u = np.atleast_1d(np.asarray(u, dtype=float))
        tangent = self.contour_at(u + 1e-6) - self.contour_at(u - 1e-6)  # contour runs upper TE -> nose -> lower TE
        return np.arctan2(tangent[:, 0], -tangent[:, 1])                 # inward normal = tangent turned by +90 degrees

    def nose_radius_and_window(self, max_angle: float = 60.0) -> Tuple[float, np.ndarray]:
        """The radius of curvature of the contour at the leading edge, and the trial start points.

        Trial start points are the nose points whose inward normal is within `max_angle`
        degrees of the chord: the camber line leaves the nose along that normal, so this angle
        is the leading-edge angle a start point would give.

        Args:
            max_angle (float): Largest leading-edge angle considered, degrees. Defaults to 60.

        Returns:
            Tuple[float, np.ndarray]: Nose radius r, and the range [u_min, u_max] of the trial
                start points.
        """
        u = np.linspace(-0.4, 0.4, 4001)
        C = self.contour_at(u)
        d1 = np.gradient(C, u, axis=0)
        d2 = np.gradient(d1, u, axis=0)
        curvature = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
        angle = np.degrees(np.arctan2(d1[:, 0], -d1[:, 1]))  # direction of the inward normal (as normal_angle_at)
        inside = np.abs(angle) <= max_angle
        lo = hi = 2000  # index of u = 0
        while lo > 0 and inside[lo - 1]:
            lo -= 1
        while hi < len(u) - 1 and inside[hi + 1]:
            hi += 1
        return float(1 / abs(curvature[2000])), np.array([u[lo], u[hi]])

    def rule_d_gap(self, start: float, window_start: float, degree: int = 3, span: float = 0.1) -> float:
        """How far the start point lies from the continuation of its own camber line.

        The camber line from `start` is fitted by a polynomial y(x) of the given degree on
        window_start <= x <= window_start + span; the result is the vertical distance between
        the start point and that polynomial, continued forward to the start point's x.

        Args:
            start (float): Contour parameter of the trial start point.
            window_start (float): Front of the fit window (rule (d): one nose radius).
            degree (int): Degree of the polynomial. Defaults to 3.
            span (float): Chordwise length of the fit window. Defaults to 0.1.

        Returns:
            float: The gap g (NaN if the camber line could not be solved).
        """
        camber, _, converged = self.camber_line_from(start)
        if not converged:
            return np.nan
        x, y = camber.T
        window = (x >= window_start) & (x <= window_start + span)
        if window.sum() < degree + 2:
            return np.nan
        coefficients = np.polyfit(x[window], y[window], degree)
        return float(y[0] - np.polyval(coefficients, x[0]))

    def rule_d_start(self, n_trials: int = 31) -> float:
        """Rule (d): the trial start point whose own camber line, continued forward, passes
        through it (the gap of `rule_d_gap` is zero).

        The gap is evaluated for `n_trials` start points spread over the nose; each sign change
        is refined by Brent's method. If there are several, the one with the smallest
        leading-edge angle is taken (the others lie at the ends of the nose); if there is none,
        the trial with the smallest gap.

        Args:
            n_trials (int): Number of trial start points. Defaults to 31.

        Returns:
            float: Contour parameter of the start point.
        """
        radius, (u_min, u_max) = self.nose_radius_and_window()
        trials = np.linspace(u_min, u_max, n_trials)
        gaps = np.array([self.rule_d_gap(u, radius) for u in trials])
        roots = []
        for i in np.where(np.sign(gaps[:-1]) * np.sign(gaps[1:]) < 0)[0]:
            try:
                roots.append(brentq(self.rule_d_gap, trials[i], trials[i + 1], args=(radius,), xtol=1e-10))
            except ValueError:  # a solve inside the bracket failed: linear interpolation instead
                roots.append(trials[i] - gaps[i] * (trials[i + 1] - trials[i]) / (gaps[i + 1] - gaps[i]))
        if not roots:
            return float(trials[np.nanargmin(np.abs(gaps))])
        return float(min(roots, key=lambda u: abs(self.normal_angle_at(u)[0])))

    @cached_property
    def perpendicular_camber(self) -> Tuple[np.ndarray, np.ndarray]:
        """The camber points [N+1, 2] and perpendicular thickness [N+1], from the start point of rule (d)."""
        camber, segments, _ = self.camber_line_from(self.perpendicular_start)
        return camber, np.linalg.norm(segments, axis=1)

    @cached_property
    def perpendicular_start(self) -> float:
        """Contour parameter of the start point of the camber line (rule (d))."""
        return self.rule_d_start()

    def perpendicular_camber_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Camber line ordinate at x (linear between the stations; NaN outside the camber line).

        Args:
            x (float | np.ndarray): Chord-line fraction(s).

        Returns:
            np.ndarray: Camber ordinate(s).
        """
        camber, _ = self.perpendicular_camber
        return np.interp(x, camber[:, 0], camber[:, 1], left=np.nan, right=np.nan)

    def perpendicular_thickness_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Thickness measured perpendicular to the camber line, at the camber point with abscissa x.

        Args:
            x (float | np.ndarray): Chord-line fraction(s).

        Returns:
            np.ndarray: Thickness value(s) (NaN outside the camber line).
        """
        camber, thickness = self.perpendicular_camber
        return np.interp(x, camber[:, 0], thickness, left=np.nan, right=np.nan)

    @property
    def perpendicular_leading_edge_angle(self) -> float:
        """Direction of the camber line at its start point, radians (positive: rising)."""
        return float(self.normal_angle_at(self.perpendicular_start)[0])
