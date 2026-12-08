from typing import Optional, Tuple, Union, Literal
from functools import cached_property
from warnings import warn as warning
from abc import ABC, abstractmethod


import numpy as np
import scipy.optimize as opt
import scipy.interpolate as si
from scipy.spatial import KDTree
from scipy.special import comb
import matplotlib.pyplot as plt

from .geom2d import normalize_2d, rotate_2d_90ccw, Point2D, Geom2D
from ..util import cosine_spacing
# from .data import NormalizedAirfoilCoordinates


class Curve(ABC):
    """Abstract base class for curve definitions.

    To try and keep things general,``x`` is used as the location parameter here.

    Evaluations are either done at a location ``x`` indicating the location
    along the x-axis on a 1D curve, or a location defined by a parameter ``u``
    indicating the location on a 2D parametric curve.
    """

    @cached_property
    def points(self) -> np.ndarray:
        """Retrieve the (input) points used to define the curve."""
        # ! this definition is not fixed yet, in previous versions `points`
        # ! meant the resampled points of the curve, not the oringal input points
        raise NotImplementedError

    def evaluate_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate the curve at locations ``u``."""
        raise NotImplementedError

    def first_deriv_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate the curve's first derivative(s) at ``u``."""
        raise NotImplementedError

    def second_deriv_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Evaluate the curve's second derivative(s) at ``u``."""
        raise NotImplementedError

    def tangent_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Compute tangent vectors at locations ``u``."""
        return normalize_2d(self.first_deriv_at(u))

    def normal_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Compute normal vectors at locations ``u``."""
        return rotate_2d_90ccw(self.tangent_at(u))

    def curvature_at(self, u: Union[float, np.ndarray]) -> np.ndarray:
        """Calculate the spline curvature at ``u``
        k=|y"(x)| / (1+(y'(x))^2)^{3/2}
        """
        dx, dy = self.first_deriv_at(u).T
        ddx, ddy = self.second_deriv_at(u).T
        numerator = ddy * dx - ddx * dy         # det([dx, dy], [ddx, ddy])
        denominator = (dx**2 + dy**2) ** 1.5    # abs([dx, dy])^3
        return np.where(denominator != 0, numerator / denominator, 0)

    @property
    def max_curvature(self) -> Tuple[float, float]:
        """Finds maximum curvature of the curve.

        Returns:
            Tuple: tuple of the location and value of the maximum curvature:
                [0]: float: parametric location ``u`` of max curvature.
                [1]: float: maximum curvature value \kappa_{max}.

        """
        result = opt.minimize(
            lambda u: -self.curvature_at(u[0]) ** 2,
            0.51,
            bounds=[(0.0, 1)],
            method="SLSQP",
        )
        if not result.success:
            print("Failed to find max curvature!")
        return result.x[0], (
            np.sqrt(-result.fun) if result.success else float("nan")
        )

    def radius_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Return the radius of curvature on the curve at given location ``u``."""
        curvature = self.curvature_at(x)
        return np.where(curvature != 0, 1 / curvature, np.inf)

    @property
    def leading_edge_radius(self) -> float:
        """Return the radius of curvature at the start of the curve (parameter 0).

        For an airfoil surface, which runs from the leading edge, this is its
        nose radius. A parametric curve (B-spline, Bezier) has a finite
        curvature at u = 0, so it is evaluated exactly there. An explicit curve
        y(x) with a round nose has an infinite slope at x = 0, where the
        curvature formula gives inf/inf; `CSTCurve` and `PARSECCurve` give the
        limit in closed form instead.

        Math:
            r_le = 1 / |kappa(0)|

        Returns:
            float: Nose radius (inf for zero curvature).
        """
        return float(np.abs(np.asarray(self.radius_at(0.0)).reshape(-1)[0]))

    def distance_to(self, points: np.ndarray, n_points: int = 2001) -> np.ndarray:
        """Shortest distance from each point to the curve.

        Two stages, both on polylines through points of the curve:

        1. The curve is sampled at ``n_points`` cosine-spaced values of its
           parameter (x for explicit curves, u for parametric ones), and the
           sample nearest to each point is found (KD-tree).
        2. Around that sample (two samples to either side), the curve is
           sampled again at 33 points; this is repeated once around the
           nearest new sample. Each time the samples are 8 times closer.
           The distance to the last polyline is returned.

        The refinement matters where the samples of the first stage are
        sparse, e.g. at the nose of a curve around the whole airfoil
        (u ~ 0.5): without it, a sharp nose (radius 0.002) is missed by up to
        5e-6. With it, the error is below ~1e-7 chord everywhere. The closest
        point lies within one sample of the nearest one unless the point lies
        beyond the local centre of curvature.

        Math:
            t_ij = clip(((p_i - a_j) . (b_j - a_j)) / ||b_j - a_j||^2, 0, 1)
            d_i = min_j ||p_i - a_j - t_ij (b_j - a_j)||
            for the 32 segments a_j -> b_j of the last polyline.

        Args:
            points (np.ndarray): Points [N, 2] in the frame of the curve.
            n_points (int): Number of samples of the first stage. Defaults
                to 2001.

        Returns:
            np.ndarray: Distances [N].
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        u = cosine_spacing(0, 1, num=n_points)
        _, nearest = KDTree(np.asarray(self.evaluate_at(u), dtype=float)).query(points)
        low = u[np.clip(nearest - 2, 0, n_points - 1)]
        high = u[np.clip(nearest + 2, 0, n_points - 1)]
        rows = np.arange(len(points))
        for refinement in range(2):
            local_u = low[:, np.newaxis] + (high - low)[:, np.newaxis] * np.linspace(0.0, 1.0, 33)  # [N, 33]
            local = np.asarray(self.evaluate_at(local_u.ravel()), dtype=float).reshape(len(points), 33, 2)
            if refinement == 0:
                nearest = np.argmin(np.sum((local - points[:, np.newaxis]) ** 2, axis=-1), axis=1)
                low = local_u[rows, np.clip(nearest - 2, 0, 32)]
                high = local_u[rows, np.clip(nearest + 2, 0, 32)]
        start, segment = local[:, :-1], np.diff(local, axis=1)
        to_point = points[:, np.newaxis] - start
        length_squared = np.maximum(np.sum(segment**2, axis=-1), 1e-30)
        t = np.clip(np.sum(to_point * segment, axis=-1) / length_squared, 0.0, 1.0)
        return np.min(np.linalg.norm(to_point - t[..., np.newaxis] * segment, axis=-1), axis=1)

    def plot(self, num_points: int = 2000, fig=None, ax=None, save=True) -> None:
        """Plot the curve using matplotlib."""
        if fig is None and ax is None:
            fig, ax = plt.subplots()
        ax.plot(*self.evaluate_at(np.linspace(0,1,num_points)).T)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        if save:
            fig.savefig(f"spline_plot.pdf")
        plt.show(block=False)
        return fig, ax

    # @staticmethod
    # def arc_lengths(points: np.ndarray, normalize: bool = True) -> np.ndarray:
    #     """
    #     Approximate parameter values `u` for input points based on cumulative
    #     arc length with linear approximation.

    #     Args:
    #         points (np.ndarray): Input points of shape (m, 2).

    #     Returns:
    #         np.ndarray: Approximate `t` values in [0, 1] for each input point.
    #     """
    #     if points.ndim != 2 or points.shape[1] != 2:
    #         raise ValueError("points must be a 2D array with shape (m, 2).")

    #     distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    #     cumulative_lengths = np.insert(np.cumsum(distances), 0, 0)
    #     return (
    #         cumulative_lengths / cumulative_lengths[-1]
    #         if normalize
    #         else cumulative_lengths
    #     )


class ParametricCurve(Curve, ABC):
    """More specific curve baseclass for parametric curves."""

    @cached_property
    def spline(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Retrieve or create the spline representation of the curve."""
        raise NotImplementedError

    @property
    def control_points(self) -> np.ndarray:
        """Retrieve the control points of the spline."""
        return np.asarray(self.spline[1]).T.view(Point2D)

    @control_points.setter
    def control_points(self, value: np.ndarray) -> None:
        """Set the control points of the spline."""
        if value.ndim != 2 or (value.shape[1] != 2 and value.shape[0] != 2):
            raise ValueError(
                "Control points must be a 2D array with shape (n, 2) or (2, n)."
            )
        self.spline[1] = value.T if value.shape[1] == 2 else value

    @property
    def knots(self) -> np.ndarray:
        """Retrieve the knot vector of the spline."""
        return np.asarray(self.spline[0])

    @knots.setter
    def knots(self, value: np.ndarray) -> None:
        """Set the knot vector of the spline."""
        # if value.ndim != 1:
        #     raise ValueError("Knot vector must be a 1D array.")
        # self.spline[0] = value
        raise NotImplementedError(
            f"Nope, shouldn't do that \n" +
            f"Trying to replace degree {self.spline[0]} with {value}."
        )

    @property
    def degree(self) -> int:
        """Retrieve the degree of the spline."""
        if self.spline[2] != self.n_control_points - 1:
            raise ValueError(
                "Degree and number of control points do not match."
            )
        return self.spline[2]

    @property
    def n_control_points(self):
        """
        Retrieve the number of control points in the spline.

        Returns:
            int: The number of control points.
        """
        return len(self.control_points)

    def find_u(
            self,
            points: np.ndarray,
            verbose: bool = False,
            guess: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Find the parameter value ``u`` of the location on the curve closest
        to a given point ``(x, y)``.

        Minimizes the squared residuals between the point(s) and the curve
        (``scipy.optimize.least_squares``). Squared residuals are smooth, also
        at a point that lies on the curve, where a summed distance would have a
        kink (like |x| at 0) that makes gradient-based optimizers stop.

        Math:
            u* = argmin_u ||p - C(u)||^2,  u in [0, 1]

        Args:
            points (np.ndarray):
                A set of points to find the parametric value for.

            verbose (bool):
                Whether to print additional result information.
                Defaults to False.

            guess (np.ndarray, optional):
                Initial guess of ``u`` per point. Defaults to 0.5.

        Returns:
            np.ndarray: The parameter value ``u`` for each given point.
        """
        points = np.atleast_2d(points)
        init_guess = np.array([0.5] * len(points)) if guess is None else guess

        result = opt.least_squares(
            lambda u: (points - self.evaluate_at(u)).ravel(),
            init_guess,
            bounds=(np.zeros(len(points)), np.ones(len(points))),
        )
        if verbose:
            print(result)
        if not result.success:
            raise ValueError(
                f"failed to find u, optimization success {result.success}"
            )
        return result.x


class BSpline2D(ParametricCurve):
    """Creates a splined representation of a set of points.
    This uses the scipy.interpolate.splprep function to create a 2D
    -INTERPOLATING- spline. This means that the spline will pass through all
    points given,

    Args:
        points: A set of 2D row-vectors
        degree: Degree of the spline. Defaults to 3 (cubic spline).
    """
    def __init__(
        self,
        points: np.ndarray,
        degree: Optional[int] = 3,
        smoothing: Optional[float] = 0.0,
    ):
        self.points = points.view(Point2D)
        self._degree = degree
        self.smoothing = smoothing

    @classmethod
    def fit(
        cls,
        points: np.ndarray,
        degree: int = 3,
        smoothing: float = 0.0,
    ) -> "BSpline2D":
        """
        Fit a 2D spline to the given points.

        Does nothing but forward the inputs. mainly here for consistency with
        other classes.

        Args:
            points (np.ndarray): Input coordinates for fitting the curve. degree
            (int): Degree of the spline. Defaults to 3 (cubic spline). smoothing
            (float): Smoothing factor for the spline. Defaults to 0.0.

        Returns:
            BSpline2D: Fitted 2D spline.
        """
        return cls(points, degree, smoothing)

    @cached_property
    def spline(self):
        """1D spline representation of :py:attr:`points`.

        Returns:
            tck: Tuple of knots, the B-spline coefficients,
            degree of the spline.
        """
        return si.splprep(self.points.T, s=self.smoothing, k=self.degree)[0]

    # @property
    # def control_points(self) -> np.ndarray:
    #     """Retrieve the control points of the spline."""
    #     return self.spline[1].T.view(Point2D)

    # @control_points.setter
    # def control_points(self, value: np.ndarray) -> None:
    #     """Set the control points of the spline."""
    #     if value.ndim != 2 or (value.shape[1] != 2 and value.shape[0] != 2):
    #         raise ValueError(
    #             "Control points must be a 2D array with shape (n, 2) or (2, n)."
    #         )
    #     self.spline[1] = value.T if value.shape[1] == 2 else value

    # # @property
    # # def knots(self) -> np.ndarray:
    # #     """Retrieve the knot vector of the spline."""
    # #     return self.spline[0]

    # @knots.setter
    # def knots(self, value: np.ndarray) -> None:
    #     """Set the knot vector of the spline."""
    #     # if value.ndim != 1:
    #     #     raise ValueError("Knot vector must be a 1D array.")
    #     # self.spline[0] = value
    #     raise NotImplementedError(
    #         f"Nope, shouldn't do that \n" +
    #         f"Trying to replace degree {self.spline[0]} with {value}."
    #         )

    @property
    def degree(self):
        """Retrieve the degree of the spline."""
        return self._degree

    @degree.setter
    def degree(self, value: int) -> None:
        """Set the degree of the spline."""
        # if value < 1:
        #     raise ValueError("Degree must be greater than or equal to 1.")
        # self.spline[2] = value
        raise NotImplementedError(
            f"Nope, shouldn't do that \n" +
            f"Trying to replace degree {self.spline[2]} with {value}."
            )

    def evaluate_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> np.ndarray:
        """
        Evaluate the curve at specified parameter values ``u``.

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the curve.

        Returns:
            ndarray: The evaluated point(s) on the spline.
        """
        return np.asarray(si.splev(u, self.spline, der=0), dtype=dtype).T.view(Point2D)

    def first_deriv_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> np.ndarray:
        """
        Evaluate the curve's first derivative(s) at specified parameter values
        ``u``.

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the curve.

        Returns:
            ndarray: The evaluated point(s) on the spline.
        """
        return np.asarray(si.splev(u, self.spline, der=1), dtype=dtype).T

    def second_deriv_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> np.ndarray:
        """
        Evaluate the curve's second derivative(s) at specified parameter values
        ``u``.

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the curve.

        Returns:
            ndarray: The evaluated point(s) on the spline.
        """
        return np.asarray(si.splev(u, self.spline, der=2), dtype=dtype).T


class Bezier(ParametricCurve):
    """Represent a single Bezier curve with NumPy.

    A Bezier curve of degree n is defined by its n + 1 control points P_i,
    weighted by the Bernstein polynomials of the curve parameter u in [0, 1].
    It starts at the first and ends at the last control point, tangent to the
    first and last leg of the control polygon. Its derivatives are Bezier
    curves of lower degree (the hodograph). `BezierAirfoil` uses one per
    surface.

    Math:
        B(u) = sum_{i=0}^{n} b_{i,n}(u) P_i
        b_{i,n}(u) = binom(n, i) u^i (1 - u)^{n-i}
        B'(u) = n sum_{i=0}^{n-1} b_{i,n-1}(u) (P_{i+1} - P_i)

    Args:
        control_points (np.ndarray): Control points P_0..P_n, shape [n + 1, 2].
    """

    def __init__(self, control_points: np.ndarray):
        """Initialize a Bezier curve from its control points.

        Args:
            control_points (np.ndarray): Control points with shape [n + 1, 2].

        Returns:
            None: Attributes are stored on the instance.
        """
        control_points = np.asarray(control_points, dtype=float)
        if control_points.ndim != 2 or control_points.shape[1] != 2 or len(control_points) < 2:
            raise ValueError("control_points must have shape [n + 1, 2], with at least 2 points")
        self._control_points = control_points

    @property
    def control_points(self) -> Point2D:
        """Return the control points of the curve.

        Returns:
            Point2D: Control points with shape [n + 1, 2].
        """
        return self._control_points.view(Point2D)

    @property
    def degree(self) -> int:
        """Return the degree of the curve.

        Math:
            n = number of control points - 1

        Returns:
            int: Degree n.
        """
        return len(self._control_points) - 1

    @staticmethod
    def bernstein_basis(u: Union[float, np.ndarray], degree: int) -> np.ndarray:
        """Return the Bernstein basis matrix of a Bezier curve.

        A static method, so the same matrix serves evaluation and `fit`.

        Math:
            M_ki = binom(n, i) u_k^i (1 - u_k)^{n-i}

        Args:
            u (float | np.ndarray): Curve parameter(s) in [0, 1].
            degree (int): Degree n of the curve.

        Returns:
            np.ndarray: Basis matrix with shape [N, n + 1].
        """
        u = np.atleast_1d(np.asarray(u, dtype=float))[:, None]
        i = np.arange(degree + 1)
        return comb(degree, i) * u**i * (1.0 - u) ** (degree - i)

    def evaluate_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> Point2D:
        """
        Evaluate the curve at specified parameter values ``u``.

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the curve.

        Returns:
            Point2D: The evaluated point [x, y] for scalar ``u``, else the
                points with shape [N, 2].
        """
        points = (self.bernstein_basis(u, self.degree) @ self._control_points).astype(dtype)
        return (points[0] if np.ndim(u) == 0 else points).view(Point2D)

    def first_deriv_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> np.ndarray:
        """
        Evaluate the curve's first derivative(s) at specified parameter values
        ``u``.

        The derivative of a Bezier curve of degree n is the Bezier curve of
        degree n - 1 with control points n (P_{i+1} - P_i), and is evaluated
        as such.

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the derivative.

        Returns:
            ndarray: dB/du with shape [2] for scalar ``u``, else [N, 2].
        """
        hodograph = Bezier(self.degree * np.diff(self._control_points, axis=0))
        return np.asarray(hodograph.evaluate_at(u, dtype=dtype))

    def second_deriv_at(self, u: Union[float, np.ndarray], dtype=np.float64) -> np.ndarray:
        """
        Evaluate the curve's second derivative(s) at specified parameter values
        ``u``.

        Evaluated as the Bezier curve of degree n - 2 with control points
        n (n - 1) (P_{i+2} - 2 P_{i+1} + P_i), see `first_deriv_at`. Zero for
        a straight line (n = 1).

        Args:
            u (float or array-like): Parameter value(s) at which to evaluate
                the derivative.

        Returns:
            ndarray: d2B/du2 with shape [2] for scalar ``u``, else [N, 2].
        """
        if self.degree < 2:
            return np.zeros_like(np.asarray(self.evaluate_at(u, dtype=dtype)))
        hodograph = Bezier(
            self.degree * (self.degree - 1) * np.diff(self._control_points, n=2, axis=0)
        )
        return np.asarray(hodograph.evaluate_at(u, dtype=dtype))

    def parameter_at_x(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Return the curve parameter u at which the curve reaches x.

        With non-decreasing control-point x, x(u) is non-decreasing (a Bezier
        curve does not oscillate more than its control polygon), so u is
        unique wherever x(u) increases. It is interpolated on 1001 values of
        u and refined by Newton steps on x(u) - x = 0, with x'(u) from the
        hodograph. Where x'(u) = 0 (at u = 0 for a vertical tangent, i.e. two
        control points at the first x), the step is skipped.

        Math:
            u <- clip(u - (x(u) - x) / x'(u), 0, 1)

        Args:
            x (float | np.ndarray): x-values within the x-range of the curve.

        Returns:
            np.ndarray: Curve parameters u in [0, 1] with shape [N].
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        control_x = self._control_points[:, 0]
        if np.any(np.diff(control_x) < 0.0):
            raise ValueError("parameter_at_x needs non-decreasing control-point x")
        u_grid = np.linspace(0.0, 1.0, 1001)
        u = np.interp(x, self.bernstein_basis(u_grid, self.degree) @ control_x, u_grid)
        derivative_x = self.degree * np.diff(control_x)  # control points of x'(u)
        for _ in range(6):
            slope = self.bernstein_basis(u, self.degree - 1) @ derivative_x
            residual = self.bernstein_basis(u, self.degree) @ control_x - x
            step = np.divide(residual, slope, out=np.zeros_like(u), where=slope > 1e-12)
            u = np.clip(u - step, 0.0, 1.0)
        return u

    @classmethod
    def _least_squares_system(
        cls,
        points: np.ndarray,
        control_point_x: np.ndarray,
        fixed_y: dict[int, float] | None,
        smoothing: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The damped linear least-squares system of `fit` for fixed
        control-point x, with the fixed y-values moved to the right-hand side.

        Separate from the solve (`_least_squares_y`) so that
        `BezierAirfoil.fit` can couple the systems of both surfaces
        (``shared_leading_edge_radius``).

        Args:
            points (np.ndarray): Data points [N, 2].
            control_point_x (np.ndarray): x-values of the control points
                [n + 1], non-decreasing.
            fixed_y (dict[int, float] | None): Fixed y-values {index: y}.
            smoothing (float): Weight of the second-difference penalty.

        Returns:
            tuple: (system of the free y-values [N + n - 1, F], right-hand
                side [N + n - 1], mask of the free control points [n + 1],
                y-values of all control points with the fixed ones filled in
                [n + 1]).
        """
        degree = len(control_point_x) - 1
        u = cls(np.column_stack([control_point_x, np.zeros(degree + 1)])).parameter_at_x(points[:, 0])
        system = np.vstack([
            cls.bernstein_basis(u, degree) / np.sqrt(len(points)),
            np.sqrt(smoothing) * np.diff(np.eye(degree + 1), n=2, axis=0),
        ])
        target = np.concatenate([points[:, 1] / np.sqrt(len(points)), np.zeros(degree - 1)])

        # fixed values move to the right-hand side
        y_control = np.zeros(degree + 1)
        free = np.ones(degree + 1, dtype=bool)
        for index, value in (fixed_y or {}).items():
            y_control[index] = value
            free[index] = False
        rhs = target - system[:, ~free] @ y_control[~free]
        return system[:, free], rhs, free, y_control

    @classmethod
    def _least_squares_y(
        cls,
        points: np.ndarray,
        control_point_x: np.ndarray,
        fixed_y: dict[int, float] | None,
        smoothing: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Solve the damped linear least-squares problem of `fit` for fixed
        control-point x (`_least_squares_system`).

        Args:
            points (np.ndarray): Data points [N, 2].
            control_point_x (np.ndarray): x-values of the control points
                [n + 1], non-decreasing.
            fixed_y (dict[int, float] | None): Fixed y-values {index: y}.
            smoothing (float): Weight of the second-difference penalty.

        Returns:
            tuple: (y-values of all control points [n + 1], weighted residuals
                of the system: N data rows, then n - 1 penalty rows).
        """
        system, rhs, free, y_control = cls._least_squares_system(points, control_point_x, fixed_y, smoothing)
        y_control[free] = np.linalg.lstsq(system, rhs, rcond=None)[0]
        return y_control, system @ y_control[free] - rhs

    @classmethod
    def fit(
        cls,
        points: np.ndarray,
        control_point_x: np.ndarray,
        fixed_y: dict[int, float] | None = None,
        smoothing: float = 0.0,
        free_x: bool = False,
    ) -> "Bezier":
        """Fit the control points to data points by least squares.

        With the x-values of the control points fixed and non-decreasing,
        x(u) is a fixed monotonic function, so every data point has a known
        curve parameter u_k with x(u_k) = x_k (`parameter_at_x`). The
        y-values of the control points then enter linearly, and the fit is a
        linear least-squares problem. Fixed y-values (e.g. of the end points)
        are moved to the right-hand side.

        A Bezier curve of high degree fitted this way can reach the data with
        large control-point y of alternating sign: neighbouring Bernstein
        polynomials of high degree are nearly parallel, so the oscillations
        cancel on the curve. ``smoothing`` penalizes the second differences of
        the control-point y (the damping term ``"deriv"`` of the former
        SLSQP fit, here part of the linear problem). It is weighted against
        the mean squared residual, so it does not depend on the number of
        data points.

        With ``free_x``, the x-values between the control point(s) at the
        first x and the last control point are fitted as well (variable
        projection): for every candidate x, the y-values follow from the
        linear problem above, and ``scipy.optimize.least_squares`` moves the
        x. The x-values stay increasing and inside their range because they
        are written as the cumulative sum of softmax(z) gaps. ``control_point_x``
        is the initial guess.

        Math:
            u_k: x(u_k) = x_k,  x(u) = sum_i b_{i,n}(u) X_i
            Y* = argmin_Y 1/N sum_k (sum_i b_{i,n}(u_k) Y_i - y_k)^2
                          + smoothing sum_i (Y_{i-1} - 2 Y_i + Y_{i+1})^2
            free_x: X_i = X_f + (X_n - X_f) sum_{j<=i} softmax(z)_j

        Args:
            points (np.ndarray): Data points [N, 2], with x within the range
                of ``control_point_x``.
            control_point_x (np.ndarray): x-values of the control points
                [n + 1], non-decreasing (strictly increasing after the first
                value with ``free_x``).
            fixed_y (dict[int, float], optional): y-values of control points
                that are not fitted, as {index: y}. Defaults to None (all
                fitted).
            smoothing (float): Weight of the second-difference penalty on the
                control-point y. Defaults to 0 (plain least squares).
            free_x (bool): Also fit the x-values of the inner control points.
                Defaults to False.

        Returns:
            Bezier: Fitted curve.
        """
        points = np.asarray(points, dtype=float)
        control_point_x = np.asarray(control_point_x, dtype=float)
        if np.any(np.diff(control_point_x) < 0.0):
            raise ValueError("control_point_x must be non-decreasing")
        first = np.flatnonzero(control_point_x == control_point_x[0]).max()
        last = len(control_point_x) - 1
        if free_x and last - first >= 2:
            gaps = np.diff(control_point_x[first:])
            if np.any(gaps <= 0.0):
                raise ValueError("free_x needs strictly increasing control_point_x after the first value")
            length = control_point_x[last] - control_point_x[first]

            def free_control_point_x(z: np.ndarray) -> np.ndarray:
                z = np.concatenate([[0.0], z])
                weights = np.exp(z - z.max())
                x = control_point_x.copy()
                x[first + 1:last] = control_point_x[first] + length * np.cumsum(weights)[:-1] / weights.sum()
                return x

            # the residuals are ~1e-5 (chord units); scaled to 1 at the start,
            # so that the default tolerances of least_squares apply
            scale = 1.0 / max(np.linalg.norm(cls._least_squares_y(points, control_point_x, fixed_y, smoothing)[1]), 1e-300)
            result = opt.least_squares(
                lambda z: scale * cls._least_squares_y(points, free_control_point_x(z), fixed_y, smoothing)[1],
                np.log(gaps[1:] / gaps[0]),
                bounds=(-20.0, 20.0),  # gaps between e^-20 and e^20 times the first one
                x_scale="jac",
            )
            control_point_x = free_control_point_x(result.x)
        y_control = cls._least_squares_y(points, control_point_x, fixed_y, smoothing)[0]
        return cls(np.column_stack([control_point_x, y_control]))


class ExplicitCurve(Curve):
    """Abstract base class for explicit curves y(x).

    An explicit curve gives the ordinate as a function of the chordwise
    location, y = f(x), on the normalized chord x in [0, 1]. The location ``x``
    is therefore also the curve parameter: evaluation, derivatives and the
    geometric quantities derived from them all take ``x``. This is the
    counterpart of `ParametricCurve`, where points are evaluated at a curve
    parameter ``u``.

    Subclasses implement `ordinate_at`, `first_deriv_at` and `second_deriv_at`
    (y, dy/dx and d2y/dx2, each with shape [N]) and set ``eps``. Point
    evaluation, tangent, normal, curvature and radius are shared. Used by the
    CST/Kulfan (`CSTCurve`, `KulfanModifiedCST`) and PARSEC (`PARSECCurve`)
    parameterizations.
    """

    @staticmethod
    def _ensure_1d(x: np.ndarray | float) -> np.ndarray:
        """Convert scalar/array input into a one-dimensional NumPy array.

        This helper enforces a uniform input layout for all evaluation methods.

        Math:
            scalar -> shape [1]
            vector -> shape [N]

        Args:
            x (np.ndarray | float): Scalar or one-dimensional input.

        Returns:
            np.ndarray: One-dimensional float array.
        """
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 0:
            return arr.reshape(1)
        if arr.ndim == 1:
            return arr
        raise ValueError("Input x must be scalar or 1D array")

    @classmethod
    def _prepare_input(cls, x: np.ndarray | float) -> np.ndarray:
        """Validate and normalize chordwise input coordinates.

        Explicit curves in this package are defined only on the normalized
        chord interval [0, 1]. A classmethod, so it can also be used before a
        curve exists (e.g. to build a design matrix for a fit).

        Math:
            x in [0, 1]

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: One-dimensional validated x array.
        """
        x = cls._ensure_1d(x)
        if np.any(x < 0.0) or np.any(x > 1.0):
            raise ValueError("x must be in the range [0, 1]")
        return x

    def ordinate_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate ordinate values y(x) as a 1D array.

        Each parameterization defines its own ordinate function; the shared
        `__call__` and `evaluate_at` interfaces are built on top of it.

        Math:
            y = f(x)

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Ordinate values with shape [N].
        """
        raise NotImplementedError

    def __call__(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the ordinate y(x) with scalar/array semantic preservation.

        This method is kept as a convenience alias for compatibility. The
        canonical geometry API entry point remains `evaluate_at`.

        Math:
            y = f(x)

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            float | np.ndarray: Scalar for scalar input, else vector [N].
        """
        scalar_input = np.asarray(x).ndim == 0
        y = self.ordinate_at(x)
        return float(y[0]) if scalar_input else y

    def evaluate_at(self, x: np.ndarray | float) -> Point2D:
        """Evaluate and return geometric points [x, y(x)].

        This convenience method is used by curve and airfoil utilities that
        operate on explicit coordinate arrays.

        Math:
            p_i = [x_i, y(x_i)]

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            Point2D: Point array with shape [N, 2].
        """
        x_vec = self._prepare_input(x)
        y_vec = self.ordinate_at(x_vec)
        return np.column_stack([x_vec, y_vec]).view(Point2D)

    def find_u(self, points: np.ndarray) -> np.ndarray:
        """Return the curve parameter of point(s) on the curve.

        For an explicit curve the parameter is the chordwise location itself,
        so this returns the x-coordinates. It mirrors `ParametricCurve.find_u`,
        so code that evaluates curve quantities at a given point (e.g. the
        curvature at an airfoil crest) works for both kinds of curves.

        Math:
            u = x

        Args:
            points (np.ndarray): Point(s) [x, y] with shape [2] or [N, 2].

        Returns:
            np.ndarray: Curve parameter(s) with shape [N].
        """
        return np.atleast_2d(points)[:, 0]

    def tangent_at(self, x: float | np.ndarray) -> np.ndarray:
        """Compute normalized tangent vectors of the graph y(x).

        The tangent for each x is formed from [1, y'(x)] and normalized.

        Math:
            t = [1, y'] / sqrt(1 + y'^2)

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Tangent vector(s), shape [2] or [N, 2].
        """
        scalar_input = np.asarray(x).ndim == 0
        x_vec = self._prepare_input(x)
        dy = self.first_deriv_at(x_vec)
        mag = np.sqrt(1.0 + dy**2)
        tangent = np.column_stack([np.ones_like(dy) / mag, dy / mag])
        return tangent[0] if scalar_input else tangent

    def normal_at(self, x: float | np.ndarray, direction: str = "outward") -> np.ndarray:
        """Compute normalized normal vectors of the graph y(x).

        The default outward convention applies a +90 degree rotation of the
        tangent [1, y'].

        Math:
            n_out = [-y', 1] / sqrt(1 + y'^2)
            n_in  = [ y',-1] / sqrt(1 + y'^2)

        Args:
            x (float | np.ndarray): Chordwise location(s).
            direction (str): Either "outward" or "inward".

        Returns:
            np.ndarray: Normal vector(s), shape [2] or [N, 2].
        """
        scalar_input = np.asarray(x).ndim == 0
        x_vec = self._prepare_input(x)
        dy = self.first_deriv_at(x_vec)
        mag = np.sqrt(1.0 + dy**2)

        if direction == "outward":
            normal = np.column_stack([-dy / mag, np.ones_like(dy) / mag])
        elif direction == "inward":
            normal = np.column_stack([dy / mag, -np.ones_like(dy) / mag])
        else:
            raise ValueError("direction must be 'outward' or 'inward'")

        return normal[0] if scalar_input else normal

    def curvature_at(self, x: float | np.ndarray) -> np.ndarray:
        """Compute scalar curvature of y(x).

        Math:
            kappa(x) = y''(x) / (1 + y'(x)^2)^{3/2}

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Curvature values with shape [N].
        """
        x_vec = self._prepare_input(x)
        dy = self.first_deriv_at(x_vec)
        d2y = self.second_deriv_at(x_vec)
        return d2y / np.power(1.0 + dy**2, 1.5)

    def radius_at(self, x: float | np.ndarray) -> np.ndarray:
        """Compute radius of curvature.

        Math:
            R(x) = 1 / kappa(x)

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Radius values with shape [N], using inf at zero curvature.
        """
        kappa = self.curvature_at(x)
        return np.where(np.abs(kappa) > self.eps, 1.0 / kappa, np.inf)


class CSTCurve(ExplicitCurve):
    r"""Represent a single Class-Shape Transformation (CST) curve with NumPy.

    This class models a one-dimensional surface ordinate function y(x) on the
    normalized chord interval x in [0, 1]. Stores one coefficient vector per
    instance. The last term is Kulfan's trailing-edge term: it opens the
    trailing edge to y(1) = Delta y_te (e.g. +-t_te/2 for the upper and lower
    surface of an airfoil, `CSTAirfoil`). It is 0 by default, e.g. for the
    camber and thickness curves of `decompose`.

    Math:
        :math:`y(x) = C(x) * S(x) + x * \Delta y_{te}` :math:`C(x) = x^{n1} (1 - x)^{n2}`
        :math:`S(x) = \sum_{k=0}^{n} a_k * \binom{n}{k} * x^k * (1 - x)^{n-k}`

    Args:
        coefficients (np.ndarray): Bernstein weights a_k with shape [K]. n1
        (float): Leading-edge class exponent. n2 (float): Trailing-edge class
        exponent. trailing_edge_offset (float): Ordinate Delta y_te at x = 1.
    """

    def __init__(
        self,
        coefficients: np.ndarray,
        n1: float = 0.5,
        n2: float = 1.0,
        trailing_edge_offset: float = 0.0,
    ):
        """Initialize a single-curve CST model.

        The coefficient vector defines the Bernstein expansion order. The
        polynomial degree is K - 1, where K is the number of coefficients.

        Math:
            n = K - 1
            k = [0, 1, ..., n]

        Args:
            coefficients (np.ndarray): CST coefficients with shape [K].
            n1 (float): Leading-edge class exponent in C(x).
            n2 (float): Trailing-edge class exponent in C(x).
            trailing_edge_offset (float): Ordinate at the trailing edge,
                Delta y_te = y(1). Defaults to 0 (closed).

        Returns:
            None: Attributes are stored on the instance.
        """
        coeffs = np.asarray(coefficients, dtype=float).reshape(-1)
        if coeffs.ndim != 1 or coeffs.size < 1:
            raise ValueError("coefficients must be a 1D array with at least one value")

        self.n1 = float(n1)
        self.n2 = float(n2)
        self.coefficients = coeffs
        self._trailing_edge_offset = float(trailing_edge_offset)
        self.k_vec = np.arange(self.n_coefficients, dtype=float)
        self.eps = np.finfo(float).eps

    @property
    def trailing_edge_offset(self) -> float:
        """Return the ordinate of the curve at the trailing edge.

        Math:
            Delta y_te = y(1)

        Args:
            None.

        Returns:
            float: Trailing-edge ordinate Delta y_te.
        """
        return self._trailing_edge_offset

    @property
    def n_coefficients(self) -> int:
        """Return the number of CST coefficients.

        This value equals the number of Bernstein basis weights in the shape
        function.

        Math:
            K = len(a)

        Args:
            None.

        Returns:
            int: Number of coefficients K.
        """
        return int(self.coefficients.size)

    @property
    def degree(self) -> int:
        """Return the Bernstein polynomial degree.

        The CST shape function uses Bernstein basis of degree n = K - 1.

        Math:
            n = K - 1

        Args:
            None.

        Returns:
            int: Polynomial degree n.
        """
        return self.n_coefficients - 1

    @property
    def k(self) -> np.ndarray:
        """Return the Bernstein index vector.

        This is the vector of integer exponents used in x^k and (1-x)^{n-k}.

        Math:
            k = [0, 1, ..., n]

        Args:
            None.

        Returns:
            np.ndarray: Index vector of shape [K].
        """
        return self.k_vec

    @property
    def n(self) -> int:
        """Alias for the Bernstein polynomial degree.

        Math:
            n = K - 1

        Args:
            None.

        Returns:
            int: Polynomial degree.
        """
        return self.degree

    @property
    def leading_edge_radius(self) -> float:
        """Return the nose radius of the curve (at x = 0), in closed form.

        Near the leading edge a CST curve behaves like y ~ a_0 x^{n1}, since
        S(0) = a_0; the trailing-edge term (and Kulfan's leading-edge term in
        `KulfanModifiedCST`) grows like x, so it does not change the nose. For
        the round nose of n1 = 1/2 this is the parabola x = y^2 / a_0^2, with
        radius a_0^2 / 2. The curvature formula cannot be evaluated at x = 0
        itself (the slope is infinite there), and near it is accurate only to
        ~sqrt(x): about 1e-4 at x = 1e-8.

        Math:
            n1 = 1/2:  r_le = a_0^2 / 2
            n1 < 1/2:  r_le = inf (flat nose),   n1 > 1/2:  r_le = 0 (sharp nose)

        Args:
            None.

        Returns:
            float: Nose radius.
        """
        if self.n1 == 0.5:
            return 0.5 * float(self.coefficients[0]) ** 2
        return np.inf if self.n1 < 0.5 else 0.0

    @property
    def fitted_points(self) -> np.ndarray | None:
        """Return points used during the last fit, if available.

        This attribute is populated by `fit` to preserve the original data used
        in least-squares reconstruction.

        Math:
            The stored matrix is [x_i, y_i] for i = 1..N.

        Args:
            None.

        Returns:
            np.ndarray | None: Array with shape [N, 2], or None if unset.
        """
        return getattr(self, "_fitted_points", None)

    @cached_property
    def binomial_weights(self) -> np.ndarray:
        """Compute and cache binomial weights for Bernstein basis functions.

        The weights are reused across all evaluations, avoiding repeated
        combinatorial computations.

        Math:
            w_k = binom(n, k), k = 0..n

        Args:
            None.

        Returns:
            np.ndarray: Binomial coefficients with shape [K].
        """
        return comb(self.n, self.k)

    def class_function(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the class function C(x).

        The class function controls leading/trailing edge behavior independently
        from the shape coefficients.

        Math:
            C(x) = x^{n1} (1 - x)^{n2}

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Class values with shape [N].
        """
        x = self._prepare_input(x)
        return np.power(x, self.n1) * np.power(1.0 - x, self.n2)

    def bernstein_basis(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate all Bernstein basis terms at x.

        Math:
            B_{n,k}(x) = x^k (1 - x)^{n-k}

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Basis matrix with shape [N, K].
        """
        x = self._prepare_input(x)[:, None]
        return np.power(x, self.k) * np.power(1.0 - x, self.n - self.k)

    def weighted_basis_matrix(self, x: np.ndarray | float) -> np.ndarray:
        """Build the full weighted CST design matrix.

        This matrix multiplies directly with the coefficient vector to produce
        y(x) in one linear algebra operation.

        Math:
            M(x) = C(x) * B(x) * binom(n, k)
            y = M @ a

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Weighted basis matrix with shape [N, K].
        """
        x_vec = self._prepare_input(x)
        return (
            self.class_function(x_vec)[:, None]
            * self.bernstein_basis(x_vec)
            * self.binomial_weights
        )

    def shape_function(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the CST shape function S(x).

        Math:
            S(x) = sum_{k=0}^{n} a_k * binom(n,k) * B_{n,k}(x)

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Shape-function values with shape [N].
        """
        basis = self.bernstein_basis(x)
        return basis @ (self.coefficients * self.binomial_weights)

    C = class_function
    S = shape_function
    B = bernstein_basis
    M = weighted_basis_matrix

    def ordinate_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate ordinate values y(x) as a 1D array.

        Subclasses can override this method to extend the ordinate model while
        preserving the shared `evaluate_at` curve interface.

        Math:
            y(x) = C(x) * S(x) + x * Delta y_te

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Ordinate values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return self.class_function(x_vec) * self.shape_function(x_vec) + x_vec * self.trailing_edge_offset

    @classmethod
    def fit(
        cls,
        data: np.ndarray,
        num_coefficients: int = 6,
        n1: float = 0.5,
        n2: float = 1.0,
        verbose: bool = False,
        rcond: float | None = None,
    ) -> "CSTCurve":
        """Fit CST coefficients to point data via linear least squares.

        With fixed exponents n1 and n2, the CST model is linear in the
        coefficient vector, so a direct least-squares solve is sufficient.

        Math:
            y \approx M a
            a* = argmin_a ||M a - y||_2

        Args:
            data (np.ndarray): Fitting coordinates with shape [N, 2].
            num_coefficients (int): Number of coefficients K.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            verbose (bool): If True, prints solve diagnostics.
            rcond (float | None): Least-squares cutoff passed to lstsq.

        Returns:
            CSTCurve: Fitted curve instance.
        """
        pts = np.asarray(data, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("data must have shape [N, 2]")
        if pts.shape[0] < num_coefficients:
            raise ValueError(
                f"Need at least {num_coefficients} points to fit {num_coefficients} coefficients"
            )

        x = pts[:, 0]
        y = pts[:, 1]
        if np.any(x < 0.0) or np.any(x > 1.0):
            raise ValueError("x coordinates must be in [0, 1]")

        x_safe = np.clip(x, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        n = int(num_coefficients - 1)
        k = np.arange(num_coefficients, dtype=float)
        binom = comb(n, k)

        Cx = np.power(x_safe, n1) * np.power(1.0 - x_safe, n2)
        Bx = np.power(x_safe[:, None], k) * np.power(1.0 - x_safe[:, None], n - k)
        Mx = Cx[:, None] * Bx * binom

        coeffs, residuals, rank, svals = np.linalg.lstsq(Mx, y, rcond=rcond)
        if verbose:
            print(f"Residuals: {residuals}")
            print(f"Rank of M: {rank}")
            print(f"Singular values: {svals}")

        curve = cls(coeffs, n1=n1, n2=n2)
        curve._fitted_points = pts.copy()
        return curve

    def class_first_derivative(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate the first derivative of the class function.

        Math:
            C'(x) = n1 x^{n1-1}(1-x)^{n2} - n2 x^{n1}(1-x)^{n2-1}

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: First derivative values with shape [N].
        """
        x = self._prepare_input(x)
        x_safe = np.clip(x, self.eps, 1.0 - self.eps)
        one_minus_x = np.clip(1.0 - x_safe, self.eps, None)
        return (
            self.n1 * np.power(x_safe, self.n1 - 1.0) * np.power(one_minus_x, self.n2)
            - self.n2 * np.power(x_safe, self.n1) * np.power(one_minus_x, self.n2 - 1.0)
        )

    def class_second_derivative(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate the second derivative of the class function.

        Math:
            C''(x) = n1(n1-1)x^{n1-2}(1-x)^{n2}
                    -2n1n2 x^{n1-1}(1-x)^{n2-1}
                    +n2(n2-1)x^{n1}(1-x)^{n2-2}

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative values with shape [N].
        """
        x = self._prepare_input(x)
        x_safe = np.clip(x, self.eps, 1.0 - self.eps)
        one_minus_x = np.clip(1.0 - x_safe, self.eps, None)
        return (
            self.n1
            * (self.n1 - 1.0)
            * np.power(x_safe, self.n1 - 2.0)
            * np.power(one_minus_x, self.n2)
            - 2.0
            * self.n1
            * self.n2
            * np.power(x_safe, self.n1 - 1.0)
            * np.power(one_minus_x, self.n2 - 1.0)
            + self.n2
            * (self.n2 - 1.0)
            * np.power(x_safe, self.n1)
            * np.power(one_minus_x, self.n2 - 2.0)
        )

    def shape_first_derivative(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate the first derivative of the shape function.

        Math:
            S'(x) = sum_k a_k binom(n,k)
                    [k x^{k-1}(1-x)^{n-k} - (n-k)x^k(1-x)^{n-k-1}]

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: First derivative values with shape [N].
        """
        x = self._prepare_input(x)
        x_col = np.clip(x, self.eps, 1.0 - self.eps)[:, None]
        one_minus_x = np.clip(1.0 - x_col, self.eps, None)

        basis_derivative = (
            self.k * np.power(x_col, self.k - 1.0) * np.power(one_minus_x, self.n - self.k)
            - (self.n - self.k)
            * np.power(x_col, self.k)
            * np.power(one_minus_x, self.n - self.k - 1.0)
        )
        return basis_derivative @ (self.coefficients * self.binomial_weights)

    def shape_second_derivative(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate the second derivative of the shape function.

        Math:
            S''(x) = sum_k a_k binom(n,k) [
                     k(k-1)x^{k-2}(1-x)^{n-k}
                     -2k(n-k)x^{k-1}(1-x)^{n-k-1}
                     +(n-k)(n-k-1)x^k(1-x)^{n-k-2} ]

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative values with shape [N].
        """
        x = self._prepare_input(x)
        x_col = np.clip(x, self.eps, 1.0 - self.eps)[:, None]
        one_minus_x = np.clip(1.0 - x_col, self.eps, None)

        basis_second_derivative = (
            self.k
            * (self.k - 1.0)
            * np.power(x_col, self.k - 2.0)
            * np.power(one_minus_x, self.n - self.k)
            - 2.0
            * self.k
            * (self.n - self.k)
            * np.power(x_col, self.k - 1.0)
            * np.power(one_minus_x, self.n - self.k - 1.0)
            + (self.n - self.k)
            * (self.n - self.k - 1.0)
            * np.power(x_col, self.k)
            * np.power(one_minus_x, self.n - self.k - 2.0)
        )
        return basis_second_derivative @ (self.coefficients * self.binomial_weights)

    def first_deriv_at(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate dy/dx for the CST curve.

        Math:
            y'(x) = C'(x)S(x) + C(x)S'(x) + Delta y_te

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: First derivative dy/dx with shape [N].
        """
        x = self._prepare_input(x)
        return (
            self.class_first_derivative(x) * self.shape_function(x)
            + self.class_function(x) * self.shape_first_derivative(x)
            + self.trailing_edge_offset
        )

    def second_deriv_at(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate d2y/dx2 for the CST curve.

        Math:
            y''(x) = C''(x)S(x) + 2C'(x)S'(x) + C(x)S''(x)

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative d2y/dx2 with shape [N].
        """
        x = self._prepare_input(x)
        return (
            self.class_second_derivative(x) * self.shape_function(x)
            + 2.0 * self.class_first_derivative(x) * self.shape_first_derivative(x)
            + self.class_function(x) * self.shape_second_derivative(x)
        )

    class_first_deriv = class_first_derivative
    class_second_deriv = class_second_derivative
    shape_first_deriv = shape_first_derivative
    shape_second_deriv = shape_second_derivative

    dC = class_first_derivative
    d2C = class_second_derivative
    dS = shape_first_derivative
    d2S = shape_second_derivative

    first_derivative_at = first_deriv_at
    second_derivative_at = second_deriv_at


class KulfanModifiedCST(CSTCurve):
    """Represent a single Kulfan-modified CST curve.

    This class extends `CSTCurve` with Kulfan's leading-edge modification
    and writes its trailing-edge term as a thickness and a surface side:
    Delta y_te = s_te * t_te / 2 (`trailing_edge_offset`).

    Math:
        y_mod(x) = y_base(x)
                   + w_le * x * (1 - x)^{n + 0.5}
                   + s_te * t_te * x / 2

    Args:
        coefficients (np.ndarray): Base CST coefficients with shape [K].
        leading_edge_weight (float): Kulfan leading-edge weight w_le.
        trailing_edge_thickness (float): Trailing-edge thickness t_te (>= 0).
        surface_type (str | None): "upper" or "lower". If None, inferred.
        n1 (float): Leading-edge class exponent.
        n2 (float): Trailing-edge class exponent.

    Returns:
        None: Class is initialized in place.
    """

    def __init__(
        self,
        coefficients: np.ndarray,
        leading_edge_weight: float = 0.0,
        trailing_edge_thickness: float = 0.0,
        surface_type: str | None = None,
        n1: float = 0.5,
        n2: float = 1.0,
    ):
        """Initialize a Kulfan-modified single-surface CST curve.

        The sign of the trailing-edge linear modifier is determined from
        `surface_type`, where upper uses +1 and lower uses -1.

        Math:
            delta_le(x) = w_le * x * (1 - x)^{n + 0.5}
            delta_te(x) = s_te * t_te * x / 2

        Args:
            coefficients (np.ndarray): Base coefficients [K].
            leading_edge_weight (float): Leading-edge modifier weight.
            trailing_edge_thickness (float): Non-negative TE thickness.
            surface_type (str | None): "upper" or "lower".
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.

        Returns:
            None: Attributes are stored on the instance.
        """
        super().__init__(coefficients=coefficients, n1=n1, n2=n2)

        le = float(np.asarray(leading_edge_weight, dtype=float).reshape(-1)[0])
        te = float(np.asarray(trailing_edge_thickness, dtype=float).reshape(-1)[0])
        if te < 0.0:
            warning(
                "Trailing-edge thickness must be non-negative. Using absolute value."
            )
        self.leading_edge_weight = le
        self.trailing_edge_thickness = abs(te)

        # a first coefficient of zero (no nose term, e.g. the camber line of a
        # symmetric airfoil) fits either surface type
        inferred = self.infer_surface_type() if surface_type is None or self.coefficients[0] != 0.0 else None
        if surface_type is None:
            self.surface_type = inferred
        else:
            st = str(surface_type).lower()
            if st not in ("upper", "lower"):
                raise ValueError("surface_type must be 'upper' or 'lower'")
            if inferred is not None and st != inferred:
                raise ValueError(
                    f"Provided surface_type '{st}' does not match inferred type '{inferred}'"
                )
            self.surface_type = st

    def infer_surface_type(self) -> str:
        """Infer surface type from the first CST coefficient sign.

        Positive first coefficient corresponds to upper surfaces and negative to
        lower surfaces in this convention.

        Math:
            sign(a_0) > 0 -> upper
            sign(a_0) < 0 -> lower

        Args:
            None.

        Returns:
            str: Inferred surface type, either "upper" or "lower".
        """
        c0 = float(self.coefficients[0])
        if c0 > 0.0:
            return "upper"
        if c0 < 0.0:
            return "lower"
        raise ValueError(
            "Cannot infer surface_type from first coefficient when it is zero"
        )

    @property
    def te_sign(self) -> float:
        """Return signed TE multiplier for this surface.

        Math:
            s_te = +1 (upper), -1 (lower)

        Args:
            None.

        Returns:
            float: Signed TE multiplier.
        """
        return 1.0 if self.surface_type == "upper" else -1.0

    @property
    def trailing_edge_offset(self) -> float:
        """Return the ordinate of the curve at the trailing edge.

        Math:
            Delta y_te = s_te * t_te / 2

        Args:
            None.

        Returns:
            float: Trailing-edge ordinate Delta y_te.
        """
        return self.te_sign * self.trailing_edge_thickness / 2.0

    @property
    def parameters(self) -> np.ndarray:
        """Return Kulfan parameters as one vector.

        The output layout matches the single-surface convention:
        [coefficients..., leading_edge_weight, trailing_edge_thickness].

        Math:
            p = [a_0, ..., a_n, w_le, t_te]

        Args:
            None.

        Returns:
            np.ndarray: Parameter vector of shape [K + 2].
        """
        return np.concatenate(
            [
                self.coefficients,
                np.array([self.leading_edge_weight, self.trailing_edge_thickness]),
            ]
        )

    params = parameters

    def leading_edge_mod(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the Kulfan leading-edge modifier term.

        Math:
            delta_le(x) = w_le * x * (1 - x)^{n + 0.5}

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Leading-edge modifier values with shape [N].
        """
        x_vec = self._prepare_input(x)
        one_minus_x = np.clip(1.0 - x_vec, self.eps, None)
        return self.leading_edge_weight * x_vec * np.power(one_minus_x, self.degree + 0.5)

    def trailing_edge_mod(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the Kulfan trailing-edge modifier term.

        Math:
            delta_te(x) = s_te * t_te * x / 2

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Trailing-edge modifier values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return self.te_sign * self.trailing_edge_thickness * x_vec / 2.0

    def ordinate_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate modified Kulfan-CST ordinate values y_mod(x).

        Math:
            y_mod = y_cst + delta_le,  y_cst = C S + delta_te (`CSTCurve`)

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Modified ordinate values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return super().ordinate_at(x_vec) + self.leading_edge_mod(x_vec)

    def leading_edge_mod_first_derivative(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate d(delta_le)/dx.

        Math:
            d/dx delta_le = w_le * [
                (1 - x)^{n+0.5} - (n+0.5)x(1-x)^{n-0.5}
            ]

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: First derivative of LE modifier with shape [N].
        """
        x_vec = self._prepare_input(x)
        one_minus_x = np.clip(1.0 - x_vec, self.eps, None)
        exponent = self.degree + 0.5
        return self.leading_edge_weight * (
            np.power(one_minus_x, exponent)
            - exponent * x_vec * np.power(one_minus_x, exponent - 1.0)
        )

    def leading_edge_mod_second_derivative(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate d2(delta_le)/dx2.

        Math:
            d2/dx2 delta_le = w_le * [
                -2p(1-x)^{p-1} + p(p-1)x(1-x)^{p-2}
            ], p = n + 0.5

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative of LE modifier with shape [N].
        """
        x_vec = self._prepare_input(x)
        one_minus_x = np.clip(1.0 - x_vec, self.eps, None)
        exponent = self.degree + 0.5
        return self.leading_edge_weight * (
            -2.0 * exponent * np.power(one_minus_x, exponent - 1.0)
            + exponent
            * (exponent - 1.0)
            * x_vec
            * np.power(one_minus_x, exponent - 2.0)
        )

    def trailing_edge_mod_first_derivative(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate d(delta_te)/dx.

        Math:
            d/dx delta_te = s_te * t_te / 2

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: Constant first derivative values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return np.ones_like(x_vec) * self.te_sign * self.trailing_edge_thickness / 2.0

    def trailing_edge_mod_second_derivative(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate d2(delta_te)/dx2.

        The trailing-edge modifier is linear in x, so its second derivative is
        identically zero.

        Math:
            d2/dx2 delta_te = 0

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: Zero array with shape [N].
        """
        x_vec = self._prepare_input(x)
        return np.zeros_like(x_vec)

    dLE_mod = leading_edge_mod_first_derivative
    d2LE_mod = leading_edge_mod_second_derivative
    dTE_mod = trailing_edge_mod_first_derivative
    d2TE_mod = trailing_edge_mod_second_derivative

    def first_deriv_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate first derivative of the modified curve.

        Math:
            y'_mod = y'_cst + delta'_le,  y'_cst includes delta'_te (`CSTCurve`)

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: First derivative values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return super().first_deriv_at(x_vec) + self.leading_edge_mod_first_derivative(x_vec)

    def second_deriv_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate second derivative of the modified curve.

        Math:
            y''_mod = y''_base + delta''_le + delta''_te
            delta''_te = 0

        Args:
            x (np.ndarray | float): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative values with shape [N].
        """
        x_vec = self._prepare_input(x)
        return (
            super().second_deriv_at(x_vec)
            + self.leading_edge_mod_second_derivative(x_vec)
        )

    first_derivative_at = first_deriv_at
    second_derivative_at = second_deriv_at

    def consistent_surface_type(self) -> bool:
        """Check consistency between coefficient sign and surface label.

        Math:
            sign(a_0) > 0 iff surface_type == upper
            sign(a_0) < 0 iff surface_type == lower

        Args:
            None.

        Returns:
            bool: True when sign convention matches the stored surface type.
        """
        sign = np.sign(self.coefficients[0])
        return (sign > 0 and self.surface_type == "upper") or (
            sign < 0 and self.surface_type == "lower"
        )

    @classmethod
    def fit(
        cls,
        points: np.ndarray,
        n_coefficients: int = 8,
        trailing_edge_solution: str = "fit",
        surface_type: str | None = None,
        n1: float = 0.5,
        n2: float = 1.0,
        rcond: float | None = None,
    ) -> "KulfanModifiedCST":
        """Fit a single Kulfan-modified CST curve to point data.

        This solves a linear least-squares system for coefficients and Kulfan
        modifiers. Two trailing-edge strategies are supported:
        - "fit": solve signed TE term in the linear system.
        - "data": infer signed TE from the endpoint and solve remaining terms.

        Math:
            y \approx M(theta) where
            theta = [a_0..a_n, w_le, t_te] (fit)
            theta = [a_0..a_n, w_le] with known t_te (data)

        Args:
            points (np.ndarray): Coordinates with shape [N, 2].
            n_coefficients (int): Number of CST coefficients K.
            trailing_edge_solution (str): "fit" or "data".
            surface_type (str | None): Optional forced surface label.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            rcond (float | None): Least-squares cutoff.

        Returns:
            KulfanModifiedCST: Fitted modified CST curve instance.
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points must have shape [N, 2]")
        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError("trailing_edge_solution must be 'fit' or 'data'")

        n_unknowns = n_coefficients + (2 if trailing_edge_solution == "fit" else 1)
        if pts.shape[0] < n_unknowns:
            raise ValueError(
                f"Need at least {n_unknowns} points to fit this model, got {pts.shape[0]}"
            )

        x_vals = pts[:, 0]
        y_vals = pts[:, 1]
        if np.any(x_vals < 0.0) or np.any(x_vals > 1.0):
            raise ValueError("x coordinates must lie within [0, 1]")

        eps = np.finfo(float).eps
        x = np.clip(x_vals, eps, 1.0 - eps)
        n = int(n_coefficients - 1)
        k = np.arange(n_coefficients, dtype=float)
        binom = comb(n, k)

        Cx = np.power(x, n1) * np.power(1.0 - x, n2)
        Bx = np.power(x[:, None], k) * np.power(1.0 - x[:, None], n - k)
        Mx = Cx[:, None] * Bx * binom
        le_mod = x * np.power(1.0 - x, n + 0.5)

        if trailing_edge_solution == "fit":
            te_mod = x / 2.0
            M = np.column_stack([Mx, le_mod, te_mod])
            solution, *_ = np.linalg.lstsq(M, y_vals, rcond=rcond)
            coeffs = solution[:n_coefficients]
            le_weight = float(solution[-2])
            te_signed = float(solution[-1])
        else:
            te_signed = float(2.0 * y_vals[-1])
            y_target = y_vals - (x / 2.0) * te_signed
            M = np.column_stack([Mx, le_mod])
            solution, *_ = np.linalg.lstsq(M, y_target, rcond=rcond)
            coeffs = solution[:n_coefficients]
            le_weight = float(solution[-1])

        te_thickness = abs(te_signed)

        if abs(te_signed) > eps:
            inferred_surface = "upper" if te_signed > 0 else "lower"
        elif coeffs[0] > 0:
            inferred_surface = "upper"
        elif coeffs[0] < 0:
            inferred_surface = "lower"
        elif surface_type is not None:
            inferred_surface = str(surface_type).lower()
        else:
            raise ValueError(
                "Cannot infer surface_type from points. Pass surface_type explicitly."
            )

        if surface_type is not None and str(surface_type).lower() != inferred_surface:
            raise ValueError(
                "Provided surface_type conflicts with inferred surface orientation"
            )

        curve = cls(
            coefficients=coeffs,
            leading_edge_weight=le_weight,
            trailing_edge_thickness=te_thickness,
            surface_type=inferred_surface,
            n1=n1,
            n2=n2,
        )
        curve._fitted_points = pts.copy()
        return curve


class PARSECCurve(ExplicitCurve):
    """Represent a single PARSEC surface curve with NumPy.

    PARSEC describes each airfoil surface by a polynomial in half-integer
    powers of x. Its six coefficients map one-to-one onto six geometric
    parameters of the surface: leading-edge radius, crest location, crest
    curvature, trailing-edge ordinate and trailing-edge slope. The curve stores
    the coefficients, which keeps evaluation and least-squares fitting linear;
    the parameters are derived from them. The torch version is
    `numfoil.torch.curve.PARSECCurve` (same polynomial and parameters).

    The powers are n/2 (1/2, 1, ..., 3), a variant of Sobieczky's original
    n - 1/2 (1/2, 3/2, ..., 11/2). Both have the x^{1/2} term for the round
    nose and the same six parameters, but they give different shapes between
    those conditions: fitted to 200 UIUC airfoils, the n/2 powers are 2.5
    times more accurate (median RMS 4.7e-4 against 1.4e-3 chord).

    Math:
        y(x) = a_1 x^{1/2} + a_2 x + a_3 x^{3/2} + a_4 x^2 + a_5 x^{5/2} + a_6 x^3
        r_le = a_1^2 / 2
        x_z: y'(x_z) = 0,  y_z = y(x_z),  k_z = y''(x_z)
        y_te = y(1),  dy_te = y'(1)

    Args:
        coefficients (np.ndarray): Polynomial coefficients a_1..a_6, shape [6].
            The sign of a_1 sets the surface type (+ upper, - lower).
    """

    def __init__(self, coefficients: np.ndarray):
        """Initialize a single PARSEC surface curve from its coefficients.

        Math:
            p = [1/2, 1, 3/2, 2, 5/2, 3]  (exponents of x)

        Args:
            coefficients (np.ndarray): Polynomial coefficients with shape [6].

        Returns:
            None: Attributes are stored on the instance.
        """
        coeffs = np.asarray(coefficients, dtype=float).reshape(-1)
        if coeffs.size != 6:
            raise ValueError("PARSEC curves have exactly 6 coefficients")

        self.coefficients = coeffs
        self.exponents = np.arange(1, 7, dtype=float) / 2.0
        self.eps = np.finfo(float).eps

    @classmethod
    def from_parameters(
        cls,
        r_le: float,
        x_z: float,
        y_z: float,
        k_z: float,
        y_te: float,
        dy_te: float,
        surface_type: Literal["upper", "lower"],
    ) -> "PARSECCurve":
        """Build a PARSEC surface curve from its six geometric parameters.

        The leading-edge radius fixes a_1; the other five conditions give a
        linear 5x5 system for a_2..a_6 (NumPy version of
        `numfoil.torch.curve.PARSECCurve.from_parameters`).

        Math:
            a_1 = s * sqrt(2 r_le),  s = +1 (upper), -1 (lower)
            y(1) = y_te,  y'(1) = dy_te
            y(x_z) = y_z,  y'(x_z) = 0,  y''(x_z) = k_z

        Args:
            r_le (float): Leading-edge radius.
            x_z (float): Chordwise location of the crest.
            y_z (float): Ordinate of the crest.
            k_z (float): Second derivative y'' at the crest.
            y_te (float): Trailing-edge ordinate.
            dy_te (float): Trailing-edge slope dy/dx.
            surface_type (Literal["upper", "lower"]): Surface the curve
                describes; sets the sign of a_1.

        Returns:
            PARSECCurve: Curve with the matching coefficients.
        """
        eps = np.finfo(float).eps
        x_z = float(np.clip(x_z, eps, 1.0 - eps))
        sign = 1.0 if surface_type == "upper" else -1.0
        a1 = sign * np.sqrt(2.0 * abs(r_le))

        sqrt_xz = np.sqrt(x_z)
        A = np.array([
            [1.0, 1.0, 1.0, 1.0, 1.0],                                       # y(1)
            [1.0, 1.5, 2.0, 2.5, 3.0],                                       # y'(1)
            [x_z, x_z * sqrt_xz, x_z**2, x_z**2 * sqrt_xz, x_z**3],          # y(x_z)
            [1.0, 1.5 * sqrt_xz, 2.0 * x_z, 2.5 * x_z * sqrt_xz, 3.0 * x_z**2],  # y'(x_z)
            [0.0, 0.75 / sqrt_xz, 2.0, 3.75 * sqrt_xz, 6.0 * x_z],           # y''(x_z)
        ])
        b = np.array([
            y_te - a1,
            dy_te - 0.5 * a1,
            y_z - a1 * sqrt_xz,
            -0.5 * a1 / sqrt_xz,
            k_z + 0.25 * a1 / (x_z * sqrt_xz),
        ])
        return cls(np.concatenate([[a1], np.linalg.solve(A, b)]))

    @classmethod
    def basis(cls, x: np.ndarray | float) -> np.ndarray:
        """Return the PARSEC basis matrix x^p for the six exponents.

        A classmethod, so the same matrix serves evaluation and the linear
        least-squares fit in `PARSECAirfoil.fit`.

        Math:
            M_ij = x_i^{p_j},  p = [1/2, 1, 3/2, 2, 5/2, 3]

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Basis matrix with shape [N, 6].
        """
        x = cls._prepare_input(x)
        return np.power(x[:, None], np.arange(1, 7, dtype=float) / 2.0)

    def ordinate_at(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate ordinate values y(x) as a 1D array.

        Math:
            y(x) = sum_j a_j x^{p_j}

        Args:
            x (np.ndarray | float): Chordwise location(s) in [0, 1].

        Returns:
            np.ndarray: Ordinate values with shape [N].
        """
        return self.basis(x) @ self.coefficients

    def first_deriv_at(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate dy/dx for the PARSEC curve.

        Singular at x = 0 (the x^{1/2} term), as for any round-nosed airfoil.

        Math:
            y'(x) = sum_j a_j p_j x^{p_j - 1}

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: First derivative dy/dx with shape [N].
        """
        x = self._prepare_input(x)
        return np.power(x[:, None], self.exponents - 1.0) @ (self.coefficients * self.exponents)

    def second_deriv_at(self, x: float | np.ndarray) -> np.ndarray:
        """Evaluate d2y/dx2 for the PARSEC curve.

        Math:
            y''(x) = sum_j a_j p_j (p_j - 1) x^{p_j - 2}

        Args:
            x (float | np.ndarray): Chordwise location(s).

        Returns:
            np.ndarray: Second derivative d2y/dx2 with shape [N].
        """
        x = self._prepare_input(x)
        return np.power(x[:, None], self.exponents - 2.0) @ (
            self.coefficients * self.exponents * (self.exponents - 1.0)
        )

    @property
    def surface_type(self) -> str:
        """Return the surface type from the sign of a_1 (the nose direction).

        Math:
            a_1 >= 0 -> "upper",  a_1 < 0 -> "lower"

        Args:
            None.

        Returns:
            str: "upper" or "lower".
        """
        return "upper" if self.coefficients[0] >= 0.0 else "lower"

    @property
    def leading_edge_radius(self) -> float:
        """Return the leading-edge radius.

        Math:
            r_le = a_1^2 / 2

        Args:
            None.

        Returns:
            float: Leading-edge radius.
        """
        return float(0.5 * self.coefficients[0] ** 2)

    @cached_property
    def crest(self) -> Point2D:
        """Return the crest: maximum of an upper, minimum of a lower surface.

        Found by bounded scalar minimization of -y (upper) or y (lower) on
        x in (0, 1); at the crest y'(x_z) = 0.

        Math:
            x_z = argmax_x s * y(x),  y_z = y(x_z)

        Args:
            None.

        Returns:
            Point2D: Crest point [x_z, y_z] with shape [1, 2].
        """
        sign = 1.0 if self.surface_type == "upper" else -1.0
        result = opt.minimize_scalar(
            lambda x: -sign * self.ordinate_at(x)[0],
            bounds=(self.eps, 1.0 - self.eps),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not result.success:
            raise RuntimeError(f"Failed to find the PARSEC crest: {result.message}")
        return self.evaluate_at(result.x)

    @property
    def crest_curvature(self) -> float:
        """Return the second derivative at the crest (PARSEC's k_z).

        At the crest y' = 0, so y'' equals the curvature there.

        Math:
            k_z = y''(x_z)

        Args:
            None.

        Returns:
            float: Second derivative y'' at the crest.
        """
        return float(self.second_deriv_at(self.crest[0, 0])[0])

    @property
    def parameters(self) -> np.ndarray:
        """Return the six PARSEC parameters of this surface.

        Same order as `numfoil.torch.curve.PARSECCurve.parameters`.

        Math:
            p = [r_le, x_z, y_z, k_z, y_te, dy_te]

        Args:
            None.

        Returns:
            np.ndarray: Parameter vector with shape [6].
        """
        return np.array([
            self.leading_edge_radius,
            self.crest[0, 0],
            self.crest[0, 1],
            self.crest_curvature,
            float(self.ordinate_at(1.0)[0]),
            float(self.first_deriv_at(1.0)[0]),
        ])

    first_derivative_at = first_deriv_at
    second_derivative_at = second_deriv_at


class CSTAirfoilSurface:
    """Wrap upper and lower explicit curves as one perimeter-parameterized surface.

    This adapter keeps compatibility with older APIs that expect a single
    parametric airfoil curve while the underlying representation uses two
    single-valued functions y_u(x) and y_l(x). Any `ExplicitCurve` works (CST,
    Kulfan, PARSEC); coefficient arrays are read as plain CST coefficients.

    Math:
        x(u) = |1 - 2u|, u in [0, 1]
        y(u) = y_u(x(u)) for u <= 0.5, else y_l(x(u))

    Args:
        upper_surface (ExplicitCurve | np.ndarray): Upper curve or its CST
            coefficients.
        lower_surface (ExplicitCurve | np.ndarray): Lower curve or its CST
            coefficients.

    Returns:
        None: Class is initialized in place.
    """

    def __init__(
        self,
        upper_surface: ExplicitCurve | np.ndarray,
        lower_surface: ExplicitCurve | np.ndarray,
    ):
        """Initialize a perimeter wrapper around upper/lower explicit curves.

        If coefficient arrays are provided, they are converted to `CSTCurve`
        instances with default class exponents.

        Math:
            upper_part = CSTCurve(upper_surface) if needed
            lower_part = CSTCurve(lower_surface) if needed

        Args:
            upper_surface (ExplicitCurve | np.ndarray): Upper curve or CST
                coefficients.
            lower_surface (ExplicitCurve | np.ndarray): Lower curve or CST
                coefficients.

        Returns:
            None: Attributes are stored on the instance.
        """
        self.upper_part = (
            upper_surface
            if isinstance(upper_surface, ExplicitCurve)
            else CSTCurve(upper_surface)
        )
        self.lower_part = (
            lower_surface
            if isinstance(lower_surface, ExplicitCurve)
            else CSTCurve(lower_surface)
        )

    @classmethod
    def fit(cls, data: np.ndarray, num_coefficients: int = 6, n1: float = 0.5, n2: float = 1.0):
        """Fit upper and lower CST curves from full Selig-style coordinates.

        The method finds the leading-edge split index from the minimum x value,
        then fits each branch independently with shared class exponents.

        Math:
            upper = fit(data[:le+1][::-1])
            lower = fit(data[le:])

        Args:
            data (np.ndarray): Airfoil coordinates with shape [N, 2].
            num_coefficients (int): Number of coefficients per side.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.

        Returns:
            CSTAirfoilSurface: Wrapper containing fitted upper/lower curves.
        """
        pts = np.asarray(data, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("data must have shape [N, 2]")

        switch_idx = int(np.argmin(pts[:, 0]))
        if switch_idx <= 0 or switch_idx >= len(pts) - 1:
            raise ValueError("Could not locate a valid leading-edge split index")

        upper = CSTCurve.fit(pts[: switch_idx + 1][::-1], num_coefficients, n1, n2)
        lower = CSTCurve.fit(pts[switch_idx:], num_coefficients, n1, n2)

        return cls(upper, lower)

    @cached_property
    def coefficients(self) -> np.ndarray:
        """Return concatenated upper and lower coefficient vectors.

        Math:
            c = [c_upper, c_lower]

        Args:
            None.

        Returns:
            np.ndarray: Concatenated coefficients with shape [K_u + K_l].
        """
        return np.concatenate([
            self.upper_part.coefficients, self.lower_part.coefficients
        ])


    def x(self, u):
        """Map perimeter parameter u to chord coordinate x.

        This symmetric mapping moves from trailing edge to leading edge and back
        to trailing edge.

        Math:
            x(u) = |1 - 2u|

        Args:
            u (float | np.ndarray): Perimeter parameter(s) in [0, 1].

        Returns:
            float | np.ndarray: Mapped chord coordinate(s) in [0, 1].
        """
        return np.abs(1 - 2 * u)

    def evaluate_at(self, u):
        """Evaluate perimeter parameter u into explicit [x, y] coordinates.

        The branch selection is piecewise: upper branch for u <= 0.5 and lower
        branch for u >= 0.5.

        Math:
            p(u) = [x(u), y_u(x(u))] if u <= 0.5
                 = [x(u), y_l(x(u))] if u >= 0.5

        Args:
            u (float | np.ndarray): Perimeter parameter(s) in [0, 1].

        Returns:
            Point2D: Evaluated points with shape [N, 2] or [1, 2].
        """
        if np.any(u < 0.0) or np.any(u > 1.0):
            raise ValueError("Parameter u must be in [0,1].")

        x = self.x(u)
        if np.array(x).ndim == 0:
            if u <= 0.5:
                y = self.upper_part.evaluate_at(x)[0, 1]
            else:
                y = self.lower_part.evaluate_at(x)[0, 1]
        else:
            y = np.zeros_like(x)
            if np.any(u <= 0.5):
                y[u <= 0.5] = self.upper_part.evaluate_at(x[u <= 0.5])[:, 1]
            if np.any(u >= 0.5):
                y[u >= 0.5] = self.lower_part.evaluate_at(x[u >= 0.5])[:, 1]
        return np.array([x, y]).T.view(Point2D)

    def __call__(self, u):
        """Alias to evaluate points at perimeter parameter u.

        Math:
            __call__(u) == evaluate_at(u)

        Args:
            u (float | np.ndarray): Perimeter parameter(s).

        Returns:
            Point2D: Evaluated coordinates.
        """
        return self.evaluate_at(u)

