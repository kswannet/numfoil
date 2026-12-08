import numpy as np
import matplotlib.pyplot as plt
import re

import scipy.interpolate as si
import scipy.optimize as opt
import scipy.integrate as spi

from functools import cached_property
from typing import Union, Tuple, Optional, Literal
from abc import ABCMeta, abstractmethod, ABC
from  warnings import warn as warning

from numfoil.data.datafile import AirfoilDataFile
from numfoil.data.normalization import AirfoilNormalizer
from numfoil.util import cosine_spacing, chebyshev_nodes, ensure_1d_vector, selig
from numfoil.geometry.fitting import equality_constrained_lstsq
from numfoil.geometry.spline import (
    Curve,
    ParametricCurve,
    ExplicitCurve,
    BSpline2D,
    Bezier,
    CSTCurve, KulfanModifiedCST, CSTAirfoilSurface,
    PARSECCurve,
)
from .geom2d import (
    GeometricMoments2D,
    Point2D,
    Vector2D,
    normalize_2d,
    rotate_2d_90ccw,
)


from scipy.special import comb

AIRFOIL_REPR_REGEX = re.compile(r"[.]([A-Z])\w+")
EPS = 1e-12


class AirfoilBase(ABC):
    """Abstract Base Class definition of an :py:class:`Airfoil`.

    An airfoil consists of two parts:

    - ``surface_curve``: one normalized B-spline through the airfoil data (see
      ``AirfoilNormalizer.normalized_bspline``). It is used to normalize the
      data and keeps the input points (``surface_curve.points``). Airfoils that
      are not made from data, e.g. from parameters, have none.
    - ``upper_surface`` and ``lower_surface``: the curves of the
      parameterization (B-spline, Kulfan/CST, Bezier or PARSEC), both running
      from the leading edge (curve parameter 0) to the trailing edge (1).

    All geometry (surface ordinates, thickness, camber, crests, leading- and
    trailing-edge quantities, points, plotting) is defined here, on top of the
    two surface curves, and works for every parameterization: parametric
    curves (``ParametricCurve``, parameter u) and explicit curves y(x)
    (``ExplicitCurve``) share the same evaluation and derivative interface.
    What differs per parameterization is how the curves are obtained from
    data, `fit`, and the parameter-based constructors of each subclass.
    Points are returned as ``(x, value)`` and angles in radians.
    """

    def __init__(
        self,
        upper_surface: Curve,
        lower_surface: Curve,
        surface_curve: Optional[BSpline2D] = None,
        name: str = "",
        description: str = "",
    ):
        """Initialize an airfoil from its upper and lower surface curves.

        Args:
            upper_surface (Curve):
                Upper surface curve of the parameterization, running from the
                leading edge (curve parameter 0) to the trailing edge (1).
            lower_surface (Curve):
                Lower surface curve of the parameterization, same direction.
            surface_curve (BSpline2D, optional):
                Normalized B-spline through the airfoil data, keeping the input
                points. None for airfoils that were not made from data.
                Defaults to None.
            name (str):
                Short airfoil label, usually the filename.
            description (str):
                Full name of the airfoil, usually the file header.

        Returns:
            None: Attributes are stored on the instance.
        """
        self._upper_surface = upper_surface
        self._lower_surface = lower_surface
        self.surface_curve = surface_curve
        # the shortened name of the airfoil, usually the filename
        self.name = name
        # the full name of the airfoil, usually from the file header
        self.description = name if description is None else description.replace(' AIRFOIL', '')
        # the raw input points, set when the airfoil is made from data
        self.data_points = None

    @classmethod
    def from_file(
        cls,
        filepath: str,
        normalize: bool = True,
        **fit_kwargs,
    ) -> "AirfoilBase":
        """Returns an airfoil of the calling class from a data file.

        Reads the coordinates with `AirfoilDataFile` and passes them to
        `from_coordinate_array`, with the filename as name and the header as
        description.

        Args:
            filepath (str): path to the data file.
            normalize (bool): Whether to normalize the points before fitting.
                Defaults to True. Please, don't change it.
            **fit_kwargs: Additional arguments for the fitting method of the
                parameterization (see the `fit` method of the class).

        Returns:
            AirfoilBase: Airfoil object initialized with data from file.
        """
        datafile = AirfoilDataFile(filepath)
        return cls.from_coordinate_array(
            datafile.points,
            name=datafile.filename,
            description=datafile.header,
            normalize=normalize,
            **fit_kwargs,
        )

    @classmethod
    def from_coordinate_array(
        cls,
        points: np.ndarray,
        name: str = "",
        description: str = "",
        normalize: bool = True,
        n_points: int = 100,
        **fit_kwargs,
    ) -> "AirfoilBase":
        """Creates an airfoil of the calling class from an array of points.

        Every parameterization goes through the same steps:

        1. The points are turned into the normalized B-spline surface curve
           (``BsplineAirfoil.from_coordinate_array``, which uses
           ``AirfoilNormalizer.normalized_bspline``).
        2. Its upper and lower surfaces are sampled at ``n_points``
           cosine-spaced x, rounded to 1e-6. These are the same samples GADes
           ``KulfanAirfoilDataset`` fits the training data to.
        3. The parameterization is fitted to these samples (`fit`).
        4. The B-spline surface curve and the input points are kept on the
           airfoil (``surface_curve``, ``data_points``).

        ``BsplineAirfoil`` overrides this method: its parameterization is the
        B-spline surface curve itself.

        Args:
            points (np.ndarray):
                Array of airfoil coordinate points, shape (n, 2), Selig format.
            name (str):
                Name of the airfoil.
            description (str):
                Description of the airfoil. (Any additional text)
            normalize (bool):
                Whether to normalize the points before fitting.
                Defaults to True. Keep it True, please.
            n_points (int):
                Number of cosine-spaced samples per surface for the fit.
                Defaults to 100.
            **fit_kwargs:
                Additional arguments for the fitting method of the
                parameterization (see the `fit` method of the class).

        Returns:
            AirfoilBase: Airfoil object fitted to the input points.
        """
        bspline_airfoil = BsplineAirfoil.from_coordinate_array(
            points, name=name, description=description, normalize=normalize,
        )
        x = cosine_spacing(0, 1, num=n_points)
        airfoil = cls.fit(
            upper_points=np.column_stack([x, bspline_airfoil.upper_surface_at(x)]).round(6),
            lower_points=np.column_stack([x, bspline_airfoil.lower_surface_at(x)]).round(6),
            name=bspline_airfoil.name,
            description=bspline_airfoil.description,
            **fit_kwargs,
        )
        airfoil.surface_curve = bspline_airfoil.surface_curve
        airfoil.data_points = np.asarray(points)
        return airfoil

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        name: str = "",
        description: str = "",
        **kwargs,
    ) -> "AirfoilBase":
        """Fits the parameterization to upper and lower surface points.

        This is the part that differs per parameterization; every subclass
        implements it with its own options.

        Args:
            upper_points (np.ndarray): Upper surface points [N_u, 2], from the
                leading edge to the trailing edge, normalized chord.
            lower_points (np.ndarray): Lower surface points [N_l, 2], same
                direction.
            name (str): Short airfoil label.
            description (str): Optional long description.
            **kwargs: Options of the parameterization's fit.

        Returns:
            AirfoilBase: Fitted airfoil object.
        """
        raise NotImplementedError

    @property
    def surface(self):
        """Returns a parametric surface curve representing the entire airfoil.

        Only defined by parameterizations that have one (B-spline: the surface
        curve itself; Kulfan and PARSEC: a perimeter wrapper around the two
        explicit curves). All geometry here uses the upper and lower surface
        curves instead.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no single surface curve, "
            "use upper_surface and lower_surface."
        )

    @property
    def upper_surface(self) -> Curve:
        """Returns the upper surface curve of the parameterization."""
        return self._upper_surface

    @property
    def lower_surface(self) -> Curve:
        """Returns the lower surface curve of the parameterization."""
        return self._lower_surface

    @cached_property
    def camber_line(self) -> ParametricCurve:
        """Returns the curve object for the camber line of the airfoil.

        The camber line is a B-spline through the midpoints of the upper and
        lower surface at 200 cosine-spaced x. This is the fallback for
        parameterizations without an exact camber curve (B-spline, Bezier with
        free control-point x); CST, Kulfan, PARSEC and Bezier with shared
        control-point x override it with the exact curve of their own family.

        Returns:
            ParametricCurve : The camber line object of the airfoil.
        """
        x = cosine_spacing(0, 1, 200)
        y_upper = self.upper_surface_at(x)
        y_lower = self.lower_surface_at(x)
        y_camber = 0.5 * (y_upper + y_lower)
        return BSpline2D(
            np.column_stack([x, y_camber])
        )

    @cached_property
    def thickness_distribution(self) -> ParametricCurve:
        """Returns the thickness distribution of the airfoil.

        The thickness distribution is a B-spline through the distance between
        the upper and lower surface at 200 cosine-spaced x. This is the
        fallback for parameterizations without an exact thickness curve
        (B-spline, Bezier with free control-point x); CST, Kulfan, PARSEC and
        Bezier with shared control-point x override it with the exact curve of
        their own family.

        Returns:
            ParametricCurve : The thickness distribution object of the airfoil.
        """
        x = cosine_spacing(0, 1, 200)
        y_upper = self.upper_surface_at(x)
        y_lower = self.lower_surface_at(x)
        thickness = (y_upper - y_lower)
        return BSpline2D(
            np.column_stack([x, thickness])
        )

    @property
    def cambered(self) -> bool:
        """Returns if the current :py:class:`Airfoil` is cambered."""
        raise NotImplementedError

    @cached_property
    def upper_surface_at(self) -> si.PchipInterpolator | ExplicitCurve:
        """Interpolator for upper surface spline.
        Returns upper airfoil ordinates at ``x``.

        An explicit upper surface curve (y(x), e.g. Kulfan or PARSEC) is
        returned itself, it evaluates the ordinates exactly. For a parametric
        curve (B-spline, Bezier), the ordinates are interpolated between 200
        points on the curve.

        Usage:
            `obj.upper_surface_at(x: Union[float, np.ndarray]) -> np.ndarray`

        Args:
            x (float, np.ndarray): Chord-line fraction (0 = LE, 1 = TE)

        Returns:
            interpolator results: upper surface y ordinate at x.
        """
        if isinstance(self.upper_surface, ExplicitCurve):
            return self.upper_surface
        points = self.upper_surface.evaluate_at(
            cosine_spacing(0, 1, num=200)
        )
        if not np.all(np.diff(points[:, 0]) > 0):
            warning(
                "Upper surface x-coordinates are not strictly increasing, "
                "interpolator may be inaccurate. "
                "This is likely due to surface splines exceeding range x=[0,1], "
                "Use normalize Bspline airfoil to avoid this."
            )
        # filter out all points with non-increasing x-coordinates
        # this prevents a lot of headaches
        x, y = points[points[:, 0] == np.maximum.accumulate(points[:, 0])].T
        assert np.all(np.diff(x) > 0)
        return si.PchipInterpolator(x, y, extrapolate=True)

    @cached_property
    def lower_surface_at(self) -> si.PchipInterpolator | ExplicitCurve:
        """Callable interpolator for lower surface spline.
        Returns lower airfoil ordinates at ``x``.

        An explicit lower surface curve (y(x), e.g. Kulfan or PARSEC) is
        returned itself, it evaluates the ordinates exactly. For a parametric
        curve (B-spline, Bezier), the ordinates are interpolated between 200
        points on the curve.

        Usage:
            `obj.lower_surface_at(x: Union[float, np.ndarray]) -> np.ndarray`

        Args:
            x (float, np.ndarray): Chord-line fraction (0 = LE, 1 = TE)

        Returns:
            float, np.ndarray: lower surface y ordinate at x. (interpolator results)
        """
        if isinstance(self.lower_surface, ExplicitCurve):
            return self.lower_surface
        points = self.lower_surface.evaluate_at(
            cosine_spacing(0, 1, num=200)
        )
        if not np.all(np.diff(points[:, 0]) > 0):
            warning(
                "Lower surface x-coordinates are not strictly increasing. "
                "Interpolator may be inaccurate."
            )
        x, y = points[points[:, 0] == np.maximum.accumulate(points[:, 0])].T
        assert np.all(np.diff(x) > 0)
        return si.PchipInterpolator(x, y, extrapolate=True)

    @cached_property
    def camber_line_at(self) -> si.PchipInterpolator | ExplicitCurve:
        """Callable interpolator for the camber line.
        Returns camber line ordinates at ``x``.

        An explicit camber curve (y(x): CST, Kulfan, PARSEC) is returned
        itself, it evaluates the ordinates exactly. For a parametric curve
        (B-spline, Bezier) the ordinates are interpolated between 200 points
        on the curve, as for the surfaces (`upper_surface_at`).

        Usage:
            `obj.camber_line_at(x: Union[float, np.ndarray]) -> np.ndarray`

        Args:
            x (float, np.ndarray): Chord-line fraction (0 = LE, 1 = TE)

        Returns:
            float, np.ndarray: camber line y ordinate at x. (interpolator results)
        """
        if isinstance(self.camber_line, ExplicitCurve):
            return self.camber_line
        points = self.camber_line.evaluate_at(
            cosine_spacing(0, 1, num=200)  # formerly 100 points
        )
        x, y = points[points[:, 0] == np.maximum.accumulate(points[:, 0])].T
        assert np.all(np.diff(x) > 0)
        return si.PchipInterpolator(x, y, extrapolate=True)

    def camber_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Simply a pointer to the camber_line_at.
        Returns the camber at specified x locations.

        Args:
            x (float, np.ndarray): Chord-line fraction (0 = LE, 1 = TE)

        Returns:
            float, np.ndarray: camber value at x.
        """
        return self.camber_line_at(x)

    def thickness_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Calculates the thickness at specified x locations.

        Args:
            x (float, np.ndarray): Chord-line fraction (0 = LE, 1 = TE)

        Returns:
            float, np.ndarray: thickness value at x.
        """
        y_upper = self.upper_surface_at(x)
        y_lower = self.lower_surface_at(x)
        return y_upper - y_lower

    @cached_property
    def max_thickness(self) -> Tuple[float, float]:
        """Finds and returns the location and value of maximum thickness.
        Uses optimization for exact solution, stored as a cached property so it
        only needs to run once.

        Returns:
            Tuple[float, float]: (x location, thickness value)
        """
        # result = opt.minimize(
        #     lambda x: -self.thickness_at(x), 0.5, bounds=[(0, 1)]
        # )
        # if not result.success:
        #     raise RuntimeError("Failed to find maximum thickness.")
        # return result.x[0], -result.fun
        result = opt.minimize(
            lambda u:
                -self.thickness_distribution.evaluate_at(u)[0][1],
                0.5,
                bounds=[(0, 1)]
        )
        if not result.success:
            print(result)
            raise RuntimeError("Failed to find upper crest.")
        # [x, t]; reshape: an explicit curve gives the point as [1, 2]
        return self.thickness_distribution.evaluate_at(result.x[0]).reshape(-1)

    @cached_property
    def max_camber(self) -> Tuple[float, float]:
        """Finds the location and value of maximum camber."""
        # result = opt.minimize(lambda x: -self.camber_at(x), 0.5, bounds=[(0, 1)])
        # if result.success:
        #     return result.x[0], -result.fun
        # else:
        #     raise RuntimeError("Failed to find maximum camber.")
        result = opt.minimize(
            lambda u: -abs(self.camber_line.evaluate_at(u)[0][1]), 0.5, bounds=[(0, 1)]
        )
        if not result.success:
            print(result)
            # raise RuntimeError("Failed to find max camber.")
            warning("Failed to find max camber.")
        # [x, c]; reshape: an explicit curve gives the point as [1, 2]
        return self.camber_line.evaluate_at(result.x[0]).reshape(-1)

    @cached_property
    def area(self) -> float:
        """Calculates the approximate area of the airfoil.
        For a more accurate solution, call the area property of `geometric_moments`.
        """
        x = cosine_spacing(0, 1, num=1000)
        t = self.thickness_at(x)
        return np.trapezoid(t, x)
        # return spi.simpson(t, x)

    @cached_property
    def geometric_moments(self) -> GeometricMoments2D:
        """Cached geometric moments computed from the closed airfoil contour.

        Returns:
            GeometricMoments2D: Reusable moment container for area descriptors.
        """
        return GeometricMoments2D.from_polygon(self.points, max_total_order=4)

    @cached_property
    def leading_edge_radius(self) -> float:
        """Returns the leading edge radius of the airfoil.

        The inverse of the mean nose curvature of the upper and lower surface,
        from their exact nose radii (`Curve.leading_edge_radius`: closed form
        for CST, Kulfan and PARSEC, the curvature at u = 0 for B-spline and
        Bezier). When both surfaces have the same nose radius (PARSEC) this is
        that radius. When they differ, as in most CST, Kulfan, Bezier and
        B-spline fits, the curvature jumps at the nose and this is the
        harmonic mean of the two; they are ``upper_surface.leading_edge_radius``
        and ``lower_surface.leading_edge_radius``.

        (Formerly estimated from the curvature at curve parameter 1e-8, which
        for a round explicit nose is off by up to ~3e-4.)

        Math:
            r_le = 1 / (0.5 * (1 / r_u + 1 / r_l))

        Returns:
            float: Leading edge radius (inf for zero curvature).
        """
        kappa = 0.5 * sum(
            1.0 / curve.leading_edge_radius if curve.leading_edge_radius > 0 else np.inf
            for curve in (self.upper_surface, self.lower_surface)
        )
        return np.inf if kappa < EPS else 1.0 / kappa

    @cached_property
    def upper_crest(self) -> Point2D:
        """Returns the upper crest of the airfoil, the highest point of the
        upper surface.

        Returns:
            Point2D: Crest point [x, y].
        """
        result = opt.minimize(
            lambda u: -self.upper_surface.evaluate_at(u)[0][1], 0.5, bounds=[(0, 1)]
        )
        if not result.success:
            print(result)
            raise RuntimeError("Failed to find upper crest.")
        return self.upper_surface.evaluate_at(result.x[0]).reshape(-1)

    @cached_property
    def lower_crest(self) -> Point2D:
        """Returns the lower crest of the airfoil, the lowest point of the
        lower surface.

        Returns:
            Point2D: Crest point [x, y].
        """
        result = opt.minimize(
            lambda u: self.lower_surface.evaluate_at(u)[0][1], 0.5, bounds=[(0, 1)]
        )
        if not result.success:
            print(result)
            raise RuntimeError("Failed to find lower crest.")
        return self.lower_surface.evaluate_at(result.x[0]).reshape(-1)

    @cached_property
    def upper_crest_curvature(self) -> float:
        """Returns the curvature of the upper surface at its crest.

        The curvature is evaluated at the curve parameter of the crest
        (``find_u``: u for parametric curves, x for explicit curves).

        Returns:
            float: Curvature at the upper crest.
        """
        u_crest = self.upper_surface.find_u(self.upper_crest)
        return float(np.asarray(self.upper_surface.curvature_at(u_crest)).reshape(-1)[0])

    @cached_property
    def lower_crest_curvature(self) -> float:
        """Returns the curvature of the lower surface at its crest.

        The curvature is evaluated at the curve parameter of the crest
        (``find_u``: u for parametric curves, x for explicit curves).

        Returns:
            float: Curvature at the lower crest.
        """
        u_crest = self.lower_surface.find_u(self.lower_crest)
        return float(np.asarray(self.lower_surface.curvature_at(u_crest)).reshape(-1)[0])

    @cached_property
    def trailing_edge(self) -> Point2D:
        """Returns the trailing edge point of the airfoil, midway between the
        upper and lower surface ends."""
        return 0.5 * (
            self.upper_surface.evaluate_at(1.0).reshape(-1)
            + self.lower_surface.evaluate_at(1.0).reshape(-1)
        )

    @cached_property
    def trailing_edge_thickness(self) -> float:
        """Returns the gap between the upper and lower surfaces at the trailing edge."""
        return float(np.abs(
            self.upper_surface_at(1) - self.lower_surface_at(1)
        ))

    @cached_property
    def leading_edge(self) -> float:
        """Returns the leading edge ordinate of the airfoil."""
        raise NotImplementedError(
            "Leading edge undefined."
        )

    @cached_property
    def trailing_edge_upper_vector(self) -> np.ndarray:
        """Unit tangent of the upper surface at the trailing edge (pointing aft)."""
        return np.asarray(self.upper_surface.tangent_at(1 - EPS)).reshape(-1).view(Vector2D)

    @cached_property
    def trailing_edge_lower_vector(self) -> np.ndarray:
        """Unit tangent of the lower surface at the trailing edge (pointing aft)."""
        return np.asarray(self.lower_surface.tangent_at(1 - EPS)).reshape(-1).view(Vector2D)

    @cached_property
    def trailing_edge_vector(self) -> np.ndarray:
        """Unit tangent of the camber line at the trailing edge (pointing aft)."""
        return np.asarray(self.camber_line.tangent_at(1 - EPS)).reshape(-1).view(Vector2D)

    @cached_property
    def leading_edge_vector(self) -> np.ndarray:
        """Unit tangent of the camber line at the leading edge (pointing aft)."""
        return np.asarray(self.camber_line.tangent_at(0 + EPS)).reshape(-1).view(Vector2D)

    @cached_property
    def trailing_edge_wedge_angle(self) -> float:
        """Angle between the upper and lower surface at the trailing edge.

        Positive for a normal trailing edge, where the upper surface comes down
        onto the lower one. Negative when the surfaces cross just before the
        trailing edge, e.g. a Kulfan fit with a negative wedge (numfoil
        ``docs/airfoil_repair.md``, case M).

        Math:
            gamma_te = angle(t_lower) - angle(t_upper)

        Returns:
            float: Trailing edge wedge angle in radians.
        """
        upper, lower = self.trailing_edge_upper_vector, self.trailing_edge_lower_vector
        return float(np.arctan2(lower[1], lower[0]) - np.arctan2(upper[1], upper[0]))

    @cached_property
    def trailing_edge_angle(self) -> float:
        """Angle of the camber line at the trailing edge with the chord line.

        Positive when the camber line goes up towards the trailing edge.

        Returns:
            float: Trailing edge angle in radians.
        """
        return float(np.arctan2(self.trailing_edge_vector[1], self.trailing_edge_vector[0]))

    @cached_property
    def leading_edge_angle(self) -> float:
        """Angle of the camber line at the leading edge with the chord line.

        Positive when the camber line goes up behind the leading edge.

        Returns:
            float: Leading edge angle in radians.
        """
        return float(np.arctan2(self.leading_edge_vector[1], self.leading_edge_vector[0]))

    @property
    def points(self) -> np.ndarray:
        """Returns sampled points of the airfoil surface.
        Conventional format of 199 points in Selig format: 100 cosine-spaced
        points for upper and lower surface each, minus the duplicate leading
        edge point.
        """
        x = cosine_spacing(0, 1, num=100)
        return np.vstack([
            np.column_stack([x, self.upper_surface_at(x)])[::-1],
            np.column_stack([x, self.lower_surface_at(x)])[1:],
        ]).view(Point2D)

    def distance_to(self, points: np.ndarray, n_points: int = 2001) -> np.ndarray:
        """Shortest distance from each point to the airfoil surface.

        Used to measure how well a parameterization reproduces coordinate
        data, e.g. the raw ``.dat`` points: the distance is measured normal to
        the surface, so it does not blow up near the nose like a difference
        in y at fixed x does, and it is the same measure for every curve type.
        It is the smaller of the distances to the upper and the lower surface
        curve (`Curve.distance_to`).

        Args:
            points (np.ndarray): Points [N, 2] in the airfoil's frame.
            n_points (int): Samples per surface curve. Defaults to 2001.

        Returns:
            np.ndarray: Distances [N].
        """
        return np.minimum(
            self.upper_surface.distance_to(points, n_points),
            self.lower_surface.distance_to(points, n_points),
        )

    def plot(self, n_points=1000, show=True, **pltkwargs):
        """Plots the airfoil geometry."""
        x = cosine_spacing(0, 1, num=n_points)
        fig, ax = plt.subplots()
        ax.plot(*self.upper_surface.evaluate_at(x).T, label="Upper Surface", **pltkwargs)
        ax.plot(*self.lower_surface.evaluate_at(x).T, label="Lower Surface", **pltkwargs)
        ax.plot(*self.camber_line.evaluate_at(x).T, label="Camber Line", **pltkwargs)
        ax.set_title(
            self.description.replace("#", "")
            or self.name
            or "Airfoil"
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best")
        ax.set_ylim(-0.4, 0.4)
        if show:
            plt.show()
        return fig, ax

    ###############################
    ### Aliases for convenience ###
    ###############################

    @property
    def t_max(self):
        return self.max_thickness

    @property
    def c_max(self):
        return self.max_camber

    @property
    def r_le(self):
        return self.leading_edge_radius

    @property
    def z_u(self):
        return self.upper_crest

    @property
    def z_l(self):
        return self.lower_crest

    @property
    def k_z_u(self):
        return self.upper_crest_curvature

    @property
    def k_z_l(self):
        return self.lower_crest_curvature

    @property
    def t_te(self):
        return self.trailing_edge_thickness

    @property
    def trailing_edge_gap(self):
        return self.trailing_edge_thickness



class BsplineAirfoil(AirfoilBase):
    """Unified airfoil class handling points-based airfoils with inconsistent or
    missing data.

    The parameterization is the B-spline surface curve itself: the normalized
    interpolating B-spline through the data (``surface_curve``). The upper and
    lower surface curves are B-splines split off it at the leading edge.
    """

    def __init__(
        self,
        surface_curve: ParametricCurve,
        name: str = "",
        description: str = "",
    ):
        """Initialize a B-spline airfoil from its surface curve.

        Args:
            surface_curve (ParametricCurve): B-spline through the airfoil
                points, preferably normalized (``AirfoilNormalizer``).
            name (str): Short airfoil label, usually the filename.
            description (str): Full name of the airfoil, usually the file header.

        Returns:
            None: Attributes are stored on the instance.
        """
        # the upper and lower surface curves are derived from the surface curve
        super().__init__(None, None, surface_curve=surface_curve, name=name, description=description)

        # If the spline is not a normalized one, these properties still need to
        # be added. There should be a better way to do this, but problems for later
        if not hasattr(self.surface_curve, 'u_leading_edge'):
            self.surface_curve.leading_edge, self.surface_curve.u_leading_edge = AirfoilNormalizer.find_leading_edge(
                self.surface_curve,
                0.5 * (self.surface_curve.evaluate_at(0) + self.surface_curve.evaluate_at(1))
            )

    @classmethod
    def from_coordinate_array(
        cls,
        points: np.ndarray,
        name: str = "",
        description: str = "",
        normalize: bool = True,
    ):
        """Creates an Airfoil object from an array of points.

        Args:
            points (np.ndarray):
                Array of airfoil coordinate points.

            name (str):
                Name of the airfoil.

            description (str):
                Description of the airfoil. (Any additional text)

            normalize (bool):
                Whether to normalize the points before fitting.
                Defaults to True. Keep it True, please.
                (if set to False, please don't, but also you better be damn sure
                the coordinates are properly formatted with a proper leading and
                trailing edge)

        Raises:
            TypeError: Input must be a numpy array.
            ValueError: Invalid shape for input array.

        Returns:
            Airfoil: Airfoil object initialized with input
        """
        if not isinstance(points, np.ndarray):
            raise TypeError("Input must be a numpy array.")
        if points.shape[1] != 2:
            raise ValueError("Input array must have shape (n, 2).")

        # surface_spline = (
        #     AirfoilNormalizer.normalize(points) if normalize
        #     else BSpline2D(points)
        # )

        airfoil = cls(
            AirfoilNormalizer.normalized_bspline(points) if normalize else BSpline2D(points),
            name=name,
            description=description,
        )
        airfoil.data_points = points
        return airfoil

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        name: str = "",
        description: str = "",
    ) -> "BsplineAirfoil":
        """Creates a B-spline airfoil through upper and lower surface points.

        The two surfaces are joined into one point array in Selig format and
        interpolated by the B-spline surface curve, without normalization (the
        points are expected to be normalized already, e.g. samples of another
        airfoil).

        Args:
            upper_points (np.ndarray): Upper surface points [N_u, 2], from the
                leading edge to the trailing edge.
            lower_points (np.ndarray): Lower surface points [N_l, 2], from the
                leading edge to the trailing edge, sharing the leading edge
                point with the upper surface.
            name (str): Name of the airfoil.
            description (str): Description of the airfoil.

        Returns:
            BsplineAirfoil: Airfoil object through the input points.
        """
        return cls.from_coordinate_array(
            np.vstack([np.asarray(upper_points)[::-1], np.asarray(lower_points)[1:]]),
            name=name,
            description=description,
            normalize=False,
        )

    @classmethod
    def from_camber_thickness(
        cls,
        thickness_curve: ParametricCurve | np.ndarray,
        camber_curve: ParametricCurve | np.ndarray,
        name: str = "",
        description: str = ""
    ) -> "BsplineAirfoil":
        """
        Construct airfoil from camber and thickness distributions.

        Args:
            camber_curve (ParametricCurve): Bezier curve for camber line.
            thickness_curve (ParametricCurve): Bezier curve for thickness distribution.
            name (str): Optional name of airfoil.
            description (str): Optional long description.

        Returns:
            BezierAirfoil: New instance created from camber + thickness curves.
        """
        if not isinstance(camber_curve, type(thickness_curve)):
            raise TypeError("Camber and thickness curves must be of the same type (curve object or array).")

        # TODO if x values are already the same, no need for spline interpolation
        if isinstance(camber_curve, np.ndarray) and isinstance(thickness_curve, np.ndarray) \
            and (camber_curve[:,0] == thickness_curve[:,0]).all():
            camber_curve = BSpline2D(camber_curve)
            thickness_curve = BSpline2D(thickness_curve)

        # Bsplines are parametric, so interpolation is needed to ensure x-coordinates align
        x_vals = cosine_spacing(0, 1, num=200)
        camber_points = np.column_stack([
            x_vals,
            si.PchipInterpolator(
                *camber_curve.evaluate_at(x_vals).T,
                extrapolate=True
            )(x_vals)
        ])
        half_thickness_points = np.column_stack([
            x_vals,
            si.PchipInterpolator(
                *thickness_curve.evaluate_at(x_vals).T,
                extrapolate=True
            )(x_vals)/2
        ])
        surface_curve = BSpline2D(
            np.vstack([
                (camber_points + half_thickness_points)[::-1],
                (camber_points - half_thickness_points)[1:]
            ])
        )
        obj = cls(
            surface_curve,
            name=name,
            description=description,
        )
        obj.thickness_distribution = thickness_curve
        obj.camber_line = camber_curve
        return obj

    @property
    def surface(self) -> ParametricCurve:
        """Returns a parametric surface curve representing the entire airfoil."""
        return self.surface_curve

    @cached_property
    def upper_surface(self) -> ParametricCurve:
        """Returns the Bspline curve object for the upper surface of the airfoil.

        Returns:
            ParametricCurve: The upper surface Bspline object of the airfoil.
        """
        curve = BSpline2D(
            AirfoilNormalizer.remove_overshoots(
                self.surface.evaluate_at(
                    cosine_spacing(0, self.surface.u_leading_edge, num=100)[::-1]
                )
            )
        )
        # endpoint snapping to avoid precision errors
        adjusted_control_points = curve.control_points
        # force leading edge point to be at x=0
        adjusted_control_points[0][0] = 0.0
        adjusted_control_points[0][1] = 0.0
        # force final control point to bet at x=1
        direction = adjusted_control_points[-1] - adjusted_control_points[-2]
        magnitude = (1.0 - adjusted_control_points[-1][0]) / direction[0]
        adjusted_control_points[-1] += magnitude * direction
        curve.control_points = adjusted_control_points
        return curve

    @cached_property
    def lower_surface(self) -> ParametricCurve:
        """Returns the Bspline curve object for the lower surface of the airfoil.

        Returns:
            ParametricCurve: The lower surface Bspline object of the airfoil.
        """
        curve = BSpline2D(
            AirfoilNormalizer.remove_overshoots(
                self.surface.evaluate_at(
                    cosine_spacing(self.surface.u_leading_edge, 1, num=100)
                )
            )
        )
        # endpoint snapping to avoid precision errors
        adjusted_control_points = curve.control_points
        # force leading edge point to be at x=0
        adjusted_control_points[0][0] = 0.0
        adjusted_control_points[0][1] = 0.0
        # force final control point to bet at x=1
        direction = adjusted_control_points[-1] - adjusted_control_points[-2]
        magnitude = (1.0 - adjusted_control_points[-1][0]) / direction[0]
        adjusted_control_points[-1] += magnitude * direction
        curve.control_points = adjusted_control_points
        return curve


class BezierAirfoil(AirfoilBase):
    """Airfoil with one Bezier curve per surface.

    The upper and lower surfaces are each a Bezier curve (`Bezier`), both
    running from the leading edge, whose control point (0, 0) they share, to
    the trailing edge. `fit` fits the two curves separately to points of each
    surface by linear least squares, with the second control point of each
    curve on x = 0. Both curves then leave the leading edge vertically, which
    gives the rounded nose with a vertical tangent. The airfoil therefore has no
    single surface curve: one Bezier curve through all control points would be
    a different, smoother curve, and only a composite curve with a knot at the
    leading edge reproduces the two surfaces. The geometry is shared with the
    other parameterizations in `AirfoilBase`.
    """

    def __init__(
        self,
        upper_surface: Bezier,
        lower_surface: Bezier,
        surface_curve: Optional[BSpline2D] = None,
        name: str = "",
        description: str = "",
    ):
        """Initialize a Bezier airfoil from its upper and lower surface curves.

        Args:
            upper_surface (Bezier): Upper surface Bezier curve, from the
                leading edge to the trailing edge.
            lower_surface (Bezier): Lower surface Bezier curve, same
                direction.
            surface_curve (BSpline2D, optional): Normalized B-spline through
                the airfoil data. Defaults to None.
            name (str): Short airfoil label, usually the filename.
            description (str): Full name of the airfoil, usually the file header.

        Returns:
            None: Attributes are stored on the instance.
        """
        super().__init__(
            upper_surface, lower_surface, surface_curve=surface_curve, name=name, description=description,
        )

    @classmethod
    def from_control_points(
        cls,
        control_points: np.ndarray,
        name: str = "",
        description: str = "",
    ) -> "BezierAirfoil":
        """Creates an Airfoil object from control points.

        The control points of both surfaces are given as one array in Selig
        order (trailing edge, upper surface, leading edge, lower surface,
        trailing edge). The middle point is the leading edge, shared by the
        upper and lower surface curves.

        Args:
            control_points (np.ndarray):
                Array of airfoil control points, shape (2n - 1, 2) for n
                control points per surface.
            name (str):
                Name of the airfoil.
            description (str):
                Description of the airfoil. (Any additional text)

        Returns:
            BezierAirfoil: Airfoil object initialized with input
        """
        control_points = np.asarray(control_points, dtype=float)
        i_le = len(control_points) // 2
        return cls(
            Bezier(control_points[i_le::-1]),
            Bezier(control_points[i_le:]),
            name=name,
            description=description,
        )

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        n_control_points: int = 13,
        control_point_spacing: str | np.ndarray = "cosine",
        trailing_edge_thickness: float | None = None,
        smoothing: float = 2e-10,
        free_x: bool = False,
        name: str = "",
        description: str = "",
        shared_leading_edge_radius: bool = False,
    ) -> "BezierAirfoil":
        """Fits a Bezier curve to each surface by least squares (`Bezier.fit`).

        Both curves share the x-values of their control points: the leading
        edge (0, 0), followed by ``n_control_points`` values of
        ``control_point_spacing`` from 0 to 1. The second control point thus
        lies on x = 0 as well, so both curves leave the leading edge vertically:
        a rounded nose with a vertical tangent. The last control point is the
        trailing edge, taken from the data or from ``trailing_edge_thickness``.
        Only the y-values of the control points in between are fitted, for the
        upper and lower surface separately; with ``free_x`` also their x-values
        (the leading edge, the point above it and the trailing edge stay).

        Without ``smoothing``, the control points of a fit with many control
        points oscillate with large amplitude (median largest |y| 0.6 with 13
        and 7 with 18 control points per side on the UIUC airfoils) while the
        curve stays close to the data; with 9 per side they stay near the
        surface (0.19). The default 2e-10 is the largest weight that keeps
        the fitting error within 10% of plain least squares for six test
        airfoils with 13 control points per side; it reduces the oscillation
        only partly. Larger weights (e.g. 1e-7) bound the control points at
        the cost of accuracy. See ``docs/parameterizations_demo.ipynb``,
        section 2.3, and ``docs/bezier_fit_demo.ipynb``.

        The control point above (below) the leading edge must lie on its own
        side of the chord, at |y| >= 0.002: on the other side the curve would
        leave the leading edge the wrong way and form a cusp (29 UIUC airfoils,
        e.g. ``du861372``, ``fx79w660a``). Where the fit puts it closer, the
        surface is refitted with it held at |y| = 0.002; with this single
        violated bound, that is the constrained least-squares solution.

        Math:
            X = [0, s_1 = 0, s_2, ..., s_n = 1],  s = control_point_spacing
            Y_0 = 0,  Y_n = y(1),  Y_1..Y_{n-1} by least squares
            + smoothing sum_i (Y_{i-1} - 2 Y_i + Y_{i+1})^2
            s Y_1 >= 0.002,  s = +1 (upper), -1 (lower)

        Args:
            upper_points (np.ndarray):
                Upper surface points [N_u, 2], from the leading edge to the
                trailing edge, normalized chord.
            lower_points (np.ndarray):
                Lower surface points [N_l, 2], same direction.
            n_control_points (int):
                Number of control points PER SIDE to use for the fitting, not
                counting the shared leading edge point. E.g. if 13, total number
                of control points will be 27: 13 for upper surface, 13 for lower
                surface, and 1 shared for the leading edge clamp.
                Defaults to 13.
            control_point_spacing (str | np.ndarray):
                x-spacing of the control points after the leading edge, from 0
                to 1: "cosine", "linear", "chebyshev" or an array starting at 0.
                Defaults to "cosine".
            trailing_edge_thickness (float | None):
                Thickness of the trailing edge. If specified, the end control
                points are placed at (1, +-t/2). If None, they are the last data
                points. Defaults to None.
            smoothing (float):
                Weight of the penalty on the second differences of the
                control-point y, relative to the mean squared residual. 0 gives
                plain least squares. Defaults to 2e-10.
            free_x (bool):
                Also fit the x-values of the inner control points, starting from
                ``control_point_spacing``. Fits about 3 times closer, but takes
                ~0.2 s per airfoil with 8 and ~0.7 s with 13 control points
                (fixed x: ~4 ms). Defaults to False.
            name (str):
                Name of the airfoil.
            description (str):
                Description of the airfoil. (Any additional text)
            shared_leading_edge_radius (bool):
                Tie the control points next to the leading edge,
                Y_l,1 = -Y_u,1. Both surfaces share the control-point x, so
                their nose radii n/(n-1) Y_1^2 / X_2 are then equal; the two
                surfaces are fitted in one system. Not with ``free_x``.
                Defaults to False.

        Raises:
            ValueError: Unknown control point spacing.

        Returns:
            BezierAirfoil: Fitted airfoil object.
        """
        if isinstance(control_point_spacing, str):
            match control_point_spacing:
                case "cosine":
                    spacing = cosine_spacing(0, 1, n_control_points)
                case "linear":
                    spacing = np.linspace(0, 1, n_control_points)
                case "chebyshev":
                    spacing = chebyshev_nodes(0, 1, n_control_points)
                case _:
                    raise ValueError(f"Unknown control point spacing: {control_point_spacing}")
        else:
            spacing = np.asarray(control_point_spacing, dtype=float)
        # the leading edge point, then the spacing: its first value (x = 0)
        # gives the vertical tangent at the leading edge
        control_point_x = np.concatenate([[0.0], spacing])

        if shared_leading_edge_radius:
            if free_x:
                raise NotImplementedError("shared_leading_edge_radius is not available with free_x")
            # Y_l,1 = -Y_u,1: both surfaces in one system, with the Y_l,1 column
            # folded into the Y_u,1 column (the first free y-value of each side)
            fixed, systems = [], []
            for points, sign in ((upper_points, 1.0), (lower_points, -1.0)):
                points = np.asarray(points, dtype=float)
                fixed.append({
                    0: 0.0,
                    len(control_point_x) - 1:
                        points[-1, 1] if trailing_edge_thickness is None else sign * trailing_edge_thickness / 2,
                })
                systems.append(Bezier._least_squares_system(points, control_point_x, fixed[-1], smoothing))
            (system_u, rhs_u, free_u, y_u), (system_l, rhs_l, free_l, y_l) = systems
            n_free = system_u.shape[1]
            system = np.block([
                [system_u, np.zeros((system_u.shape[0], n_free))],
                [np.zeros((system_l.shape[0], n_free)), system_l],
            ])
            system[:, 0] -= system[:, n_free]
            solution = np.linalg.lstsq(np.delete(system, n_free, axis=1), np.concatenate([rhs_u, rhs_l]), rcond=None)[0]
            solution = np.insert(solution, n_free, -solution[0])
            y_u[free_u], y_l[free_l] = solution[:n_free], solution[n_free:]
            # the nose bound, for both sides at once: hold Y_1 at +-0.002
            # (both fixed, so the sides are independent again)
            if y_u[1] < 0.002:
                y_u = Bezier.fit(np.asarray(upper_points, dtype=float), control_point_x,
                                 fixed_y={**fixed[0], 1: 0.002}, smoothing=smoothing).control_points[:, 1]
                y_l = Bezier.fit(np.asarray(lower_points, dtype=float), control_point_x,
                                 fixed_y={**fixed[1], 1: -0.002}, smoothing=smoothing).control_points[:, 1]
            return cls(
                Bezier(np.column_stack([control_point_x, y_u])),
                Bezier(np.column_stack([control_point_x, y_l])),
                name=name,
                description=description,
            )

        curves = []
        for points, sign in ((upper_points, 1.0), (lower_points, -1.0)):
            points = np.asarray(points, dtype=float)
            # leading edge at the origin, trailing edge from the data or thickness
            fixed_y = {
                0: 0.0,
                len(control_point_x) - 1:
                    points[-1, 1] if trailing_edge_thickness is None else sign * trailing_edge_thickness / 2,
            }
            curve = Bezier.fit(points, control_point_x, fixed_y=fixed_y, smoothing=smoothing, free_x=free_x)
            # keep the control point next to the leading edge on its own side
            if sign * curve.control_points[1, 1] < 0.002:
                curve = Bezier.fit(
                    points, control_point_x, fixed_y={**fixed_y, 1: sign * 0.002}, smoothing=smoothing, free_x=free_x
                )
            curves.append(curve)
        return cls(
            curves[0],
            curves[1],
            name=name,
            description=description,
        )

    @classmethod
    def from_file(
        cls,
        filepath: str,
        normalize: bool = True,
        data_type: str = "coordinates",
        **fit_kwargs,
    ) -> "BezierAirfoil":
        """Returns an Airfoil object from a data file.

        Args:
            filepath (str): path to the data file.
            normalize (bool): Whether to normalize the points before fitting.
                Defaults to True. Please, don't change it.
            data_type (str): What the file contains: "coordinates" (airfoil
                coordinates, fitted as in `AirfoilBase.from_file`) or
                "control_points" (the control points, see
                `from_control_points`). Defaults to "coordinates".
            **fit_kwargs: Additional arguments for `fit`.

        Returns:
            BezierAirfoil: Airfoil object initialized with data from file.
        """
        match data_type:
            case "coordinates":
                return super().from_file(filepath, normalize=normalize, **fit_kwargs)
            case "control_points":
                datafile = AirfoilDataFile(filepath)
                return cls.from_control_points(
                    datafile.points,
                    name=datafile.filename,
                    description=datafile.header,
                )
            case _:
                raise ValueError(f"Unknown data type: {data_type}")

    @classmethod
    def from_camber_thickness(
        cls,
        thickness_curve: ParametricCurve | np.ndarray,
        camber_curve: ParametricCurve | np.ndarray,
        name: str = "",
        description: str = "",
        points: np.ndarray = None,
    ) -> "BezierAirfoil":
        """
        Construct airfoil from camber and thickness distributions.

        The upper and lower control points are the camber control points plus
        and minus half the thickness control points, so both curves need the
        same x-values for their control points.

        Args:
            camber_curve (ParametricCurve): Bezier curve for camber line.
            thickness_curve (ParametricCurve): Bezier curve for thickness distribution.
            name (str): Optional name of airfoil.
            description (str): Optional long description.
            points (np.ndarray): Optional data points the curves were fitted
                to, stored as ``data_points``.

        Returns:
            BezierAirfoil: New instance created from camber + thickness curves.
        """
        if not isinstance(camber_curve, type(thickness_curve)):
            raise TypeError("Camber and thickness curves must be of the same type (curve object or array).")

        if isinstance(camber_curve, ParametricCurve) and isinstance(thickness_curve, ParametricCurve):
            # Ensure x-coordinates align
            x_camber = camber_curve.control_points[:, 0]
            y_camber = camber_curve.control_points[:, 1]
            x_thickness = thickness_curve.control_points[:, 0]
            y_thickness = thickness_curve.control_points[:, 1]
        else:
            # Assume they are numpy arrays
            x_camber = camber_curve[:, 0]
            y_camber = camber_curve[:, 1]
            x_thickness = thickness_curve[:, 0]
            y_thickness = thickness_curve[:, 1]

        if not np.all(x_camber == x_thickness):
            raise ValueError("Camber and thickness curves must have the same x-coordinates.")
        x = x_camber

        # Reconstruct upper/lower surface control points
        y_upper = y_camber + 0.5 * y_thickness
        y_lower = y_camber - 0.5 * y_thickness

        upper_cp = np.column_stack([x[::-1], y_upper[::-1]])  # Reverse for trailing → leading
        lower_cp = np.column_stack([x[1:], y_lower[1:]])      # Skip duplicate LE point

        airfoil = cls.from_control_points(
            np.vstack([upper_cp, lower_cp]),
            name=name,
            description=description,
        )
        airfoil.data_points = points
        airfoil.thickness_distribution = thickness_curve
        airfoil.camber_line = camber_curve
        return airfoil

    @property
    def control_points(self) -> np.ndarray:
        """Returns the control points of both surfaces as one array.

        Selig order (trailing edge, upper surface, leading edge, lower surface,
        trailing edge) with the shared leading edge point once, the inverse of
        `from_control_points`.

        Returns:
            np.ndarray: Control points with shape (2n - 1, 2).
        """
        return np.vstack([
            self.upper_surface.control_points[::-1],
            self.lower_surface.control_points[1:],
        ]).view(Point2D)

    def _shared_control_x(self) -> bool:
        """Whether both surfaces have the same control-point x (every fit with
        fixed x): then a point at curve parameter u has the same x on both,
        and thickness and camber are exact Bezier curves."""
        upper, lower = np.asarray(self.upper_surface.control_points), np.asarray(self.lower_surface.control_points)
        return upper.shape == lower.shape and np.array_equal(upper[:, 0], lower[:, 0])

    @cached_property
    def thickness_distribution(self) -> ParametricCurve:
        """Returns the thickness distribution: an exact Bezier curve when both
        surfaces share their control-point x, with the difference of the
        control-point y. With free control-point x (each surface its own x) it
        is no Bezier curve; then the B-spline of `AirfoilBase` (~1e-6 off).

        Math:
            t(u) = sum_i b_{i,n}(u) [X_i, Y_u,i - Y_l,i]

        Returns:
            ParametricCurve: Thickness curve.
        """
        if not self._shared_control_x():
            return super().thickness_distribution
        upper, lower = np.asarray(self.upper_surface.control_points), np.asarray(self.lower_surface.control_points)
        return Bezier(np.column_stack([upper[:, 0], upper[:, 1] - lower[:, 1]]))

    @cached_property
    def camber_line(self) -> ParametricCurve:
        """Returns the camber line: an exact Bezier curve with the mean
        control-point y when both surfaces share their control-point x,
        otherwise the B-spline of `AirfoilBase`.

        Math:
            c(u) = sum_i b_{i,n}(u) [X_i, (Y_u,i + Y_l,i) / 2]

        Returns:
            ParametricCurve: Camber curve.
        """
        if not self._shared_control_x():
            return super().camber_line
        upper, lower = np.asarray(self.upper_surface.control_points), np.asarray(self.lower_surface.control_points)
        return Bezier(np.column_stack([upper[:, 0], 0.5 * (upper[:, 1] + lower[:, 1])]))


class CSTAirfoil(AirfoilBase):
    """Represent one Class-Shape Transformation (CST) airfoil (Kulfan, 2008).

    Each surface is a `CSTCurve`: the class function C(x) = x^n1 (1-x)^n2
    times a Bernstein polynomial of degree K - 1 (the shape function), plus
    the trailing-edge term, which opens the trailing edge to a thickness t_te
    shared by both surfaces. `KulfanAirfoil` adds Kulfan's leading-edge
    modification to this.

    Math:
        y_u(x) = C(x) S_u(x) + t_te * x / 2
        y_l(x) = C(x) S_l(x) - t_te * x / 2
        S(x) = sum_{k=0}^{K-1} a_k binom(K-1, k) x^k (1-x)^{K-1-k}

    Parameter layout:
        [upper_coeffs | lower_coeffs | te_thickness]

    The geometry (surface ordinates, thickness, crests, edges, points) is
    shared with the other parameterizations in `AirfoilBase`; this class adds
    the CST fit, the parameter-based constructors and evaluation helpers.

    Args:
        upper_surface (CSTCurve): Upper CST curve (a_0 > 0).
        lower_surface (CSTCurve): Lower CST curve (a_0 < 0).
        surface_curve (BSpline2D, optional): Normalized B-spline through the
            airfoil data, when the airfoil was fitted to data.
        name (str): Short airfoil label.
        description (str): Optional long description.

    Attributes:
        upper_surface (CSTCurve): Upper surface curve object.
        lower_surface (CSTCurve): Lower surface curve object.
        surface_curve (BSpline2D | None): B-spline through the airfoil data.
        name (str): Short airfoil label.
        description (str): Optional long description.
        full_name (str): Full airfoil name, typically from description or name.
        data_points (np.ndarray | None):
            Optional array of raw data points used for fitting.
    """

    def __init__(
        self,
        upper_surface: CSTCurve,
        lower_surface: CSTCurve,
        surface_curve: Optional[BSpline2D] = None,
        name: str = "",
        description: str = "",
    ):
        """Initialize a single CST airfoil object.

        The constructor only accepts fully formed upper/lower surface objects
        and validates consistency of shared parameters.

        Args:
            upper_surface (CSTCurve): Upper surface model.
            lower_surface (CSTCurve): Lower surface model.
            surface_curve (BSpline2D, optional): Normalized B-spline through
                the airfoil data. Defaults to None.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            None: Attributes are stored on the instance.
        """
        super().__init__(
            upper_surface, lower_surface, surface_curve=surface_curve, name=name, description=description,
        )
        self.full_name = self.description or name

        self.eps = max(self._upper_surface.eps, self._lower_surface.eps)
        self._validate_curves()

    def _validate_curves(self) -> None:
        """Validate upper/lower surface compatibility for one airfoil.

        Math:
            K_u = K_l,  n1_u = n1_l,  n2_u = n2_l,
            a_0,u > 0 > a_0,l,
            Delta y_te,u = -Delta y_te,l >= 0  (shared thickness t_te)

        Args:
            None.

        Returns:
            None: Raises on incompatibility.
        """
        if self._upper_surface.n_coefficients != self._lower_surface.n_coefficients:
            raise ValueError("Upper and lower surfaces must use the same number of coefficients")
        if not self._upper_surface.n1 == self._lower_surface.n1:
            raise ValueError("Upper and lower surfaces must share n1 exponent")
        if not self._upper_surface.n2 == self._lower_surface.n2:
            raise ValueError("Upper and lower surfaces must share n2 exponent")
        if not self._upper_surface.coefficients[0] > 0.0 > self._lower_surface.coefficients[0]:
            raise ValueError("upper_surface needs a_0 > 0 and lower_surface a_0 < 0")
        upper_offset = self._upper_surface.trailing_edge_offset
        lower_offset = self._lower_surface.trailing_edge_offset
        if upper_offset < 0.0 or not np.isclose(upper_offset, -lower_offset, rtol=1e-8, atol=1e-10):
            raise ValueError("Upper/lower surfaces must share the trailing-edge thickness (offsets +-t_te/2)")

    @classmethod
    def from_tensor(
        cls,
        parameters: np.ndarray,
        name: str = "",
        description: str = "",
        n1: float = 0.5,
        n2: float = 1.0,
    ) -> "CSTAirfoil":
        """Build an airfoil from a flattened CST parameter vector.

        Math:
            len(p) = 2K + 1
            p = [a_u(0..K-1), a_l(0..K-1), t_te]

        Args:
            parameters (np.ndarray): Flat vector of shape [2K + 1].
            name (str): Airfoil short name.
            description (str): Optional textual description.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.

        Returns:
            CSTAirfoil: Instantiated single-airfoil object.
        """
        params = np.asarray(parameters, dtype=float).reshape(-1)
        if params.size < 3 or params.size % 2 != 1:
            raise ValueError("Parameter length must be odd: 2*n_coeff + 1")
        n_coeffs = (params.size - 1) // 2
        return cls.from_cst_params(
            upper_coeffs=params[:n_coeffs],
            lower_coeffs=params[n_coeffs:-1],
            t_te=float(params[-1]),
            n1=n1,
            n2=n2,
            name=name,
            description=description,
        )

    @classmethod
    def from_cst_params(
        cls,
        upper_coeffs: np.ndarray,
        lower_coeffs: np.ndarray,
        t_te: float = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
    ) -> "CSTAirfoil":
        """Build an airfoil from explicit upper/lower CST parameters.
        This is the more verbose, keyword-argument version of `from_tensor`.

        Math:
            Delta y_te,u = +t_te / 2,  Delta y_te,l = -t_te / 2

        Args:
            upper_coeffs (np.ndarray): Upper CST coefficients [K].
            lower_coeffs (np.ndarray): Lower CST coefficients [K].
            t_te (float): Trailing-edge thickness (>= 0).
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            CSTAirfoil: Instantiated airfoil object.
        """
        return cls(
            upper_surface=CSTCurve(upper_coeffs, n1=n1, n2=n2, trailing_edge_offset=t_te / 2.0),
            lower_surface=CSTCurve(lower_coeffs, n1=n1, n2=n2, trailing_edge_offset=-t_te / 2.0),
            name=name,
            description=description,
        )

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        n_coefficients: int = 8,
        *,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
        rcond: Optional[float] = None,
        shared_leading_edge_radius: bool = False,
    ) -> "CSTAirfoil":
        """Fit the CST coefficients of both surfaces by linear least squares.

        With the class exponents fixed, both surfaces are linear in their
        coefficients (`CSTCurve.weighted_basis_matrix`). They are solved
        together because they share the trailing-edge thickness: taken from
        the last points (``"data"``, as `KulfanAirfoil.fit`) or fitted as one
        more unknown (``"fit"``). The first coefficients are kept on their own
        side of the chord (a_0,u >= eps, a_0,l <= -eps).

        With ``shared_leading_edge_radius`` the two nose terms are tied,
        a_l,0 = -a_u,0, so both surfaces get the same leading-edge radius
        a_0^2 / 2 (`CSTCurve.leading_edge_radius`). This costs some accuracy
        (UIUC, Kulfan n = 8: median RMS +6%, +40% at the 90th percentile);
        without it the two radii differ by a median 25%.

        Math:
            [M_u  0 ] [a_u]   [y_u - x_u t_te / 2]
            [ 0  M_l] [a_l] = [y_l + x_l t_te / 2]     ("data")
            t_te = max(y_u(1) - y_l(1), 0)
            shared radius: a_l,0 = -a_u,0  (column a_u,0 becomes M_u,0 - M_l,0)

        Args:
            upper_points (np.ndarray): Upper points [N_u, 2], leading edge to
                trailing edge.
            lower_points (np.ndarray): Lower points [N_l, 2], same direction.
            n_coefficients (int): Number of coefficients K per side.
            trailing_edge_solution (Literal["fit", "data"]): TE strategy.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.
            rcond (Optional[float]): Least-squares cutoff.
            shared_leading_edge_radius (bool): Tie the nose terms,
                a_l,0 = -a_u,0 (one leading-edge radius). Defaults to False.

        Returns:
            CSTAirfoil: Fitted airfoil object.
        """
        upper_points = np.asarray(upper_points, dtype=float)
        lower_points = np.asarray(lower_points, dtype=float)
        if upper_points.ndim != 2 or upper_points.shape[1] != 2:
            raise ValueError("upper_points must have shape [N, 2]")
        if lower_points.ndim != 2 or lower_points.shape[1] != 2:
            raise ValueError("lower_points must have shape [N, 2]")
        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError("trailing_edge_solution must be 'fit' or 'data'")

        basis = CSTCurve(np.ones(n_coefficients), n1=n1, n2=n2)
        M_upper = basis.weighted_basis_matrix(upper_points[:, 0])
        M_lower = basis.weighted_basis_matrix(lower_points[:, 0])
        M = np.block([
            [M_upper, np.zeros_like(M_upper)],
            [np.zeros_like(M_lower), M_lower],
        ])
        y = np.concatenate([upper_points[:, 1], lower_points[:, 1]])
        te_column = np.concatenate([upper_points[:, 0], -lower_points[:, 0]]) / 2.0
        if shared_leading_edge_radius:
            # a_l,0 = -a_u,0: fold the a_l,0 column into the a_u,0 column, copy back after the solve
            M[:, 0] -= M[:, n_coefficients]
            M = np.delete(M, n_coefficients, axis=1)
        if trailing_edge_solution == "data":
            te_thickness = max(float(upper_points[-1, 1] - lower_points[-1, 1]), 0.0)
            solution = np.linalg.lstsq(M, y - te_column * te_thickness, rcond=rcond)[0]
        else:
            solution = np.linalg.lstsq(np.column_stack([M, te_column]), y, rcond=rcond)[0]
            te_thickness = max(float(solution[-1]), 0.0)
        if shared_leading_edge_radius:
            solution = np.insert(solution, n_coefficients, -solution[0])

        eps = np.finfo(float).eps
        upper_coeffs = solution[:n_coefficients]
        lower_coeffs = solution[n_coefficients:2 * n_coefficients]
        upper_coeffs[0] = max(upper_coeffs[0], eps)
        lower_coeffs[0] = min(lower_coeffs[0], -eps)
        airfoil = cls.from_cst_params(
            upper_coeffs, lower_coeffs, t_te=te_thickness, n1=n1, n2=n2, name=name, description=description,
        )
        airfoil.data_points = np.vstack([upper_points[::-1], lower_points[1:]])
        return airfoil

    @property
    def parameters(self) -> np.ndarray:
        """Return flattened CST parameter vector for this airfoil.

        Math:
            p = [a_u, a_l, t_te],  t_te = 2 Delta y_te,u

        Args:
            None.

        Returns:
            np.ndarray: Flat parameter vector with shape [2K + 1].
        """
        return np.concatenate([
            self.upper_surface.coefficients,
            self.lower_surface.coefficients,
            [2.0 * self.upper_surface.trailing_edge_offset],
        ])

    params = parameters

    @cached_property
    def thickness_distribution(self) -> CSTCurve:
        """Returns the thickness distribution: an exact CST curve.

        The thickness of two CST surfaces with the same class function is
        itself a CST curve, with the difference of the coefficients and the
        trailing-edge thickness as its trailing-edge term. Kulfan's
        leading-edge term is the same on both surfaces and cancels, so
        `KulfanAirfoil` uses this too.

        Math:
            t(x) = C(x) (S_u(x) - S_l(x)) + x (Delta y_te,u - Delta y_te,l)
                 = C(x) S_{a_u - a_l}(x) + x t_te

        Returns:
            CSTCurve: Thickness curve.
        """
        upper, lower = self.upper_surface, self.lower_surface
        return CSTCurve(
            upper.coefficients - lower.coefficients, n1=upper.n1, n2=upper.n2,
            trailing_edge_offset=upper.trailing_edge_offset - lower.trailing_edge_offset,
        )

    @cached_property
    def camber_line(self) -> CSTCurve:
        """Returns the camber line: an exact CST curve with the mean of the
        coefficients (its trailing-edge term is zero for the symmetric trailing
        edge of a CST airfoil).

        Math:
            c(x) = C(x) S_{(a_u + a_l)/2}(x) + x (Delta y_te,u + Delta y_te,l) / 2

        Returns:
            CSTCurve: Camber curve.
        """
        upper, lower = self.upper_surface, self.lower_surface
        return CSTCurve(
            0.5 * (upper.coefficients + lower.coefficients), n1=upper.n1, n2=upper.n2,
            trailing_edge_offset=0.5 * (upper.trailing_edge_offset + lower.trailing_edge_offset),
        )

    @property
    def batch_size(self) -> int:
        """Return pseudo-batch size for API compatibility.

        This NumPy class represents one airfoil only.

        Math:
            B = 1

        Args:
            None.

        Returns:
            int: Always 1.
        """
        return 1

    @property
    def is_batched(self) -> bool:
        """Indicate whether multiple airfoils are represented.

        Math:
            is_batched = (B > 1)

        Args:
            None.

        Returns:
            bool: Always False for this class.
        """
        return False

    def __len__(self) -> int:
        """Return number of represented airfoils.

        Math:
            len(self) = 1

        Args:
            None.

        Returns:
            int: Always 1.
        """
        return 1

    def evaluate_at(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate upper and lower ordinates at chord locations x.

        This follows the geometry-module convention of exposing an explicit
        `evaluate_at` method rather than a torch-style `forward` entry point.

        Math:
            y_u = upper_surface.evaluate_at(x)[:, 1]
            y_l = lower_surface.evaluate_at(x)[:, 1]

        Args:
            x (np.ndarray): Chordwise locations in [0, 1], shape [N].

        Returns:
            Tuple[np.ndarray, np.ndarray]: (y_upper, y_lower), each shape [N].
        """
        x = ensure_1d_vector(x)
        if np.any((x < 0.0) | (x > 1.0)):
            raise ValueError("x must be in [0, 1]")
        y_upper = self.upper_surface.evaluate_at(x)[:, 1]
        y_lower = self.lower_surface.evaluate_at(x)[:, 1]
        return y_upper, y_lower

    def coordinates_at(self, x: np.ndarray, dtype=np.float64) -> np.ndarray:
        """Return Selig-format coordinates sampled at x locations.

        The order is TE->LE on the upper side and LE->TE on the lower side,
        excluding duplicate leading-edge point.

        Math:
            P = [ (x, y_u)[::-1], (x, y_l)[1:] ]

        Args:
            x (np.ndarray): Chordwise locations in [0, 1], shape [N].
            dtype (np.dtype): Output floating dtype.

        Returns:
            np.ndarray: Coordinates with shape [2N-1, 2].
        """
        x = ensure_1d_vector(x)
        y_upper, y_lower = self.evaluate_at(x)
        return np.vstack(
            [
                np.column_stack([x, y_upper])[::-1],
                np.column_stack([x, y_lower])[1:],
            ]
        ).astype(dtype).view(Point2D)

    @property
    def surface(self) -> CSTAirfoilSurface:
        """Return compatibility perimeter wrapper around both surfaces.

        Math:
            surface(u) switches between y_u and y_l via x(u)=|1-2u|

        Args:
            None.

        Returns:
            CSTAirfoilSurface: Parametric wrapper object.
        """
        return CSTAirfoilSurface(self.upper_surface, self.lower_surface)

    def _validate_thickness(self) -> bool:
        """Check sampled thickness non-negativity.

        The check uses cosine spacing to emphasize LE/TE resolution.

        Math:
            valid iff min_x t(x) >= 0 over sampled nodes

        Args:
            None.

        Returns:
            bool: True when sampled thickness is non-negative.
        """
        beta = np.linspace(0.0, np.pi, 512)
        x = 0.5 * (1.0 - np.cos(beta))
        return bool(np.all(self.thickness_at(x) >= 0.0))


class KulfanAirfoil(CSTAirfoil):
    """Represent one Kulfan airfoil: a `CSTAirfoil` with Kulfan's
    leading-edge modification.

    Both surfaces are `KulfanModifiedCST` curves. They add the leading-edge
    modification term to the CST surfaces, with one weight w_le shared by
    both surfaces, and keep the shared trailing-edge thickness of the CST
    airfoil. The batched, differentiable torch version is
    `numfoil.torch.airfoil.KulfanAirfoil` (formerly ``TorchKulfanAirfoil``).

    Math:
        y_u(x) = y_cst,u(x) + w_le * x * (1-x)^{n+0.5} + t_te * x / 2
        y_l(x) = y_cst,l(x) + w_le * x * (1-x)^{n+0.5} - t_te * x / 2

    Parameter layout:
        [upper_coeffs | lower_coeffs | le_weight | te_thickness]

    The geometry (surface ordinates, thickness, crests, edges, points) is
    shared with the other parameterizations in `AirfoilBase`, the
    construction and evaluation helpers with `CSTAirfoil`; this class adds the
    Kulfan fit and the parameter-based constructors.

    Args:
        upper_surface (KulfanModifiedCST): Upper Kulfan-modified CST curve.
        lower_surface (KulfanModifiedCST): Lower Kulfan-modified CST curve.
        surface_curve (BSpline2D, optional): Normalized B-spline through the
            airfoil data, when the airfoil was fitted to data.
        name (str): Short airfoil label.
        description (str): Optional long description.

    Returns:
        None: Class is initialized in place.

    Attributes:
        upper_surface (KulfanModifiedCST): Upper surface curve object.
        lower_surface (KulfanModifiedCST): Lower surface curve object.
        surface_curve (BSpline2D | None): B-spline through the airfoil data.
        name (str): Short airfoil label.
        description (str): Optional long description.
        full_name (str): Full airfoil name, typically from description or name.
        data_points (np.ndarray | None):
            Optional array of raw data points used for fitting.

    Methods:
        fit: Class method to fit the airfoil to upper/lower surface points.
        from_tensor: Class method to build from flat parameter vector.
        from_kulfan_params: Class method to build from Kulfan parameters.
        ...
    """

    def _validate_curves(self) -> None:
        """Validate upper/lower surface compatibility for one airfoil.

        This guard ensures both surfaces are structurally consistent and use the
        expected orientation convention (upper positive, lower negative near LE).

        Math:
            K_u = K_l,
            n1_u = n1_l,
            n2_u = n2_l,
            w_le,u = w_le,l,
            t_te,u = t_te,l

        Args:
            None.

        Returns:
            None: Raises on incompatibility.
        """
        if self._upper_surface.n_coefficients != self._lower_surface.n_coefficients:
            # this is probably not strictly necessary, but good to be consistent
            raise ValueError(
                "Upper and lower surfaces must use the same number of coefficients"
            )
        if self._upper_surface.surface_type != "upper":
            raise ValueError("upper_surface.surface_type must be 'upper'")
        if self._lower_surface.surface_type != "lower":
            raise ValueError("lower_surface.surface_type must be 'lower'")

        if not self._upper_surface.n1 == self._lower_surface.n1:
            raise ValueError("Upper and lower surfaces must share n1 exponent")
        if not self._upper_surface.n2 == self._lower_surface.n2:
            raise ValueError("Upper and lower surfaces must share n2 exponent")

        if not np.isclose(
            self._upper_surface.leading_edge_weight,
            self._lower_surface.leading_edge_weight,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError("Upper/lower surfaces must share leading-edge weight")

        if not np.isclose(
            self._upper_surface.trailing_edge_thickness,
            self._lower_surface.trailing_edge_thickness,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError("Upper/lower surfaces must share trailing-edge thickness")

    @classmethod
    def from_tensor(
        cls,
        parameters: np.ndarray,
        name: str = "",
        description: str = "",
        n1: float = 0.5,
        n2: float = 1.0,
    ) -> "KulfanAirfoil":
        """Build an airfoil from a flattened Kulfan parameter vector.

        Math:
            len(p) = 2K + 2
            p = [a_u(0..K-1), a_l(0..K-1), w_le, t_te]

        Args:
            parameters (np.ndarray): Flat vector of shape [2K + 2].
            name (str): Airfoil short name.
            description (str): Optional textual description.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.

        Returns:
            KulfanAirfoil: Instantiated single-airfoil object.
        """
        params = np.asarray(parameters, dtype=float).reshape(-1)
        if params.size < 4:
            raise ValueError("Need at least 4 parameters: [u, l, w_le, t_te]")
        if params.size % 2 != 0:
            raise ValueError("Parameter length must be even: 2*n_coeff + 2")

        n_coeffs = (params.size - 2) // 2
        upper_coeffs = params[:n_coeffs]
        lower_coeffs = params[n_coeffs:-2]
        w_le = float(params[-2])
        t_te = float(params[-1])

        return cls.from_kulfan_params(
            upper_coeffs=upper_coeffs,
            lower_coeffs=lower_coeffs,
            w_le=w_le,
            t_te=t_te,
            n1=n1,
            n2=n2,
            name=name,
            description=description,
        )

    @classmethod
    def from_cst_params(
        cls,
        upper_coeffs: np.ndarray,
        lower_coeffs: np.ndarray,
        t_te: float = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
    ) -> "KulfanAirfoil":
        """Build the Kulfan airfoil of a CST airfoil: no leading-edge
        modification (w_le = 0), see `CSTAirfoil.from_cst_params`.

        Math:
            w_le = 0

        Args:
            upper_coeffs (np.ndarray): Upper CST coefficients [K].
            lower_coeffs (np.ndarray): Lower CST coefficients [K].
            t_te (float): Trailing-edge thickness.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            KulfanAirfoil: Instantiated airfoil object.
        """
        return cls.from_kulfan_params(
            upper_coeffs, lower_coeffs, w_le=0.0, t_te=t_te, n1=n1, n2=n2, name=name, description=description,
        )

    @classmethod
    def from_kulfan_params(
        cls,
        upper_coeffs: np.ndarray,
        lower_coeffs: np.ndarray,
        w_le: float = 0.0,
        t_te: float = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
    ) -> "KulfanAirfoil":
        """Build an airfoil from explicit upper/lower Kulfan parameters.
        This is the more verbose, keyword-argument version of `from_tensor`.

        Math:
            y_u uses +t_te*x/2,
            y_l uses -t_te*x/2,
            both share the same w_le and t_te.

        Args:
            upper_coeffs (np.ndarray): Upper CST coefficients [K].
            lower_coeffs (np.ndarray): Lower CST coefficients [K].
            w_le (float): Leading-edge modifier weight.
            t_te (float): Trailing-edge thickness magnitude.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            KulfanAirfoil: Instantiated airfoil object.
        """
        upper_curve = KulfanModifiedCST(
            coefficients=np.asarray(upper_coeffs, dtype=float).reshape(-1),
            leading_edge_weight=float(w_le),
            trailing_edge_thickness=float(abs(t_te)),
            surface_type="upper",
            n1=n1,
            n2=n2,
        )
        lower_curve = KulfanModifiedCST(
            coefficients=np.asarray(lower_coeffs, dtype=float).reshape(-1),
            leading_edge_weight=float(w_le),
            trailing_edge_thickness=float(abs(t_te)),
            surface_type="lower",
            n1=n1,
            n2=n2,
        )
        return cls(
            upper_surface=upper_curve,
            lower_surface=lower_curve,
            name=name,
            description=description,
        )

    @classmethod
    def from_points(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        n_coefficients: int = 8,
        *,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
    ) -> "KulfanAirfoil":
        """Fit and construct an airfoil from separate upper/lower coordinates.

        This convenience constructor forwards to `fit` with identical
        parameters.

        Math:
            p* = argmin_p ||y_u(x) - y_u,data||_2 + ||y_l(x) - y_l,data||_2

        Args:
            upper_points (np.ndarray): Upper surface points [N_u, 2].
            lower_points (np.ndarray): Lower surface points [N_l, 2].
            n_coefficients (int): Coefficients per side.
            trailing_edge_solution (Literal["fit", "data"]): TE strategy.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            KulfanAirfoil: Fitted airfoil object.
        """
        return cls.fit(
            upper_points=upper_points,
            lower_points=lower_points,
            n_coefficients=n_coefficients,
            trailing_edge_solution=trailing_edge_solution,
            n1=n1,
            n2=n2,
            name=name,
            description=description,
        )

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        n_coefficients: int = 8,
        *,
        use_kulfan_modifiers: bool = True,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        n1: float = 0.5,
        n2: float = 1.0,
        name: str = "",
        description: str = "",
        rcond: Optional[float] = None,
        shared_leading_edge_radius: bool = False,
    ) -> "KulfanAirfoil":
        """Jointly fit upper/lower Kulfan-CST surfaces to point clouds.

        The solve is linear in unknown coefficients and optional Kulfan
        modifiers. With shared modifiers enabled, a block system is assembled
        for both surfaces.

        With ``shared_leading_edge_radius`` the nose terms are tied,
        a_l,0 = -a_u,0, so both surfaces get the same leading-edge radius (see
        `CSTAirfoil.fit`).

        Math:
            M theta = y
            theta = [a_u, a_l, w_le, t_te]  (fit mode)
            theta = [a_u, a_l, w_le]         (data TE mode)
            shared radius: a_l,0 = -a_u,0

        Args:
            upper_points (np.ndarray): Upper points [N_u, 2].
            lower_points (np.ndarray): Lower points [N_l, 2].
            n_coefficients (int): Number of coefficients per side.
            use_kulfan_modifiers (bool): If True, fit LE/TE modifiers.
            trailing_edge_solution (Literal["fit", "data"]): TE strategy.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str): Airfoil short name.
            description (str): Optional textual description.
            rcond (Optional[float]): Least-squares cutoff.
            shared_leading_edge_radius (bool): Tie the nose terms,
                a_l,0 = -a_u,0 (one leading-edge radius). Defaults to False.

        Returns:
            KulfanAirfoil: Fitted airfoil object.
        """
        upper_points = np.asarray(upper_points, dtype=float)
        lower_points = np.asarray(lower_points, dtype=float)

        if upper_points.ndim != 2 or upper_points.shape[1] != 2:
            raise ValueError("upper_points must have shape [N, 2]")
        if lower_points.ndim != 2 or lower_points.shape[1] != 2:
            raise ValueError("lower_points must have shape [N, 2]")
        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError("trailing_edge_solution must be 'fit' or 'data'")

        min_samples = n_coefficients + (2 if use_kulfan_modifiers else 0)
        if upper_points.shape[0] < min_samples or lower_points.shape[0] < min_samples:
            raise ValueError(
                f"Need at least {min_samples} points per side for this fit"
            )

        x_upper = upper_points[:, 0]
        y_upper = upper_points[:, 1]
        x_lower = lower_points[:, 0]
        y_lower = lower_points[:, 1]

        if np.any((x_upper < 0.0) | (x_upper > 1.0)):
            raise ValueError("upper_points x coordinates must be in [0, 1]")
        if np.any((x_lower < 0.0) | (x_lower > 1.0)):
            raise ValueError("lower_points x coordinates must be in [0, 1]")

        eps = np.finfo(float).eps
        x_upper = np.clip(x_upper, eps, 1.0 - eps)
        x_lower = np.clip(x_lower, eps, 1.0 - eps)

        k = np.arange(n_coefficients, dtype=float)
        n = n_coefficients - 1
        binom = comb(n, k)

        # Matrix formulation of the CST basis functions for upper surfaces
        Cx_upper = np.power(x_upper, n1) * np.power(1.0 - x_upper, n2)
        Bx_upper = np.power(x_upper[:, None], k) * np.power(
            1.0 - x_upper[:, None],
            n - k,
        )
        Mx_upper = Cx_upper[:, None] * Bx_upper * binom

        # Matrix formulation of the CST basis functions for lower surfaces
        Cx_lower = np.power(x_lower, n1) * np.power(1.0 - x_lower, n2)
        Bx_lower = np.power(x_lower[:, None], k) * np.power(
            1.0 - x_lower[:, None],
            n - k,
        )
        Mx_lower = Cx_lower[:, None] * Bx_lower * binom

        # Add columns for Kulfan modifiers to solve the combined system.
        # Upper and lower curve must be fit simultaneously to solve for shared
        # modifier parameters, which must be identical for both sides.
        if use_kulfan_modifiers:
            le_mod_upper = x_upper * np.power(1.0 - x_upper, n + 0.5)
            le_mod_lower = x_lower * np.power(1.0 - x_lower, n + 0.5)

            te_mod_upper = x_upper / 2.0
            te_mod_lower = -x_lower / 2.0

            if trailing_edge_solution == "data":
                te_thickness = max(float(y_upper[-1] - y_lower[-1]), 0.0)
                y_upper_target = y_upper - te_mod_upper * te_thickness
                y_lower_target = y_lower - te_mod_lower * te_thickness
            else:
                te_thickness = None
                y_upper_target = y_upper
                y_lower_target = y_lower

            zeros_upper = np.zeros((x_upper.size, n_coefficients))
            zeros_lower = np.zeros((x_lower.size, n_coefficients))

            M_upper = np.hstack(
                [
                    Mx_upper,
                    zeros_upper,
                    le_mod_upper[:, None],
                ]
            )
            M_lower = np.hstack(
                [
                    zeros_lower,
                    Mx_lower,
                    le_mod_lower[:, None],
                ]
            )

            if trailing_edge_solution == "fit":
                M_upper = np.hstack([M_upper, te_mod_upper[:, None]])
                M_lower = np.hstack([M_lower, te_mod_lower[:, None]])

            M = np.vstack([M_upper, M_lower])
            y = np.concatenate([y_upper_target, y_lower_target])
            if shared_leading_edge_radius:
                # a_l,0 = -a_u,0: fold the a_l,0 column into the a_u,0 column, copy back after the solve
                M[:, 0] -= M[:, n_coefficients]
                M = np.delete(M, n_coefficients, axis=1)
            solution, *_ = np.linalg.lstsq(M, y, rcond=rcond)
            if shared_leading_edge_radius:
                solution = np.insert(solution, n_coefficients, -solution[0])

            upper_coeffs = solution[:n_coefficients]
            lower_coeffs = solution[n_coefficients : 2 * n_coefficients]

            if trailing_edge_solution == "fit":
                le_weight = float(solution[-2])
                te_thickness = max(float(solution[-1]), 0.0)
            else:
                le_weight = float(solution[-1])
                te_thickness = float(te_thickness)

            upper_coeffs[0] = max(upper_coeffs[0], eps)
            lower_coeffs[0] = min(lower_coeffs[0], -eps)

            upper_curve = KulfanModifiedCST(
                coefficients=upper_coeffs,
                leading_edge_weight=le_weight,
                trailing_edge_thickness=te_thickness,
                surface_type="upper",
                n1=n1,
                n2=n2,
            )
            lower_curve = KulfanModifiedCST(
                coefficients=lower_coeffs,
                leading_edge_weight=le_weight,
                trailing_edge_thickness=te_thickness,
                surface_type="lower",
                n1=n1,
                n2=n2,
            )
        # else, if the vanilla version is used without modifiers, just use the
        # standard CST fit for upper and lower surfaces separately. These are
        # then turned into modified curves with the modifiers set to 0. There is
        # no real reason for this conversion apart from potential compatibility
        # issues, but the curve itself remains the same.
        else:
            if shared_leading_edge_radius:
                # a_l,0 = -a_u,0 couples the two surfaces: one block system
                # instead of the two separate CST fits
                M = np.block([
                    [Mx_upper, np.zeros((Mx_upper.shape[0], n_coefficients))],
                    [np.zeros((Mx_lower.shape[0], n_coefficients)), Mx_lower],
                ])
                M[:, 0] -= M[:, n_coefficients]
                M = np.delete(M, n_coefficients, axis=1)
                solution = np.linalg.lstsq(M, np.concatenate([y_upper, y_lower]), rcond=rcond)[0]
                solution = np.insert(solution, n_coefficients, -solution[0])
                upper_base = CSTCurve(solution[:n_coefficients], n1=n1, n2=n2)
                lower_base = CSTCurve(solution[n_coefficients:], n1=n1, n2=n2)
            else:
                upper_base = CSTCurve.fit(
                    upper_points,
                    num_coefficients=n_coefficients,
                    n1=n1,
                    n2=n2,
                    rcond=rcond,
                )
                lower_base = CSTCurve.fit(
                    lower_points,
                    num_coefficients=n_coefficients,
                    n1=n1,
                    n2=n2,
                    rcond=rcond,
                )
            upper_base.coefficients[0] = max(upper_base.coefficients[0], eps)
            lower_base.coefficients[0] = min(lower_base.coefficients[0], -eps)

            upper_curve = KulfanModifiedCST(
                coefficients=upper_base.coefficients,
                leading_edge_weight=0.0,
                trailing_edge_thickness=0.0,
                surface_type="upper",
                n1=n1,
                n2=n2,
            )
            lower_curve = KulfanModifiedCST(
                coefficients=lower_base.coefficients,
                leading_edge_weight=0.0,
                trailing_edge_thickness=0.0,
                surface_type="lower",
                n1=n1,
                n2=n2,
            )

        airfoil = cls(
            upper_surface=upper_curve,
            lower_surface=lower_curve,
            name=name,
            description=description,
        )
        airfoil.data_points = np.vstack([upper_points[::-1], lower_points[1:]])
        return airfoil

    @property
    def parameters(self) -> np.ndarray:
        """Return flattened Kulfan parameter vector for this airfoil.

        Math:
            p = [a_u, a_l, w_le, t_te]

        Args:
            None.

        Returns:
            np.ndarray: Flat parameter vector with shape [2K + 2].
        """
        return np.concatenate(
            [
                self.upper_surface.coefficients,
                self.lower_surface.coefficients,
                np.array(
                    [
                        self.upper_surface.leading_edge_weight,
                        self.upper_surface.trailing_edge_thickness,
                    ]
                ),
            ]
        )

    params = parameters

    @cached_property
    def camber_line(self) -> KulfanModifiedCST:
        """Returns the camber line: an exact Kulfan curve.

        Both surfaces carry the same leading-edge term, so the camber line has
        it as well, with the mean of the coefficients; the trailing-edge terms
        (+-t_te/2) cancel. (The thickness distribution is the CST curve of
        `CSTAirfoil`, where the leading-edge terms cancel.)

        Math:
            c(x) = C(x) S_{(a_u + a_l)/2}(x) + w_le x (1 - x)^{n + 0.5}

        Returns:
            KulfanModifiedCST: Camber curve (t_te = 0).
        """
        upper, lower = self.upper_surface, self.lower_surface
        coefficients = 0.5 * (upper.coefficients + lower.coefficients)
        return KulfanModifiedCST(
            coefficients, leading_edge_weight=upper.leading_edge_weight, trailing_edge_thickness=0.0,
            # the surface side only sets the sign of the (zero) trailing-edge term
            surface_type="upper" if coefficients[0] >= 0.0 else "lower", n1=upper.n1, n2=upper.n2,
        )

    def plot(
        self,
        title: Optional[str] = None,
        num_points: int = 2000,
        save_dir: Optional[str] = None,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Plot upper and lower Kulfan surfaces with parameter annotations.

        A dense chordwise grid is used for visualization quality. The parameter
        textbox displays fitted Kulfan coefficients and shared modifiers.

        Math:
            plot y_u(x), y_l(x) for x in [0, 1]

        Args:
            title (Optional[str]): Optional figure title.
            num_points (int): Number of x samples for plotting.
            save_dir (Optional[str]): Optional output image path.

        Returns:
            Tuple[plt.Figure, plt.Axes]: Matplotlib figure and axes objects.
        """
        x = np.linspace(0.0, 1.0, num_points)
        y_upper, y_lower = self.evaluate_at(x)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x, y_upper, "b-", label="Upper Kulfan Surface")
        ax.plot(x, y_lower, "r-", label="Lower Kulfan Surface")
        ax.set_title(title or "Kulfan Airfoil")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.legend(loc="best")

        upper_coeffs = np.round(self.upper_surface.coefficients, 4)
        lower_coeffs = np.round(self.lower_surface.coefficients, 4)
        w_le = self.upper_surface.leading_edge_weight
        t_te = self.upper_surface.trailing_edge_thickness

        row_fmt = "{:<14} " + " ".join(["{:>8.4f}"] * len(upper_coeffs))
        text = (
            row_fmt.format("Upper coeffs:", *upper_coeffs)
            + "\n"
            + row_fmt.format("Lower coeffs:", *lower_coeffs)
            + "\n"
            + f"{'LE weight:':<15} {w_le:>8.4f}\n"
            + f"{'TE thickness:':<14} {t_te:>8.4f}"
        )

        plt.subplots_adjust(bottom=0.245, top=0.925)
        plt.figtext(
            0.1,
            0.0275,
            text,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white"),
            linespacing=1.5,
        )

        if save_dir is not None:
            fig.savefig(save_dir)

        return fig, ax


class PARSECAirfoil(AirfoilBase):
    """Represent one PARSEC airfoil with NumPy curve models.

    Both surfaces are `PARSECCurve` polynomials sharing the leading-edge
    radius. The 11 PARSEC parameters (leading-edge radius, crest location and
    curvature of each surface, trailing-edge ordinate, thickness, direction and
    wedge angle) follow from the 12 coefficients, which have one degree of
    freedom less because |a_1| is shared. The torch version is
    `numfoil.torch.airfoil.PARSECAirfoil` (same polynomial, parameters and
    signs); the trailing-edge wedge angle gamma_te is positive for a normal
    airfoil.

    The geometry (surface ordinates, thickness, crests, edges, points) is
    shared with the other parameterizations in `AirfoilBase`; this class adds
    the PARSEC fit and the parameter-based constructor.

    Math:
        y_u(x) = sum_j a_u,j x^{p_j},  y_l(x) = sum_j a_l,j x^{p_j}
        p = [1/2, 1, 3/2, 2, 5/2, 3]
        a_u,1 = -a_l,1 = sqrt(2 r_le)

    Parameter layout:
        [r_le, x_z_u, y_z_u, k_z_u, x_z_l, y_z_l, k_z_l, y_te, t_te, theta_te, gamma_te]

    Args:
        upper_surface (PARSECCurve): Upper PARSEC curve (a_1 > 0).
        lower_surface (PARSECCurve): Lower PARSEC curve (a_1 < 0).
        surface_curve (BSpline2D, optional): Normalized B-spline through the
            airfoil data, when the airfoil was fitted to data.
        name (str): Short airfoil label.
        description (str): Optional long description.
    """

    def __init__(
        self,
        upper_surface: PARSECCurve,
        lower_surface: PARSECCurve,
        surface_curve: Optional[BSpline2D] = None,
        name: str = "",
        description: str = "",
    ):
        """Initialize a PARSEC airfoil from its upper and lower surface curves.

        Args:
            upper_surface (PARSECCurve): Upper surface curve.
            lower_surface (PARSECCurve): Lower surface curve.
            surface_curve (BSpline2D, optional): Normalized B-spline through
                the airfoil data. Defaults to None.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            None: Attributes are stored on the instance.
        """
        super().__init__(
            upper_surface, lower_surface, surface_curve=surface_curve, name=name, description=description,
        )
        self._validate_curves()

    def _validate_curves(self) -> None:
        """Validate that the two surfaces form one PARSEC airfoil.

        Math:
            a_u,1 >= 0 > a_l,1,
            r_le,u = r_le,l

        Args:
            None.

        Returns:
            None: Raises on incompatibility.
        """
        if self.upper_surface.surface_type != "upper":
            raise ValueError("upper_surface must be an upper surface (a_1 >= 0)")
        if self.lower_surface.surface_type != "lower":
            raise ValueError("lower_surface must be a lower surface (a_1 < 0)")
        if not np.isclose(
            self.upper_surface.leading_edge_radius,
            self.lower_surface.leading_edge_radius,
            rtol=1e-8,
            atol=1e-12,
        ):
            raise ValueError("Upper/lower surfaces must share the leading-edge radius")

    @classmethod
    def from_parsec_params(
        cls,
        r_le: float,
        x_z_u: float,
        y_z_u: float,
        k_z_u: float,
        x_z_l: float,
        y_z_l: float,
        k_z_l: float,
        y_te: float = 0.0,
        t_te: float = 0.0,
        theta_te: float = 0.0,
        gamma_te: float = 0.0,
        name: str = "",
        description: str = "",
    ) -> "PARSECAirfoil":
        """Build an airfoil from the 11 PARSEC parameters.

        The trailing-edge thickness and wedge angle are split symmetrically
        over the two surfaces. Angles are in radians; the wedge angle
        ``gamma_te`` is positive for a normal trailing edge, where the upper
        surface comes down onto the lower one (same definition as
        `AirfoilBase.trailing_edge_wedge_angle`).

        Math:
            y_te,u = y_te + t_te / 2,  y_te,l = y_te - t_te / 2
            y'_u(1) = tan(theta_te - gamma_te / 2)
            y'_l(1) = tan(theta_te + gamma_te / 2)

        Args:
            r_le (float): Leading-edge radius, shared by both surfaces.
            x_z_u (float): Chordwise location of the upper crest.
            y_z_u (float): Ordinate of the upper crest.
            k_z_u (float): Second derivative y'' at the upper crest.
            x_z_l (float): Chordwise location of the lower crest.
            y_z_l (float): Ordinate of the lower crest.
            k_z_l (float): Second derivative y'' at the lower crest.
            y_te (float): Trailing-edge ordinate (camber at x=1).
            t_te (float): Trailing-edge thickness.
            theta_te (float): Trailing-edge direction (camber angle at x=1).
            gamma_te (float): Trailing-edge wedge angle, positive for a normal
                airfoil.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            PARSECAirfoil: Instantiated airfoil object.
        """
        t_te = abs(t_te)
        upper_curve = PARSECCurve.from_parameters(
            r_le, x_z_u, y_z_u, k_z_u,
            y_te=y_te + t_te / 2.0,
            dy_te=np.tan(theta_te - gamma_te / 2.0),
            surface_type="upper",
        )
        lower_curve = PARSECCurve.from_parameters(
            r_le, x_z_l, y_z_l, k_z_l,
            y_te=y_te - t_te / 2.0,
            dy_te=np.tan(theta_te + gamma_te / 2.0),
            surface_type="lower",
        )
        return cls(
            upper_surface=upper_curve,
            lower_surface=lower_curve,
            name=name,
            description=description,
        )

    @classmethod
    def fit(
        cls,
        upper_points: np.ndarray,
        lower_points: np.ndarray,
        name: str = "",
        description: str = "",
    ) -> "PARSECAirfoil":
        """Fit a PARSEC airfoil to upper and lower surface points.

        PARSEC curves are linear in their coefficients, so the fit is a linear
        least-squares problem in the 12 coefficients [a_u, a_l], with three
        linear equality constraints:

        - a_u,1 + a_l,1 = 0: one leading-edge radius for both surfaces;
        - sum(a_u) = y_u(1) and sum(a_l) = y_l(1): the trailing edge is taken
          from the last data points, like ``trailing_edge_solution="data"`` in
          `KulfanAirfoil.fit`.

        The PARSEC parameters follow from the fitted coefficients
        (`parameters`).

        Math:
            min ||M_u a_u - y_u||^2 + ||M_l a_l - y_l||^2
            s.t. a_u,1 + a_l,1 = 0,  sum(a_u) = y_u,N,  sum(a_l) = y_l,N

        Args:
            upper_points (np.ndarray): Upper surface points [N_u, 2], from the
                leading edge to the trailing edge, normalized chord.
            lower_points (np.ndarray): Lower surface points [N_l, 2], same
                direction.
            name (str): Airfoil short name.
            description (str): Optional textual description.

        Returns:
            PARSECAirfoil: Fitted airfoil object.
        """
        upper = np.asarray(upper_points, dtype=float)
        lower = np.asarray(lower_points, dtype=float)
        M_upper = PARSECCurve.basis(np.clip(upper[:, 0], 0.0, 1.0))  # [N_u, 6]
        M_lower = PARSECCurve.basis(np.clip(lower[:, 0], 0.0, 1.0))  # [N_l, 6]
        M = np.block([
            [M_upper, np.zeros_like(M_upper)],
            [np.zeros_like(M_lower), M_lower],
        ])  # [N_u + N_l, 12]
        y = np.concatenate([upper[:, 1], lower[:, 1]])

        G = np.zeros((3, 12))
        G[0, [0, 6]] = 1.0      # a_u,1 + a_l,1 = 0 (shared leading-edge radius)
        G[1, :6] = 1.0          # y_u(1) = sum(a_u)
        G[2, 6:] = 1.0          # y_l(1) = sum(a_l)
        h = np.array([0.0, upper[-1, 1], lower[-1, 1]])

        coefficients = equality_constrained_lstsq(M, y, G, h)
        airfoil = cls(
            upper_surface=PARSECCurve(coefficients[:6]),
            lower_surface=PARSECCurve(coefficients[6:]),
            name=name,
            description=description,
        )
        airfoil.data_points = np.vstack([upper[::-1], lower[1:]])
        return airfoil

    @property
    def parameters(self) -> np.ndarray:
        """Return the 11 PARSEC parameters, angles in radians.

        Same layout as `numfoil.torch.airfoil.PARSECAirfoil.parameters`; the wedge angle is
        positive for a normal airfoil and equals `trailing_edge_wedge_angle`.

        Math:
            y_te = (y_te,u + y_te,l) / 2,  t_te = |y_te,u - y_te,l|
            theta_te = (atan(y'_u(1)) + atan(y'_l(1))) / 2
            gamma_te = atan(y'_l(1)) - atan(y'_u(1))

        Args:
            None.

        Returns:
            np.ndarray: [r_le, x_z_u, y_z_u, k_z_u, x_z_l, y_z_l, k_z_l,
            y_te, t_te, theta_te, gamma_te].
        """
        r_le, x_z_u, y_z_u, k_z_u, y_te_u, dy_te_u = self.upper_surface.parameters
        _, x_z_l, y_z_l, k_z_l, y_te_l, dy_te_l = self.lower_surface.parameters
        return np.array([
            r_le,
            x_z_u, y_z_u, k_z_u,
            x_z_l, y_z_l, k_z_l,
            0.5 * (y_te_u + y_te_l),
            abs(y_te_u - y_te_l),
            0.5 * (np.arctan(dy_te_u) + np.arctan(dy_te_l)),
            np.arctan(dy_te_l) - np.arctan(dy_te_u),
        ])

    params = parameters

    @cached_property
    def thickness_distribution(self) -> PARSECCurve:
        """Returns the thickness distribution: an exact PARSEC polynomial, with
        the difference of the coefficients.

        Math:
            t(x) = sum_j (a_u,j - a_l,j) x^{p_j}

        Returns:
            PARSECCurve: Thickness curve.
        """
        return PARSECCurve(self.upper_surface.coefficients - self.lower_surface.coefficients)

    @cached_property
    def camber_line(self) -> PARSECCurve:
        """Returns the camber line: an exact PARSEC polynomial, with the mean
        of the coefficients (a_1 = 0: the nose radius is shared).

        Math:
            c(x) = sum_j (a_u,j + a_l,j) / 2 x^{p_j}

        Returns:
            PARSECCurve: Camber curve.
        """
        return PARSECCurve(0.5 * (self.upper_surface.coefficients + self.lower_surface.coefficients))

    @cached_property
    def surface(self) -> CSTAirfoilSurface:
        """Return a perimeter-parameterized surface wrapper.

        Math:
            u in [0, 0.5] -> upper,  u in [0.5, 1] -> lower

        Args:
            None.

        Returns:
            CSTAirfoilSurface: Wrapper around both PARSEC curves.
        """
        return CSTAirfoilSurface(self.upper_surface, self.lower_surface)


class NACA4Airfoil(AirfoilBase):
    """Creates a NACA 4 series :py:class:`Airfoil` from digit input.
    NACA code format "NACAcxtt":
        - c: maximum camber value * 100
        - x: chordwise location of maximum camber * 10
        - tt: maximum thickness * 100

    Args:
        naca_code: 4-digit NACA airfoil code, i.e. "naca0012" or "0012"

    Keyword Arguments:
        te_closed: Sets if the trailing-edge of the airfoil is closed.
            Defaults to False.

    Attributes:
        max_camber: Maximum camber as a percentage of the chord. Valid
            inputs range from 0-9 % maximum camber. Defaults to 0.
        camber_location: Location of maximum camber in tenths of the
            chord length. A value of 1 would mean 10% of the chord.
            Defaults to 0.
        max_thickness: Maximum thickness as a percentage of the chord.
    """

    def __init__(
        self, naca_code: str, *, te_closed: bool = False,
    ):
        self.max_camber, self.camber_location, self.max_thickness = self.parse_naca_code(
            naca_code
        )
        if (self.max_camber == 0) ^ (self.camber_location == 0):
            raise ValueError(
                "Non-zero camber value cannot have 0 as chordwise location."
            )

        self.te_closed = te_closed

        self.description = f"NACA 4-series airfoil with max camber {self.max_camber*100:.1f}% at {self.camber_location*100:.1f}% chord and max thickness {self.max_thickness*100:.1f}%."

    @property
    def cambered(self) -> bool:
        """Returns if the current :py:class:`Airfoil` is cambered."""
        return self.max_camber != 0 and self.camber_location != 0

    @cached_property
    def naca_camber_curve(self):
        class Camberline(Curve):
            def __init__(self, m, p):
                self.max_camber = m
                self.camber_location = p

            @property
            def cambered(self) -> bool:
                """Returns if the current :py:class:`Airfoil` is cambered."""
                return self.max_camber != 0 and self.camber_location != 0

            def evaluate_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
                """Returns camber-line points at the supplied ``x``.
                Args:
                    x: Chord-line fractions (0 = LE, 1 = TE), length n
                Returns:
                    np.ndarray: Camber-line points at x, with shape (n, 2)
                """
                # Setting up chord-line and camber-line point arrays
                x = ensure_1d_vector(x)
                pts_c = np.zeros((x.size, 2))
                pts_c[:, 0] = x

                # Localizing inputs for speed and clarity
                m = self.max_camber
                p = self.camber_location

                if self.cambered:
                    fwd, aft = x <= p, x > p  # Indices before and after max ordinate
                    pts_c[fwd, 1] = (m / (p ** 2)) * (2 * p * x[fwd] - x[fwd] ** 2)
                    pts_c[aft, 1] = (m / (1 - p) ** 2) * (
                        (1 - 2 * p) + 2 * p * x[aft] - x[aft] ** 2
                    )
                return pts_c

            def first_deriv_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
                """Returns the camber-line tangent vector at supplied ``x``."""
                # Setting up chord-line and camber-line tangent arrays
                x = ensure_1d_vector(x)
                t_c = np.repeat(
                    np.array([[1, 0]], dtype=np.float64), repeats=x.size, axis=0
                )

                # Localizing inputs for speed and clarity
                m = self.max_camber
                p = self.camber_location

                if self.cambered:
                    fwd, aft = x <= p, x > p  # Indices before and after max ordinate
                    t_c[fwd, 1] = (2 * m / p ** 2) * (p - x[fwd])
                    t_c[aft, 1] = (2 * m / (1 - p) ** 2) * (p - x[aft])

                return t_c

            def __call__(self, x: Union[float, np.ndarray]) -> np.ndarray:
                return self.evaluate_at(x)

        return Camberline(self.max_camber, self.camber_location)

    def camber_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
        """Returns camber-line ordinates at the supplied ``x``."""
        return self.camber_line.evaluate_at(x)[:, 1]

    @cached_property
    def naca_thickness_distribution(self):
        class ThicknessDistribution(Curve):
            def __init__(self, t, te):
                self.max_thickness = t
                self.te_closed = te

            def half_thickness_at(self, x: np.ndarray) -> np.ndarray:
                """Calculates the NACA-4 series 'Half-Thickness' y_t at ``x``.

                Args:
                    x: Chord-line fraction (0 = LE, 1 = TE)
                Returns:
                    y_t: Half-thickness at x.
                """
                x = ensure_1d_vector(x)
                return (self.max_thickness / 0.2) * (
                    0.2969 * np.sqrt(x)
                    - 0.1260 * x
                    - 0.3516 * (x ** 2)
                    + 0.2843 * (x ** 3)
                    - (0.1036 if self.te_closed else 0.1015) * (x ** 4)
                )

            def evaluate_at(self, x: Union[float, np.ndarray]) -> np.ndarray:
                """Returns thickness distribution points at the supplied ``x``.
                Args:
                    x: Chord-line fractions (0 = LE, 1 = TE), length n
                Returns:
                    np.ndarray: Thickness distribution points at x, with shape (n, 2)
                """
                x = ensure_1d_vector(x)
                pts_t = np.zeros((x.size, 2))
                pts_t[:, 0] = x
                pts_t[:, 1] = self.half_thickness_at(x) * 2
                return pts_t

            def __call__(self, x: Union[float, np.ndarray]) -> np.ndarray:
                return self.evaluate_at(x)

        return ThicknessDistribution(self.max_thickness, self.te_closed)

    def offset_vectors_at(self, x: np.ndarray) -> np.ndarray:
        """Returns half-thickness magnitude vectors at ``x``."""
        n_c = self.naca_camber_curve.normal_at(x)  # Camber normal-vectors
        y_t = self.naca_thickness_distribution.half_thickness_at(x)  # Half thicknesses
        return np.multiply(n_c, y_t.reshape(x.size, 1), out=n_c)

    def plot(self, *args, show: bool = True, **kwargs):
        """Specializes the :py:class:`Airfoil` plot with a title."""
        # Turning off plot display to be able to display after the
        # title is added to the plot
        fig, ax = super().plot(*args, **kwargs, show=False)
        ax.set_title(
            "{name} {te_shape} Trailing-Edge Airfoil".format(
                name=self.name, te_shape="Closed" if self.te_closed else "Open"
            )
        )
        plt.show() if show else ()  # Rendering plot window if show is true
        return fig, ax

    @property
    def name(self) -> str:
        """Returns the name of the airfoil from current attributes."""
        return "NACA{m:.0f}{p:.0f}{t:02.0f}".format(
            m=self.max_camber * 100,
            p=self.camber_location * 10,
            t=self.max_thickness * 100,
        )

    def __repr__(self) -> str:
        """Overwrites string repr. to include airfoil name."""
        return re.sub(
            AIRFOIL_REPR_REGEX, f".{self.name}Airfoil", super().__repr__()
        )

    @staticmethod
    def parse_naca_code(naca_code: str) -> Tuple[float, float, float]:
        """Parses a ``naca_code`` into the 3 (scaled) values needed:
        max camber, max camber location, and maximum thickness.

        Note:
            ``naca_code`` can include the prefix "naca" or "NACA".

        Raise:
            ValueError: If a``naca_code`` is supplied with
                missing digits or invalid characters.

        Returns:
            Tuple(float, float, float):
                max camber, max camber location, max thickness.
        """
        digits = naca_code.upper().strip("NACA")
        if len(digits) == 4 and all(d.isdigit() for d in digits):
            max_camber, camber_location, max_t1, max_t2 = map(int, digits)
            return (
                max_camber / 100,
                camber_location / 10,
                float(f".{max_t1}{max_t2}")  # 0."t1""t2"
            )
        else:
            raise ValueError("NACA code must contain 4 numbers")

    # For compatibility, individual curves are also represented as splines
    @cached_property
    def upper_surface(self) -> ParametricCurve:
        """Returns the upper surface curve of the airfoil as Bspline."""
        x = cosine_spacing(0, 1, num=200)
        return BSpline2D(
            self.camber_line.evaluate_at(x) + self.offset_vectors_at(x)
        )

    @cached_property
    def lower_surface(self) -> ParametricCurve:
        """Returns the lower surface curve of the airfoil as Bspline."""
        x = cosine_spacing(0, 1, num=200)
        return BSpline2D(
            self.camber_line.evaluate_at(x) - self.offset_vectors_at(x)
        )

    @cached_property
    def surface(self)-> ParametricCurve:
        x = cosine_spacing(0, 1, num=200)
        return BSpline2D(
            np.vstack([
                (self.camber_line.evaluate_at(x) + self.offset_vectors_at(x))[::-1],
                (self.camber_line.evaluate_at(x) - self.offset_vectors_at(x))[1:]
            ])
        )

    @cached_property
    def camber_line(self) -> ParametricCurve:
        """Returns the camber line curve of the airfoil as Bspline."""
        return BSpline2D(
            self.naca_camber_curve.evaluate_at(cosine_spacing(0, 1, num=200))
        )

    @cached_property
    def thickness_distribution(self) -> ParametricCurve:
        """Returns the thickness distribution curve of the airfoil as Bspline."""
        return BSpline2D(
            self.naca_thickness_distribution.evaluate_at(cosine_spacing(0, 1, num=200))
        )

    def to_bspline_airfoil(self) -> BsplineAirfoil:
        """Converts the NACA4Airfoil to a BsplineAirfoil by fitting a spline to the airfoil points."""
        x = cosine_spacing(0, 1, num=200)
        return BsplineAirfoil.from_coordinate_array(
            np.vstack([
                (self.camber_line.evaluate_at(x) + self.offset_vectors_at(x))[::-1],
                (self.camber_line.evaluate_at(x) - self.offset_vectors_at(x))[1:]
            ])
        )



