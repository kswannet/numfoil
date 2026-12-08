"""Differentiable, batched PyTorch versions of the numfoil airfoils.

Every class here mirrors the NumPy class of the same name in
`numfoil.geometry.airfoil`: `AirfoilBase` holds the geometry shared by all
parameterizations (surface ordinates, thickness, camber, crests, leading- and
trailing-edge quantities, points), defined on top of an upper and a lower
surface curve from `numfoil.torch.curve`; the subclasses add the
parameter-based constructors and the fits:

- `BsplineAirfoil`: two `BSpline2D` surfaces, converted from NumPy.
- `BezierAirfoil`: two `Bezier` surfaces, fit with fixed control-point x.
- `CSTAirfoil`: two `CSTCurve` surfaces with a shared trailing-edge thickness.
- `KulfanAirfoil`: `CSTAirfoil` with Kulfan's shared leading-edge weight
  (`KulfanModifiedCST`); the parameterization of the GADes training data.
- `PARSECAirfoil`: two `PARSECCurve` surfaces with a shared nose radius.

The conventions of `numfoil.torch.curve` hold here too: "batched in, batched
out", dtype and device follow the inputs, everything is differentiable, and
the classes are plain classes (not ``nn.Module``). Points are returned as
(x, value) and angles in radians, as in NumPy. Former torch names are kept
as aliases (``TorchKulfanAirfoil``, ``TorchPARSECAirfoil``, ``forward``,
``parsec_params``, ...).
"""

import copy
import warnings
from typing import List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..data.repair import repair_negative_thickness_points_torch as fix_t
from ..geometry.fitting import equality_constrained_lstsq
from ..util import chebyshev_nodes, cosine_spacing
from .curve import (
    BSpline2D,
    Bezier,
    CSTCurve,
    Curve,
    Device,
    ExplicitCurve,
    KulfanModifiedCST,
    PARSECCurve,
    TensorLike,
)
from .parameterization import PARSEC

import matplotlib.pyplot as plt

#: Offset from the trailing edge for the trailing-edge tangents (as in NumPy)
EPS = 1e-12

Name = Optional[Union[str, List[str]]]


# TODO : make airfoil class with dependcy injection of curve types, a truly
# generic airfoil class with CST, Bezier, etc curve support and universal fit
# method. (AirfoilBase is now the generic class for every curve type; a
# universal fit method is still open.)


class AirfoilBase:
    """Base class of the torch airfoils: the geometry of two surface curves.

    Mirrors `numfoil.geometry.airfoil.AirfoilBase`. An airfoil is an upper and
    a lower surface curve, both running from the leading edge (curve
    parameter 0) to the trailing edge (1), with the same batch layout. All
    geometry is defined here and works for explicit curves y(x) (CST, Kulfan,
    PARSEC) and parametric curves (B-spline, Bezier) alike: for a parametric
    surface, the ordinate at x is evaluated at the curve parameter where the
    surface reaches x (`ParametricCurve.parameter_at_x`), exactly instead of
    NumPy's interpolation between 200 points.

    Maxima (crests, maximum thickness and camber) are found on a grid and
    refined by Newton steps (`numfoil.torch.curve.Curve._maximize`); NumPy uses
    ``scipy.optimize``. The results agree with NumPy to the accuracy of
    NumPy's optimizer, and their locations are differentiable here.

    Args:
        upper_surface (Curve): Upper surface curve.
        lower_surface (Curve): Lower surface curve.
        surface_curve (optional): The NumPy B-spline through the airfoil
            data, if known; kept for reference only.
        name (str | list[str], optional): Airfoil name, or one name per
            airfoil of a batch.
        description (str): Full name of the airfoil.
        device (torch.device | str, optional): Device to move the surfaces to.
    """

    def __init__(
        self,
        upper_surface: Curve,
        lower_surface: Curve,
        surface_curve=None,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ):
        """Initialize an airfoil from its upper and lower surface curves.

        Args:
            upper_surface (Curve): Upper surface, leading to trailing edge.
            lower_surface (Curve): Lower surface, same direction.
            surface_curve (optional): NumPy B-spline through the data.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.

        Returns:
            None: Attributes are stored on the instance.
        """
        if device is not None:
            upper_surface, lower_surface = upper_surface.to(device=device), lower_surface.to(device=device)
        self._upper_surface = upper_surface
        self._lower_surface = lower_surface
        self.surface_curve = surface_curve
        self.name = name
        self.description = description.replace(" AIRFOIL", "") if description else ""
        # the input points, set by the fits
        self.data_points = None
        if upper_surface.batch_size != lower_surface.batch_size or upper_surface.is_batched != lower_surface.is_batched:
            raise ValueError(
                "Upper and lower surfaces must have the same batch layout, got "
                f"{upper_surface.batch_size} (batched: {upper_surface.is_batched}) and "
                f"{lower_surface.batch_size} (batched: {lower_surface.is_batched})"
            )

    @property
    def upper_surface(self) -> Curve:
        """The upper surface curve of the parameterization."""
        return self._upper_surface

    @upper_surface.setter
    def upper_surface(self, curve: Curve) -> None:
        """Replace the upper surface (used by the thickness repair and `to`)."""
        self._upper_surface = curve

    @property
    def lower_surface(self) -> Curve:
        """The lower surface curve of the parameterization."""
        return self._lower_surface

    @lower_surface.setter
    def lower_surface(self, curve: Curve) -> None:
        """Replace the lower surface (used by the thickness repair and `to`)."""
        self._lower_surface = curve

    # ------------------------------------------------------------------ #
    # Batch layout, dtype and device
    # ------------------------------------------------------------------ #
    @property
    def batch_size(self) -> int:
        """Number of airfoils B (1 for an unbatched airfoil)."""
        # sanity check, shouldn't trigger due to earlier validation, but just in case
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces have different batch sizes: "
                f"{self.upper_surface.batch_size} and {self.lower_surface.batch_size}"
            )
        return self.upper_surface.batch_size

    @property
    def is_batched(self) -> bool:
        """Whether the airfoil was built from batched parameters."""
        return self.upper_surface.is_batched

    def __len__(self) -> int:
        """Number of airfoils B."""
        return self.batch_size

    @property
    def num(self) -> int:
        """Number of airfoils included (formerly ``params.shape[0]``, which gave
        the number of parameters for a single airfoil)"""
        return self.batch_size

    @property
    def dtype(self) -> torch.dtype:
        """dtype of the surfaces."""
        return self.upper_surface.dtype

    @property
    def device(self) -> torch.device:
        """Device of the surfaces."""
        return self.upper_surface.device

    @property
    def eps(self) -> float:
        """Machine epsilon of the airfoil's dtype."""
        return self.upper_surface.eps

    def to(self, device: Device = None, dtype: Optional[torch.dtype] = None) -> "AirfoilBase":
        """Return a copy on another device and/or dtype (differentiable).

        Args:
            device (torch.device | str, optional): Target device.
            dtype (torch.dtype, optional): Target dtype.

        Returns:
            AirfoilBase: Converted copy.
        """
        new = copy.copy(self)
        new.upper_surface = self.upper_surface.to(device=device, dtype=dtype)
        new.lower_surface = self.lower_surface.to(device=device, dtype=dtype)
        return new

    def __getitem__(self, idx: int) -> "AirfoilBase":
        """Get a single airfoil from the batch.
        Should make indexing possible.

        Args:
            idx (int): Index of the airfoil to retrieve (a slice gives a batch).
        Returns:
            AirfoilBase: A new instance containing only the selected airfoil.
        """
        if not self.is_batched:
            raise IndexError("Cannot index into a non-batched airfoil.")
        return type(self)(
            upper_surface=self.upper_surface[idx],
            lower_surface=self.lower_surface[idx],
            # a single name (str) is kept; indexing it gave one character
            name=self.name[idx] if isinstance(self.name, list) else self.name,
            description=self.description,
        )

    def _prepare_input(self, x: TensorLike) -> torch.Tensor:
        """Chordwise locations as [1, X] (shared) or [B, X] (see `Curve._prepare_input`)."""
        return self.upper_surface._prepare_input(x)

    def _batch_output(self, value: torch.Tensor, x: Optional[TensorLike] = None) -> torch.Tensor:
        """Remove the batch dimension for an unbatched airfoil (see
        `Curve._batch_output`)."""
        return self.upper_surface._batch_output(value, x)

    def _column(self, value: float) -> torch.Tensor:
        """A location for every airfoil, [B, 1], in the airfoil's dtype."""
        return torch.full((self.batch_size, 1), value, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------ #
    # Surfaces, thickness and camber
    # ------------------------------------------------------------------ #
    @property
    def surface(self) -> None:
        raise NotImplementedError(
            f"Torch based {type(self).__name__} parameterization does not support a single unified surface curve representation."
            " Use upper_surface and lower_surface separately."
        )

    @staticmethod
    def _graph(curve: Curve, x: torch.Tensor) -> torch.Tensor:
        """A surface as a graph: its ordinate y at chordwise locations x.

        An explicit curve is evaluated directly; a parametric curve at the
        parameter u where it reaches x (`ParametricCurve.parameter_at_x`).

        Math:
            explicit: y(x);   parametric: y(u) with x(u) = x

        Args:
            curve (Curve): The surface.
            x (torch.Tensor): Prepared chordwise locations [1 or B, X].

        Returns:
            torch.Tensor: Ordinates [B, X].
        """
        if isinstance(curve, ExplicitCurve):
            return curve.ordinate_at(x)
        return curve.evaluate_at(curve.parameter_at_x(x))[..., 1]

    def upper_surface_at(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate upper surface at given x locations.

        A parametric surface (Bezier, B-spline) is evaluated at the curve
        parameter where it reaches x (`_graph`).

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            y_upper: Upper surface y-coordinates, shape ((batch,) n_points)
        """
        return self._batch_output(self._graph(self.upper_surface, self._prepare_input(x)), x)

    def lower_surface_at(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate lower surface at given x locations.

        A parametric surface (Bezier, B-spline) is evaluated at the curve
        parameter where it reaches x (`_graph`).

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            y_lower: Lower surface y-coordinates, shape ((batch,) n_points)
        """
        return self._batch_output(self._graph(self.lower_surface, self._prepare_input(x)), x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate upper and lower surfaces.

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            (y_upper, y_lower), both shape ((batch,) n_points)
        """
        return self.upper_surface_at(x), self.lower_surface_at(x)

    evaluate_at = forward  # the NumPy name
    __call__ = forward

    def thickness_at(self, x: torch.Tensor) -> torch.Tensor:
        """Local thickness t(x) = y_upper(x) - y_lower(x)"""
        y_upper, y_lower = self.forward(x)
        return y_upper - y_lower

    def camber_at(self, x: torch.Tensor) -> torch.Tensor:
        """Local camber c(x) = (y_upper(x) + y_lower(x)) / 2

        Args:
            x: Chordwise locations, shape (n_points,)
        Returns:
            c: Camber values, shape ((batch,) n_points)
        """
        y_upper, y_lower = self.forward(x)
        return (y_upper + y_lower) / 2

    def _extremum(self, curve: Curve, sign: Optional[float] = None) -> torch.Tensor:
        """The point of a curve where sign * y is largest, per airfoil.

        Searched over the curve's own parameter: x of an explicit curve, u of a
        parametric one. The largest y over u is the largest over x (x(u)
        increases along an airfoil curve), so a parametric curve needs no
        x -> u inversion here. Used for the crests (on the surfaces) and for
        the maximum thickness and camber (on `thickness_distribution` and
        `camber_line`), with the derivatives of the curve itself
        (`Curve._maximize`: grid, then Newton steps).

        Math:
            p* = argmax_p s y(p),  point = [x(p*), y(p*)]
            s = +1 (maximum), -1 (minimum), or the sign of the largest |y|

        Args:
            curve (Curve): The curve, batched like the airfoil.
            sign (float, optional): +1 or -1; if None, the sign of the largest
                |y| on the grid, per airfoil (for the camber).

        Returns:
            torch.Tensor: The point [x, y], shape [B, 2].
        """
        explicit = isinstance(curve, ExplicitCurve)

        def derivatives(p: torch.Tensor) -> List[torch.Tensor]:
            """y and its first two derivatives with respect to the curve parameter p [B, X]."""
            if explicit:
                return [curve.ordinate_at(p), curve.first_deriv_at(p), curve.second_deriv_at(p)]
            return [curve.evaluate_at(p)[..., 1], curve.first_deriv_at(p)[..., 1], curve.second_deriv_at(p)[..., 1]]

        if sign is None:
            with torch.no_grad():
                values = derivatives(self._search_grid.expand(self.batch_size, -1))[0]           # [B, G]
                largest = torch.gather(values, -1, values.abs().argmax(dim=-1, keepdim=True))    # [B, 1]
                sign = torch.where(largest < 0, -1.0, 1.0).to(self.dtype)
        p = Curve._maximize(lambda p: [sign * v for v in derivatives(p)], self._search_grid, self.batch_size)
        return curve.evaluate_at(p.unsqueeze(-1))[:, 0]                                         # [B, 2]

    @property
    def _search_grid(self) -> torch.Tensor:
        """Grid for the maxima: 1001 cosine-spaced values of the curve
        parameter without the end points (where the slope of a round nose is
        infinite)."""
        return torch.as_tensor(cosine_spacing(0, 1, 1001)[1:-1], dtype=self.dtype, device=self.device)

    @property
    def max_thickness(self) -> torch.Tensor:
        """Find maximum thickness and its location.

        The maximum of `thickness_distribution`, found on a grid and refined
        by Newton steps with the curve's own derivatives (`_extremum`), so the
        location is differentiable (formerly the largest of 2000 grid values).
        Returned as [x, value], as in NumPy (formerly the tuple (t_max, x_max)).

        Returns:
            torch.Tensor: [x_max, t_max], shape ((batch,) 2)
        """
        return self._batch_output(self._extremum(self.thickness_distribution, 1.0))

    @property
    def max_camber(self) -> torch.Tensor:
        """
        Find maximum camber and its location.

        The largest camber magnitude of `camber_line`, with its sign preserved
        (`_extremum`). Returned as [x, value], as in NumPy (formerly the tuple
        (c_max, x_max)).

        Returns:
            torch.Tensor: [x_max, c_max], shape ((batch,) 2)
        """
        return self._batch_output(self._extremum(self.camber_line))

    @property
    def thickness_distribution(self) -> Curve:
        """The thickness distribution as a curve: the fallback.

        The interpolating B-spline through the thickness at 200 cosine-spaced
        x (`BSpline2D.fit`, the spline of NumPy's ``thickness_distribution``),
        for airfoil classes without an exact thickness curve: `BsplineAirfoil`,
        and `BezierAirfoil` with free control-point x (~1e-6 chord off). The
        other classes override it with the exact curve of their own family.
        (Formerly a Kulfan curve least-squares fitted to the samples, exact
        only for CST and Kulfan airfoils, up to 6e-4 off for the others.)

        Returns:
            Curve: Thickness curve [x, t], batched like the airfoil.
        """
        x = torch.as_tensor(cosine_spacing(0, 1, 200), device=self.device, dtype=self.dtype)
        thickness = self.thickness_at(x)  # [(B,) 200]
        return BSpline2D.fit(torch.stack([x.expand_as(thickness), thickness], dim=-1))  # points [(B,) 200, 2]

    @property
    def camber_line(self) -> Curve:
        """The camber line as a curve: the fallback (see
        `thickness_distribution`), the interpolating B-spline through the
        camber at 200 cosine-spaced x.

        Returns:
            Curve: Camber curve [x, c], batched like the airfoil.
        """
        x = torch.as_tensor(cosine_spacing(0, 1, 200), device=self.device, dtype=self.dtype)
        camber = self.camber_at(x)  # [(B,) 200]
        return BSpline2D.fit(torch.stack([x.expand_as(camber), camber], dim=-1))  # points [(B,) 200, 2]

    @property
    def area(self, n_points: int = 1000) -> torch.Tensor:
        """
        Compute airfoil cross-sectional area using numerical integration.

        Args:
            n_points: Number of chordwise points for integration.

        Returns:
            Airfoil area, shape (batch,)
        """
        # cosine-spaced, as in NumPy (formerly linspace)
        x = torch.as_tensor(cosine_spacing(0, 1, n_points), device=self.device, dtype=self.dtype)
        t = self.thickness_at(x)  # shape (batch, n_points)

        # Numerical integration using the trapezoidal rule
        area = torch.trapz(t, x, dim=-1)  # shape (batch,)

        return area

    # ------------------------------------------------------------------ #
    # Crests and edges
    # ------------------------------------------------------------------ #
    @property
    def leading_edge_radius(self) -> torch.Tensor:
        """
        Leading edge radius from the curvature at the nose.

        r_LE = 1 / |κ(0)|, with the mean nose curvature of the upper and lower
        surface, from their exact nose radii (`Curve.leading_edge_radius`:
        closed form for CST, Kulfan and PARSEC, the curvature at u = 0 for
        B-spline and Bezier). When both surfaces have the same nose radius
        (PARSEC) this is that radius. When they differ, as in most CST,
        Kulfan, Bezier and B-spline fits, the curvature jumps at the nose and
        this is the harmonic mean of the two; they are
        ``upper_surface.leading_edge_radius`` and
        ``lower_surface.leading_edge_radius``. As in NumPy.

        (Formerly the curvature at x = 1e-8, off by up to ~3e-4 for a round
        explicit nose, ~9e-4 in float32.)

        Math:
            r_le = 1 / (0.5 * (1 / r_u + 1 / r_l))

        Returns:
            LE radius, shape (batch,)
        """
        # Nose curvature of upper and lower surfaces (1 / 0 = inf for a sharp nose)
        kappa_upper = 1.0 / self.upper_surface.leading_edge_radius
        kappa_lower = 1.0 / self.lower_surface.leading_edge_radius

        kappa_avg = (torch.abs(kappa_upper) + torch.abs(kappa_lower)) / 2

        # Avoid division by zero: a flat nose (zero curvature) has an infinite
        # radius (formerly 1 / (kappa + eps), which gave 1 / eps there and
        # shifted every other value by eps)
        flat = kappa_avg == 0
        return torch.where(flat, torch.inf, 1.0 / torch.where(flat, 1.0, kappa_avg))

    @property
    def upper_crest(self) -> torch.Tensor:
        """
        Find upper crest point (max y) and its x-location.

        Found on a grid and refined by Newton steps (`_extremum`)
        (formerly the largest of 2000 grid values).

        Returns:
            torch.Tensor: [x_crest, y_crest], shape ((batch,) 2)
        """
        return self._batch_output(self._extremum(self.upper_surface, 1.0))

    @property
    def lower_crest(self) -> torch.Tensor:
        """
        Find lower crest point (min y) and its x-location.

        Found on a grid and refined by Newton steps (`_extremum`)
        (formerly the smallest of 2000 grid values).

        Returns:
            torch.Tensor: [x_crest, y_crest], shape ((batch,) 2)
        """
        return self._batch_output(self._extremum(self.lower_surface, -1.0))

    @property
    def upper_crest_curvature(self) -> torch.Tensor:
        """
        Compute curvature at upper crest point.

        Evaluated at the curve parameter of the crest (`find_u`: x for an
        explicit, u for a parametric surface), as in NumPy.

        Returns:
            Curvature at upper crest, shape (batch,)
        """
        # (formerly self.upper_surface.curvature, which did not exist)
        u_crest = self.upper_surface.find_u(self.upper_crest.unsqueeze(-2))  # [(B,) 1]
        return self.upper_surface.curvature_at(u_crest).squeeze(-1)

    @property
    def lower_crest_curvature(self) -> torch.Tensor:
        """
        Compute curvature at lower crest point.

        Evaluated at the curve parameter of the crest (`find_u`: x for an
        explicit, u for a parametric surface), as in NumPy.

        Returns:
            Curvature at lower crest, shape (batch,)
        """
        # (formerly self.lower_surface.curvature, which did not exist)
        u_crest = self.lower_surface.find_u(self.lower_crest.unsqueeze(-2))  # [(B,) 1]
        return self.lower_surface.curvature_at(u_crest).squeeze(-1)

    @property
    def trailing_edge(self) -> torch.Tensor:
        """The trailing-edge point, midway between the surface ends.

        Returns:
            torch.Tensor: [x, y], [(B,) 2].
        """
        end = self._column(1.0)
        point = 0.5 * (self.upper_surface.evaluate_at(end) + self.lower_surface.evaluate_at(end))[:, 0]
        return self._batch_output(point)

    @property
    def trailing_edge_thickness(self) -> torch.Tensor:
        """
        Actual trailing edge thickness at x=1.

        Returns:
            TE thickness, shape (batch,)
        """
        x_te = torch.tensor([1.0], device=self.device, dtype=self.dtype)
        return self.thickness_at(x_te).squeeze(-1)

    @property
    def leading_edge(self):
        """The leading-edge ordinate is undefined (as in NumPy)."""
        raise NotImplementedError("Leading edge undefined.")

    @property
    def trailing_edge_upper_vector(self) -> torch.Tensor:
        """Unit tangent of the upper surface at the trailing edge (pointing aft).

        Returns:
            torch.Tensor: [(B,) 2].
        """
        return self._batch_output(self.upper_surface.tangent_at(self._column(1.0 - EPS))[:, 0])

    @property
    def trailing_edge_lower_vector(self) -> torch.Tensor:
        """Unit tangent of the lower surface at the trailing edge (pointing aft).

        Returns:
            torch.Tensor: [(B,) 2].
        """
        return self._batch_output(self.lower_surface.tangent_at(self._column(1.0 - EPS))[:, 0])

    @property
    def trailing_edge_vector(self) -> torch.Tensor:
        """Unit tangent of the camber line at the trailing edge (pointing aft).

        The camber slope is the mean of the surface slopes.

        Math:
            c'(1) = (y_u'(1) + y_l'(1)) / 2,  v = [1, c'] / sqrt(1 + c'^2)

        Returns:
            torch.Tensor: [(B,) 2].
        """
        location = self._column(1.0 - EPS)
        upper = self.upper_surface.tangent_at(location)[:, 0]
        lower = self.lower_surface.tangent_at(location)[:, 0]
        slope = 0.5 * (upper[:, 1] / upper[:, 0] + lower[:, 1] / lower[:, 0])
        vector = torch.stack([torch.ones_like(slope), slope], dim=-1) / torch.sqrt(1.0 + slope**2).unsqueeze(-1)
        return self._batch_output(vector)

    @property
    def leading_edge_vector(self) -> torch.Tensor:
        """Unit direction of the camber line at the leading edge (pointing aft).

        The camber slope of a round nose is singular at x = 0 (for unequal
        surface nose terms), so, like NumPy's camber spline through 200
        cosine-spaced samples, the direction is taken over the first sample
        interval, from x = 0 to the first sample (x = 6.2e-5).

        Math:
            v ~ [x_1, c(x_1) - c(0)],  x_1 = first cosine sample of 200

        Returns:
            torch.Tensor: [(B,) 2].
        """
        x = torch.as_tensor(cosine_spacing(0, 1, 200)[:2], dtype=self.dtype, device=self.device)
        camber = self.camber_at(x.expand(self.batch_size, -1))            # [B, 2]
        vector = torch.stack([(x[1] - x[0]).expand(self.batch_size), camber[:, 1] - camber[:, 0]], dim=-1)
        return self._batch_output(vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True))

    @property
    def trailing_edge_wedge_angle(self) -> torch.Tensor:
        """Angle between the upper and lower surface at the trailing edge.

        Positive for a normal trailing edge, where the upper surface comes
        down onto the lower one; negative when the surfaces cross just before
        the trailing edge.

        Math:
            gamma_te = angle(t_lower) - angle(t_upper)

        Returns:
            torch.Tensor: Wedge angle in radians, [(B,)].
        """
        upper, lower = self.trailing_edge_upper_vector, self.trailing_edge_lower_vector
        return torch.atan2(lower[..., 1], lower[..., 0]) - torch.atan2(upper[..., 1], upper[..., 0])

    @property
    def trailing_edge_angle(self) -> torch.Tensor:
        """Angle of the camber line with the chord line at the trailing edge.

        Positive when the camber line goes up towards the trailing edge.

        Returns:
            torch.Tensor: Angle in radians, [(B,)].
        """
        vector = self.trailing_edge_vector
        return torch.atan2(vector[..., 1], vector[..., 0])

    @property
    def leading_edge_angle(self) -> torch.Tensor:
        """Angle of the camber line with the chord line at the leading edge.

        Positive when the camber line goes up behind the leading edge.

        Returns:
            torch.Tensor: Angle in radians, [(B,)].
        """
        vector = self.leading_edge_vector
        return torch.atan2(vector[..., 1], vector[..., 0])

    @property
    def parsec(self) -> PARSEC:
        """Get PARSEC parameterization of the airfoil.

        Measured from the geometry, for every parameterization. The angles are
        in radians: the trailing-edge direction is the camber-line angle, the
        wedge angle is positive for a normal airfoil (as in NumPy).

        Returns:
            PARSEC instance with parameters for the airfoil.
        """
        x_z_u, y_z_u = self.upper_crest.unbind(-1)
        x_z_l, y_z_l = self.lower_crest.unbind(-1)

        return PARSEC.from_values(
            r_le=self.leading_edge_radius,
            x_z_u=x_z_u,
            y_z_u=y_z_u,
            k_z_u=self.upper_crest_curvature,
            x_z_l=x_z_l,
            y_z_l=y_z_l,
            k_z_l=self.lower_crest_curvature,
            y_te=0.0,
            t_te=self.trailing_edge_thickness,
            theta_te=self.trailing_edge_angle,
            gamma_te=self.trailing_edge_wedge_angle,
            device=self.device,
        )

    # ------------------------------------------------------------------ #
    # Points, comparison and plotting
    # ------------------------------------------------------------------ #
    def coordinates_at(self, x: torch.Tensor, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Get airfoil coordinates in Selig format at given chordwise locations.

        Args:
            x: Chordwise locations, shape (n_points,)
            dtype: Output dtype; the airfoil's dtype if None (formerly float32)

        Returns:
            Coordinates, shape ((batch,) 2*n_points-1, 2)
        """
        x_in, x = x, self._prepare_input(x)  # [1, n_points] or [B, n_points]
        y_upper = self.upper_surface_at(x)  # [B, n_points]
        y_lower = self.lower_surface_at(x)  # [B, n_points]

        x = x.expand_as(y_upper)  # [B, n_points]

        coordinates = torch.cat([
            torch.stack([x, y_upper], dim=-1).flip(dims=[-2]),  # [B, n_points, 2] reversed
            torch.stack([x, y_lower], dim=-1)[..., 1:, :],      # [B, n_points-1, 2] skip LE
            ], dim=-2
        )  # [B, 2*n_points-1, 2]
        if dtype is not None:
            coordinates = coordinates.to(dtype=dtype)
        return self._batch_output(coordinates, x_in)  # formerly .squeeze(), which also dropped a batch of one

    @property
    def points(self) -> torch.Tensor:
        """
        Get airfoil points at cosine-spaced locations in Selig format.
        100 points per side, 199 total.

        Convenience method;
        This is the same as `coordinates_at(cosine_spacing(0, 1, 100))`

        Returns:
            torch.Tensor: Coordinates, shape [(batch,) 199, 2], in the airfoil's
            dtype (formerly always float32)
        """
        n_points = 100  # default number of points per surface, 199 total
        x = torch.as_tensor(
            cosine_spacing(0, 1, n_points),
            device=self.device,
            dtype=self.dtype,
        )

        return self.coordinates_at(x)

    def distance_to(self, points: TensorLike, n_points: int = 2001) -> torch.Tensor:
        """Shortest distance from each point to the airfoil surface.

        The smaller of the distances to the upper and lower surface
        (`Curve.distance_to`), measured normal to the surface.

        Args:
            points (TensorLike): Points [N, 2] or [B, N, 2].
            n_points (int): Samples per surface. Defaults to 2001.

        Returns:
            torch.Tensor: Distances [(B,) N].
        """
        return torch.minimum(
            self.upper_surface.distance_to(points, n_points), self.lower_surface.distance_to(points, n_points)
        )

    def plot(
        self,
        idx: int = 0,
        title: Optional[str] = None,
        color: Optional[str] = None,
        num_points: int = 2000,
        save_dir: Optional[str] = None,
        fig=None, ax=None,
    ) -> "plt.Figure":
        """Plot airfoil using matplotlib.

        For a single airfoil with Kulfan surfaces, its parameters are shown
        below the plot.

        Args:
            idx (int): Index of airfoil to plot in batch.
            title (Optional[str]): Title for the plot.
            num_points (int): Number of points to evaluate along the chord for a smooth plot.
            save_dir (Optional[str]): Directory to save the plot.
                Default None, does not save.

        Returns:
            Tuple[plt.Figure, plt.Axes]
        """
        x = torch.linspace(0, 1, num_points, device=self.device, dtype=self.dtype)
        y_upper, y_lower = self.forward(x)

        if not self.is_batched:
            y_upper = y_upper.unsqueeze(0)
            y_lower = y_lower.unsqueeze(0)

        x = x.detach().cpu().numpy()
        y_upper = y_upper.detach().cpu().numpy()
        y_lower = y_lower.detach().cpu().numpy()

        figsize = (10, 6) #if not self.is_batched else (10, 4)

        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y_upper[idx], color or 'b-', label='Upper Surface')
        ax.plot(x, y_lower[idx], color or 'r-', label='Lower Surface')
        ax.fill_between(x, y_lower[idx], y_upper[idx], color=color or 'lightgray', alpha=0.2 if color is not None else 1)
        ax.axis('equal')
        ax.set_title(title or self.name or type(self).__name__)
        ax.set_xlabel('x/c')
        ax.set_ylabel('y/c')
        ax.axis('equal')
        ax.grid(True)
        ax.legend()
        ax.set_facecolor("white")
        plt.tight_layout()

        # if there is only one Kulfan airfoil, display parameters
        if not self.is_batched and isinstance(self.upper_surface, KulfanModifiedCST):
            # Get parameters for the selected airfoil (idx)
            upper_coeffs = self.upper_surface._coefficients[idx].detach().cpu().numpy().round(4)
            lower_coeffs = self.lower_surface._coefficients[idx].detach().cpu().numpy().round(4)
            w_le = self.upper_surface._leading_edge_weight[idx].item()
            t_te = self.upper_surface._trailing_edge_thickness[idx].item()

            # # Format the textbox text
            # textstr = (f"Upper coeffs: {upper_coeffs.round(4)}\n"
            #     f"Lower coeffs: {lower_coeffs.round(4)}\n"
            #     f"LE weight:       {w_le:.4f}\n"
            #     f"TE thickness:    {t_te:.4f}")

            # # Add textbox under the plot
            # plt.subplots_adjust(bottom=0.225, top=0.9)  # Adjust bottom margin to create space
            # plt.figtext(0.2, 0.03, textstr, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))

            # Format as aligned columns (monospace helps alignment)
            row_format = "{:<14} " + " ".join(["{:>8.4f}"] * len(upper_coeffs))

            textstr = (
                row_format.format("Upper coeffs:", *upper_coeffs) + "\n" +
                row_format.format("Lower coeffs:", *lower_coeffs) + "\n" +
                f"{'LE weight:':<15} {w_le:>8.4f}\n"
                f"{'TE thickness:':<14} {t_te:>8.4f}"
            )
            plt.subplots_adjust(bottom=0.245, top=0.925)  # Adjust bottom margin to create space
            plt.figtext(
                0.1, 0.0275, textstr, fontsize=10,
                # fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white"),
                linespacing=1.5,
            )

        if save_dir is not None:
            filepath = f"{save_dir}"
            fig.savefig(filepath, )
        return fig, ax

    @property
    def t_max(self) -> torch.Tensor:
        """Alias of `max_thickness`."""
        return self.max_thickness

    @property
    def c_max(self) -> torch.Tensor:
        """Alias of `max_camber`."""
        return self.max_camber

    @property
    def r_le(self) -> torch.Tensor:
        """Alias of `leading_edge_radius`."""
        return self.leading_edge_radius

    @property
    def z_u(self) -> torch.Tensor:
        """Alias of `upper_crest`."""
        return self.upper_crest

    @property
    def z_l(self) -> torch.Tensor:
        """Alias of `lower_crest`."""
        return self.lower_crest

    @property
    def k_z_u(self) -> torch.Tensor:
        """Alias of `upper_crest_curvature`."""
        return self.upper_crest_curvature

    @property
    def k_z_l(self) -> torch.Tensor:
        """Alias of `lower_crest_curvature`."""
        return self.lower_crest_curvature

    @property
    def t_te(self) -> torch.Tensor:
        """Alias of `trailing_edge_thickness`."""
        return self.trailing_edge_thickness

    @property
    def trailing_edge_gap(self) -> torch.Tensor:
        """Alias of `trailing_edge_thickness`."""
        return self.trailing_edge_thickness

class BsplineAirfoil(AirfoilBase):
    """Airfoil with B-spline surfaces, evaluated in torch.

    Mirrors the evaluation of `numfoil.geometry.airfoil.BsplineAirfoil`.
    Normalization and the interpolating fit stay in NumPy; `from_numpy`
    converts its upper and lower surface B-splines, after which every
    geometric quantity is differentiable with respect to their control points.

    Args:
        upper_surface (BSpline2D): Upper surface, leading to trailing edge.
        lower_surface (BSpline2D): Lower surface, same direction.
        surface_curve (optional): The NumPy surface B-spline, for reference.
        name (str | list[str], optional): Name(s).
        description (str): Full name.
        device (torch.device | str, optional): Target device.
    """

    @classmethod
    def from_numpy(cls, airfoil, device: Device = None) -> "BsplineAirfoil":
        """Convert a NumPy `BsplineAirfoil` (or a list of them, as a batch).

        Args:
            airfoil: `numfoil.geometry.airfoil.BsplineAirfoil` or a list.
            device (torch.device | str, optional): Target device.

        Returns:
            BsplineAirfoil: The torch airfoil (float64).
        """
        airfoils = airfoil if isinstance(airfoil, (list, tuple)) else None
        if airfoils is None:
            return cls(
                BSpline2D.from_numpy(airfoil.upper_surface), BSpline2D.from_numpy(airfoil.lower_surface),
                surface_curve=airfoil.surface_curve, name=airfoil.name, description=airfoil.description, device=device,
            )
        return cls(
            BSpline2D.from_numpy([a.upper_surface for a in airfoils]),
            BSpline2D.from_numpy([a.lower_surface for a in airfoils]),
            name=[a.name for a in airfoils], device=device,
        )


class BezierAirfoil(AirfoilBase):
    """Airfoil with one Bezier curve per surface.

    Mirrors `numfoil.geometry.airfoil.BezierAirfoil`. Both curves start at
    the leading edge (0, 0); the second control point lies on x = 0 as well,
    so both leave the leading edge vertically (a round nose).

    Args:
        upper_surface (Bezier): Upper surface, leading to trailing edge.
        lower_surface (Bezier): Lower surface, same direction.
        surface_curve (optional): NumPy B-spline through the data.
        name (str | list[str], optional): Name(s).
        description (str): Full name.
        device (torch.device | str, optional): Target device.
    """

    @classmethod
    def from_control_points(
        cls,
        control_points: TensorLike,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ) -> "BezierAirfoil":
        """Build the airfoil from the control points of both surfaces.

        Selig order: trailing edge, upper surface, leading edge, lower
        surface, trailing edge, with the shared leading-edge point once.

        Args:
            control_points (TensorLike): [2n - 1, 2] or [B, 2n - 1, 2].
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.

        Returns:
            BezierAirfoil: The airfoil.
        """
        points, batched = Curve._as_batched_tensor(control_points, 2, device=device, name="control_points")
        i_le = points.shape[1] // 2
        upper = points[:, : i_le + 1].flip(dims=[1])                      # leading to trailing edge
        lower = points[:, i_le:]
        if not batched:
            upper, lower = upper[0], lower[0]
        return cls(Bezier(upper), Bezier(lower), name=name, description=description)

    @property
    def control_points(self) -> torch.Tensor:
        """Control points of both surfaces in Selig order (the inverse of
        `from_control_points`).

        Returns:
            torch.Tensor: [(B,) 2n - 1, 2].
        """
        upper, lower = self.upper_surface._control_points, self.lower_surface._control_points
        return self._batch_output(torch.cat([upper.flip(dims=[1]), lower[:, 1:]], dim=1))

    def _shared_control_x(self) -> bool:
        """Whether both surfaces have the same control-point x (every fit with
        fixed x): then a point at curve parameter u has the same x on both, and
        thickness and camber are exact Bezier curves."""
        upper, lower = self.upper_surface._control_points, self.lower_surface._control_points
        return upper.shape == lower.shape and torch.equal(upper[..., 0], lower[..., 0])

    @property
    def thickness_distribution(self) -> Curve:
        """The thickness distribution: an exact Bezier curve when both surfaces
        share their control-point x (`_shared_control_x`), with the difference
        of the control-point y. With free control-point x (each surface its
        own x) it is no Bezier curve; then the interpolating B-spline of
        `AirfoilBase` (~1e-6 off). As in NumPy.

        Math:
            t(u) = sum_i b_{i,n}(u) [X_i, Y_u,i - Y_l,i]

        Returns:
            Curve: Thickness curve, batched like the airfoil.
        """
        if not self._shared_control_x():
            return super().thickness_distribution
        upper, lower = self.upper_surface._control_points, self.lower_surface._control_points
        control = torch.stack([upper[..., 0], upper[..., 1] - lower[..., 1]], dim=-1)  # [B, n+1, 2]
        return Bezier(control if self.is_batched else control[0])

    @property
    def camber_line(self) -> Curve:
        """The camber line: an exact Bezier curve with the mean control-point y
        when both surfaces share their control-point x, otherwise the
        interpolating B-spline of `AirfoilBase` (see `thickness_distribution`).

        Math:
            c(u) = sum_i b_{i,n}(u) [X_i, (Y_u,i + Y_l,i) / 2]

        Returns:
            Curve: Camber curve, batched like the airfoil.
        """
        if not self._shared_control_x():
            return super().camber_line
        upper, lower = self.upper_surface._control_points, self.lower_surface._control_points
        control = torch.stack([upper[..., 0], (upper[..., 1] + lower[..., 1]) / 2.0], dim=-1)
        return Bezier(control if self.is_batched else control[0])

    @classmethod
    def fit(
        cls,
        upper_points: TensorLike,
        lower_points: TensorLike,
        n_control_points: int = 13,
        control_point_spacing: Union[str, TensorLike] = "cosine",
        trailing_edge_thickness: Optional[float] = None,
        smoothing: float = 2e-10,
        free_x: bool = False,
        name: Name = None,
        description: str = "",
        device: Device = None,
        shared_leading_edge_radius: bool = False,
    ) -> "BezierAirfoil":
        """Fit a Bezier curve to each surface by least squares (`Bezier.fit`).

        Same fit as NumPy's `BezierAirfoil.fit` with fixed control-point x,
        batched and differentiable: the control-point x are the leading edge
        (0, 0) followed by ``n_control_points`` values of
        ``control_point_spacing`` from 0 to 1; the last control point is the
        trailing edge (from the data or ``trailing_edge_thickness``); the
        y-values in between are fitted with the second-difference penalty
        ``smoothing``. The control point next to the leading edge is kept on
        its own side of the chord at |y| >= 0.002 (otherwise the curve leaves
        the nose the wrong way); where the fit puts it closer, that surface
        is refitted with it held at |y| = 0.002.

        With ``shared_leading_edge_radius`` the second control points are
        tied, Y_l,1 = -Y_u,1, so both surfaces get the same leading-edge
        radius r = n/(n-1) Y_1^2/X_2 (both surfaces share the control-point
        x). Both surfaces are then one least-squares system; the nose bound
        holds Y_1 at +-0.002 on both sides at once.

        ``free_x`` is NumPy-only (nonlinear, offline); convert its result
        with `from_numpy`.

        Math:
            X = [0, s_1 = 0, s_2, ..., s_n = 1]
            Y_0 = 0,  Y_n = y(1),  Y_1..Y_{n-1} by least squares
            + smoothing sum_i (Y_{i-1} - 2 Y_i + Y_{i+1})^2
            s Y_1 >= 0.002,  s = +1 (upper), -1 (lower)

        Args:
            upper_points (TensorLike): Upper points [N_u, 2] or [B, N_u, 2],
                leading to trailing edge.
            lower_points (TensorLike): Lower points, same layout.
            n_control_points (int): Control points per side, without the
                shared leading-edge point. Defaults to 13.
            control_point_spacing (str | TensorLike): "cosine", "linear",
                "chebyshev" or values from 0 to 1. Defaults to "cosine".
            trailing_edge_thickness (float, optional): End points at
                (1, +-t/2); the last data points if None.
            smoothing (float): Penalty weight. Defaults to 2e-10.
            free_x (bool): Not supported in torch; raises if True.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.
            shared_leading_edge_radius (bool): Tie Y_l,1 = -Y_u,1 (one
                leading-edge radius). Defaults to False.

        Returns:
            BezierAirfoil: Fitted airfoil, batched like the points.
        """
        if free_x:
            raise NotImplementedError(
                "free_x is only available in numfoil.geometry.airfoil.BezierAirfoil.fit; "
                "convert its result with numfoil.torch.BezierAirfoil.from_numpy."
            )
        if isinstance(control_point_spacing, str):
            spacings = {"cosine": cosine_spacing, "linear": np.linspace, "chebyshev": chebyshev_nodes}
            if control_point_spacing not in spacings:
                raise ValueError(f"Unknown control point spacing: {control_point_spacing}")
            spacing = spacings[control_point_spacing](0, 1, n_control_points)
        else:
            spacing = control_point_spacing

        if shared_leading_edge_radius:
            # Y_l,1 = -Y_u,1: both surfaces in one system, with the Y_l,1 column
            # folded into the Y_u,1 column (the first free y-value of each side)
            upper, batched = Curve._as_batched_tensor(upper_points, 2, device=device, name="upper_points")
            lower, _ = Curve._as_batched_tensor(lower_points, 2, device=device, name="lower_points")
            spacing_tensor = torch.as_tensor(spacing, dtype=upper.dtype, device=upper.device)
            control_x = torch.cat([torch.zeros(1, dtype=upper.dtype, device=upper.device), spacing_tensor])
            last = len(control_x) - 1
            fixed, systems = [], []
            for points, sign in ((upper, 1.0), (lower, -1.0)):
                fixed.append({0: 0.0, last: points[:, -1, 1] if trailing_edge_thickness is None else sign * trailing_edge_thickness / 2})
                systems.append(Bezier._least_squares_system(points, control_x, fixed[-1], smoothing))
            (system_u, rhs_u, free, fixed_u), (system_l, rhs_l, _, fixed_l) = systems
            n_free = system_u.shape[-1]
            system = torch.cat([
                torch.cat([system_u, torch.zeros_like(system_u)], dim=-1),
                torch.cat([torch.zeros_like(system_l), system_l], dim=-1),
            ], dim=1)                                                                          # [B, R_u + R_l, 2F]
            system = torch.cat(
                [system[..., :1] - system[..., n_free:n_free + 1], system[..., 1:n_free], system[..., n_free + 1:]], dim=-1
            )
            solution = torch.linalg.lstsq(system, torch.cat([rhs_u, rhs_l], dim=1).unsqueeze(-1)).solution.squeeze(-1)
            solution = torch.cat([solution[..., :n_free], -solution[..., :1], solution[..., n_free:]], dim=-1)  # [B, 2F]
            control = []
            for fixed_side, solution_side in ((fixed_u, solution[..., :n_free]), (fixed_l, solution[..., n_free:])):
                fitted = dict(zip(free, solution_side.unbind(dim=-1)))
                y_control = torch.stack([fixed_side[i] if i in fixed_side else fitted[i] for i in range(last + 1)], dim=-1)
                control.append(torch.stack([control_x.expand_as(y_control), y_control], dim=-1))  # [B, n+1, 2]
            # the nose bound, for both sides at once: hold Y_1 at +-0.002
            # (both fixed, so the sides are independent again)
            wrong_side = control[0][:, 1, 1] < 0.002                                           # [B]
            if torch.any(wrong_side):
                for side, (points, sign) in enumerate(((upper, 1.0), (lower, -1.0))):
                    bounded = Bezier.fit(points, control_x, fixed_y={**fixed[side], 1: sign * 0.002}, smoothing=smoothing)
                    control[side] = torch.where(wrong_side[:, None, None], bounded._control_points, control[side])
            return cls(
                Bezier(control[0] if batched else control[0][0]),
                Bezier(control[1] if batched else control[1][0]),
                name=name, description=description,
            )

        curves = []
        for points, sign in ((upper_points, 1.0), (lower_points, -1.0)):
            points, batched = Curve._as_batched_tensor(points, 2, device=device, name="points")
            spacing_tensor = torch.as_tensor(spacing, dtype=points.dtype, device=points.device)
            control_x = torch.cat([torch.zeros(1, dtype=points.dtype, device=points.device), spacing_tensor])
            last = len(control_x) - 1
            # leading edge at the origin, trailing edge from the data or thickness
            fixed_y = {0: 0.0, last: points[:, -1, 1] if trailing_edge_thickness is None else sign * trailing_edge_thickness / 2}
            curve = Bezier.fit(points, control_x, fixed_y=fixed_y, smoothing=smoothing)
            # keep the control point next to the leading edge on its own side
            wrong_side = sign * curve._control_points[:, 1, 1] < 0.002                       # [B]
            if torch.any(wrong_side):
                bounded = Bezier.fit(points, control_x, fixed_y={**fixed_y, 1: sign * 0.002}, smoothing=smoothing)
                control = torch.where(wrong_side[:, None, None], bounded._control_points, curve._control_points)
                curve = Bezier(control)
            curves.append(Bezier(curve._control_points if batched else curve._control_points[0]))
        return cls(curves[0], curves[1], name=name, description=description)

    @classmethod
    def from_numpy(cls, airfoil, device: Device = None) -> "BezierAirfoil":
        """Convert a NumPy `BezierAirfoil` (or a list of them with the same
        number of control points, as a batch); float64.

        Args:
            airfoil: `numfoil.geometry.airfoil.BezierAirfoil` or a list.
            device (torch.device | str, optional): Target device.

        Returns:
            BezierAirfoil: The torch airfoil.
        """
        if isinstance(airfoil, (list, tuple)):
            return cls(
                Bezier.from_numpy([a.upper_surface for a in airfoil]), Bezier.from_numpy([a.lower_surface for a in airfoil]),
                name=[a.name for a in airfoil], device=device,
            )
        return cls(
            Bezier.from_numpy(airfoil.upper_surface), Bezier.from_numpy(airfoil.lower_surface),
            surface_curve=airfoil.surface_curve, name=airfoil.name, description=airfoil.description, device=device,
        )

    def to_numpy(self):
        """Return the NumPy `BezierAirfoil` (a list for a batch)."""
        from ..geometry.airfoil import BezierAirfoil as NumpyBezierAirfoil

        uppers, lowers = self.upper_surface.to_numpy(), self.lower_surface.to_numpy()
        if not self.is_batched:
            return NumpyBezierAirfoil(uppers, lowers, name=self.name or "", description=self.description)
        names = self.name if isinstance(self.name, list) else [self.name or ""] * self.batch_size
        return [NumpyBezierAirfoil(u, l, name=n or "") for u, l, n in zip(uppers, lowers, names)]


class CSTAirfoil(AirfoilBase):
    """Airfoil with plain CST surfaces and a shared trailing-edge thickness.

    Mirrors `numfoil.geometry.airfoil.CSTAirfoil`. Each surface is a
    `CSTCurve` whose trailing-edge term opens the trailing edge by +-t_te/2.

    Math:
        y_u(x) = C(x) S_u(x) + x t_te / 2
        y_l(x) = C(x) S_l(x) - x t_te / 2

    Parameter layout:
        [a_u (K), a_l (K), t_te]

    Args:
        upper_surface (CSTCurve): Upper surface (a_0 > 0).
        lower_surface (CSTCurve): Lower surface (a_0 < 0).
        surface_curve (optional): NumPy B-spline through the data.
        name (str | list[str], optional): Name(s).
        description (str): Full name.
        device (torch.device | str, optional): Target device.
    """

    def __init__(
        self,
        upper_surface: CSTCurve,
        lower_surface: CSTCurve,
        surface_curve=None,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ):
        """Initialize from two compatible CST surfaces.

        Args:
            upper_surface (CSTCurve): Upper surface curve.
            lower_surface (CSTCurve): Lower surface curve.
            surface_curve (optional): NumPy B-spline through the data.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.

        Returns:
            None: Attributes are stored on the instance.
        """
        super().__init__(upper_surface, lower_surface, surface_curve=surface_curve, name=name,
                         description=description, device=device)
        self.full_name = self.description or name
        self._validate_curves()

    def _validate_curves(self) -> None:
        """Check that the two surfaces form one CST airfoil.

        Raises for a different number of coefficients or exponents, or
        trailing-edge offsets that are not +-t_te/2. The signs of the first
        coefficients (a_u,0 > 0 > a_l,0) only warn, unlike NumPy: airfoils
        made from network outputs can violate them during training.
        """
        upper, lower = self.upper_surface, self.lower_surface
        if upper.n_coefficients != lower.n_coefficients:
            raise ValueError("Upper and lower surfaces must use the same number of coefficients")
        if upper.n1 != lower.n1 or upper.n2 != lower.n2:
            raise ValueError("Upper and lower surfaces must share the exponents n1 and n2")
        offset_upper, offset_lower = upper._trailing_edge_offset, lower._trailing_edge_offset
        if torch.any(offset_upper < 0) or not torch.allclose(offset_upper, -offset_lower, rtol=1e-6, atol=1e-10):
            raise ValueError("Upper/lower surfaces must share the trailing-edge thickness (offsets +-t_te/2)")
        if not (torch.all(upper._coefficients[:, 0] > 0) and torch.all(lower._coefficients[:, 0] < 0)):
            warnings.warn("CST airfoil with a_u,0 <= 0 or a_l,0 >= 0: the surfaces leave the nose the wrong way.")

    @classmethod
    def from_tensor(
        cls,
        parameters: TensorLike,
        name: Name = None,
        description: str = "",
        n1: float = 0.5,
        n2: float = 1.0,
        device: Device = None,
    ) -> "CSTAirfoil":
        """Build the airfoil from its parameter vector.

        Math:
            p = [a_u (K), a_l (K), t_te]

        Args:
            parameters (TensorLike): [2K + 1] or [B, 2K + 1].
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            device (torch.device | str, optional): Target device.

        Returns:
            CSTAirfoil: The airfoil, batched like ``parameters``.
        """
        parameters = torch.as_tensor(parameters)
        n_parameters = parameters.shape[-1]
        if parameters.ndim > 2 or n_parameters < 3 or n_parameters % 2 != 1:
            raise ValueError(f"Parameters must be [2K + 1] or [B, 2K + 1], got shape {tuple(parameters.shape)}")
        K = (n_parameters - 1) // 2
        return cls.from_cst_params(
            parameters[..., :K], parameters[..., K:-1], t_te=parameters[..., -1],
            n1=n1, n2=n2, name=name, description=description, device=device,
        )

    @classmethod
    def from_cst_params(
        cls,
        upper_coeffs: TensorLike,
        lower_coeffs: TensorLike,
        t_te: TensorLike = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ) -> "CSTAirfoil":
        """Build the airfoil from coefficients and trailing-edge thickness.

        Math:
            Delta y_te = +-|t_te| / 2

        Args:
            upper_coeffs (TensorLike): [K] or [B, K].
            lower_coeffs (TensorLike): [K] or [B, K].
            t_te (TensorLike): Trailing-edge thickness, scalar or [B].
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.

        Returns:
            CSTAirfoil: The airfoil.
        """
        # |t_te| / 2 without a detour through float32 for Python numbers
        half = torch.abs(t_te) / 2.0 if torch.is_tensor(t_te) else np.abs(np.asarray(t_te, dtype=np.float64)) / 2.0
        upper = CSTCurve(upper_coeffs, n1=n1, n2=n2, trailing_edge_offset=half, device=device)
        lower = CSTCurve(lower_coeffs, n1=n1, n2=n2, trailing_edge_offset=-half, device=upper.device)
        return cls(upper, lower, name=name, description=description)

    @classmethod
    def fit(
        cls,
        upper_points: TensorLike,
        lower_points: TensorLike,
        n_coefficients: int = 8,
        *,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        n1: float = 0.5,
        n2: float = 1.0,
        name: Name = None,
        description: str = "",
        rcond: Optional[float] = None,
        device: Device = None,
        shared_leading_edge_radius: bool = False,
    ) -> "CSTAirfoil":
        """Fit both surfaces jointly with one trailing-edge thickness.

        One least-squares solve per airfoil for [a_u, a_l] (and t_te with
        ``"fit"``); with ``"data"`` the thickness is the gap between the last
        points, clipped at 0, and moves to the right-hand side. The first
        coefficients are kept at a_u,0 >= eps and a_l,0 <= -eps. With
        ``shared_leading_edge_radius`` the nose terms are tied,
        a_l,0 = -a_u,0, so both surfaces get the same leading-edge radius. As
        in NumPy; batched and differentiable.

        Math:
            [M_u 0; 0 M_l] [a_u; a_l] + [x_u / 2; -x_l / 2] t_te ~ [y_u; y_l]
            "data": t_te = max(y_u,N - y_l,N, 0)

        Args:
            upper_points (TensorLike): [N_u, 2] or [B, N_u, 2].
            lower_points (TensorLike): [N_l, 2] or [B, N_l, 2].
            n_coefficients (int): Coefficients per surface K. Defaults to 8.
            trailing_edge_solution (str): "data" (default) or "fit".
            n1 (float): Leading-edge class exponent.
            n2 (float): Trailing-edge class exponent.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            rcond (float, optional): Cutoff of ``torch.linalg.lstsq``.
            device (torch.device | str, optional): Target device.
            shared_leading_edge_radius (bool): Tie the nose terms,
                a_l,0 = -a_u,0 (one leading-edge radius). Defaults to False.

        Returns:
            CSTAirfoil: Fitted airfoil, batched like the points.
        """
        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError("trailing_edge_solution must be 'fit' or 'data'")
        upper, batched = Curve._as_batched_tensor(upper_points, 2, device=device, name="upper_points")
        lower, _ = Curve._as_batched_tensor(lower_points, 2, dtype=upper.dtype, device=upper.device, name="lower_points")
        B = upper.shape[0]
        basis = CSTCurve(torch.ones(B, n_coefficients, dtype=upper.dtype, device=upper.device), n1=n1, n2=n2)
        M_upper = basis.weighted_basis_matrix(upper[..., 0])                                # [B, N_u, K]
        M_lower = basis.weighted_basis_matrix(lower[..., 0])                                # [B, N_l, K]
        M = torch.cat([
            torch.cat([M_upper, torch.zeros_like(M_upper)], dim=-1),
            torch.cat([torch.zeros_like(M_lower), M_lower], dim=-1),
        ], dim=1)                                                                           # [B, N, 2K]
        y = torch.cat([upper[..., 1], lower[..., 1]], dim=1)                                # [B, N]
        te_column = torch.cat([upper[..., 0], -lower[..., 0]], dim=1) / 2.0                 # [B, N]
        K = n_coefficients
        if shared_leading_edge_radius:
            # a_l,0 = -a_u,0: fold the a_l,0 column into the a_u,0 column, copy back after the solve
            M = torch.cat([M[..., :1] - M[..., K:K + 1], M[..., 1:K], M[..., K + 1:]], dim=-1)
        if trailing_edge_solution == "data":
            te_thickness = (upper[:, -1, 1] - lower[:, -1, 1]).clamp_min(0.0)               # [B]
            solution = torch.linalg.lstsq(M, (y - te_column * te_thickness.unsqueeze(-1)).unsqueeze(-1), rcond=rcond).solution
        else:
            solution = torch.linalg.lstsq(torch.cat([M, te_column.unsqueeze(-1)], dim=-1), y.unsqueeze(-1), rcond=rcond).solution
            te_thickness = solution[:, -1, 0].clamp_min(0.0)
        solution = solution.squeeze(-1)
        if shared_leading_edge_radius:
            solution = torch.cat([solution[..., :K], -solution[..., :1], solution[..., K:]], dim=-1)
        eps = torch.finfo(upper.dtype).eps
        upper_coeffs = torch.cat([solution[:, :1].clamp_min(eps), solution[:, 1:n_coefficients]], dim=-1)
        lower_coeffs = torch.cat([
            solution[:, n_coefficients:n_coefficients + 1].clamp_max(-eps), solution[:, n_coefficients + 1:2 * n_coefficients]
        ], dim=-1)
        if not batched:
            upper_coeffs, lower_coeffs, te_thickness = upper_coeffs[0], lower_coeffs[0], te_thickness[0]
        airfoil = cls.from_cst_params(upper_coeffs, lower_coeffs, t_te=te_thickness, n1=n1, n2=n2,
                                      name=name, description=description)
        airfoil.data_points = airfoil._batch_output(torch.cat([upper.flip(dims=[1]), lower[:, 1:]], dim=1).detach())
        return airfoil

    @property
    def parameters(self) -> torch.Tensor:
        """The parameter vector.

        Math:
            p = [a_u, a_l, t_te],  t_te = 2 Delta y_te,u

        Returns:
            torch.Tensor: [(B,) 2K + 1].
        """
        value = torch.cat([
            self.upper_surface._coefficients,
            self.lower_surface._coefficients,
            2.0 * self.upper_surface._trailing_edge_offset,                    # [B, 1]
        ], dim=-1)
        return self._batch_output(value)

    params = parameters

    @property
    def shape(self) -> torch.Size:
        return self.params.shape

    @property
    def thickness_distribution(self) -> CSTCurve:
        """The thickness distribution: an exact CST curve.

        The thickness of two CST surfaces with the same class function is
        itself a CST curve, with the difference of the coefficients and the
        trailing-edge thickness as its trailing-edge term. Kulfan's
        leading-edge term is the same on both surfaces and cancels, so
        `KulfanAirfoil` uses this too. As in NumPy.

        Math:
            t(x) = C(x) (S_u(x) - S_l(x)) + x (Delta y_te,u - Delta y_te,l)
                 = C(x) S_{a_u - a_l}(x) + x t_te

        Returns:
            CSTCurve: Thickness curve, batched like the airfoil.
        """
        upper, lower = self.upper_surface, self.lower_surface
        coefficients = upper._coefficients - lower._coefficients                       # [B, K]
        offset = (upper._trailing_edge_offset - lower._trailing_edge_offset)[:, 0]     # [B], t_te
        if not self.is_batched:
            coefficients, offset = coefficients[0], offset[0]
        return CSTCurve(coefficients, n1=upper.n1, n2=upper.n2, trailing_edge_offset=offset)

    @property
    def camber_line(self) -> CSTCurve:
        """The camber line: an exact CST curve, with the mean of the
        coefficients (its trailing-edge term is zero for the symmetric
        trailing edge of a CST airfoil). As in NumPy.

        Math:
            c(x) = C(x) (S_u(x) + S_l(x)) / 2 + x (Delta y_te,u + Delta y_te,l) / 2
                 = C(x) S_{(a_u + a_l)/2}(x)

        Returns:
            CSTCurve: Camber curve, batched like the airfoil.
        """
        upper, lower = self.upper_surface, self.lower_surface
        coefficients = (upper._coefficients + lower._coefficients) / 2.0               # [B, K]
        offset = (upper._trailing_edge_offset + lower._trailing_edge_offset)[:, 0] / 2.0
        if not self.is_batched:
            coefficients, offset = coefficients[0], offset[0]
        return CSTCurve(coefficients, n1=upper.n1, n2=upper.n2, trailing_edge_offset=offset)

    def _validate_thickness(self) -> bool:
        """
        Check if thickness stays positive along the chord.

        Returns:
            bool: True if all sampled thickness values exceed tolerance.
        """
        beta = torch.linspace(0.0, torch.pi, 512, device=self.device)
        x = 0.5 * (1.0 - torch.cos(beta))
        return torch.all(self.thickness_at(x) >= 0).item()

    @classmethod
    def from_numpy(cls, airfoil, device: Device = None) -> "CSTAirfoil":
        """Convert a NumPy `CSTAirfoil` (or a list of them, as a batch); float64."""
        airfoils = airfoil if isinstance(airfoil, (list, tuple)) else [airfoil]
        parameters = torch.as_tensor(np.stack([np.asarray(a.parameters) for a in airfoils]))
        first = airfoils[0]
        n1, n2 = first.upper_surface.n1, first.upper_surface.n2
        if isinstance(airfoil, (list, tuple)):
            return cls.from_tensor(parameters, name=[a.name for a in airfoils], n1=n1, n2=n2, device=device)
        return cls.from_tensor(parameters[0], name=first.name, description=first.description, n1=n1, n2=n2, device=device)

    def to_numpy(self):
        """Return the NumPy airfoil of the same class (a list for a batch)."""
        from ..geometry import airfoil as numpy_airfoil

        numpy_class = getattr(numpy_airfoil, type(self).__name__)
        parameters = self.parameters.detach().cpu().double().numpy().reshape(self.batch_size, -1)
        names = self.name if isinstance(self.name, list) else [self.name or ""] * self.batch_size
        airfoils = [
            numpy_class.from_tensor(p, name=n or "", description=self.description,
                                    n1=self.upper_surface.n1, n2=self.upper_surface.n2)
            for p, n in zip(parameters, names)
        ]
        return airfoils if self.is_batched else airfoils[0]


class KulfanAirfoil(CSTAirfoil):
    """
    Batched Kulfan (CST) airfoil with comprehensive geometric analysis.

    Automatically handles both single airfoils and batches. All geometric
    properties are computed on the MODIFIED surfaces (including LE/TE adjustments).

    Parameter layout: [upper_coeffs | lower_coeffs | le_weight | te_thickness]

    Mirrors `numfoil.geometry.airfoil.KulfanAirfoil`: a `CSTAirfoil` whose
    surfaces (`KulfanModifiedCST`) also share Kulfan's leading-edge weight.
    The geometry (thickness, camber, crests, edges, points, plot) is shared
    with the other parameterizations in `AirfoilBase`. Formerly
    ``TorchKulfanAirfoil`` (kept as an alias).
    """

    def _validate_curves(self):
        # if self.upper_surface.n_coefficients != self.lower_surface.n_coefficients:
        if self.upper_surface.parameters.shape != self.lower_surface.parameters.shape:
            # TODO : I don't think they really need to have the same number of
            # TODO | coefficients, but it's good to be consistent
            raise ValueError(
                "Mismatched upper and lower surface parameter shapes: "
                f"Upper and lower surfaces must have the same number of CST coefficients, "
                f"got {self.upper_surface.parameters.shape} and {self.lower_surface.parameters.shape}, "
            )
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces must have the same batch size, "
                f"got {self.upper_surface.batch_size} and {self.lower_surface.batch_size}"
            )
        if self.upper_surface.leading_edge_weight.shape != self.lower_surface.leading_edge_weight.shape:
            raise ValueError(
                "Upper and lower surfaces must have the same leading edge weight shape, "
                f"got {self.upper_surface.leading_edge_weight.shape} and "
                f"{self.lower_surface.leading_edge_weight.shape}"
            )
        if (
            self.upper_surface.trailing_edge_thickness.shape
            != self.lower_surface.trailing_edge_thickness.shape
        ):
            raise ValueError(
                "Upper and lower surfaces must have the same trailing edge thickness defined."
                f"got {self.upper_surface.trailing_edge_thickness.shape} and "
                f"{self.lower_surface.trailing_edge_thickness.shape}"
            )
        # the surfaces share w_le and t_te (as in NumPy); otherwise surfaces built
        # by hand with different values give a wrong `parameters` (the upper ones)
        if not torch.allclose(
            self.upper_surface.leading_edge_weight, self.lower_surface.leading_edge_weight, rtol=1e-8, atol=1e-10
        ):
            raise ValueError("Upper and lower surfaces must share the leading edge weight.")
        if not torch.allclose(
            self.upper_surface.trailing_edge_thickness, self.lower_surface.trailing_edge_thickness, rtol=1e-8, atol=1e-10
        ):
            raise ValueError("Upper and lower surfaces must share the trailing edge thickness.")
        # # ! some way to turn this off? always turn this off? but then no validation?
        # if self.thickness_at(torch.linspace(0, 1, 200)).min() < 0:
        #     raise ValueError(
        #         "Negative thickness detected in airfoil. Check parameters or increase tolerance."
        #         f" Problematic airfoil indices: {torch.argwhere(self.thickness_at(torch.linspace(0, 1, 200))[...,:].amin(dim=-1)<0).squeeze()}"
        #     )

    @classmethod
    def from_tensor(
        cls,
        parameters: torch.Tensor | np.ndarray,
        name: Optional[str | list[str]] = None,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
        description: str = "",
    ) -> "KulfanAirfoil":
        """Create airfoil from Kulfan parameter tensor.
        This measns a tensor of shape [batch, 2*n_coeffs + 2], where the batch
        dimension is optional, and the number of CST coefficients should be the
        same for upper and lower surfaces.

        The parameters should be ordered as:
            - upper CST coefficients
            - lower CST coefficients
            - leading edge weight
            - trailing edge thickness

        Args:
            parameters (torch.Tensor | np.ndarray, shape [batch, 2*n_coeffs + 2]):
                tensor of upper and lower CST coefficients concatenated
                with leading edge weight and trailing edge thickness.
            name (Optional[str | list[str]]): Airfoil name(s) or generic label.
            n1 (float): CST exponent n1, default 0.5
            n2 (float): CST exponent n2, default 1.0
            device (Optional[torch.device | str]): Torch device
            description (str): Full name of the airfoil (as in NumPy)

        Returns:
            KulfanAirfoil instance (batched if ``parameters`` is)

        Note:
            This method is just a convenience wrapper around
            `from_kulfan_params`. The difference being that `from_kulfan_params`
            requires separate tensors for upper and lower coefficients, leading
            edge weight, and trailing edge thickness, while this method accepts
            a single tensor of parameters which is split internally, before
            passing the components to `from_kulfan_params`.
        """
        # first some validation
        if parameters.ndim > 2:
            raise ValueError(
                f"Parameters tensor must be 2D (batch, n_params), got shape {parameters.shape}"
            )
        n_params = parameters.shape[-1]
        if n_params < 4:
            raise ValueError(
                f"Need at least 4 parameters (1 upper, 1 lower, w_le, t_te), got {n_params}"
            )
        if n_params % 2 != 0:
            raise ValueError(
                f"Number of CST parameters must be even (2*n_coeffs + 2), got {n_params}"
            )
        n_coeffs = (n_params - 2) // 2

        upper_coeffs = parameters[..., :n_coeffs]
        lower_coeffs = parameters[..., n_coeffs:-2]
        w_le = parameters[..., -2]
        t_te = parameters[..., -1]

        return cls(
            KulfanModifiedCST(
                upper_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="upper",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            KulfanModifiedCST(
                lower_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="lower",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            name=name,
            description=description,
            device=device,
        )

    @classmethod
    def from_cst_params(
        cls,
        upper_coeffs: TensorLike,
        lower_coeffs: TensorLike,
        t_te: TensorLike = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ) -> "KulfanAirfoil":
        """Build a Kulfan airfoil without leading-edge modification (w_le = 0), as in NumPy."""
        return cls.from_kulfan_params(upper_coeffs, lower_coeffs, w_le=0.0, t_te=t_te, n1=n1, n2=n2,
                                      name=name, description=description, device=device)

    @classmethod
    def from_kulfan_params(
        cls,
        upper_coeffs: torch.Tensor | np.ndarray,
        lower_coeffs: torch.Tensor | np.ndarray,
        w_le: torch.Tensor | np.ndarray = 0.0,
        t_te: torch.Tensor | np.ndarray = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
        name: Optional[str | list[str]] = None,
        description: str = "",
        ) -> "KulfanAirfoil":
        t_te = abs(t_te)  # ensure non-negative TE thickness
        return cls(
            KulfanModifiedCST(
                upper_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="upper",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            KulfanModifiedCST(
                lower_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="lower",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            name=name,
            description=description,
        )

    @classmethod
    def from_points(
        cls,
        upper_points: TensorLike,
        lower_points: TensorLike,
        n_coefficients: int = 8,
        *,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        n1: float = 0.5,
        n2: float = 1.0,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ) -> "KulfanAirfoil":
        """Alias of `fit` with the default options (as in NumPy)."""
        return cls.fit(upper_points, lower_points, n_coefficients, trailing_edge_solution=trailing_edge_solution,
                       n1=n1, n2=n2, name=name, description=description, device=device)

    @property
    def parameters(self) -> torch.Tensor:
        """Get Kulfan parameters as a single tensor.

        Returns:
            torch.Tensor, shape [(batch,) 2*n_coeffs + 2]
        """
        return self._batch_output(torch.cat([
            self.upper_surface._coefficients,             # [B, n_coeffs]
            self.lower_surface._coefficients,             # [B, n_coeffs]
            self.upper_surface._leading_edge_weight,      # [B, 1]
            self.upper_surface._trailing_edge_thickness,  # [B, 1]
        ], dim=-1))  # formerly .squeeze(), which also dropped the batch dimension of a batch of one

    params = parameters

    @property
    def wiggliness(self) -> torch.Tensor:
        """Get wiggliness: the sum of the surfaces' wiggliness, the squared
        second differences of their parameters (`KulfanModifiedCST.wiggliness`).

        Returns:
            torch.Tensor, shape [(batch,)]
        """
        return self.upper_surface.wiggliness + self.lower_surface.wiggliness

    @property
    def camber_line(self) -> KulfanModifiedCST:
        """The camber line: an exact Kulfan curve.

        Both surfaces carry the same leading-edge term, so the camber line has
        it as well, with the mean of the coefficients; the trailing-edge terms
        (+-t_te/2) cancel. (The thickness distribution is the CST curve of
        `CSTAirfoil`, where the leading-edge terms cancel.) As in NumPy.

        Math:
            c(x) = C(x) S_{(a_u + a_l)/2}(x) + w_le x (1 - x)^{n + 0.5}

        Returns:
            KulfanModifiedCST: Camber curve (t_te = 0), batched like the airfoil.
        """
        upper, lower = self.upper_surface, self.lower_surface
        coefficients = (upper._coefficients + lower._coefficients) / 2.0               # [B, K]
        w_le = upper._leading_edge_weight[:, 0]                                         # [B]
        if not self.is_batched:
            coefficients, w_le = coefficients[0], w_le[0]
        # The surface side only sets the sign of the trailing-edge term, which is
        # zero here; the sign of a_0 can be anything (or zero) for a camber line,
        # so its consistency warnings mean nothing and are silenced.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return KulfanModifiedCST(
                coefficients, leading_edge_weight=w_le, trailing_edge_thickness=0.0, surface_type="upper",
                n1=upper.n1, n2=upper.n2, validate_surface_type=False,
            )

    @classmethod
    def _least_squares_system(
        cls,
        upper_points: torch.Tensor,
        lower_points: torch.Tensor,
        n_coefficients: int = 8,
        n1: float = 0.5,
        n2: float = 1.0,
        trailing_edge_solution: Literal["fit", "data"] = "data",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """The joint least-squares problem M c = y that :meth:`fit` solves with
        Kulfan modifiers (see the equation in its docstring).

        Args:
            upper_points (torch.Tensor): Upper surface points [B, N_u, 2].
            lower_points (torch.Tensor): Lower surface points [B, N_l, 2].
            n_coefficients (int): CST coefficients per surface, K.
            n1 (float): Class exponent near x=0.
            n2 (float): Class exponent near x=1.
            trailing_edge_solution (Literal["fit", "data"]): With ``"data"``
                the trailing-edge thickness is taken from the data and moved
                to the right-hand side; with ``"fit"`` it is an unknown.

        Returns:
            Tuple: ``M`` [B, N_u + N_l, 2K+1 (+1 for "fit")], ``y``
            [B, N_u + N_l, 1] and the trailing-edge thickness taken from the
            data [B, 1] (None for ``"fit"``). Unknowns c = [a_u (K), a_l (K),
            w_le (, t_te)].
        """
        x_upper = upper_points[..., 0]  # [B, N_u]
        x_lower = lower_points[..., 0]  # [B, N_l]
        y_upper = upper_points[..., 1]  # [B, N_u]
        y_lower = lower_points[..., 1]  # [B, N_l]

        batch_size = upper_points.shape[0]
        dtype = upper_points.dtype
        device = upper_points.device
        n = n_coefficients - 1

        # the CST design matrix (formerly _cst_design_matrix, now CSTCurve.weighted_basis_matrix)
        basis = CSTCurve(torch.ones(batch_size, n_coefficients, dtype=dtype, device=device), n1=n1, n2=n2)
        Mx_upper = basis.weighted_basis_matrix(x_upper)  # [B, N_upper, K]
        Mx_lower = basis.weighted_basis_matrix(x_lower)  # [B, N_lower, K]

        # Shared LE modifier weights
        le_mod_upper = x_upper * torch.pow(1.0 - x_upper, n + 0.5)  # [N_upper]
        le_mod_lower = x_lower * torch.pow(1.0 - x_lower, n + 0.5)  # [N_lower]

        # TE modifier weights (with sign for surface)
        te_mod_upper = x_upper / 2.0  # [1, N_upper] (positive for upper)
        te_mod_lower = -x_lower / 2.0  # [1, N_lower] (negative for lower)

        te_thickness = None
        # If using data-driven TE solution to avoid negative solution, move
        # known TE contribution to RHS by subtracting it from the targets
        if trailing_edge_solution == "data":
            # Pre-determine trailing edge thickness from data
            te_thickness = (
                y_upper[..., -1] - y_lower[..., -1]
            ).round(decimals=6).clamp_min(0.0).unsqueeze(-1)  # [B, 1]

            # Known TE contribution moved to RHS, so subtract here:
            # upper uses +x/2 * t_te, lower uses -x/2 * t_te
            y_upper = y_upper - te_mod_upper * te_thickness
            y_lower = y_lower - te_mod_lower * te_thickness

        # Zeros for the off-diagonal blocks
        # zeros_upper: [B, N_upper, K]
        zeros_upper = torch.zeros(
            batch_size, x_upper.size(-1), n_coefficients, device=device, dtype=dtype,
        )
        # zeros_lower: [B, N_lower, K]
        zeros_lower = torch.zeros(
            batch_size, x_lower.size(-1), n_coefficients, device=device, dtype=dtype
        )

        # Construct the Upper Block: [Mx_upper | 0 | le_mod]
        # Dimensions: [B, N_upper, K + K + 1] = [B, N_upper, 2K+1]
        M_upper = torch.cat(
            [
                Mx_upper,                     # Upper coeffs basis
                zeros_upper,                  # Lower coeffs basis (zeros)
                le_mod_upper.unsqueeze(-1),   # Shared LE weight basis
                # te_mod_upper.unsqueeze(-1),   # Shared TE thickness basis, moved to RHS
            ],
            dim=-1,
        )  # [B, N_upper, 2K+1]

        # Construct the Lower Block: [0 | Mx_lower | le_mod]
        # Dimensions: [B, N_lower, 2K+1]
        M_lower = torch.cat(
            [
                zeros_lower,                  # Upper coeffs basis (zeros)
                Mx_lower,                     # Lower coeffs basis
                le_mod_lower.unsqueeze(-1),   # Shared LE weight basis
                # te_mod_lower.unsqueeze(-1),   # Shared TE thickness basis, moved to RHS
            ],
            dim=-1,
        )  # [B, N_lower, 2K+1]

        # If solving for TE thickness, add TE modifier to design matrix
        if trailing_edge_solution == "fit":
            # [Mx_upper | 0 | le_mod | te_mod]
            M_upper = torch.cat(
                [
                    M_upper,
                    te_mod_upper.unsqueeze(-1)  # Shared TE thickness basis
                ],
                dim=-1
            )  # [B, N_upper, 2K+2]
            # [Mx_lower | 0 | le_mod | te_mod]
            M_lower = torch.cat(
                [
                    M_lower,
                    te_mod_lower.unsqueeze(-1)  # Shared TE thickness basis
                ],
                dim=-1
            )  # [B, N_lower, 2K+2]

        # Combined design matrix and targets
        M_combined = torch.cat([M_upper, M_lower], dim=1)  # [1, N_upper + N_lower, 2*K+1(2)]
        y_combined = torch.cat([y_upper, y_lower], dim=1).unsqueeze(-1)  # [1, N_total, 1] adjusted for known TE contribution
        return M_combined, y_combined, te_thickness

    @classmethod
    def thickness_rows(
        cls,
        x: np.ndarray,
        te_thickness: float = 0.0,
        n_coefficients: int = 8,
        n1: float = 0.5,
        n2: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Thickness as a linear function of the unknowns of :meth:`fit`.

        With Kulfan modifiers and ``trailing_edge_solution="data"`` the
        unknowns are c = [a_u (K), a_l (K), w_le], and

            t(x) = y_upper(x) - y_lower(x) = T(x) c + t0(x),
            T(x) = [B(x), -B(x), 0],  t0(x) = t_te * x,

        with B the CST basis. The leading-edge modifier is shared by both
        surfaces and cancels. This is the Kulfan part of
        `least_squares_without_crossing`.

        Args:
            x (np.ndarray): Chordwise check points [N].
            te_thickness (float): Trailing-edge thickness t_te.
            n_coefficients (int): CST coefficients per surface, K.
            n1 (float): Class exponent near x=0.
            n2 (float): Class exponent near x=1.

        Returns:
            Tuple[np.ndarray, np.ndarray]: ``T`` [N, 2K+1] and ``t0`` [N], float64.
        """
        x = torch.as_tensor(np.asarray(x, dtype=np.float64)).reshape(1, -1)
        basis = CSTCurve(torch.ones(1, n_coefficients, dtype=torch.float64), n1=n1, n2=n2)
        basis = basis.weighted_basis_matrix(x)[0].numpy()  # [N, K]
        T = np.hstack([basis, -basis, np.zeros((basis.shape[0], 1))])
        return T, te_thickness * x[0].numpy()

    @staticmethod
    def wedge_row(n_coefficients: int = 8) -> np.ndarray:
        """The trailing-edge wedge a_u[-1] - a_l[-1] as a row in the unknowns
        of :meth:`thickness_rows`. Near a closed trailing edge the thickness
        is (1 - x) times this wedge."""
        row = np.zeros(2 * n_coefficients + 1)
        row[n_coefficients - 1], row[2 * n_coefficients - 1] = 1.0, -1.0
        return row

    @staticmethod
    def least_squares_without_crossing(
        M: np.ndarray,
        y: np.ndarray,
        T: np.ndarray,
        t0: np.ndarray,
        wedge_row: np.ndarray | None = None,
        bound: np.ndarray | float = 0.0,
        max_iter: int = 30,
        tol: float = 1e-10,
    ) -> tuple[np.ndarray, list]:
        """Least-squares fit whose surfaces do not cross.

        Solves ``min ||M c - y||`` subject to ``T c + t0 >= bound``, for any
        parameterization whose fit is linear least squares in c and whose
        thickness is linear in c: t(x) = T(x) c + t0(x). Without a crossing the
        plain least-squares solution is returned, so a fit that does not cross is
        unchanged. Otherwise the result is the fit closest to the data (in the
        least-squares sense) among those with t >= bound at every row of T.

        Active-set method:

        1. Solve without constraints.
        2. If the thickness at the row closest to the trailing edge (the last
           row of T) is negative and ``wedge_row @ c < 0``, add the constraint
           ``wedge_row @ c >= 0``. A crossing caused by a negative trailing-edge
           wedge reaches a closed trailing edge, and no finite set of thickness
           rows can hold it there.
        3. Otherwise add ``t >= bound`` at the most negative row.
        4. Solve with the active constraints as equalities
           (:func:`equality_constrained_lstsq`); drop the constraint with the
           most negative Lagrange multiplier while any is negative.
        5. Repeat from 2 until nothing crosses.

        The parameterization supplies only M, y, T, t0 and the wedge row; for
        Kulfan CST these come from `_least_squares_system`, `thickness_rows`
        and `wedge_row`. The solver itself knows nothing about Kulfan. It is a
        method of this class while the Kulfan repair is its only user; it moves
        to `numfoil.geometry.fitting` when another parameterization uses it.

        Args:
            M (np.ndarray): Design matrix [N_data, P].
            y (np.ndarray): Targets [N_data].
            T (np.ndarray): Thickness rows [N_check, P], at check points ordered
                by increasing x, without the leading and trailing edge points.
            t0 (np.ndarray): Thickness offset [N_check].
            wedge_row (np.ndarray, optional): Trailing-edge wedge as a row [P];
                only for a closed trailing edge.
            bound (np.ndarray | float): Minimum thickness per check point.
            max_iter (int): Maximum number of constraints added.
            tol (float): Thickness below ``bound - tol`` counts as crossing.

        Returns:
            tuple[np.ndarray, list]: Coefficients [P] and the active constraints
                (row indices of T, and ``"wedge"``).
        """
        M, y, T, t0 = (np.asarray(a, dtype=np.float64) for a in (M, y, T, t0))
        bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), t0.shape)
        c = np.linalg.lstsq(M, y, rcond=None)[0]
        rows, rhs, active = [], [], []
        for _ in range(max_iter):
            gap = T @ c + t0 - bound
            i = int(np.argmin(gap))
            if gap[i] >= -tol:
                return c, active
            if wedge_row is not None and "wedge" not in active and wedge_row @ c < 0 and gap[-1] < 0:
                rows.append(np.asarray(wedge_row, dtype=np.float64)); rhs.append(0.0); active.append("wedge")
            else:
                rows.append(T[i]); rhs.append(bound[i] - t0[i]); active.append(i)
            while True:
                G, h = np.array(rows), np.array(rhs)
                c = equality_constrained_lstsq(M, y, G, h)
                # KKT: M^T (M c - y) = G^T lam; a negative multiplier means the
                # constraint pushes the wrong way and is not needed.
                lam = np.linalg.lstsq(G.T, M.T @ (M @ c - y), rcond=None)[0]
                if len(rows) == 1 or lam.min() >= -1e-12:
                    break
                j = int(np.argmin(lam))
                rows.pop(j); rhs.pop(j); active.pop(j)
        warnings.warn(f"least_squares_without_crossing: still crossing after {max_iter} constraints.")
        return c, active

    @classmethod
    def fit(
        cls,
        upper_points: torch.Tensor | np.ndarray,
        lower_points: torch.Tensor | np.ndarray,
        n_coefficients: int = 8,
        *,
        use_kulfan_modifiers: bool = True,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        name: Optional[str | list[str]] = None,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
        rcond: Optional[float] = None,
        repair_negative_thickness: bool = False,
        zero_te_wedge: bool = False,
        thickness_repair: Literal["local", "constrained"] = "local",
        description: str = "",
        shared_leading_edge_radius: bool = False,
    ) -> "KulfanAirfoil":
        """Jointly fit upper and lower surfaces to Selig-format coordinates with
        shared Kulfan modifiers for leading and trailing edge.

        ! MAKE SURE THE INPUT DATA IS CLEANED AND NORMALIZED FFS!

        This method solves a single least squares problem for both surfaces,
        ensuring the leading-edge weight and trailing-edge thickness are shared.
        The design matrix stacks upper and lower bases vertically, with shared
        LE/TE columns.

        The least-squares system solves, for each batch element, the block-linear
        problem:

        :math:`\\begin{bmatrix} M_{upper} & w_{le,upper} & t_{te,upper} \\\\
                  M_{lower} & w_{le,lower} & t_{te,lower} \\end{bmatrix}
         \\begin{bmatrix} a_u \\\\ a_l \\\\ w_{le} \\\\ t_{te} \\end{bmatrix}
         = \\begin{bmatrix} y_{upper} \\\\ y_{lower} \\end{bmatrix}`,

         or simpler:
            M θ = y,
            θ = [a_u, a_l, w_le, t_te]^T,

         where:
            - a_u ∈ R^{K} are the upper CST coefficients,
            - a_l ∈ R^{K} are the lower CST coefficients,
            - w_le is the shared leading-edge weight,
            - t_te is the shared trailing-edge thickness magnitude (sign handled
              via the row construction: +x/2 for the upper rows, -x/2 for the lower rows).

        Args:
            upper_points (torch.Tensor | np.ndarray):
                Upper surface points [(B,) N, 2].
            lower_points (torch.Tensor | np.ndarray):
                Lower surface points [(B,) N, 2].
            n_coefficients (int):
                Number of CST coefficients per surface.
            use_kulfan_modifiers (bool):
                Fit KulfanModifiedCST when True. When False, each surface is a
                plain CST fit with w_le = t_te = 0 (as in NumPy).
            n1 (float):
                Class exponent near x=0.
            n2 (float):
                Class exponent near x=1.
            device (torch.device | str, optional):
                Target device; the device of the points if None (the dtype
                also follows the points).
            rcond (float, optional):
                Cutoff for least squares.
            trailing_edge_solution (Literal["fit", "data"]):
                Whether to fit the trailing edge or use data-driven approach.
            repair_negative_thickness (bool):
                If True, airfoils whose fit has negative thickness are repaired
                locally and refitted (see :meth:`_force_positive_thickness`).
                All other airfoils are unaffected.
            zero_te_wedge (bool):
                If True, constrain the last upper and lower CST coefficients to
                be equal, i.e. a zero trailing-edge wedge angle (only with
                ``use_kulfan_modifiers``). Used by the thickness repair.
            thickness_repair (Literal["local", "constrained"]):
                How ``repair_negative_thickness`` repairs a crossing fit (see
                :meth:`_force_positive_thickness`). ``"local"`` (default):
                zero-wedge refit, then local corrections and refits.
                ``"constrained"``: the least-squares fit to the data with
                thickness >= 0 (opt-in, not used for the GADes datasets).
            description (str):
                Full name of the airfoil (as in NumPy).
            shared_leading_edge_radius (bool):
                Tie the nose terms, a_l,0 = -a_u,0, so both surfaces get the
                same leading-edge radius (as in NumPy; opt-in, it changes the
                fitted geometry). Defaults to False.

        Returns:
            KulfanAirfoil: Fitted model, batched like the points.

        Raises:
            ValueError: If insufficient points or surfaces overlap.

        NOTE: Solving for all parameters resulted in the trailing edge being
        unconstraint, allowing negative values. To fix this, the trailing edge
        thickness is first determined from the data (distance between upper and
        lower surfaces at x=1), and then the fit is performed with this value
        fixed, solving only for the CST coefficients and leading edge weight.
        The alternative is just taking the absolute value of the solution for
        t_te, but this changes the geometry slightly. Differences are small, but
        present nonetheless.
        """
        # the device of the points by default (formerly CUDA if available)
        target_device = torch.device(device) if device is not None else (
            upper_points.device if torch.is_tensor(upper_points) else torch.device("cpu")
        )
        if upper_points.ndim > 3 or upper_points.shape[-1] != 2 or \
           lower_points.ndim > 3 or lower_points.shape[-1] != 2:
            raise ValueError(
                "coordinates must have shape [N, 2], but got:\n"
                f" upper_points.shape={upper_points.shape}, "
                f" lower_points.shape={lower_points.shape}"
            )

        if zero_te_wedge and not use_kulfan_modifiers:
            raise ValueError("zero_te_wedge requires use_kulfan_modifiers=True.")
        if thickness_repair not in ("local", "constrained"):
            raise ValueError(
                f"Invalid thickness_repair: {thickness_repair}. Must be 'local' or 'constrained'."
            )

        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError(
                f"Invalid trailing_edge_solution: {trailing_edge_solution}. "
                "Must be 'fit' or 'data'."
            )

        # todo: this one needs work
        # if not (
        #         torch.all(  # all x in [0, 1]
        #             (0 <= pts[..., 0])     # x >= 0
        #             & (pts[..., 0] <= 1)   # x <= 1
        #         )
        #     or
        #         torch.all(  # all x1 in (0, eps)
        #             all(0 < pts[..., 0, 0].item() < eps)
        #         )
        #     or
        #         torch.all(  # all x1 in (0, eps)
        #             all(eps < pts[..., -1, 1].item() < 1)
        #         )
        #     ) for pts in (upper_points, lower_points):
        #     raise ValueError("x-coordinates must be in [0, 1] and endpoints should be at x = 0 and 1.")

        # batched in, batched out: a batch of one keeps its batch dimension
        batched = upper_points.ndim == 3

        def _ensure_batched(points: torch.Tensor, name: str) -> torch.Tensor:
            # the dtype follows the points (formerly always float32)
            pts = torch.as_tensor(points, device=target_device)
            if not pts.is_floating_point():
                pts = pts.to(torch.get_default_dtype())
            if pts.ndim == 2:
                pts = pts.unsqueeze(0)
            if pts.ndim != 3 or pts.shape[-1] != 2:
                raise ValueError(
                    f"{name} must have shape [N, 2] or [B, N, 2]; received {tuple(points.shape)}"
                )
            return pts  # [B, N, 2]

        upper_points = _ensure_batched(upper_points, "upper_points")
        lower_points = _ensure_batched(lower_points, "lower_points")
        if upper_points.shape[0] != lower_points.shape[0]:
            raise ValueError(
                "Upper and lower surfaces must share the same batch size; "
                f"got {upper_points.shape[0]} and {lower_points.shape[0]}."
            )
        min_samples = n_coefficients + (2 if use_kulfan_modifiers else 0)
        if upper_points.shape[-2] < min_samples or lower_points.shape[-2] < min_samples:
            raise ValueError(
                "Insufficient points to fit requested order. "
                f"Need at least {min_samples} points per surface for "
                f"{n_coefficients} coefficients, got "
                f"{upper_points.shape[-2]} and {lower_points.shape[-2]}."
            )

        dtype = upper_points.dtype
        eps = torch.finfo(dtype).eps

        if use_kulfan_modifiers:
            M_combined, y_combined, te_thickness = cls._least_squares_system(
                upper_points, lower_points, n_coefficients, n1, n2, trailing_edge_solution
            )

            if zero_te_wedge:
                # Equality constraint a_u[-1] = a_l[-1]: merge the two columns
                # into one shared coefficient, solve, then copy it back.
                i_u, i_l = n_coefficients - 1, 2 * n_coefficients - 1
                M_combined = torch.cat(
                    [
                        M_combined[..., :i_u],
                        M_combined[..., i_u:i_u + 1] + M_combined[..., i_l:i_l + 1],
                        M_combined[..., i_u + 1:i_l],
                        M_combined[..., i_l + 1:],
                    ],
                    dim=-1,
                )
            K = n_coefficients
            if shared_leading_edge_radius:
                # a_l0 = -a_u0: fold the a_l0 column into the a_u0 column (the a_l0
                # column is still at index K after the wedge merge above)
                M_combined = torch.cat(
                    [M_combined[..., :1] - M_combined[..., K:K + 1], M_combined[..., 1:K], M_combined[..., K + 1:]],
                    dim=-1,
                )

            # Solve joint least squares
            solution = torch.linalg.lstsq(M_combined, y_combined, rcond=rcond).solution.squeeze(-1)  # [B, 2*K+1(2)]
            if shared_leading_edge_radius:
                solution = torch.cat([solution[..., :K], -solution[..., :1], solution[..., K:]], dim=-1)
            if zero_te_wedge:
                solution = torch.cat(
                    [solution[..., :i_l], solution[..., i_u:i_u + 1], solution[..., i_l:]], dim=-1
                )

            # Extract parameters
            upper_coeffs = solution[..., :n_coefficients]
            lower_coeffs = solution[..., n_coefficients : 2 * n_coefficients]

            if trailing_edge_solution == "fit":
                # te_thickness = torch.abs(solution[..., -1])
                te_thickness = solution[..., -1].clamp_min(0.0)
                # Ensure TE thickness is positive
                le_weight = solution[..., -2]
            else:
                te_thickness = te_thickness.squeeze(-1)  # [B]
                le_weight = solution[..., -1]
        else:
            # Plain CST: no shared modifiers. Each surface is fitted on its own,
            # as in NumPy (the former code stacked both systems along the batch
            # dimension and built surfaces without modifiers, which failed).
            if shared_leading_edge_radius:
                # a_l0 = -a_u0 couples the two surfaces: one block system instead of
                # the two separate CST fits (x clipped to [eps, 1 - eps], as in CSTCurve.fit)
                K = n_coefficients
                basis = CSTCurve(torch.ones(upper_points.shape[0], K, dtype=dtype, device=target_device), n1=n1, n2=n2)
                Mx_upper = basis.weighted_basis_matrix(upper_points[..., 0].clamp(eps, 1.0 - eps))   # [B, N_u, K]
                Mx_lower = basis.weighted_basis_matrix(lower_points[..., 0].clamp(eps, 1.0 - eps))   # [B, N_l, K]
                M = torch.cat([
                    torch.cat([Mx_upper, torch.zeros_like(Mx_upper)], dim=-1),
                    torch.cat([torch.zeros_like(Mx_lower), Mx_lower], dim=-1),
                ], dim=1)
                M = torch.cat([M[..., :1] - M[..., K:K + 1], M[..., 1:K], M[..., K + 1:]], dim=-1)
                y = torch.cat([upper_points[..., 1], lower_points[..., 1]], dim=1).unsqueeze(-1)
                solution = torch.linalg.lstsq(M, y, rcond=rcond).solution.squeeze(-1)
                solution = torch.cat([solution[..., :K], -solution[..., :1], solution[..., K:]], dim=-1)
                upper_coeffs, lower_coeffs = solution[..., :K], solution[..., K:]
            else:
                upper_coeffs = CSTCurve.fit(upper_points, num_coefficients=n_coefficients, n1=n1, n2=n2, rcond=rcond)._coefficients
                lower_coeffs = CSTCurve.fit(lower_points, num_coefficients=n_coefficients, n1=n1, n2=n2, rcond=rcond)._coefficients
            le_weight = torch.zeros(upper_coeffs.shape[0], device=target_device, dtype=dtype)
            te_thickness = torch.zeros(upper_coeffs.shape[0], device=target_device, dtype=dtype)

        # first coefficient on either side must be clamped (out of place: the
        # former in-place assignment broke backward() through the fit)
        upper_coeffs = torch.cat([torch.clamp(upper_coeffs[..., :1], min=eps), upper_coeffs[..., 1:]], dim=-1)
        lower_coeffs = torch.cat([torch.clamp(lower_coeffs[..., :1], max=-eps), lower_coeffs[..., 1:]], dim=-1)

        if not batched:  # batched in, batched out
            upper_coeffs, lower_coeffs = upper_coeffs[0], lower_coeffs[0]
            le_weight, te_thickness = le_weight[0], te_thickness[0]

        upper_curve = KulfanModifiedCST(
            coefficients=upper_coeffs,
            leading_edge_weight=le_weight,
            trailing_edge_thickness=te_thickness,
            surface_type="upper",
            n1=n1,
            n2=n2,
            device=target_device,
        )
        lower_curve = KulfanModifiedCST(
            coefficients=lower_coeffs,
            leading_edge_weight=le_weight,
            trailing_edge_thickness=te_thickness,
            surface_type="lower",
            n1=n1,
            n2=n2,
            device=target_device,
        )

        airfoil = cls(
            upper_surface=upper_curve,
            lower_surface=lower_curve,
            device=target_device,
            name=name,
            description=description,
        )
        # the points fitted to, in Selig order (as in NumPy)
        airfoil.data_points = airfoil._batch_output(torch.cat([upper_points.flip(dims=[1]), lower_points[:, 1:]], dim=1).detach())
        if repair_negative_thickness:
            airfoil._force_positive_thickness(
                upper_points, lower_points,
                trailing_edge_solution=trailing_edge_solution, rcond=rcond,
                method=thickness_repair, shared_leading_edge_radius=shared_leading_edge_radius,
            )
        return airfoil

    def _force_positive_thickness(
        self,
        upper_points: Optional[torch.Tensor] = None,
        lower_points: Optional[torch.Tensor] = None,
        n_points: int = 512,
        max_passes: int = 5,
        locality_sigma: float = 0.3,
        edge_power: float = 0.4,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        rcond: Optional[float] = None,
        method: Literal["local", "constrained"] = "local",
        shared_leading_edge_radius: bool = False,
    ) -> None:
        """Remove negative thickness from fitted airfoils.

        A least-squares fit can cross its surfaces near a thin trailing edge
        even when the points it was fitted to do not cross (UIUC ``mh150`` and
        ``naca63206``: -1e-4 and -3e-4 chord at x > 0.98, after the point repair
        in ``GADes.KulfanAirfoilDataset``). Only airfoils whose thickness is
        negative somewhere between the leading and trailing edge (checked on a
        cosine grid of ``n_points``) are changed; all others keep their
        parameters exactly.

        1. **Crossing at a closed trailing edge.** Near x=1 the thickness is
           ``t_te * x + (1 - x) * (a_u[-1] - a_l[-1])``, so with ``t_te = 0``
           a last upper CST coefficient below the last lower one (a negative
           wedge angle) crosses the surfaces all the way to x=1. If the data
           points are given, such airfoils are refitted with
           ``a_u[-1] = a_l[-1]`` (zero wedge angle). This is the least-squares
           fit to the data among fits with a non-negative wedge angle: with a
           single violated linear constraint, the optimum lies on its boundary.
        2. **Any crossing left.** Sample both fitted surfaces, open the worst
           crossing with
           :func:`numfoil.data.repair.repair_negative_thickness_points_torch`
           (``min_thickness=None``: the most negative thickness t becomes
           +|t|, with a smooth correction that is zero at the leading and
           trailing edge; same settings as the point repair in GADes), refit
           the samples, and repeat at most ``max_passes`` times. This step
           alone cannot remove a crossing at a closed trailing edge, because
           its correction vanishes at x=1 faster than the crossing does.

        With ``method="constrained"`` (opt-in) neither step runs. Each crossing
        airfoil is refitted to its data with the constraint thickness >= 0, by
        `least_squares_without_crossing` on
        :meth:`_least_squares_system`, :meth:`thickness_rows` and
        :meth:`wedge_row`, checked at 4001 cosine-spaced x plus 400 points
        close to x=1. The result is the least-squares fit to the data that
        does not cross. For a crossing caused by a negative wedge it is the
        zero-wedge fit of step 1; for a crossing elsewhere it adds the fewest
        thickness constraints needed, instead of a correction field.

        Args:
            upper_points (torch.Tensor, optional): Data the airfoils were
                fitted to, ``[B, N, 2]``. Needed for step 1.
            lower_points (torch.Tensor, optional): Same, lower surface.
            n_points (int): Number of cosine-spaced chordwise samples.
            max_passes (int): Maximum repair-and-refit passes in step 2.
            locality_sigma (float): Gaussian width of the correction (chord).
            edge_power (float): Sharpness of the leading/trailing-edge tapers.
            trailing_edge_solution (Literal["fit", "data"]): TE handling for refit.
            rcond (float, optional): Cutoff for least squares in the refits.
            method (Literal["local", "constrained"]): Steps 1 and 2 (default),
                or the constrained least-squares refit, which needs the data
                points and ``trailing_edge_solution="data"``.
            shared_leading_edge_radius (bool): The refits keep a_l,0 = -a_u,0
                (as the fit they repair). Defaults to False.

        Returns:
            None. Updates this instance in place.
        """
        if method not in ("local", "constrained"):
            raise ValueError(f"Invalid method: {method}. Must be 'local' or 'constrained'.")
        if method == "constrained" and (upper_points is None or lower_points is None):
            raise ValueError('method="constrained" needs the data points.')
        if method == "constrained" and trailing_edge_solution != "data":
            raise ValueError('method="constrained" needs trailing_edge_solution="data".')
        dtype = self.upper_surface.coefficients.dtype
        x = torch.as_tensor(cosine_spacing(0, 1, n_points), dtype=dtype, device=self.device)
        n1 = float(getattr(self.upper_surface, "n1", 0.5))
        n2 = float(getattr(self.upper_surface, "n2", 1.0))
        names = self.name if isinstance(self.name, list) else [self.name] * self.batch_size
        fit_kwargs = dict(
            n_coefficients=self.upper_surface.coefficients.shape[-1],
            use_kulfan_modifiers=True,
            trailing_edge_solution=trailing_edge_solution,
            n1=n1,
            n2=n2,
            device=self.device,
            rcond=rcond,
            repair_negative_thickness=False,
            shared_leading_edge_radius=shared_leading_edge_radius,
        )

        def negative() -> torch.Tensor:
            thickness = self.thickness_at(x).reshape(-1, n_points)
            return torch.where(thickness[:, 1:-1].amin(dim=-1) < 0)[0]

        def replace(idx: torch.Tensor, refit: "KulfanAirfoil") -> None:
            params = self.parameters.reshape(self.batch_size, -1).clone()
            params[idx] = refit.parameters.reshape(len(idx), -1).to(params.dtype)
            new = type(self).from_tensor(
                params if self.is_batched else params.squeeze(0),
                name=self.name, n1=n1, n2=n2, device=self.device,
            )
            self.upper_surface = new.upper_surface
            self.lower_surface = new.lower_surface

        bad = negative()
        if len(bad) == 0:
            return
        repaired = bad.tolist()

        if method == "constrained":
            n_coefficients = fit_kwargs["n_coefficients"]
            eps = torch.finfo(dtype).eps
            x_check = np.unique(np.concatenate(
                [cosine_spacing(0, 1, 4001), 1.0 - np.logspace(-6, -2, 400)]
            ))[1:-1]  # without the leading and trailing edge points
            T, x_te = type(self).thickness_rows(x_check, 1.0, n_coefficients, n1, n2)  # t0 = t_te * x
            te_wedge_row = type(self).wedge_row(n_coefficients)
            K = n_coefficients
            if shared_leading_edge_radius:
                # a_l0 = -a_u0: the same column fold as in fit, for T and the wedge row
                T = np.column_stack([T[:, 0] - T[:, K], np.delete(T, [0, K], axis=1)])
                te_wedge_row = np.concatenate([[te_wedge_row[0] - te_wedge_row[K]], np.delete(te_wedge_row, [0, K])])
            params = []
            for i in repaired:
                M, y, te_thickness = type(self)._least_squares_system(
                    upper_points[i:i + 1].to(torch.float64), lower_points[i:i + 1].to(torch.float64),
                    n_coefficients, n1, n2, "data",
                )
                te_thickness = float(te_thickness.reshape(-1)[0])
                M = M[0].detach().cpu().numpy()  # .detach(): the data points may track gradients (a fit inside a training loop)
                if shared_leading_edge_radius:
                    M = np.column_stack([M[:, 0] - M[:, K], np.delete(M, [0, K], axis=1)])
                c, _ = type(self).least_squares_without_crossing(
                    M, y[0, :, 0].detach().cpu().numpy(), T, te_thickness * x_te,
                    wedge_row=te_wedge_row if te_thickness == 0.0 else None,
                )
                if shared_leading_edge_radius:
                    c = np.insert(c, K, -c[0])
                # first coefficient on either side clamped, as in fit
                c[0], c[n_coefficients] = max(c[0], eps), min(c[n_coefficients], -eps)
                params.append(np.append(c, te_thickness))
            replace(bad, type(self).from_tensor(
                torch.tensor(np.array(params), dtype=dtype, device=self.device),
                n1=n1, n2=n2, device=self.device,
            ))
            bad = negative()
            max_passes = 0  # no local passes after the constrained refit

        # Step 1: negative trailing-edge wedge angle -> refit the data with zero wedge.
        if method == "local" and upper_points is not None and lower_points is not None:
            a_u = self.upper_surface.coefficients.reshape(self.batch_size, -1)[bad, -1]
            a_l = self.lower_surface.coefficients.reshape(self.batch_size, -1)[bad, -1]
            wedge = bad[a_u < a_l]
            if len(wedge):
                replace(wedge, type(self).fit(
                    upper_points=upper_points[wedge],
                    lower_points=lower_points[wedge],
                    zero_te_wedge=True,
                    **fit_kwargs,
                ))
                bad = negative()

        # Step 2: local repair of the fitted samples and refit.
        for _ in range(max_passes):
            if len(bad) == 0:
                break
            y_u, y_l = self.forward(x)
            y_u, y_l = y_u.reshape(-1, n_points)[bad], y_l.reshape(-1, n_points)[bad]
            x_b = x.expand(len(bad), -1)
            upper_fixed, lower_fixed = fix_t(
                upper_points=torch.stack([x_b, y_u], dim=-1),
                lower_points=torch.stack([x_b, y_l], dim=-1),
                min_thickness=None,
                weighting="edge_anchored",
                locality_sigma=locality_sigma,
                edge_power=edge_power,
            )
            replace(bad, type(self).fit(
                upper_points=upper_fixed, lower_points=lower_fixed, **fit_kwargs
            ))
            bad = negative()

        label = ", ".join(str(names[i] if names[i] is not None else i) for i in repaired)
        warnings.warn(
            f"TorchKulfanAirfoil.fit: negative thickness in {len(repaired)} fitted "
            f"airfoil(s) ({label}); repaired and refitted.",
            RuntimeWarning,
        )
        if len(bad):
            label = ", ".join(str(names[i] if names[i] is not None else i) for i in bad.tolist())
            warnings.warn(
                f"TorchKulfanAirfoil.fit: negative thickness left after repair in: {label}.",
                RuntimeWarning,
            )


class PARSECAirfoil(AirfoilBase):
    r"""Batched PARSEC airfoil (upper + lower surface).

    This class supports the classic PARSEC trailing-edge ordinate `y_te`, but
    defaults to the common *chord-line* convention where the camber-line
    trailing edge lies on the x-axis.

    PARSEC nomenclature used here (requested symbols):
        - `r_le`  : leading edge radius
        - `x_z_u`, `y_z_u` : upper crest ("z") location and ordinate
        - `k_z_u` : upper crest curvature, $k := y''_u(x_z_u)$
        - `x_z_l`, `y_z_l` : lower crest location and ordinate
        - `k_z_l` : lower crest curvature, $k := y''_l(x_z_l)$
        - `y_te`  : camber-line trailing-edge ordinate (a.k.a. `z_te`)
        - `t_te`  : trailing edge thickness (gap)
        - `theta_te` : trailing edge camber-line angle (theta; alpha reserved)
        - `gamma_te` : trailing edge wedge angle (gamma), positive for a normal
          airfoil, where the upper surface comes down onto the lower one

    Coordinate convention (important):
        The chord line is defined to be the x-axis from (0,0) → (1,0).
        Under this convention, the *default* is `y_te = 0`, i.e. the camber-line
        trailing edge is at (1, 0).

        If you pass a nonzero `y_te`, the airfoil is still well-defined: it
        simply shifts the camber-line trailing edge to (1, y_te).

    Trailing edge relations used to translate airfoil-level parameters into
    per-surface PARSEC constraints:

        $$
        y_{te}^u = y_{te} + \frac{t_{te}}{2},\quad
        y_{te}^l = y_{te} - \frac{t_{te}}{2}
        $$

        $$
        \left.\frac{dy_u}{dx}\right|_{x=1} = \tan\left(\theta_{te}-\frac{\gamma_{te}}{2}\right),\quad
        \left.\frac{dy_l}{dx}\right|_{x=1} = \tan\left(\theta_{te}+\frac{\gamma_{te}}{2}\right)
        $$

        These are the signs of the NumPy `numfoil.geometry.airfoil.PARSECAirfoil`
        (the former torch class had gamma the other way round, so a positive
        gamma crossed the surfaces).

    Curvature definition (surface-level):

        $$
        \kappa(x) = \frac{y''(x)}{\left(1 + (y'(x))^2\right)^{3/2}}
        $$

    Mirrors `numfoil.geometry.airfoil.PARSECAirfoil`; formerly
    ``TorchPARSECAirfoil`` (kept as an alias). The geometry (thickness,
    crests, edges, points) is shared with the other parameterizations in
    `AirfoilBase`.

    Args:
        upper_surface [PARSECCurve]: PARSEC upper surface curve.
        lower_surface [PARSECCurve]: PARSEC lower surface curve.
        surface_curve: NumPy B-spline through the data (reference only).
        name [str | list[str], optional]: Airfoil name(s).
        description [str]: Full name.
        device [Optional[torch.device | str]]: Target device.
    """

    def __init__(
        self,
        upper_surface: PARSECCurve,
        lower_surface: PARSECCurve,
        surface_curve=None,
        name: Name = None,
        description: str = "",
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__(upper_surface, lower_surface, surface_curve=surface_curve, name=name,
                         description=description, device=device)
        self._validate_curves()

    def _validate_curves(self) -> None:
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces must have the same batch size, "
                f"got {self.upper_surface.batch_size} and {self.lower_surface.batch_size}."
            )

        # Similar to `TorchKulfanAirfoil`, certain airfoil-level quantities must be
        # shared between upper and lower surfaces. For PARSEC this includes a
        # single leading-edge radius.
        if not torch.allclose(
            self.upper_surface.r_le,
            self.lower_surface.r_le,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                "PARSEC airfoil requires a shared leading-edge radius `r_le` "
                "between upper and lower surfaces."
            )

    @classmethod
    def from_parsec_params(
        cls,
        *,
        r_le: torch.Tensor | np.ndarray | float,
        x_z_u: torch.Tensor | np.ndarray | float,
        y_z_u: torch.Tensor | np.ndarray | float,
        k_z_u: torch.Tensor | np.ndarray | float,
        x_z_l: torch.Tensor | np.ndarray | float,
        y_z_l: torch.Tensor | np.ndarray | float,
        k_z_l: torch.Tensor | np.ndarray | float,
        y_te: torch.Tensor | np.ndarray | float = 0.0,
        t_te: torch.Tensor | np.ndarray | float = 0.0,
        theta_te: torch.Tensor | np.ndarray | float = 0.0,
        gamma_te: torch.Tensor | np.ndarray | float = 0.0,
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
        name: Name = None,
        description: str = "",
    ) -> "PARSECAirfoil":
        """Construct a PARSEC airfoil from named parameters (keyword-only).

        This remains for backwards compatibility, but is now implemented via
        `ParsecParams.from_values(...)` + `from_parsec(...)`. The wedge angle
        ``gamma_te`` is positive for a normal airfoil (NumPy's sign).
        """
        parsec = PARSEC.from_values(
            r_le=r_le,
            x_z_u=x_z_u, y_z_u=y_z_u, k_z_u=k_z_u,
            x_z_l=x_z_l, y_z_l=y_z_l, k_z_l=k_z_l,
            y_te=y_te, t_te=t_te,
            theta_te=theta_te, gamma_te=gamma_te,
            device=device,
        )
        return cls.from_parsec(parsec, angles_in_degrees=angles_in_degrees, device=device,
                               name=name, description=description)

    @classmethod
    def from_parsec(
        cls,
        params: PARSEC,
        *,
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
        name: Name = None,
        description: str = "",
    ) -> "PARSECAirfoil":
        """Construct a PARSEC airfoil directly from a `PARSEC` object.

        This is the “clean core” constructor: all unpacking/defaulting lives in
        `PARSEC`, while this method focuses only on the PARSEC geometry
        relations and surface construction.
        """
        # the dtype and device follow the parameters (formerly float32 and CUDA if available)
        p = params.to(device=device)

        # Enforce non-negative thickness (gap).
        t_te = torch.abs(p.t_te)

        # Convert angles if needed.
        theta = p.theta_te
        gamma = p.gamma_te
        if angles_in_degrees:
            theta = theta * torch.pi / 180.0
            gamma = gamma * torch.pi / 180.0

        # Per-surface TE ordinates (upper/lower).
        y_te_u = p.y_te + t_te / 2.0
        y_te_l = p.y_te - t_te / 2.0

        # Per-surface TE slopes (NumPy's sign of gamma; formerly theta + gamma/2
        # for the upper surface, so a positive gamma crossed the surfaces).
        dy_te_u = torch.tan(theta - gamma / 2.0)
        dy_te_l = torch.tan(theta + gamma / 2.0)

        upper = PARSECCurve.from_parameters(
            r_le=p.r_le,
            x_z=p.x_z_u,
            y_z=p.y_z_u,
            k_z=p.k_z_u,
            y_te=y_te_u,
            dy_te=dy_te_u,
            surface_type="upper",
        )
        lower = PARSECCurve.from_parameters(
            r_le=p.r_le,
            x_z=p.x_z_l,
            y_z=p.y_z_l,
            k_z=p.k_z_l,
            y_te=y_te_l,
            dy_te=dy_te_l,
            surface_type="lower",
        )
        return cls(upper, lower, name=name, description=description)

    @classmethod
    def from_parsec_tensor(
        cls,
        parameters: torch.Tensor | np.ndarray,
        *,
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
        name: Name = None,
        description: str = "",
    ) -> "PARSECAirfoil":
        """Create PARSEC airfoil from a parameter tensor.

        This now delegates parsing/defaulting to `ParsecParams.from_tensor(...)`.
        """
        parsec = PARSEC.from_tensor(parameters).to(device=device)  # dtype follows the input (formerly float32)
        return cls.from_parsec(parsec, angles_in_degrees=angles_in_degrees, device=device,
                               name=name, description=description)

    @classmethod
    def fit(
        cls,
        upper_points: TensorLike,
        lower_points: TensorLike,
        name: Name = None,
        description: str = "",
        device: Device = None,
    ) -> "PARSECAirfoil":
        """Fit a PARSEC airfoil to upper and lower surface points.

        PARSEC curves are linear in their coefficients, so the fit is a
        linear least-squares problem in the 12 coefficients [a_u, a_l] with
        three linear equality constraints, as in NumPy:

        - a_u,1 + a_l,1 = 0: one leading-edge radius for both surfaces;
        - sum(a_u) = y_u(1) and sum(a_l) = y_l(1): the trailing edge is taken
          from the last data points.

        Solved per airfoil by the null-space method of
        `numfoil.geometry.fitting.equality_constrained_lstsq`, batched and
        differentiable: G is the same for every airfoil, so its QR
        decomposition is computed once.

        Math:
            min ||M_u a_u - y_u||^2 + ||M_l a_l - y_l||^2
            s.t. G a = h:  a_u,1 + a_l,1 = 0,  sum(a_u) = y_u,N,  sum(a_l) = y_l,N
            G^T = Q R,  a_p = Q_1 R_1^{-T} h,  a = a_p + Q_2 w*,
            w* = argmin_w ||M Q_2 w - (y - M a_p)||

        Args:
            upper_points (TensorLike): Upper points [N_u, 2] or [B, N_u, 2].
            lower_points (TensorLike): Lower points, same layout.
            name (str | list[str], optional): Name(s).
            description (str): Full name.
            device (torch.device | str, optional): Target device.

        Returns:
            PARSECAirfoil: Fitted airfoil, batched like the points.
        """
        upper, batched = Curve._as_batched_tensor(upper_points, 2, device=device, name="upper_points")
        lower, _ = Curve._as_batched_tensor(lower_points, 2, dtype=upper.dtype, device=upper.device, name="lower_points")
        M_upper = PARSECCurve.basis(upper[..., 0].clamp(0.0, 1.0))                         # [B, N_u, 6]
        M_lower = PARSECCurve.basis(lower[..., 0].clamp(0.0, 1.0))                         # [B, N_l, 6]
        M = torch.cat([
            torch.cat([M_upper, torch.zeros_like(M_upper)], dim=-1),
            torch.cat([torch.zeros_like(M_lower), M_lower], dim=-1),
        ], dim=1)                                                                           # [B, N, 12]
        y = torch.cat([upper[..., 1], lower[..., 1]], dim=1)                                # [B, N]

        G = torch.zeros(3, 12, dtype=upper.dtype, device=upper.device)
        G[0, [0, 6]] = 1.0      # a_u,1 + a_l,1 = 0 (shared leading-edge radius)
        G[1, :6] = 1.0          # y_u(1) = sum(a_u)
        G[2, 6:] = 1.0          # y_l(1) = sum(a_l)
        h = torch.stack([torch.zeros_like(upper[:, -1, 1]), upper[:, -1, 1], lower[:, -1, 1]], dim=-1)  # [B, 3]

        Q, R = torch.linalg.qr(G.T, mode="complete")                                        # [12, 12], [12, 3]
        particular = torch.linalg.solve_triangular(R[:3].T, h.unsqueeze(-1), upper=False)  # [B, 3, 1]
        a_particular = (Q[:, :3] @ particular).squeeze(-1)                                  # [B, 12]
        Z = Q[:, 3:]                                                                        # [12, 9]
        residual = y - (M @ a_particular.unsqueeze(-1)).squeeze(-1)
        w = torch.linalg.lstsq(M @ Z, residual.unsqueeze(-1)).solution                      # [B, 9, 1]
        coefficients = a_particular + (Z @ w).squeeze(-1)                                   # [B, 12]
        if not batched:
            coefficients = coefficients[0]
        airfoil = cls(PARSECCurve(coefficients[..., :6]), PARSECCurve(coefficients[..., 6:]), name=name, description=description)
        airfoil.data_points = airfoil._batch_output(torch.cat([upper.flip(dims=[1]), lower[:, 1:]], dim=1).detach())
        return airfoil

    @property
    def parameters(self) -> torch.Tensor:
        """Return the classic 11-parameter PARSEC tensor (the NumPy name;
        formerly ``parsec_params``, kept as an alias).

        Parameter order:
            [ r_le,
              x_z_u, y_z_u, k_z_u,
              x_z_l, y_z_l, k_z_l,
              y_te, t_te,
              theta_te, gamma_te ]

        Notes:
            For airfoils constructed with default `y_te=0`, this returns
            `y_te ≈ 0` (exact up to numerical/broadcast effects).
            gamma_te is positive for a normal airfoil (NumPy's sign).
        """

        # unbind(-1): also for a batch (unpacking a [B, 6] tensor gave its rows)
        r_le, x_z_u, y_z_u, k_z_u, y_te_u, dy_te_u = self.upper_surface.parameters.unbind(dim=-1)
        _, x_z_l, y_z_l, k_z_l, y_te_l, dy_te_l = self.lower_surface.parameters.unbind(dim=-1)

        # Camber-line TE ordinate and TE thickness from per-surface ordinates.
        y_te = (y_te_u + y_te_l) / 2.0
        t_te = torch.abs(y_te_u - y_te_l)

        # Recover theta_te and gamma_te from slopes:
        # dy_u = tan(theta - gamma/2), dy_l = tan(theta + gamma/2)
        theta = (torch.atan(dy_te_u) + torch.atan(dy_te_l)) / 2.0
        gamma = torch.atan(dy_te_l) - torch.atan(dy_te_u)

        return torch.stack(
            [
                r_le,
                x_z_u, y_z_u, k_z_u,
                x_z_l, y_z_l, k_z_l,
                y_te, t_te,
                theta, gamma
            ],
            dim=-1,
        )  # formerly .squeeze(), which also dropped the batch dimension of a batch of one

    params = parameters
    parsec_params = parameters

    @property
    def thickness_distribution(self) -> PARSECCurve:
        """The thickness distribution: an exact PARSEC polynomial, with the
        difference of the coefficients. As in NumPy.

        Math:
            t(x) = sum_j (a_u,j - a_l,j) x^{p_j}

        Returns:
            PARSECCurve: Thickness curve, batched like the airfoil.
        """
        coefficients = self.upper_surface._coefficients - self.lower_surface._coefficients
        return PARSECCurve(coefficients if self.is_batched else coefficients[0])

    @property
    def camber_line(self) -> PARSECCurve:
        """The camber line: an exact PARSEC polynomial, with the mean of the
        coefficients (a_1 = 0: the nose radius is shared). As in NumPy.

        Math:
            c(x) = sum_j (a_u,j + a_l,j) / 2 x^{p_j}

        Returns:
            PARSECCurve: Camber curve, batched like the airfoil.
        """
        coefficients = (self.upper_surface._coefficients + self.lower_surface._coefficients) / 2.0
        return PARSECCurve(coefficients if self.is_batched else coefficients[0])

    @classmethod
    def from_numpy(cls, airfoil, device: Device = None) -> "PARSECAirfoil":
        """Convert a NumPy `PARSECAirfoil` (or a list of them, as a batch); float64."""
        if isinstance(airfoil, (list, tuple)):
            upper = PARSECCurve(torch.as_tensor(np.stack([a.upper_surface.coefficients for a in airfoil])))
            lower = PARSECCurve(torch.as_tensor(np.stack([a.lower_surface.coefficients for a in airfoil])))
            return cls(upper, lower, name=[a.name for a in airfoil], device=device)
        return cls(
            PARSECCurve.from_numpy(airfoil.upper_surface), PARSECCurve.from_numpy(airfoil.lower_surface),
            surface_curve=airfoil.surface_curve, name=airfoil.name, description=airfoil.description, device=device,
        )

    def to_numpy(self):
        """Return the NumPy `PARSECAirfoil` (a list for a batch)."""
        from ..geometry.airfoil import PARSECAirfoil as NumpyPARSECAirfoil

        uppers, lowers = self.upper_surface.to_numpy(), self.lower_surface.to_numpy()
        if not self.is_batched:
            return NumpyPARSECAirfoil(uppers, lowers, name=self.name or "", description=self.description)
        names = self.name if isinstance(self.name, list) else [self.name or ""] * self.batch_size
        return [NumpyPARSECAirfoil(u, l, name=n or "") for u, l, n in zip(uppers, lowers, names)]


# Former torch names, kept so that existing scripts, notebooks and the
# reproduction of the legacy and ICAS models keep working.
TorchKulfanAirfoil = KulfanAirfoil
TorchPARSECAirfoil = PARSECAirfoil
