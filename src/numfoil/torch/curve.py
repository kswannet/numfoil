"""Differentiable, batched PyTorch versions of the numfoil curves.

Every class here mirrors the NumPy class of the same name in
`numfoil.geometry.spline`: same class names, method names, arguments,
parameter layouts and conventions ((x, value) points, radians). What differs
is how the numbers are stored and computed:

- **Batches.** A curve holds one or more curves of the same kind. The rule is
  "batched in, batched out": a curve built from unbatched parameters (e.g.
  coefficients [K]) returns results without a batch dimension, exactly like
  NumPy; a curve built from batched parameters ([B, K], also for B = 1)
  returns results with a leading batch dimension [B, ...]. Internally the
  parameters are always stored as [B, ...] (B = 1 for an unbatched curve), in
  private attributes such as ``_coefficients``; the public properties remove
  the batch dimension again for an unbatched curve.
- **Evaluation locations.** ``x`` (explicit curves) or ``u`` (parametric
  curves) is a scalar, a vector [X] shared by every curve of the batch, or a
  matrix [B, X] with its own locations per curve. A matrix input always gives
  an output with the batch dimension, also for an unbatched curve (B = 1).
- **dtype and device follow the inputs.** float64 parameters give float64
  results, float32 parameters float32 results; Python floats get torch's
  default dtype. Nothing is cast to float32 or moved to CUDA behind the
  user's back; ``device=`` moves a curve on construction, and ``to`` returns
  a moved or cast copy. ``eps`` is the machine epsilon of the curve's dtype.
- **Differentiable.** Gradients flow from every result back to the tensors
  the curve was built from, and from fitted curves back to the fitted points.
  Locations found by a search (crests, the parameter of a given x) are found
  without gradient tracking and then refined by one Newton step with
  gradient tracking, so the location itself is differentiable (implicit
  function theorem).
- **Plain classes, not ``nn.Module``.** The curves hold tensors but have no
  learnable parameters, and ``nn.Module.parameters()`` would clash with the
  ``parameters`` property that NumPy uses for the parameter vector.

Old torch names are kept as aliases (``TorchCSTCurve``, ``TorchPARSECCurve``,
``forward``, ``first_derivative_at``, ...), so existing scripts and the
reproduction of the legacy and ICAS models keep working.

Dimension names used in the comments:
    B: batch size (number of curves)
    X: number of evaluation locations (x or u)
    K: number of CST coefficients
    N: number of data points of a fit
"""

import copy
import math
import warnings
from typing import Callable, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..util import cosine_spacing

TensorLike = Union[torch.Tensor, np.ndarray, Sequence[float], float]
Device = Optional[Union[torch.device, str]]


class Curve:
    """Base class of the torch curves: batch handling and shared geometry.

    Mirrors `numfoil.geometry.spline.Curve`. Holds what every curve shares:

    - the batch layout (`batch_size`, `is_batched`, `__getitem__`) and the
      dtype and device of the curve (`dtype`, `device`, `eps`, `to`);
    - the input and output conventions (`_prepare_input`, `_batch_output`,
      see the module docstring);
    - the geometry of a parametric curve B(u) = [x(u), y(u)] from its first
      and second derivative: `tangent_at`, `normal_at`, `curvature_at`,
      `radius_at`. `ExplicitCurve` replaces these with the special case
      x(u) = u;
    - the search for a maximum (`_maximize`, also used by the airfoils), the
      distance from points to the curve (`distance_to`) and `plot`.

    Subclasses store their parameters as tensors with the batch dimension
    first and list the attribute names in ``_tensor_names``, so that `to` and
    `__getitem__` work for all of them.
    """

    #: names of the tensor attributes that carry the batch dimension first
    _tensor_names: Tuple[str, ...] = ()

    @staticmethod
    def _as_batched_tensor(
        value: TensorLike,
        ndim: int,
        dtype: Optional[torch.dtype] = None,
        device: Device = None,
        name: str = "value",
    ) -> Tuple[torch.Tensor, bool]:
        """Convert a parameter to a tensor with a leading batch dimension.

        A tensor keeps its dtype (and its gradient), a NumPy array its dtype
        (float64), and Python numbers get torch's default dtype; integer
        inputs become the default floating dtype. ``dtype`` and ``device``
        override this when given.

        Math:
            unbatched: shape [*S]     -> [1, *S], batched = False
            batched:   shape [B, *S]  -> [B, *S], batched = True

        Args:
            value (TensorLike): The parameter.
            ndim (int): Number of dimensions of ONE curve's parameter, e.g. 1
                for coefficients [K], 0 for a scalar.
            dtype (torch.dtype, optional): Target dtype.
            device (torch.device | str, optional): Target device.
            name (str): Parameter name for error messages.

        Returns:
            Tuple[torch.Tensor, bool]: The tensor [B, *S] and whether the input
            had a batch dimension.
        """
        tensor = torch.as_tensor(value)
        if not tensor.is_floating_point():
            tensor = tensor.to(torch.get_default_dtype())
        tensor = tensor.to(device=device, dtype=dtype)
        if tensor.ndim == ndim:
            return tensor.unsqueeze(0), False
        if tensor.ndim == ndim + 1:
            return tensor, True
        raise ValueError(
            f"{name} must have {ndim} (one curve) or {ndim + 1} (batch) dimensions, "
            f"got shape {tuple(tensor.shape)}"
        )

    @staticmethod
    def _ndim(x: TensorLike) -> int:
        """Number of dimensions of an input, for tensors, arrays and numbers."""
        return x.ndim if torch.is_tensor(x) else np.ndim(x)

    @property
    def _reference(self) -> torch.Tensor:
        """The first tensor attribute; sets the dtype, device and batch size."""
        return getattr(self, self._tensor_names[0])

    @property
    def batch_size(self) -> int:
        """Number of curves in the batch (B)"""
        return int(self._reference.shape[0])

    @property
    def is_batched(self) -> bool:
        """Whether the curve was built from batched parameters.

        Decides whether results have a batch dimension ("batched in, batched
        out"); a curve built from parameters [1, K] is batched with B = 1.
        """
        return self._batched

    @property
    def dtype(self) -> torch.dtype:
        """dtype of the curve's tensors."""
        return self._reference.dtype

    @property
    def device(self) -> torch.device:
        """Device of the curve's tensors."""
        return self._reference.device

    @property
    def eps(self) -> float:
        """Machine epsilon of the curve's dtype (2.2e-16 for float64)."""
        return torch.finfo(self.dtype).eps

    def to(self, device: Device = None, dtype: Optional[torch.dtype] = None) -> "Curve":
        """Return a copy of the curve on another device and/or dtype.

        The conversion is differentiable (``Tensor.to``).

        Args:
            device (torch.device | str, optional): Target device.
            dtype (torch.dtype, optional): Target dtype.

        Returns:
            Curve: Converted copy; the original is unchanged.
        """
        new = copy.copy(self)
        for name in self._tensor_names:
            setattr(new, name, getattr(self, name).to(device=device, dtype=dtype))
        return new

    def __getitem__(self, idx: Union[int, slice, torch.Tensor, Sequence[int]]) -> "Curve":
        """Get curve(s) from the batch.

        An integer gives an unbatched curve (like indexing a tensor drops
        the dimension), a slice, list or tensor of indices a batched one. All
        parameters (also the Kulfan modifiers) and the fitted points are
        selected along.

        Args:
            idx (int | slice | torch.Tensor | Sequence[int]): Index of the
                curve(s) to retrieve.

        Returns:
            Curve: A new instance containing only the selected curve(s),
            sharing the tensors' memory.
        """
        if not self._batched:
            raise IndexError("Cannot index into a non-batched curve; build it from batched parameters.")
        single = isinstance(idx, (int, np.integer)) or (torch.is_tensor(idx) and idx.ndim == 0)
        new = copy.copy(self)
        names = self._tensor_names + (("_fitted_points",) if getattr(self, "_fitted_points", None) is not None else ())
        for name in names:
            value = getattr(self, name)
            setattr(new, name, value[idx].unsqueeze(0) if single else value[idx])
        new._batched = not single
        return new

    def _prepare_input(self, x: TensorLike) -> torch.Tensor:
        """Prepare input tensor: validate it and give it the layout [1 or B, X]

        The locations are converted to the curve's dtype and device (a
        differentiable conversion for tensors). A scalar becomes one location,
        a vector [X] is shared by every curve of the batch, and a matrix
        [B, X] gives every curve its own locations. Shared locations keep a
        leading dimension of 1, so that terms that depend on x only (e.g. the
        Bernstein powers) are computed once and broadcast over the batch;
        `_batch_output` expands the results to [B, ...] (a view).

        Math:
            x in [0, 1]
            scalar -> [1, 1],  [X] -> [1, X] (shared),  [B, X] -> [B, X]

        Args:
            x: Evaluation points in [0, 1] (chordwise locations of an explicit
                curve, curve parameters of a parametric one).

        Returns:
            torch.Tensor: input tensor, shape [1, X] (shared) or [B, X]

        Raises:
            ValueError: If x has another shape, or values outside [0, 1].
        """
        x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        if x.ndim == 0:
            x = x.reshape(1)
        if x.ndim == 1:
            x = x.unsqueeze(0)                                             # [X] -> [1, X], shared
        elif x.ndim != 2 or x.shape[0] not in (1, self.batch_size):
            raise ValueError(
                f"Input x must be a scalar, [X] or [B={self.batch_size}, X]; got shape {tuple(x.shape)}"
            )
        if torch.any(x < 0) or torch.any(x > 1):
            raise ValueError("x must be in the range [0, 1]")
        return x

    def _batch_output(self, value: torch.Tensor, x: Optional[TensorLike] = None) -> torch.Tensor:
        """Give a result the output layout of the batch rule.

        A result computed from shared locations only (leading dimension 1) is
        first expanded to the batch size, as a view. The batch dimension then
        stays for a batched curve, and when the locations ``x`` were given per
        batch member ([B, X]), so that methods calling each other with prepared
        [1 or B, X] locations always see [B, ...]. Otherwise (an unbatched
        curve) it is removed. This replaces the ``.squeeze()`` calls of the
        former torch classes, which also removed the batch dimension of a
        batch of one.

        Args:
            value (torch.Tensor): Result with the batch dimension (B or 1) first.
            x (TensorLike, optional): The locations as the user gave them.

        Returns:
            torch.Tensor: ``value`` [B, ...] or ``value[0]``.
        """
        if value.shape[0] != self.batch_size:
            value = value.expand(self.batch_size, *value.shape[1:])
        if self._batched or (x is not None and self._ndim(x) >= 2):
            return value
        return value[0]

    @staticmethod
    def _maximize(
        derivatives: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        grid: torch.Tensor,
        batch_size: int,
        newton_steps: int = 8,
    ) -> torch.Tensor:
        """Location of the largest value of a smooth function, per batch member.

        Used for every maximum in numfoil.torch: the crest of a PARSEC curve
        (`PARSECCurve.crest`) and the crests, maximum thickness and maximum
        camber of an airfoil (`numfoil.torch.airfoil.AirfoilBase`), so the
        search is written once. NumPy finds these with ``scipy.optimize``;
        here it takes three steps:

        1. Evaluate f on a grid and take the largest value. This finds the
           global maximum, up to the grid spacing.
        2. Refine by Newton steps on f'(x) = 0, without gradient tracking.
        3. One more Newton step, with gradient tracking.

        In step 2 a step is only taken where f'' < 0 (towards a maximum), and
        the result is kept between the two grid points next to the one of
        step 1, so the search cannot jump to another extremum. A maximum at
        the end of the grid (where f' != 0) stays at the end.

        Step 3 does not move x, because f' = 0 at the maximum. Its value does
        carry the derivative of the location with respect to the curve
        parameters (implicit function theorem), so the returned location is
        differentiable. Steps 1 and 2 need no gradient: they only find the
        point where step 3 is taken.

        Math:
            x_0 = argmax_i f(x_i)
            x_{k+1} = clip(x_k - f'(x_k) / f''(x_k), x_{i-1}, x_{i+1})   (f'' < 0)
            dx*/dtheta = -(d f'/dtheta) / f''

        Args:
            derivatives (Callable): Function of x [B, X] returning the tuple
                (f, f', f''), each [B, X].
            grid (torch.Tensor): Search grid [G], increasing.
            batch_size (int): Batch size B.
            newton_steps (int): Newton steps without gradient tracking.
                Defaults to 8.

        Returns:
            torch.Tensor: Location of the maximum per batch member, shape [B].
        """
        with torch.no_grad():
            # Step 1: the largest value on the grid
            values = derivatives(grid.expand(batch_size, -1))[0]          # [B, G]
            index = torch.argmax(values, dim=-1)                           # [B]
            x = grid[index].unsqueeze(-1)                                  # [B, 1]

            # the neighbouring grid points bound the search
            low = grid[(index - 1).clamp(min=0)].unsqueeze(-1)             # [B, 1]
            high = grid[(index + 1).clamp(max=len(grid) - 1)].unsqueeze(-1)

            # Step 2: Newton steps on f'(x) = 0, only where f'' < 0
            for _ in range(newton_steps):
                _, slope, curvature = derivatives(x)
                concave = curvature < 0
                # where f'' >= 0 the step is zero; the inner where avoids a
                # division by zero there
                step = torch.where(concave, slope / torch.where(concave, curvature, -1.0), 0.0)
                x = torch.minimum(torch.maximum(x - step, low), high)

        # Step 3: the last Newton step with gradient tracking. x does not move
        # (f' = 0), but x_new carries the derivative of the location.
        _, slope, curvature = derivatives(x)
        concave = curvature < 0
        step = torch.where(concave, slope / torch.where(concave, curvature, -1.0), torch.zeros_like(slope))
        x_new = x - step

        # at the end of the grid (f' != 0) the step leaves the bracket: keep x
        x_new = torch.where((x_new >= low) & (x_new <= high), x_new, x)
        return x_new[:, 0]

    # ------------------------------------------------------------------ #
    # Geometry of a parametric curve B(u) = [x(u), y(u)]; ExplicitCurve
    # replaces these with the case x(u) = u.
    # ------------------------------------------------------------------ #
    def evaluate_at(self, u: TensorLike) -> torch.Tensor:
        """Evaluate the curve at locations ``u``."""
        raise NotImplementedError

    def first_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """Evaluate the curve's first derivative(s) at ``u``."""
        raise NotImplementedError

    def second_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """Evaluate the curve's second derivative(s) at ``u``."""
        raise NotImplementedError

    def tangent_at(self, u: TensorLike) -> torch.Tensor:
        """Unit tangent vectors of the parametric curve.

        Math:
            t(u) = B'(u) / ||B'(u)||

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Tangents [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        derivative = self.first_deriv_at(self._prepare_input(u))           # [B, X, 2]
        norm = torch.linalg.vector_norm(derivative, dim=-1, keepdim=True)
        tangent = derivative / norm.clamp_min(torch.finfo(self.dtype).tiny)
        if self._ndim(u) == 0:
            tangent = tangent[..., 0, :]
        return self._batch_output(tangent, u)

    def normal_at(self, u: TensorLike) -> torch.Tensor:
        """Unit normal vectors: the tangent turned 90 degrees counterclockwise.

        Math:
            n(u) = [-t_y(u), t_x(u)]

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Normals with the shape of `tangent_at`.
        """
        tangent = self.tangent_at(u)
        return torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)

    def curvature_at(self, u: TensorLike) -> torch.Tensor:
        """Signed curvature of the parametric curve.

        Positive where the curve turns counterclockwise. Zero where the
        derivative vanishes (as in NumPy).

        Math:
            kappa(u) = (x' y'' - y' x'') / (x'^2 + y'^2)^{3/2}

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Curvature [(B,) X].
        """
        u_prepared = self._prepare_input(u)
        first = self.first_deriv_at(u_prepared)                            # [B, X, 2]
        second = self.second_deriv_at(u_prepared)                          # [B, X, 2]
        numerator = second[..., 1] * first[..., 0] - second[..., 0] * first[..., 1]
        denominator = (first[..., 0] ** 2 + first[..., 1] ** 2) ** 1.5
        nonzero = denominator != 0
        kappa = torch.where(nonzero, numerator / torch.where(nonzero, denominator, 1.0), 0.0)
        return self._batch_output(kappa, u)

    def radius_at(self, u: TensorLike) -> torch.Tensor:
        """Radius of curvature, infinite where the curvature is zero.

        Math:
            R(u) = 1 / kappa(u)

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Radius [(B,) X].
        """
        kappa = self.curvature_at(u)
        return torch.where(kappa != 0, 1.0 / torch.where(kappa != 0, kappa, 1.0), torch.inf)

    @property
    def leading_edge_radius(self) -> torch.Tensor:
        """Radius of curvature at the start of the curve (parameter 0).

        For an airfoil surface, which runs from the leading edge, this is its
        nose radius. A parametric curve (B-spline, Bezier) has a finite
        curvature at u = 0, so it is evaluated exactly there. An explicit curve
        y(x) with a round nose has an infinite slope at x = 0, where the
        curvature formula gives inf/inf; `CSTCurve` and `PARSECCurve` give the
        limit in closed form instead. As in NumPy.

        Math:
            r_le = 1 / |kappa(0)|

        Returns:
            torch.Tensor: Nose radius (inf for zero curvature), [(B,)].
        """
        u_le = torch.zeros(self.batch_size, 1, dtype=self.dtype, device=self.device)  # [B, 1]
        return self._batch_output(self.radius_at(u_le)[:, 0].abs())

    def distance_to(self, points: TensorLike, n_points: int = 2001) -> torch.Tensor:
        """Shortest distance from each point to the curve.

        Same search as `numfoil.geometry.spline.Curve.distance_to`, with a
        brute-force nearest sample instead of a KD-tree:

        1. Sample the curve at ``n_points`` cosine-spaced values of its
           parameter (x for explicit curves, u for parametric ones), and find
           the sample nearest to each point.
        2. Around that sample (two samples to either side), sample the curve
           again at 33 points, and find the nearest of those.
        3. Around that one (again two samples to either side), sample the
           curve a last time at 33 points. Each time the samples are 8 times
           closer. The distance to this last polyline is returned.

        The refinement matters where the samples of the first stage are
        sparse, e.g. at the nose of a curve around the whole airfoil. Only the
        last stage is computed with gradient tracking: the distance is
        differentiable with respect to the curve (through the sampled points)
        and the points, while the search that picks the samples is not.

        Math:
            t_ij = clip(((p_i - a_j) . (b_j - a_j)) / ||b_j - a_j||^2, 0, 1)
            d_i = min_j ||p_i - a_j - t_ij (b_j - a_j)||
            for the 32 segments a_j -> b_j of the last polyline.

        Args:
            points (TensorLike): Points [N, 2] (shared by the batch) or
                [B, N, 2] (per curve), in the frame of the curve.
            n_points (int): Number of samples of the first stage. Defaults
                to 2001.

        Returns:
            torch.Tensor: Distances [(B,) N].
        """
        points_in = points
        points = torch.as_tensor(points, dtype=self.dtype, device=self.device)
        if points.ndim == 2:
            points = points.unsqueeze(0).expand(self.batch_size, -1, -1)  # [N, 2] -> [B, N, 2]
        n = points.shape[1]
        steps = torch.linspace(0.0, 1.0, 33, dtype=self.dtype, device=self.device)  # [33]

        with torch.no_grad():
            # Stage 1: the nearest of n_points samples
            u = torch.as_tensor(cosine_spacing(0, 1, n_points), dtype=self.dtype, device=self.device)  # [S]
            samples = self.evaluate_at(u.expand(self.batch_size, -1))                        # [B, S, 2]
            nearest = torch.cdist(points, samples).argmin(dim=-1)                            # [B, N]

            # Stage 2: 33 samples between the parameters two samples to either side
            low = u[(nearest - 2).clamp(0, n_points - 1)]                                    # [B, N]
            high = u[(nearest + 2).clamp(0, n_points - 1)]
            local_u = low.unsqueeze(-1) + (high - low).unsqueeze(-1) * steps                  # [B, N, 33]
            local = self.evaluate_at(local_u.reshape(self.batch_size, -1))                   # [B, N*33, 2]
            local = local.reshape(self.batch_size, n, 33, 2)
            nearest = torch.sum((local - points.unsqueeze(-2)) ** 2, dim=-1).argmin(dim=-1)  # [B, N]

            # Stage 3: the parameters of the last polyline, again two samples to either side
            low = torch.gather(local_u, -1, (nearest - 2).clamp(0, 32).unsqueeze(-1))[..., 0]
            high = torch.gather(local_u, -1, (nearest + 2).clamp(0, 32).unsqueeze(-1))[..., 0]
            local_u = low.unsqueeze(-1) + (high - low).unsqueeze(-1) * steps                  # [B, N, 33]

        # the last polyline, with gradient tracking
        local = self.evaluate_at(local_u.reshape(self.batch_size, -1)).reshape(self.batch_size, n, 33, 2)
        start = local[..., :-1, :]                                                           # a_j [B, N, 32, 2]
        segment = torch.diff(local, dim=-2)                                                  # b_j - a_j
        to_point = points.unsqueeze(-2) - start                                              # p_i - a_j

        # the closest point of every segment (t in [0, 1] along it), and the
        # smallest distance over the segments
        length_squared = torch.sum(segment**2, dim=-1).clamp_min(1e-30)
        t = (torch.sum(to_point * segment, dim=-1) / length_squared).clamp(0.0, 1.0)        # [B, N, 32]
        distance = torch.linalg.vector_norm(to_point - t.unsqueeze(-1) * segment, dim=-1)
        distance = distance.amin(dim=-1)                                                     # [B, N]

        # per-curve points [B, N, 2] keep the batch dimension
        return self._batch_output(distance, points_in if self._ndim(points_in) == 3 else None)

    def plot(
        self,
        idx: int = None,
        n_points: int = 1000,
        spacing: str = "cosine",
        ax=None,
        fig=None,
        **plot_kwargs,
    ):
        """
        Plot the curve using Matplotlib.

        Args:
            idx: Index of the curve to plot from a batch; all curves if None.
            n_points: Number of points to evaluate along the chord.
            spacing: "uniform"|"linear" or "cosine" spacing of x points.
            ax: Matplotlib Axes object to plot on. If None, creates a new figure.
            **plot_kwargs: Additional keyword arguments for plt.plot().

        Returns:
            Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
                Figure and Axes objects containing the plot.
        """
        import matplotlib.pyplot as plt

        x = torch.linspace(0.0, 1.0, n_points, dtype=self.dtype, device=self.device)
        if spacing == "cosine":
            x = 0.5 * (1.0 - torch.cos(torch.pi * x))  # Cosine spacing

        points = self.evaluate_at(x.expand(self.batch_size, -1)).detach().cpu().numpy()  # [B, X, 2]

        if ax is None:
            fig, ax = plt.subplots()

        if self.batch_size == 1:
            ax.plot(points[0, :, 0], points[0, :, 1], **plot_kwargs)
        elif idx is not None:
            ax.plot(points[idx, :, 0], points[idx, :, 1], label=f"Curve {idx+1}/{self.batch_size}", **plot_kwargs)
        else:
            for i in range(self.batch_size):
                ax.plot(points[i, :, 0], points[i, :, 1], label=f"Curve {i+1}", **plot_kwargs)
            ax.legend()
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(type(self).__name__)
        ax.grid(True)
        return fig, ax


class ExplicitCurve(Curve):
    """Base class of explicit curves y(x) on the chord x in [0, 1].

    Mirrors `numfoil.geometry.spline.ExplicitCurve`. The chordwise location
    ``x`` is also the curve parameter: evaluation, derivatives and the
    geometry derived from them all take ``x``. Subclasses implement
    `ordinate_at`, `first_deriv_at` and `second_deriv_at` (y, dy/dx and
    d2y/dx2, each [(B,) X]); point evaluation, tangent, normal, curvature and
    radius are shared here (the former torch classes had a copy each). Used
    by `CSTCurve`, `KulfanModifiedCST` and `PARSECCurve`.

    The derivative methods take ``mode``: ``"analytic"`` (default) evaluates
    the closed-form derivative; ``"autograd"`` differentiates `ordinate_at`
    with torch's autograd, as a check of the analytic formulas.
    """

    @staticmethod
    def _ensure_1d(x: TensorLike) -> torch.Tensor:
        """Ensure input tensor is at least 1D.

        Args:
            x: Input tensor.

        Returns:
            torch.Tensor: The input reshaped to a vector if necessary.
        """
        x = torch.as_tensor(x)
        return x.unsqueeze(0) if x.dim() == 0 else x  # [X]

    def ordinate_at(self, x: TensorLike) -> torch.Tensor:
        """Evaluate the ordinates y(x) (implemented by the subclasses).

        Math:
            y = f(x)

        Args:
            x (TensorLike): Chordwise location(s) in [0, 1].

        Returns:
            torch.Tensor: Ordinates [(B,) X].
        """
        raise NotImplementedError

    def __call__(self, x: TensorLike) -> torch.Tensor:
        """Evaluate the ordinates, keeping a scalar input scalar.

        NumPy returns a float for a scalar ``x``; here the location
        dimension is dropped instead (a 0-d tensor, or [B] for a batch).

        Math:
            y = f(x)

        Args:
            x (TensorLike): Chordwise location(s).

        Returns:
            torch.Tensor: [(B,)] for scalar ``x``, else [(B,) X].
        """
        y = self.ordinate_at(self._prepare_input(x))                       # [B, X]
        if self._ndim(x) == 0:
            y = y[:, 0]
        return self._batch_output(y, x)

    forward = __call__

    def evaluate_at(self, x: TensorLike) -> torch.Tensor:
        """Return stacked ``(x, y)`` coordinates for convenience.

        Args:
            x: Chordwise coordinates in ``[0, 1]``, shape [X] (or [B, X]).

        Returns:
            torch.Tensor: Coordinates of shape [X, 2], or [B, X, 2].
        """
        x_prepared = self._prepare_input(x)                                # [1, X] or [B, X]
        y = self.ordinate_at(x_prepared)                                   # [B, X]
        points = torch.stack([x_prepared.expand_as(y), y], dim=-1)         # [B, X, 2]
        return self._batch_output(points, x)

    def find_u(self, points: TensorLike) -> torch.Tensor:
        """Return the curve parameter of point(s) on the curve: their x.

        Mirrors `ParametricCurve.find_u`, so code that evaluates curve
        quantities at a given point works for both kinds of curves.

        Math:
            u = x

        Args:
            points (TensorLike): Point(s) [..., 2].

        Returns:
            torch.Tensor: Curve parameter(s) [...].
        """
        return torch.as_tensor(points, dtype=self.dtype, device=self.device)[..., 0]

    def _autograd_derivative(self, x: TensorLike, order: int) -> torch.Tensor:
        """Derivative of `ordinate_at` by automatic differentiation.

        The ``mode="autograd"`` branch of every derivative method; the former
        torch classes had a copy of it in each (six in total). Every ordinate
        y[b, j] depends only on its own location x[b, j], so the gradient of
        sum(y) with respect to one location per curve ([B, X]) is the
        derivative dy/dx at every location, for the whole batch at once. (The
        former ``vmap`` over the batch failed for batches.) The graph is kept
        (``create_graph``), so the derivative is itself differentiable with
        respect to the curve parameters. As before, x is clamped to x >= eps.

        Math:
            dy/dx [b, j] = d/dx[b, j] sum_{b', j'} y[b', j']

        Args:
            x (TensorLike): Chordwise location(s).
            order (int): 1 or 2.

        Returns:
            torch.Tensor: Derivative [(B,) X].
        """
        # one location per curve, so that the gradient is not summed over the batch
        x_prepared = self._prepare_input(x).detach().expand(self.batch_size, -1).clone().clamp_min(self.eps)
        with torch.enable_grad():
            x_prepared.requires_grad_(True)
            value = self.ordinate_at(x_prepared)                           # [B, X]
            for _ in range(order):
                if not value.requires_grad:  # e.g. the second derivative of a straight line
                    value = torch.zeros_like(x_prepared)
                    break
                gradient = torch.autograd.grad(value.sum(), x_prepared, create_graph=True, allow_unused=True)[0]
                value = torch.zeros_like(x_prepared) if gradient is None else gradient
        return self._batch_output(value, x)

    def first_deriv_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """Evaluate dy/dx (implemented by the subclasses)."""
        raise NotImplementedError

    def second_deriv_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """Evaluate d2y/dx2 (implemented by the subclasses)."""
        raise NotImplementedError

    def first_derivative_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """Alias of `first_deriv_at` (the former torch name)."""
        return self.first_deriv_at(x, mode=mode)

    def second_derivative_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """Alias of `second_deriv_at` (the former torch name)."""
        return self.second_deriv_at(x, mode=mode)

    def tangent_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """Compute tangent vector at each point x.

        Math:
            t = [1, y'] / sqrt(1 + y'^2)

        Args:
            x: Chordwise locations in :math:`[0, 1]`.
            mode: Derivative mode (``"analytic"`` or ``"autograd"``).

        Returns:
            torch.Tensor: Unit tangent vectors.
                - Shape [X, 2] if single curve, [2] for scalar x
                - Shape [B, X, 2] if batch, [B, 2] for scalar x
        """
        dy_dx = self.first_deriv_at(self._prepare_input(x), mode=mode)     # [B, X]
        dx = torch.ones_like(dy_dx)
        tangent = torch.stack([dx, dy_dx], dim=-1)
        magnitude = torch.sqrt(1.0 + dy_dx**2).unsqueeze(-1)
        tangent = tangent / magnitude
        if self._ndim(x) == 0:
            tangent = tangent[..., 0, :]
        return self._batch_output(tangent, x)

    def normal_at(
        self,
        x: TensorLike,
        direction: Literal["outward", "inward"] = "outward",
        mode: str = "analytic",
    ) -> torch.Tensor:
        """Compute normal vector at each point x.

        ``direction`` comes before ``mode``, as in NumPy's
        ``normal_at(x, direction)``.

        Math:
            n_out = [-y', 1] / sqrt(1 + y'^2)
            n_in  = [ y',-1] / sqrt(1 + y'^2)

        Args:
            x (torch.Tensor): Chordwise locations in :math:`[0, 1]`.
            direction (str): Normal direction ``"outward"`` or ``"inward"``.
                Default is ``"outward"``.
            mode (str): Derivative mode (``"analytic"`` or ``"autograd"``).
                Default is ``"analytic"``.

        Returns:
            torch.Tensor: Unit normal vectors.
            - Shape [X, 2] if single curve, [2] for scalar x
            - Shape [B, X, 2] if batch, [B, 2] for scalar x
        """
        dy_dx = self.first_deriv_at(self._prepare_input(x), mode=mode)     # [B, X]
        dx = torch.ones_like(dy_dx)

        if direction == "outward":   # turn 90 degrees CCW
            normal = torch.stack([-dy_dx, dx], dim=-1)
        elif direction == "inward":  # turn 90 degrees CW
            normal = torch.stack([dy_dx, -dx], dim=-1)
        else:
            raise ValueError("direction must be 'outward' or 'inward'.")

        magnitude = torch.sqrt(1.0 + dy_dx**2).unsqueeze(-1)
        normal = normal / magnitude
        if self._ndim(x) == 0:
            normal = normal[..., 0, :]
        return self._batch_output(normal, x)

    def curvature_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        r"""
        Compute curvature :math:`\kappa(x) = y'' / (1 + (y')^2)^{3/2}`.

        Args:
            x: Chordwise locations in :math:`[0, 1]`.
            mode: Derivative mode (``"analytic"`` or ``"autograd"``).

        Returns:
            torch.Tensor: Curvature values [(B,) X].
        """
        x_prepared = self._prepare_input(x)
        dy_dx = self.first_deriv_at(x_prepared, mode=mode)
        d2y_dx2 = self.second_deriv_at(x_prepared, mode=mode)
        return self._batch_output(d2y_dx2 / torch.pow(1.0 + dy_dx**2, 1.5), x)

    def radius_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        r"""
        Compute radius of curvature :math:`R(x) = 1 / \kappa(x)`.

        Infinite where :math:`|\kappa| \le` eps, as in NumPy.

        Args:
            x: Chordwise locations in :math:`[0, 1]`.
            mode: Derivative mode (``"analytic"`` or ``"autograd"``).

        Returns:
            torch.Tensor: Radius of curvature values [(B,) X].
        """
        curvature = self.curvature_at(x, mode=mode)
        large = torch.abs(curvature) > self.eps
        return torch.where(large, 1.0 / torch.where(large, curvature, 1.0), torch.inf)


class CSTCurve(ExplicitCurve):
    r"""
    PyTorch implementation of a CST curve for differentiable airfoil design.

    The standard CST formulation: y(x) = C(x) * S(x) + x * Delta y_te
    where:
        :math:`C(x) = x^{n_1} (1 - x)^{n_2}`  (class function)
        :math:`S(x) = \sum_{k=0}^n a_k B_{n,k}(x)`  (shape function)
        :math:`B_{n,k}(x) = \binom{n}{k} x^k (1-x)^{n-k}`  (Bernstein basis polynomials)

    where:
        - k is the index of the Bernstein polynomial
        - n is the degree of the polynomial (n = number of coefficients - 1)
        - n1, n2 are the class function exponents
        - a_k are the shape coefficients (the "CST coefficients")
        - B_{n,k}(x) are the Bernstein basis polynomials of degree n
        - x is the normalized chordwise position in [0, 1]
        - Delta y_te is Kulfan's trailing-edge term: the ordinate at x = 1
          (+-t_te/2 on the two surfaces of an airfoil; 0 by default), as in
          the NumPy `numfoil.geometry.spline.CSTCurve`

    Dimension Convention:
        - B: batch size (number of curves)
        - X: number of evaluation points
        - K: number of coefficients
        - coefficients: always stored as [B, K] (batch format), B = 1 for
          unbatched input
        - x: processed as [1, X] (shared evaluation points) or [B, X]
        - Outputs: [B, X] internally; the batch dimension is removed for a
          curve built from unbatched coefficients [K] ("batched in, batched
          out", `Curve._batch_output`)

    Attributes:
        coefficients (torch.Tensor): [(B,) K]
            Coefficients a_k for the shape function
        n1 (float):
            Leading edge class exponent C(x) (0.5 for normal airfoils)
        n2 (float):
            Trailing edge class exponent C(x) (1.0 for normal airfoils)
        trailing_edge_offset (torch.Tensor): [(B,)]
            Ordinate Delta y_te at x = 1
        device (torch.device):
            Device of the tensors (that of the coefficients)
        k_vec (torch.Tensor):
            Vector of Bernstein indices
        binomial_weights (torch.Tensor):
            Binomial coefficients for Bernstein polynomials

    Methods:
        class_function(x): Compute the class function C(x)
        bernstein_basis(x): Compute the Bernstein basis functions B_{n,k}(x)
        shape_function(x): Compute the shape function S(x)
        ordinate_at(x) / forward(x): Evaluate the CST curve at points x
        evaluate_at(x): Return (x,y) coordinates of the curve
        first_deriv_at(x): Compute first derivative (analytic or autograd)
        second_deriv_at(x): Compute second derivative (analytic or autograd)
        curvature_at(x): Compute curvature using first and second derivatives
        from_numpy(curve): Create a CSTCurve from a NumPy curve or coefficients
    """

    _tensor_names = ("_coefficients", "_trailing_edge_offset")

    def __init__(
        self,
        coefficients: TensorLike,
        n1: float = 0.5,
        n2: float = 1.0,
        trailing_edge_offset: TensorLike = 0.0,
        device: Device = None,
    ):
        """Initialize the CSTCurve
        Args:
            coefficients (Union[torch.Tensor, np.ndarray]):
                Bernstein weight coefficients ``a_k`` for the shape function
                - Shape (n_coeffs,) for a single curve
                - Shape (batch_size, n_coeffs) for multiple curves
            n1 (float): Leading-edge exponent for the class function C(x)
                Default is 0.5 (typical for airfoils)
            n2 (float): Trailing-edge exponent for the class function C(x)
                Default is 1.0 (typical for airfoils)
            trailing_edge_offset (float | torch.Tensor): Ordinate
                Delta y_te = y(1), scalar or [B]. Default is 0 (closed).
            device (Optional[torch.device | str]): Device to move the tensors
                to. If None, the device of the coefficients is kept.

        Raises:
            ValueError: If coefficients is not 1D or 2D
        """
        # Ensure batch dimension [K] → [B, K]; the dtype follows the input
        self._coefficients, self._batched = self._as_batched_tensor(coefficients, 1, device=device, name="coefficients")

        # Class function exponents
        self.n1 = float(n1)
        self.n2 = float(n2)

        # Trailing-edge term, [B, 1] for broadcasting
        self._trailing_edge_offset = self._prepare_modifier_parameter(trailing_edge_offset)

    def _prepare_modifier_parameter(
        self,
        x: TensorLike,
    ) -> torch.Tensor:
        """
        Broadcast scalar or 1D tensor to match batch size [B, 1].
        Unsqueezed last dimension for broadcasting in computations later.
        Converted to the dtype and device of the coefficients.

        Args:
            x: Scalar, [1], [B] or [B, 1] value to broadcast.

        Returns:
            torch.Tensor: Shape [B, 1].

        Raises:
            ValueError: If broadcasting to [B] is impossible.
        """
        x = torch.as_tensor(
            x,
            dtype=self._coefficients.dtype,
            device=self._coefficients.device,
        )
        if x.ndim == 2 and x.shape[-1] == 1:
            x = x[:, 0]                         # [B, 1] -> [B]

        # single value: expand to batch size
        if x.ndim == 0 or (x.ndim == 1 and x.shape[0] == 1):
            x = x.reshape(1).expand(self.batch_size)  # [B]
        if x.ndim == 1:
            x = x.unsqueeze(-1)  # [B, 1]
        if x.shape[0] != self.batch_size:
            raise ValueError(
                f"Dimension mismatch: batch size is {self.batch_size}, "
                f"but LE or TE modifier has shape {tuple(x.shape)} instead."
            )
        return x

    @property
    def coefficients(self) -> torch.Tensor:
        """Bernstein weight coefficients a_k for the shape function, shape [(B,) K]"""
        return self._batch_output(self._coefficients)

    @property
    def trailing_edge_offset(self) -> torch.Tensor:
        """Ordinate of the curve at the trailing edge, Delta y_te = y(1), shape [(B,)]"""
        return self._batch_output(self._trailing_edge_offset[:, 0])

    @property
    def n_coefficients(self) -> int:
        """Number of coefficients in the shape function"""
        return self._coefficients.shape[-1]

    @property
    def degree(self) -> int:
        """Degree of the Bernstein polynomial"""
        return self.n_coefficients - 1

    @property
    def k_vec(self) -> torch.Tensor:
        """Vector of Bernstein indices [K] (computed, as the curve is not an
        ``nn.Module`` with buffers)"""
        return torch.arange(self.n_coefficients, dtype=self.dtype, device=self.device)

    # Aliases for clarity
    @property
    def k(self) -> torch.Tensor:
        """Alias for k vector for Bernstein polynomials"""
        return self.k_vec

    @property
    def n(self) -> int:
        """Alias for degree of the Bernstein polynomial"""
        return self.degree

    @property
    def leading_edge_radius(self) -> torch.Tensor:
        """Nose radius of the curve (at x = 0), in closed form, as in NumPy.

        Near the leading edge a CST curve behaves like y ~ a_0 x^{n1}, since
        S(0) = a_0; the trailing-edge term (and Kulfan's leading-edge term in
        `KulfanModifiedCST`) grows like x, so it does not change the nose. For
        the round nose of n1 = 1/2 this is the parabola x = y^2 / a_0^2, with
        radius a_0^2 / 2. The curvature formula cannot be evaluated at x = 0
        itself (the slope is infinite there), and near it is accurate only to
        ~sqrt(x): about 1e-4 at x = 1e-8, and worse in float32, where the
        derivatives clamp x to eps = 1.2e-7.

        Math:
            n1 = 1/2:  r_le = a_0^2 / 2
            n1 < 1/2:  r_le = inf (flat nose),   n1 > 1/2:  r_le = 0 (sharp nose)

        Returns:
            torch.Tensor: Nose radius, shape [(B,)].
        """
        if self.n1 == 0.5:
            return self._batch_output(0.5 * self._coefficients[:, 0] ** 2)
        radius = torch.inf if self.n1 < 0.5 else 0.0
        return self._batch_output(torch.full((self.batch_size,), radius, dtype=self.dtype, device=self.device))

    @property
    def fitted_points(self) -> torch.Tensor | None:
        """Original points used for fitting, if available."""
        points = getattr(self, "_fitted_points", None)
        return None if points is None else self._batch_output(points)

    @property
    def binomial_weights(self) -> torch.Tensor:
        """Binomial coefficients for the Bernstein polynomials, shape [K]
        (see `_compute_binomial_weights`)."""
        return self._compute_binomial_weights()

    def _compute_binomial_weights(self) -> torch.Tensor:
        r"""Compute binomial coefficients for Bernstein polynomials
        Use log-space to avoid numerical issues with large factorials

        :math:`\binom{n}{k} = \frac{n!}{k! (n-k)!}`

        where
            - n is the degree of the polynomial (n = number of coefficients - 1)
            - k is the index of the Bernstein polynomial

        returns:
            torch.Tensor: Binomial coefficients of shape [K]
        """
        # pre-create tensor of n+1 values
        n_plus_1 = torch.full((self.n_coefficients,), self.n + 1.0, dtype=self.dtype, device=self.device)
        # log-space computation of binomial coefficients (n choose k)
        log_binom = (
            torch.lgamma(n_plus_1)
            - torch.lgamma(self.k + 1.0)
            - torch.lgamma(n_plus_1 - self.k)
        )
        return torch.exp(log_binom)  # [K]

    def class_function(self, x: TensorLike) -> torch.Tensor:
        """Class function for the CST curve

        :math:`C(x) = x^{n_1} (1 - x)^{n_2}`

        args:
            x (torch.Tensor): Input tensor of shape [X] with values in [0, 1]

        returns:
            torch.Tensor: Output tensor of shape [(B,) X] representing C(x)
                for each curve in the batch.
        """
        x_in, x = x, self._prepare_input(x)  # [1, X] or [B, X]
        Cx = torch.pow(x, self.n1) * torch.pow(1.0 - x, self.n2)  # [1, X] or [B, X]
        return self._batch_output(Cx, x_in)  # [1, X] → [B, X] (or [X] for one curve)

    def bernstein_basis(self, x: TensorLike) -> torch.Tensor:
        """Calculate the Bernstein polynomial basis functions

        :math:`B_{n,k}(x) = x^k (1-x)^{n-k}`

        where
            - n is the degree of the polynomial (n = number of coefficients - 1)
            - k is the index of the Bernstein polynomial

        args:
            x (torch.Tensor): Input tensor of shape [X] with values in [0, 1]

        returns:
            torch.Tensor: Output tensor of shape [(B,) X, K] representing the
                basis functions. The last dimension corresponds to k=0,...,n. So
                column k contains B_{n,k}(x).
        """
        # Reshape x for broadcasting with k
        x_in, x = x, self._prepare_input(x).unsqueeze(-1)  # [1, X] → [1, X, 1]
        basis = torch.pow(x, self.k) * torch.pow(1.0 - x, self.n - self.k)  # [1, X, K]
        return self._batch_output(basis, x_in)

    def weighted_basis_matrix(self, x: TensorLike) -> torch.Tensor:
        r"""Calculate the weighted Bernstein polynomial basis matrix.
        The last dimension corresponds to k=0,...,n.
        So column k contains W_{n,k}(x).

        :math:`W_{n,k}(x) = \binom{n}{k} B_{n,k}(x)`
        :math:`M(x) = C(x) * B(x) * binom`

        where
            - n is the degree of the polynomial (n = number of coefficients - 1)
            - k is the index of the Bernstein polynomial

        This is the design matrix of every CST and Kulfan fit (curve and
        airfoil), which used to build it inline. With per-curve locations
        x [B, X] it gives one matrix per batch member.

        args:
            x (torch.Tensor): Input tensor of shape [X] or [B, X] with values
                in [0, 1]

        returns:
            torch.Tensor: shape [(B,) X, K] weighted basis matrix
        """
        x_in, x = x, self._prepare_input(x)
        Cx = self.class_function(x).unsqueeze(-1)                   # [B, X, 1]
        basis = self.bernstein_basis(x)                             # [B, X, K]
        weights = self.binomial_weights.unsqueeze(0).unsqueeze(0)   # [1, 1, K]
        return self._batch_output(Cx * basis * weights, x_in)       # [B, X, K]

    def shape_function(self, x: TensorLike) -> torch.Tensor:
        r"""Shape function ``S(x)``

        :math:`S(x) = \sum_{k=0}^{n} a_k B_{n,k}(x)`

        Broadcasts [B, K] weights with [1, X, K] basis to get [B, X, K],
        then sum over K.

        Args:
            x: Chordwise coordinates in ``[0, 1]``.

        Returns:
            torch.Tensor: Shape function values, shape [(B,) X].

        Notes:
            Multiplication by the pre-computed binomial coefficients keeps the expression
            numerically identical to the standard CST definition.

        **Dimension flow:**
            - basis: [B, X, K] from bernstein_basis (a view of [1, X, K] for
              shared x)
            - coefficients: [B, K]
            - binomial_weights: [K]
            - weights = coefficients * binomial_weights: [B, K]
            - weights.unsqueeze(1): [B, K] → [B, 1, K]
            - Broadcasting: [B, 1, K] * [B, X, K] → [B, X, K]
            - Sum over K: [B, X, K] → [B, X]

        """
        x_in, x = x, self._prepare_input(x)
        basis = self.bernstein_basis(x)  # [B, X, K]
        weights = self._coefficients * self.binomial_weights  # [B, K], [B, K] * [K] → [B, K]
        weighted_basis = weights.unsqueeze(1) * basis  # [B, X, K], [B, 1, K] * [B, X, K] → [B, X, K]

        return self._batch_output(weighted_basis.sum(dim=-1), x_in)  # [B, X, K] → sum(-1) → [B, X]

    C = class_function
    S = shape_function
    B = bernstein_basis
    M = weighted_basis_matrix

    def ordinate_at(self, x: TensorLike) -> torch.Tensor:
        """Evaluate the full CST curve (the former ``forward``)

        :math:`y(x) = C(x) * S(x) + x * Delta y_te`

        An explicit range check (in `_prepare_input`) protects against
        accidental extrapolation, which can lead to complex numbers in the
        class function and undefined gradients.

        Args:
            x: Chordwise coordinates in ``[0, 1]``.

        Returns:
            torch.Tensor:
                - Shape [X] if single curve
                - Shape [B, X] if batch (also B = 1)

        Raises:
            ValueError: If any element of ``x`` falls outside ``[0, 1]``.

        Dimension flow:
            - class_function(x): [B, X]
            - shape_function(x): [B, X]
            - Element-wise multiply: [B, X]
            - trailing-edge term: [1, X] * [B, 1] → [B, X]
            - Batch dimension removed for a single curve: [B=1, X] → [X]
        """
        x_in, x = x, self._prepare_input(x)  # [1, X] or [B, X]

        yx = self.class_function(x) * self.shape_function(x) + x * self._trailing_edge_offset  # [B, X]

        return self._batch_output(yx, x_in)  # [X] if single curve else [B, X]

    #  ====== Derivatives ======
    def class_first_derivative(self, x: TensorLike) -> torch.Tensor:
        """
        Compute first derivative of class function analytically.

        :math:`C'(x) = n_1 x^{n_1-1}(1-x)^{n_2} - n_2 x^{n_1}(1-x)^{n_2-1}`

        Args:
            x: Chordwise locations in [0, 1], shape [X].

        Returns:
            torch.Tensor: C'(x), shape [(B,) X].

        Notes:
            Epsilon clamping prevents division by zero when computing gradients
            near endpoints.

        Dimension flow:
            - Input: x [1, X] (shared) or [B, X]
            - Computation: element-wise operations
            - Expansion: [1, X] → [B, X] (`_batch_output`)
        """
        x_in, x = x, self._prepare_input(x)          # [1, X] or [B, X]
        one_minus_x = (1.0 - x).clamp_min(self.eps)  # [1, X]
        x = x.clamp_min(self.eps)                    # [1, X]

        dCx = (
            self.n1 * torch.pow(x, self.n1 - 1) * torch.pow(one_minus_x, self.n2)
            - self.n2 * torch.pow(x, self.n1) * torch.pow(one_minus_x, self.n2 - 1)
        )  # [1, X]
        return self._batch_output(dCx, x_in)  # [B, X]

    def class_second_derivative(self, x: TensorLike) -> torch.Tensor:
        """
        Compute second derivative of class function analytically.

        :math:`C''(x) = n_1 (n_1-1) x^{n_1-2} (1-x)^{n_2} - 2n_1 n_2
        x^{n_1-1} (1-x)^{n_2-1} + n_2 (n_2-1) x^{n_1} (1-x)^{n_2-2}`

        Args:
            x: Chordwise locations in [0, 1], shape [X].

        Returns:
            torch.Tensor: C''(x), shape [(B,) X].

        Notes:
            Epsilon clamping prevents division by zero when computing gradients
            near endpoints.

        Dimension flow:
            - Input: x [1, X] (shared) or [B, X]
            - Computation: element-wise operations
            - Expansion: [1, X] → [B, X] (`_batch_output`)
        """
        x_in, x = x, self._prepare_input(x)          # [1, X] or [B, X]
        one_minus_x = (1.0 - x).clamp_min(self.eps)  # [1, X]
        x = x.clamp_min(self.eps)                    # [1, X]

        d2Cx = (
            self.n1 * (self.n1 - 1) * torch.pow(x, self.n1 - 2) * torch.pow(one_minus_x, self.n2)
            - 2.0 * self.n1 * self.n2 * torch.pow(x, self.n1 - 1) * torch.pow(one_minus_x, self.n2 - 1)
            + self.n2 * (self.n2 - 1) * torch.pow(x, self.n1) * torch.pow(one_minus_x, self.n2 - 2)
        )  # [1, X]
        return self._batch_output(d2Cx, x_in)  # [B, X]

    def shape_first_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute first derivative of shape function analytically.

        :math:`S'(x) = \sum a_k \binom{n}{k} [k x^{k-1}(1-x)^{n-k} - (n-k)x^k(1-x)^{n-k-1}]`

        Args:
            x: Chordwise locations in [0, 1], shape [X].

        Returns:
            torch.Tensor: S'(x), shape [(B,) X].

        Notes:
            Epsilon clamping prevents division by zero when computing gradients
            near endpoints.

        Dimension flow:
            - Input: x [1, X] (shared) or [B, X]
            - Unsqueeze: [1, X] → [1, X, 1] for k-broadcasting
            - Basis derivative: [1, X, 1] * [K] → [1, X, K]
            - weights: [B, K]
            - Broadcasting: [B, 1, K] * [1, X, K] → [B, X, K]
            - Sum: [B, X, K] → [B, X]
        """
        x_in, x = x, self._prepare_input(x)          # [1, X] or [B, X]

        # Clamp and unsqueeze for k-broadcasting: [1, X] → [1, X, 1]
        one_minus_x = (1.0 - x).clamp_min(self.eps).unsqueeze(-1)  # [1, X, 1]
        x = x.clamp_min(self.eps).unsqueeze(-1)                    # [1, X, 1]
        weights = self._coefficients * self.binomial_weights       # [B, K]

        # Compute basis derivative analytically: [1, X, 1] * [K] → [1, X, K]
        basis_derivative = (
            self.k * torch.pow(x, self.k - 1) * torch.pow(one_minus_x, self.n - self.k)
            - (self.n - self.k) * torch.pow(x, self.k) * torch.pow(one_minus_x, self.n - self.k - 1)
        )  # [1, X, K]

        return self._batch_output(torch.sum(
            weights.unsqueeze(1) * basis_derivative,  # [B, 1, K] * [1, X, K]
            dim=-1
        ), x_in)  # [B, X, K] → sum(-1) → [B, X]

    def shape_second_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""Compute second derivative of shape function analytically.

        :math:`S''(x) = \sum a_k \binom{n}{k} [k(k-1)x^{k-2}(1-x)^{n-k} -
        2k(n-k)x^{k-1}(1-x)^{n-k-1} + (n-k)(n-k-1)x^k(1-x)^{n-k-2}]`

        Args:
            x: Chordwise locations in [0, 1], shape [X].

        Returns:
            torch.Tensor: S''(x), shape [(B,) X].

        Notes:
            Epsilon clamping prevents division by zero when computing gradients
            near endpoints.

        Dimension flow:
            - Input: x [1, X] (shared) or [B, X]
            - Basis 2nd derivative: [1, X, K]
            - Broadcasting with weights: [B, X, K]
            - Sum: [B, X]
        """
        x_in, x = x, self._prepare_input(x)  # [1, X] or [B, X]

        # Clamp and unsqueeze for k-broadcasting: [1, X] → [1, X, 1]
        one_minus_x = (1.0 - x).clamp_min(self.eps).unsqueeze(-1)  # [1, X, 1]
        x = x.clamp_min(self.eps).unsqueeze(-1)                    # [1, X, 1]

        weights = self._coefficients * self.binomial_weights   # [B, K]

        basis_second_derivative = (
            self.k * (self.k - 1) * torch.pow(x, self.k - 2) * torch.pow(one_minus_x, self.n - self.k)
            - 2.0 * self.k * (self.n - self.k) * torch.pow(x, self.k - 1) * torch.pow(one_minus_x, self.n - self.k - 1)
            + (self.n - self.k) * (self.n - self.k - 1) * torch.pow(x, self.k) * torch.pow(one_minus_x, self.n - self.k - 2)
        )  # [1, X, K]

        return self._batch_output(torch.sum(
            weights.unsqueeze(1) * basis_second_derivative,  # [B, 1, K] * [1, X, K]
            dim=-1
        ), x_in)  # [B, X, K] → sum(-1) → [B, X]

    #  ==== Aliases ====
    dC = class_first_derivative
    d2C = class_second_derivative
    dS = shape_first_derivative
    d2S = shape_second_derivative
    # the NumPy names
    class_first_deriv = class_first_derivative
    class_second_deriv = class_second_derivative
    shape_first_deriv = shape_first_derivative
    shape_second_deriv = shape_second_derivative

    def first_deriv_at(
        self,
        x: TensorLike,
        mode: str = "analytic",
    ) -> torch.Tensor:
        """Compute first derivative of the CST curve (the former
        ``first_derivative_at``, which stays as an alias).

        :math:`dy/dx = C'(x) S(x) + C(x) S'(x) + Delta y_te`.

        Args:
            x: Chordwise locations in [0, 1], shape [X].
            mode: ``"analytic"`` for closed-form or ``"autograd"`` for automatic differentiation.
                Default is ``"analytic"``.

        Returns:
            torch.Tensor:
                - Shape [X] if single curve
                - Shape [B, X] if batch

        Raises:
            ValueError: If mode is not recognized.
        """
        if mode == "analytic":
            x_in, x = x, self._prepare_input(x)
            return self._batch_output(
                self.class_first_derivative(x) * self.shape_function(x)
                + self.class_function(x) * self.shape_first_derivative(x)
                + self._trailing_edge_offset,
                x_in,
            )

        if mode == "autograd":
            return self._autograd_derivative(x, order=1)

        raise ValueError("mode must be 'analytic' or 'autograd'.")

    def second_deriv_at(
        self,
        x: TensorLike,
        mode: str = "analytic",
    ) -> torch.Tensor:
        """Compute second derivative of the CST curve (the former
        ``second_derivative_at``, which stays as an alias).

        :math:`d^2y/dx^2 = C''(x) S(x) + 2 C'(x) S'(x) + C(x) S''(x)`.

        Args:
            x: Chordwise locations in [0, 1], shape [X].
            mode: ``"analytic"`` or ``"autograd"``. Default is ``"analytic"``.

        Returns:
            torch.Tensor:
                - Shape [X] if single curve
                - Shape [B, X] if batch

        Raises:
            ValueError: If mode is not recognized.
        """
        if mode == "analytic":
            x_in, x = x, self._prepare_input(x)
            return self._batch_output(
                self.class_second_derivative(x) * self.shape_function(x)
                + 2.0 * self.class_first_derivative(x) * self.shape_first_derivative(x)
                + self.class_function(x) * self.shape_second_derivative(x),
                x_in,
            )

        if mode == "autograd":
            return self._autograd_derivative(x, order=2)

        raise ValueError("mode must be 'analytic' or 'autograd'.")

    @classmethod
    def from_numpy(cls, coefficients, n1: float = 0.5, n2: float = 1.0, device: Device = None) -> "CSTCurve":
        """
        Instantiate from NumPy coefficients, or from a NumPy `CSTCurve`.

        Args:
            coefficients: Bernstein weights :math:`a_k`, [K] or [B, K], or a
                `numfoil.geometry.spline.CSTCurve` (then its n1, n2 and
                trailing-edge offset are used).
            n1: Leading-edge exponent.
            n2: Trailing-edge exponent.
            device: Target device.

        Returns:
            CSTCurve: Differentiable CST curve (float64 for NumPy input).
        """
        if hasattr(coefficients, "coefficients"):  # a NumPy CSTCurve
            curve = coefficients
            return cls(
                torch.as_tensor(np.asarray(curve.coefficients)), curve.n1, curve.n2,
                trailing_edge_offset=float(curve.trailing_edge_offset), device=device,
            )
        return cls(torch.as_tensor(np.asarray(coefficients)), n1, n2, device=device)

    def to_numpy(self):
        """Return the NumPy `CSTCurve` (a list of curves for a batch)."""
        from ..geometry.spline import CSTCurve as NumpyCSTCurve

        curves = [
            NumpyCSTCurve(c, n1=self.n1, n2=self.n2, trailing_edge_offset=float(t))
            for c, t in zip(self._coefficients.detach().cpu().double().numpy(),
                            self._trailing_edge_offset[:, 0].detach().cpu().double().numpy())
        ]
        return curves if self._batched else curves[0]

    @classmethod
    def fit(
        cls,
        data: TensorLike,
        num_coefficients: int = 6,
        n1: float = 0.5,
        n2: float = 1.0,
        verbose: bool = False,
        rcond: Optional[float] = None,
        device: Device = None,
    ) -> "CSTCurve":
        """
        Fit CST coefficients to coordinates via batched least squares.

        The routine is fully differentiable: gradients flow from the fitted curve
        back to the input coordinates, making it suitable inside training loops.
        The argument names are those of the NumPy `CSTCurve.fit` (formerly
        ``points`` and ``n_coefficients``).

        Args:
            data: Tensor of shape [N, 2] or [B, N, 2] with (x, y) samples.
            num_coefficients: Number of coefficients (degree + 1).
            n1: Leading-edge exponent.
            n2: Trailing-edge exponent.
            verbose: Print the residuals, rank and singular values of the solve.
            rcond: Optional cutoff passed to torch.linalg.lstsq.
            device: Optional device override.

        Returns:
            CSTCurve with fitted coefficients, batched like ``data``.

        Raises:
            ValueError: For invalid shapes, insufficient points, or x outside
            [0, 1].

        Notes:
            In contrast to the other methods, here N is used to denote the
            number of input points, rather than X. This is to avoid confusion
            with the number of x-values used to evaluate the curve, which is the
            main purpose in the other methods.
            so, N=number of coordinate points (x,y),
            and X=number of evaluation locations x.
            K is used for the number of coefficients a_k.
        """
        # Validate input shape; add batch dimension for single curve [N, 2] → [B=1, N, 2]
        points, batched = cls._as_batched_tensor(data, 2, device=device, name="data")
        if points.shape[-1] != 2:
            raise ValueError(
                "points must have shape [N, 2] or [B, N, 2]; "
                f"got tensor with shape {tuple(points.shape)}"
            )

        # validate sufficient points
        B, N, _ = points.shape
        if N < num_coefficients:
            raise ValueError(
                f"Insufficient points to fit {num_coefficients} coefficients " \
                f"(received N={N}, need N>={num_coefficients} points)."
            )

        x = points[..., 0]  # [B, N]
        y = points[..., 1]  # [B, N]

        # validate x range
        if torch.any((x < 0) | (x > 1)):
            raise ValueError("x coordinates must lie within [0, 1].")

        # clamp x values to avoid numerical issues at endpoints
        eps = torch.finfo(points.dtype).eps
        x = x.clamp(min=eps, max=1.0 - eps)

        # Weighted Basis Matrix | Design matrix
        basis = CSTCurve(torch.ones(B, num_coefficients, dtype=points.dtype, device=points.device), n1=n1, n2=n2)
        Mx = basis.weighted_basis_matrix(x)  # [B, N, K]

        # Solve least squares
        lstsq_result = torch.linalg.lstsq(Mx, y.unsqueeze(-1), rcond=rcond)
        if verbose:
            print(f"Residuals: {lstsq_result.residuals}")
            print(f"Rank of M: {lstsq_result.rank}")
            print(f"Singular values: {lstsq_result.singular_values}")
        coeffs = lstsq_result.solution.squeeze(-1)  # [B, K]

        curve = cls(coeffs if batched else coeffs[0], n1=n1, n2=n2)
        curve._fitted_points = points.detach().clone()  # shape [B, N, 2]
        return curve

# todo: the handling of upper vs lower surface is a bit clunky.
# but idk how else to do this.


class KulfanModifiedCST(CSTCurve):
    """Airfoil specific CST curve with Kulfan leading- and trailing-edge
    modifications.

    Does not use dependency injection to keep the interface simpler.
    Probably should have it take a base CST curve instance instead of creating
    it but I don't wan't to instantiate two objects every time.

    The modified ordinate reads:
        y_mod(x) = y_base(x)
                   + w_le * x * (1 - x)^{n + 0.5}
                   + s_te * t_te * x / 2

    where:
        - y_base(x) is the standard CST curve (super-class implementation).
        - w_le is the leading-edge weight parameter (per curve).
        - t_te is the trailing-edge thickness parameter (per curve).
        - s_te is +1 for the upper surface and -1 for the lower surface.
        - n is the Bernstein polynomial degree (n = n_coefficients - 1).

    As in the NumPy `numfoil.geometry.spline.KulfanModifiedCST`, the
    trailing-edge term is the trailing-edge term of `CSTCurve`, with
    Delta y_te = s_te * t_te / 2 (`trailing_edge_offset`).

    The class fully supports batching, automatic differentiation, and analytic
    derivatives by extending the CSTCurve base implementation.

    Attributes:
        leading_edge_weight (torch.Tensor):
            Kulfan leading-edge weight ``w_le`` of shape [(B,)].

        trailing_edge_thickness (torch.Tensor):
            Kulfan trailing-edge thickness ``t_te`` of shape [(B,)].
            Always non-negative.

        surface_type (str):
            Either ``"upper"`` or ``"lower"``, determined from leading-edge
            slope.

        te_sign (float):
            Sign of the TE offset, +1.0 for upper surface, -1.0 for lower
            surface.
    """

    _tensor_names = ("_coefficients", "_leading_edge_weight", "_trailing_edge_thickness")

    def __init__(
        self,
        coefficients: TensorLike,
        leading_edge_weight: TensorLike = 0.0,
        trailing_edge_thickness: TensorLike = 0.0,
        surface_type: Optional[str] = None,
        n1: float = 0.5,
        n2: float = 1.0,
        validate_surface_type: bool = True,
        device: Device = None,
    ) -> None:
        """
        Initialize a Kulfan-modified CST curve.

        The arguments are in the order of the NumPy class; ``validate_surface_type``
        (torch only) comes after ``n2``.

        Args:
            coefficients (torch.Tensor | np.ndarray):
                CST coefficients ``a_k`` of shape [K] or [B, K].

            leading_edge_weight (torch.Tensor | float):
                Kulfan LE weight ``w_le`` (scalar or [B]).
                Default is 0.0, meaning no LE modification.

            trailing_edge_thickness (torch.Tensor | float):
                Kulfan TE thickness ``t_te`` (scalar or [B]).
                Default is 0.0, meaning no TE modification.
                Absolute value is used to ensure non-negative thickness.

            surface_type (str):
                Either ``"upper"`` (positive TE thickness) or ``"lower"`` (negative).
                Default is None, and type is inferred from leading-edge slope.

            n1 (float):
                Leading-edge class exponent.
                Default is 0.5 for conventional airfoils.

            n2 (float):
                Trailing-edge class exponent.
                Default is 1.0 for conventional airfoils.

            validate_surface_type (bool):
                If True, validates that the provided/inferred ``surface_type``
                matches the sign inferred from the first CST coefficient.
                Set False when constructing curves from unconstrained optimizer
                iterates where temporary sign flips can occur.

            device (Optional[torch.device | str]):
                Optional device for all tensors.
                Default is the device of the coefficients.

        Raises:
            ValueError: If surface is not "upper" or "lower", or parameters fail to broadcast.
        """
        # The attributes of CSTCurve.__init__, except the trailing-edge offset,
        # which follows from t_te and the surface side here.
        self._coefficients, self._batched = self._as_batched_tensor(coefficients, 1, device=device, name="coefficients")
        self.n1 = float(n1)
        self.n2 = float(n2)

        # Determine surface type
        self.surface_type = (
            surface_type.lower()
            if surface_type is not None
            else self.infer_surface_type()
        )

        # in the dtype of the coefficients directly (a Python float would
        # otherwise pass through float32 first)
        trailing_edge_thickness = torch.as_tensor(
            trailing_edge_thickness, dtype=self._coefficients.dtype, device=self._coefficients.device
        )

        # little validation
        if self.surface_type not in ("upper", "lower"):
            raise ValueError("surface_type must be 'upper' or 'lower'.")

        # In optimization loops, the first coefficient can temporarily cross zero.
        # Allow disabling this strict consistency check so constraints can guide
        # the iterate back to a valid region instead of raising immediately.
        inferred_surface = self.infer_surface_type()
        if validate_surface_type and self.surface_type != inferred_surface:
            raise ValueError(
                "Inconsistent surface type: provided surface_type "
                f"'{self.surface_type}' does not match inferred type (based on leading-edge slope) "
                f"'{inferred_surface}'."
            )
        if (not validate_surface_type) and self.surface_type != inferred_surface:
            warnings.warn(
                "Surface type and first-coefficient sign are temporarily inconsistent. "
                f"Proceeding with provided surface_type='{self.surface_type}' and inferred='{inferred_surface}'."
            )

        if not torch.all(trailing_edge_thickness >= 0):
            warnings.warn(
                "Trailing edge thickness must be non-negative. "
                "Absolute value will be used."
            )

        # Prepare LE/TE parameters so they broadcast across batch size B, [B, 1]
        self._leading_edge_weight = self._prepare_modifier_parameter(leading_edge_weight)
        self._trailing_edge_thickness = self._prepare_modifier_parameter(
            torch.abs(trailing_edge_thickness)  # trailing edge thickness always non-negative
        )

    def infer_surface_type(self) -> str:
        """Determine if the curve represents an upper or lower airfoil surface.

        Based on the sign of the first coefficient (leading-edge slope) of the shape function:
            - Positive coefficient indicates upper surface.
            - Negative coefficient indicates lower surface.

        Returns:
            str: "upper" if the first coefficients are positive, "lower" if
                negative. With both signs in the batch, the defined surface
                type (with a warning).

        Raises:
            ValueError: If both signs (or zeros) occur and no surface type is
                defined yet.
        """
        if torch.all(torch.sign(self._coefficients[..., 0]) > 0):
            return "upper"
        elif torch.all(torch.sign(self._coefficients[..., 0]) < 0):
            return "lower"
        elif getattr(self, "surface_type", None) is None:
            # (the former version referred to the undefined surface type here)
            raise ValueError(
                "Cannot infer surface_type: the first coefficients are zero or have both signs. "
                "Pass surface_type explicitly."
            )
        else:
            warnings.warn(
                "Inconsistent signs of first coefficient. Both signs occur in batch. "
                "Potentially mixed upper/lower surfaces in batch. "
                f"Continuing with defined surface type: '{self.surface_type}'."
            )
            return self.surface_type

    @property
    def leading_edge_weight(self) -> torch.Tensor:
        """Kulfan leading-edge weight w_le, shape [(B,)]"""
        return self._batch_output(self._leading_edge_weight[:, 0])

    @property
    def trailing_edge_thickness(self) -> torch.Tensor:
        """Kulfan trailing-edge thickness t_te >= 0, shape [(B,)]"""
        return self._batch_output(self._trailing_edge_thickness[:, 0])

    @property
    def parameters(self) -> torch.Tensor:
        """Get Kulfan parameters of the surface as a single tensor.

        Returns:
            torch.Tensor: Shape [(B,) K + 2] with columns [a_0 .. a_n, w_le, t_te].
        """
        return self._batch_output(torch.cat(
            [
                self._coefficients,
                self._leading_edge_weight,
                self._trailing_edge_thickness,
            ],
            dim=-1,
        ))  # [B, n_coefficients + 2]

    params = parameters

    @property
    def wiggliness(self) -> torch.Tensor:
        """Sum of squared second differences of the parameter vector.

        A roughness penalty used by the CVAE losses (``custom_models``): it
        is small when neighbouring entries of [a_0, ..., a_n, w_le, t_te]
        change smoothly. The definition is kept exactly as it was (it also
        takes differences across a_n, w_le and t_te), so that the legacy
        training runs stay reproducible.

        :math:`w = \\sum_j (p_{j+2} - 2 p_{j+1} + p_j)^2`, p = `parameters`

        Returns:
            torch.Tensor: Shape [(B,)].
        """
        parameters = torch.cat(
            [self._coefficients, self._leading_edge_weight, self._trailing_edge_thickness], dim=-1
        )  # [B, K + 2]
        return self._batch_output(torch.sum(
            torch.diff(
                torch.diff(
                    parameters,
                    dim=-1
                ),
                dim=-1
            ).pow(2),
            dim=-1
        ))  # [B]

    @property
    def te_sign(self) -> float:
        """Sign applied to trailing-edge thickness depending on surface.

        Returns:
            float: +1.0 for upper surface, -1.0 for lower surface (a float,
                as in NumPy).
        """
        match self.surface_type:
            case "upper": return 1.0
            case "lower": return -1.0
            case _: raise ValueError(
                f"Invalid surface type '{self.surface_type}' for determining TE sign."
            )

    @property
    def _trailing_edge_offset(self) -> torch.Tensor:
        """Trailing-edge term of `CSTCurve`, Delta y_te = s_te * t_te / 2, shape [B, 1]"""
        return self.te_sign * self._trailing_edge_thickness / 2.0

    def leading_edge_mod(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute the Kulfan leading-edge modification term.

        :math:`\delta_{LE}(x) = w_{le} \cdot x \cdot (1 - x)^{n + 0.5}`

        Args:
            x: Chordwise locations [X].

        Returns:
            LE modification [(B,) X].

        Notes:
            x is [1, X] for shared locations; this works as long as the
            leading edge weight is unsqueezed to [B, 1].
        """
        x_in, x = x, self._prepare_input(x)             # [1, X] or [B, X]
        one_minus_x = (1.0 - x).clamp_min(self.eps)     # [1, X]
        w_le = self._leading_edge_weight                # [B, 1]
        return self._batch_output(
            w_le * x * torch.pow(one_minus_x, self.degree + 0.5),
            x_in,
        )                                               # [X] or [B, X]

    def trailing_edge_mod(self, x: TensorLike) -> torch.Tensor:
        """Compute the Kulfan trailing-edge modification term.

        :math:`\\delta_{TE}(x) = s_{te} \\cdot t_{te} \\cdot x / 2`

        Args:
            x: Chordwise locations [X].

        Returns:
            torch.Tensor: TE modification, shape [(B,) X].
        """
        x_in, x = x, self._prepare_input(x)                 # [1, X] or [B, X]
        t_te = self._trailing_edge_thickness                # [B, 1]
        return self._batch_output(self.te_sign * t_te * x / 2.0, x_in)   # [X] or [B, X]

    def ordinate_at(self, x: TensorLike) -> torch.Tensor:
        """
        Evaluate the Kulfan modified curve at chordwise locations ``x`` (the
        former ``forward``).

        The trailing-edge term is part of the base CST curve (`CSTCurve`,
        Delta y_te = s_te * t_te / 2), as in NumPy.

        Dimension flow:
            - x: [1, X] (shared) or [B, X]
            - base_y = super().ordinate_at(x): [B, X], includes the TE term
            - LE modification added element-wise
            - output [X] for a single curve, else [B, X]

        Args:
            x: Evaluation points in [0, 1].

        Returns:
            torch.Tensor: Modified ordinates with shape [X] or [B, X].
        """
        x_in, x = x, self._prepare_input(x)    # [1, X] or [B, X]
        return self._batch_output(
            super().ordinate_at(x)             # [B, X]
            + self.leading_edge_mod(x),        # [B, X]
            x_in,
        )

    def leading_edge_mod_first_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute first derivative of the Kulfan leading-edge modification term.

        :math:`\delta_{LE}'(x) = w_le * [ (1 - x)^{n+0.5} - (n+0.5) x (1 - x)^{n-0.5} ]`

        Args:
            x: Chordwise locations [X].

        Returns:
            torch.Tensor: \delta_{LE}'(x), shape [(B,) X].
        """
        x_in, x = x, self._prepare_input(x)             # [1, X] or [B, X]
        one_minus_x = (1.0 - x).clamp_min(self.eps)     # [1, X]
        w_le = self._leading_edge_weight                # [B, 1]
        exponent = self.degree + 0.5                    # scalar
        return self._batch_output(w_le * (
            torch.pow(one_minus_x, exponent)
            - exponent * x * torch.pow(one_minus_x, exponent - 1.0)
        ), x_in)                                        # [B, X] or [X]

    def leading_edge_mod_second_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute the second derivative of the Kulfan leading-edge modification.

        ..math::
            \delta_{LE}''(x) = w_{le} \left[
            -2 (n + 0.5) (1 - x)^{n-0.5}
            + (n + 0.5)(n - 0.5) x (1 - x)^{n-1.5}
            \right]

        Dimension flow mirrors the first derivative:
            result is [B, X] ([X] for a single curve).
        """
        x_in, x = x, self._prepare_input(x)             # [1, X] or [B, X]
        one_minus_x = (1.0 - x).clamp_min(self.eps)     # [1, X]
        w_le = self._leading_edge_weight                # [B, 1]
        exponent = self.degree + 0.5                    # scalar
        return self._batch_output(w_le * (
            -2.0 * exponent * torch.pow(one_minus_x, exponent - 1.0)
            + exponent * (exponent - 1.0) * x * torch.pow(one_minus_x, exponent - 2.0)
        ), x_in)                                        # [B, X] or [X]

    def trailing_edge_mod_first_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute the first derivative of the Kulfan trailing-edge modification.
        This is a constant value.

        :math:`\delta_{TE}'(x) = s_{te} \cdot t_{te} / 2`

        Args:
            x (torch.Tensor): Chordwise locations [X].

        Returns:
            torch.Tensor: \delta_{TE}'(x), shape [(B,) X].

        Dimension flow:
            - constant: [B, 1]
            - ones_like(x): [1, X]
            - Broadcasting yields [B, X] ([X] for a single curve).
        """
        x_in, x = x, self._prepare_input(x)     # [1, X] or [B, X]
        t_te = self._trailing_edge_thickness    # [B, 1]
        return self._batch_output(
            self.te_sign * t_te / 2.0 * torch.ones_like(x),
            x_in,
        )                                       # [B, X] or [X]

    def trailing_edge_mod_second_derivative(self, x: TensorLike) -> torch.Tensor:
        r"""
        Compute the second derivative of the Kulfan trailing-edge modification.

        :math:`\delta_{TE}''(x) = 0`

        Args:
            x (torch.Tensor): Chordwise locations [X].

        Returns:
            torch.Tensor: \delta_{TE}''(x), shape [(B,) X].

        Returns a zero tensor with shape [B, X] ([X] for a single curve).
        """
        x_in, x = x, self._prepare_input(x)     # [1, X] or [B, X]
        zeros = torch.zeros_like(x)             # [1, X] → [B, X] by _batch_output
        return self._batch_output(zeros, x_in)  # [B, X] or [X]

    # Aliases
    dLE_mod = leading_edge_mod_first_derivative
    d2LE_mod = leading_edge_mod_second_derivative
    dTE_mod = trailing_edge_mod_first_derivative
    d2TE_mod = trailing_edge_mod_second_derivative

    def first_deriv_at(
        self,
        x: TensorLike,
        mode: str = "analytic",
    ) -> torch.Tensor:
        """
        Compute first derivative of the modified curve.

        ..math::
            dy_mod/dx = dy_base/dx + dLE_mod/dx
            dLE_mod/dx = w_le * [ (1 - x)^{n+0.5} - (n+0.5) x (1 - x)^{n-0.5} ]
            dy_base/dx includes dTE_mod/dx = s_te * t_te / 2 (`CSTCurve`)

        Args:
            x: Evaluation points [X].
            mode: "analytic" (default) or "autograd".

        Returns:
            torch.Tensor of shape [X] or [B, X].

        Raises:
            ValueError: When mode is invalid.
        """
        if mode == "analytic":
            x_in, x = x, self._prepare_input(x)  # [1, X] or [B, X]
            return self._batch_output(
                super().first_deriv_at(x)
                + self.leading_edge_mod_first_derivative(x),
                x_in,
            )

        if mode == "autograd":
            return self._autograd_derivative(x, order=1)

        raise ValueError("mode must be 'analytic' or 'autograd'.")

    def second_deriv_at(
        self,
        x: TensorLike,
        mode: str = "analytic",
    ) -> torch.Tensor:
        """
        Compute second derivative of the modified curve.

        ..math::
            d2y_mod/dx2 = d2y_base/dx2 + d2LE_mod/dx2 + d2TE_mod/dx2
            d2LE_mod/dx2 = w_le [ -2 (n + 0.5) (1 - x)^{n-0.5}
                                + (n + 0.5)(n - 0.5) x (1 - x)^{n-1.5} ]
            d2TE_mod/dx2 = 0

        Args:
            x: Evaluation points [X].
            mode: "analytic" (default) or "autograd".

        Returns:
            torch.Tensor of shape [X] or [B, X].

        Raises:
            ValueError: When mode is invalid.
        """
        if mode == "analytic":
            x_in, x = x, self._prepare_input(x)  # [1, X] or [B, X]
            return self._batch_output(
                super().second_deriv_at(x)
                + self.leading_edge_mod_second_derivative(x),
                # + self.trailing_edge_mod_second_derivative(x)  # zero anyway
                x_in,
            )

        if mode == "autograd":
            return self._autograd_derivative(x, order=2)

        raise ValueError("mode must be 'analytic' or 'autograd'.")

    @classmethod
    def fit(
        cls,
        points: TensorLike,
        n_coefficients: int = 8,
        trailing_edge_solution: Literal["fit", "data"] = "fit",
        surface_type: str = None,
        n1: float = 0.5,
        n2: float = 1.0,
        rcond: Optional[float] = None,
        device: Device = None,
    ) -> "KulfanModifiedCST":
        """
        Jointly fit CST coefficients and Kulfan LE/TE parameters via least squares.

        The linear system solves for ``[a_0, ..., a_{K-1}, w_le, t_te]`` in one step.
        The routine is fully differentiable with respect to the input points.

        Args:
            points: Sampled coordinates, shape [N, 2] or [B, N, 2].
            n_coefficients: Number of CST coefficients (K). Default is 8.
            trailing_edge_solution: Strategy for trailing-edge thickness.
                - "fit": solve signed ``t_te`` jointly with other parameters.
                - "data": compute signed ``t_te`` from data and keep it fixed
                  while solving for coefficients and ``w_le``.
            surface_type: Expected surface type; raises if it conflicts with
                the inferred one.
            n1 / n2: Class function exponents for the base CST curve.
            rcond: Cutoff passed to ``torch.linalg.lstsq``.
            device: Optional torch.device override.

        Returns:
            KulfanModifiedCST instance with fitted parameters, batched like
            ``points``.

        Raises:
            ValueError: For invalid inputs or insufficient sample points.

        Dimension overview:
            - points: [B, N, 2]
            - x, y: [B, N]
            - design matrix M: [B, N, K+2] for "fit", [B, N, K+1] for "data"
            - solution: [B, K+2] or [B, K+1]
        """
        # Validate input shape; add batch dimension for single curve [N, 2] → [B=1, N, 2]
        points, batched = cls._as_batched_tensor(points, 2, device=device, name="points")
        if points.shape[-1] != 2:
            raise ValueError(
                "points must have shape [N, 2] or [B, N, 2]; "
                f"received {tuple(points.shape)}."
            )

        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError(
                f"Invalid trailing_edge_solution: {trailing_edge_solution}. "
                "Must be 'fit' or 'data'."
            )

        # validate sufficient points
        B, N, _ = points.shape
        n_unknowns = n_coefficients + (2 if trailing_edge_solution == "fit" else 1)
        if N < n_unknowns:
            raise ValueError(
                f"Need at least {n_unknowns} points to fit "
                f"{n_coefficients} coefficients + "
                f"{n_unknowns - n_coefficients} modifiers; received N={N}."
            )

        dtype = points.dtype
        x_vals = points[..., 0]  # [B, N]
        y_vals = points[..., 1]  # [B, N]

        # validate x range
        if torch.any((x_vals < 0) | (x_vals > 1)):
            raise ValueError("x coordinates must lie within [0, 1].")

        # clamp x values to avoid numerical issues at endpoints
        eps = torch.finfo(dtype).eps
        x_vals = x_vals.clamp(min=eps, max=1.0 - eps)  # Avoid singularities at endpoints

        n = n_coefficients - 1  # degree, scalar
        x = x_vals.unsqueeze(-1)     # [B, N, 1]

        # Weighted Basis Matrix of the base CST curve
        basis = CSTCurve(torch.ones(B, n_coefficients, dtype=dtype, device=points.device), n1=n1, n2=n2)
        Mx = basis.weighted_basis_matrix(x_vals)          # [B, N, K]

        # Now the tensor of leading edge modifiers
        le_mod = x * torch.pow(1.0 - x, n + 0.5)          # [B, N, 1]

        if trailing_edge_solution == "fit":
            # Signed TE is solved freely by least squares.
            te_mod = x / 2.0  # [B, N, 1]
            Mx_mod = torch.cat([Mx, le_mod, te_mod], dim=-1)  # [B, N, K+2]
            y_target = y_vals.unsqueeze(-1)  # [B, N, 1]
        else:
            te_signed = 2.0 * y_vals[..., -1]  # [B], signed TE from data
            te_contrib = (x_vals / 2.0) * te_signed.unsqueeze(-1)  # [B, N]
            y_target = (y_vals - te_contrib).unsqueeze(-1)  # [B, N, 1]
            Mx_mod = torch.cat([Mx, le_mod], dim=-1)  # [B, N, K+1]

        solution = torch.linalg.lstsq(Mx_mod, y_target, rcond=rcond).solution.squeeze(-1)

        coeffs = solution[..., :n_coefficients]      # [B, K]
        if trailing_edge_solution == "fit":
            le_weights = solution[..., -2]           # [B]
            te_signed = solution[..., -1]            # [B]
            te_thickness = te_signed.abs()           # [B]
        else:
            le_weights = solution[..., -1]           # [B]
            te_thickness = te_signed.abs()           # [B]

        # Determine a single surface_type for the whole batch from signed TE.
        # If TE is exactly closed, fall back to first coefficient sign.
        nonzero_mask = torch.abs(te_signed) > eps
        if torch.any(nonzero_mask):
            nonzero_sign = torch.sign(te_signed[nonzero_mask])
            if torch.all(nonzero_sign > 0):
                inferred_surface_type = "upper"
            elif torch.all(nonzero_sign < 0):
                inferred_surface_type = "lower"
            else:
                raise ValueError(
                    "Mixed upper/lower surfaces in batch (inconsistent t_te signs)."
                )
        else:
            # on the off chance that all TE thicknesses are zero, infer from first coefficient sign
            c0_sign = torch.sign(coeffs[..., 0])
            if torch.all(c0_sign > 0):
                inferred_surface_type = "upper"
            elif torch.all(c0_sign < 0):
                inferred_surface_type = "lower"
            else:
                raise ValueError(
                    "Cannot infer surface type: trailing-edge sign is zero and "
                    "first coefficient signs are mixed in batch."
                )

        # a little extra validation doesn't hurt... right?
        if surface_type is not None and surface_type.lower() != inferred_surface_type:
            raise ValueError(
                f"Provided surface_type ('{surface_type}') conflicts with inferred type ('{inferred_surface_type}'), "
                f" based on trailing edge value or first coefficient sign."
            )

        # confirm that the first coefficient signs and TE signs are consistent
        # but gently so just a lil warning, otherwise you just know this would
        # throw an error 99% of the time...
        if not torch.all(torch.sign(coeffs[..., 0]) == torch.sign(te_signed)):
            warnings.warn(
                "Inconsistent surface orientation: first coefficient sign does not "
                "match fitted trailing-edge thickness sign.\n"
                f"First coeff signs: {torch.sign(coeffs[..., 0]).squeeze().tolist()}\n"
                f"TE thickness signs: {torch.sign(te_signed).squeeze().tolist()}\n"
                "This suggests mixed upper/lower surfaces in batch."
            )

        if not batched:  # batched in, batched out (formerly: B == 1 was squeezed)
            coeffs = coeffs[0]               # [K]
            le_weights = le_weights[0]       # []
            te_thickness = te_thickness[0]   # []

        curve = cls(
            coefficients=coeffs,
            leading_edge_weight=le_weights,
            trailing_edge_thickness=te_thickness,
            surface_type=inferred_surface_type,
            n1=n1,
            n2=n2,
        )
        curve._fitted_points = points.detach().clone()  # shape [B, N, 2]
        return curve

    def consistent_surface_type(self) -> bool:
        """Check if all surfaces have first coefficient signs consistent with
        the surface type.

        As in NumPy: a_0 > 0 for "upper", a_0 < 0 for "lower". (The former
        version compared the sign of a_0 with the sign of the trailing-edge
        thickness, which is never negative, so a lower surface was never
        consistent.)

        Returns:
            bool: True if all curves in batch have the leading-edge slope of
                their surface type; False otherwise.
        """
        first = self._coefficients[..., 0]
        return bool(torch.all(first > 0) if self.surface_type == "upper" else torch.all(first < 0))

    @classmethod
    def from_numpy(cls, curve, device: Device = None) -> "KulfanModifiedCST":
        """Build the torch curve from a NumPy `KulfanModifiedCST` (float64).

        Args:
            curve: A `numfoil.geometry.spline.KulfanModifiedCST`.
            device (torch.device | str, optional): Target device.

        Returns:
            KulfanModifiedCST: The torch curve.
        """
        return cls(
            torch.as_tensor(np.asarray(curve.coefficients)),
            leading_edge_weight=float(curve.leading_edge_weight),
            trailing_edge_thickness=float(curve.trailing_edge_thickness),
            surface_type=curve.surface_type,
            n1=curve.n1,
            n2=curve.n2,
            device=device,
        )

    def to_numpy(self):
        """Return the NumPy `KulfanModifiedCST` (a list of curves for a batch)."""
        from ..geometry.spline import KulfanModifiedCST as NumpyKulfanModifiedCST

        curves = [
            NumpyKulfanModifiedCST(
                c, leading_edge_weight=float(w), trailing_edge_thickness=float(t),
                surface_type=self.surface_type, n1=self.n1, n2=self.n2,
            )
            for c, w, t in zip(
                self._coefficients.detach().cpu().double().numpy(),
                self._leading_edge_weight[:, 0].detach().cpu().double().numpy(),
                self._trailing_edge_thickness[:, 0].detach().cpu().double().numpy(),
            )
        ]
        return curves if self._batched else curves[0]


class PARSECCurve(ExplicitCurve):
    r"""Differentiable PARSEC surface parameterization (batched).

    This class implements the classic PARSEC *per-surface* half-integer polynomial:

    $$
    y(x) = a_1 x^{1/2} + a_2 x + a_3 x^{3/2} + a_4 x^2 + a_5 x^{5/2} + a_6 x^3,
    \quad x \in [0, 1]
    $$

    As in the NumPy `numfoil.geometry.spline.PARSECCurve`, the curve stores
    the six coefficients a_1..a_6 (which keeps evaluation and fitting linear);
    the six PARSEC parameters below are derived from them, and
    `from_parameters` builds the coefficients from the parameters (the former
    constructor).

    Nomenclature (requested):
        - `r_le`: leading-edge radius
        - `x_z`, `y_z`: crest ("z") location and ordinate
        - `k_z`: crest curvature using $k := y''(x_z)$
        - `y_te`: trailing-edge ordinate (a.k.a. `z_te` in some references)
        - `dy_te`: trailing-edge slope $y'(1)$

    Constraint system (per surface):
        1) Leading edge radius sets the first coefficient magnitude:
           $a_1 = s \sqrt{2 r_{le}}$ where $s=+1$ for upper and $s=-1$ for lower.
        2) Crest point constraint: $y(x_z) = y_z$
        3) Crest slope constraint: $y'(x_z) = 0$
        4) Crest curvature constraint: $y''(x_z) = k_z$
        5) Trailing edge ordinate: $y(1) = y_{te}$
        6) Trailing edge slope: $y'(1) = dy_{te}$

    Notes:
        - Derivatives near the leading edge are singular due to $x^{-1/2}$ and
          $x^{-3/2}$. Analytic derivative methods clamp $x$ by `eps` to avoid
          inf/NaN.
        - The coefficient solve uses `torch.linalg.solve` and is differentiable.

    Args:
        coefficients: a_1..a_6, shape [6] or [B, 6]. The sign of a_1 sets the
            surface type (+ upper, - lower).
        device: Optional torch.device override.

    Attributes:
        coefficients: Polynomial coefficients [(B,) 6].
        surface_type: "upper" or "lower", from the sign of a_1.
        leading_edge_radius: a_1^2 / 2 (alias `r_le`).
        crest: Crest point [x_z, y_z]; `x_z`, `y_z` (aliases `x_crest`, `y_crest`).
        crest_curvature: k_z (aliases `k_z`, `yxx_crest`).
        y_te, dy_te: Trailing-edge ordinate and slope.
        batch_size: Number of surfaces in batch.
        parameters: PARSEC parameters as a single tensor [(B,) 6].
    """

    _tensor_names = ("_coefficients",)

    def __init__(
        self,
        coefficients: TensorLike,
        device: Device = None,
    ) -> None:
        self._coefficients, self._batched = self._as_batched_tensor(coefficients, 1, device=device, name="coefficients")
        if self._coefficients.shape[-1] != 6:
            raise ValueError("PARSEC curves have exactly 6 coefficients")

    @property
    def coefficients(self) -> torch.Tensor:
        """Polynomial coefficients a_1..a_6, shape [(B,) 6]."""
        return self._batch_output(self._coefficients)

    @classmethod
    def from_parameters(
        cls,
        r_le: TensorLike,
        x_z: TensorLike,
        y_z: TensorLike,
        k_z: TensorLike,
        y_te: TensorLike,
        dy_te: TensorLike,
        surface_type: Literal["upper", "lower"],
        device: Device = None,
    ) -> "PARSECCurve":
        """Build a PARSEC curve from its six geometric parameters.

        The former constructor, with the arguments in the order of the NumPy
        `PARSECCurve.from_parameters` (y_te before dy_te). The parameters may
        be scalars or [B]; the curve is batched if any of them is. The
        coefficients follow from `_compute_coefficients`.

        Args:
            r_le: Leading-edge radius (scalar or [B]).
            x_z: Crest x-location (scalar or [B]).
            y_z: Crest ordinate (scalar or [B]).
            k_z: Crest curvature (scalar or [B]).
            y_te: Trailing-edge ordinate (scalar or [B]).
            dy_te: Trailing-edge slope (scalar or [B]).
            surface_type: Either "upper" or "lower".
            device: Optional torch.device override.

        Returns:
            PARSECCurve: The curve.
        """
        if surface_type not in ("upper", "lower"):
            raise ValueError("surface_type must be either 'upper' or 'lower'.")

        # dtype: the widest of the tensor and array inputs (Python numbers
        # follow them), else torch's default; device: of the first tensor
        params = [r_le, x_z, y_z, k_z, y_te, dy_te]
        dtype = None
        for p in params:
            if isinstance(p, (torch.Tensor, np.ndarray, np.generic)) and torch.as_tensor(p).is_floating_point():
                dtype = torch.as_tensor(p).dtype if dtype is None else torch.promote_types(dtype, torch.as_tensor(p).dtype)
        dtype = dtype or torch.get_default_dtype()
        if device is None:
            device = next((p.device for p in params if torch.is_tensor(p)), None)

        # Prepare & broadcast parameters to a common batch size.
        tensors = [cls._as_1d_tensor(p, dtype, device) for p in params]
        batch_size = max(t.numel() for t in tensors)
        tensors = [cls._broadcast_1d(t, batch_size) for t in tensors]
        batched = any(torch.as_tensor(p).ndim == 1 for p in params)

        r_le_t, x_z_t, y_z_t, k_z_t, y_te_t, dy_te_t = tensors

        coeffs = cls._compute_coefficients(
            r_le=r_le_t,
            x_z=x_z_t,
            y_z=y_z_t,
            k_z=k_z_t,
            y_te=y_te_t,
            dy_te=dy_te_t,
            surface_type=surface_type,
        )  # [B, 6]
        return cls(coeffs if batched else coeffs[0])

    @staticmethod
    def _as_1d_tensor(
        x: TensorLike, dtype: torch.dtype, device: Device
    ) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=dtype, device=device)
        if t.ndim == 0:
            return t.unsqueeze(0)
        if t.ndim != 1:
            raise ValueError("PARSEC parameters must be scalars or 1D tensors.")
        return t

    @staticmethod
    def _broadcast_1d(t: torch.Tensor, batch_size: int) -> torch.Tensor:
        if t.numel() == 1:
            return t.expand(batch_size)
        if t.numel() != batch_size:
            raise ValueError(
                f"Batch mismatch: expected scalar or length {batch_size}, got {t.numel()}."
            )
        return t

    @staticmethod
    def _compute_coefficients(
        *,
        r_le: torch.Tensor,
        x_z: torch.Tensor,
        y_z: torch.Tensor,
        k_z: torch.Tensor,
        y_te: torch.Tensor,
        dy_te: torch.Tensor,
        surface_type: Literal["upper", "lower"],
    ) -> torch.Tensor:
        """Solve for the PARSEC polynomial coefficients per batch element.

        Unknowns: $[a_2, a_3, a_4, a_5, a_6]$.
        The first coefficient $a_1$ is fixed by the leading-edge radius.
        """
        eps = torch.finfo(r_le.dtype).eps
        r_le = torch.abs(r_le).clamp_min(eps)  # [B]
        x_z = x_z.clamp(min=eps, max=1.0 - eps)  # [B]

        sign = 1.0 if surface_type == "upper" else -1.0
        a1 = sign * torch.sqrt(2.0 * r_le)  # [B]

        sqrt_xc = torch.sqrt(x_z)
        xc = x_z
        xc_3_2 = xc * sqrt_xc
        xc2 = xc * xc
        xc_5_2 = xc2 * sqrt_xc
        xc3 = xc2 * xc
        inv_sqrt_xc = 1.0 / sqrt_xc
        inv_xc_3_2 = inv_sqrt_xc / xc

        ones = torch.ones_like(x_z)
        zeros = torch.zeros_like(x_z)

        row1 = torch.stack([ones, ones, ones, ones, ones], dim=-1)
        row2 = torch.stack(
            [
                ones,
                1.5 * ones,
                2.0 * ones,
                2.5 * ones,
                3.0 * ones,
            ],
            dim=-1,
        )
        row3 = torch.stack([xc, xc_3_2, xc2, xc_5_2, xc3], dim=-1)
        row4 = torch.stack(
            [ones, 1.5 * sqrt_xc, 2.0 * xc, 2.5 * xc_3_2, 3.0 * xc2],
            dim=-1,
        )
        row5 = torch.stack(
            [zeros, 0.75 * inv_sqrt_xc, 2.0 * ones, 3.75 * sqrt_xc, 6.0 * xc],
            dim=-1,
        )
        A = torch.stack([row1, row2, row3, row4, row5], dim=1)  # [B, 5, 5]

        b1 = y_te - a1
        b2 = dy_te - 0.5 * a1
        b3 = y_z - a1 * sqrt_xc
        b4 = -0.5 * a1 * inv_sqrt_xc
        b5 = k_z + 0.25 * a1 * inv_xc_3_2
        b = torch.stack([b1, b2, b3, b4, b5], dim=-1)  # [B, 5]

        sol = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)  # [B, 5]
        a2, a3, a4, a5, a6 = sol.unbind(dim=-1)
        return torch.stack([a1, a2, a3, a4, a5, a6], dim=-1)

    @staticmethod
    def basis(x: torch.Tensor) -> torch.Tensor:
        """Return PARSEC basis matrix [..., 6] (the NumPy name; formerly
        ``_basis``). Also the design matrix of `numfoil.torch.airfoil.PARSECAirfoil.fit`."""
        x = torch.as_tensor(x)
        sqrtx = torch.sqrt(x)
        x1 = x
        x3_2 = x * sqrtx
        x2 = x * x
        x5_2 = x2 * sqrtx
        x3 = x2 * x
        return torch.stack([sqrtx, x1, x3_2, x2, x5_2, x3], dim=-1)

    def ordinate_at(self, x: TensorLike) -> torch.Tensor:
        """Evaluate the ordinates (the former ``forward``), shape [(B,) X]."""
        x_in, x = x, self._prepare_input(x)                          # [1, X] or [B, X]
        basis = self.basis(x)  # [1, X, 6]
        y = (basis * self._coefficients.unsqueeze(1)).sum(dim=-1)    # [B, X]
        return self._batch_output(y, x_in)

    def first_deriv_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """dy/dx (the former ``first_derivative_at``), shape [(B,) X]."""
        if mode == "autograd":
            return self._autograd_derivative(x, order=1)

        if mode != "analytic":
            raise ValueError("mode must be 'analytic' or 'autograd'.")

        x_in, x = x, self._prepare_input(x)
        x_safe = x.clamp_min(self.eps)
        sqrtx = torch.sqrt(x_safe)
        inv_sqrtx = 1.0 / sqrtx
        x1 = x_safe
        x3_2 = x_safe * sqrtx
        x2 = x_safe * x_safe

        a1, a2, a3, a4, a5, a6 = self._coefficients.unbind(dim=-1)  # [B]
        dy = (
            0.5 * a1.unsqueeze(-1) * inv_sqrtx
            + a2.unsqueeze(-1)
            + 1.5 * a3.unsqueeze(-1) * sqrtx
            + 2.0 * a4.unsqueeze(-1) * x1
            + 2.5 * a5.unsqueeze(-1) * x3_2
            + 3.0 * a6.unsqueeze(-1) * x2
        )
        return self._batch_output(dy, x_in)

    def second_deriv_at(self, x: TensorLike, mode: str = "analytic") -> torch.Tensor:
        """d2y/dx2 (the former ``second_derivative_at``), shape [(B,) X]."""
        if mode == "autograd":
            return self._autograd_derivative(x, order=2)

        if mode != "analytic":
            raise ValueError("mode must be 'analytic' or 'autograd'.")

        x_in, x = x, self._prepare_input(x)
        x_safe = x.clamp_min(self.eps)
        sqrtx = torch.sqrt(x_safe)
        inv_sqrtx = 1.0 / sqrtx
        inv_x3_2 = inv_sqrtx / x_safe

        a1, _, a3, a4, a5, a6 = self._coefficients.unbind(dim=-1)  # [B]
        d2y = (
            -0.25 * a1.unsqueeze(-1) * inv_x3_2
            + 0.75 * a3.unsqueeze(-1) * inv_sqrtx
            + 2.0 * a4.unsqueeze(-1)
            + 3.75 * a5.unsqueeze(-1) * sqrtx
            + 6.0 * a6.unsqueeze(-1) * x_safe
        )
        return self._batch_output(d2y, x_in)

    @property
    def surface_type(self) -> str:
        """Surface type from the sign of a_1 (the nose direction):
        a_1 >= 0 -> "upper", a_1 < 0 -> "lower"; raises for both signs in a batch."""
        first = self._coefficients[:, 0]
        if torch.all(first >= 0):
            return "upper"
        if torch.all(first < 0):
            return "lower"
        raise ValueError("Mixed upper and lower PARSEC surfaces in the batch")

    @property
    def leading_edge_radius(self) -> torch.Tensor:
        """Leading-edge radius, r_le = a_1^2 / 2, shape [(B,)]."""
        return self._batch_output(0.5 * self._coefficients[:, 0] ** 2)

    @property
    def crest(self) -> torch.Tensor:
        """The crest [x_z, y_z]: maximum of an upper, minimum of a lower surface.

        Found on a grid and refined by Newton steps on y'(x) = 0
        (`Curve._maximize`), so it is differentiable with respect to the
        coefficients. NumPy returns shape [1, 2]; here [(B,) 2].
        """
        sign = 1.0 if self.surface_type == "upper" else -1.0
        grid = torch.as_tensor(cosine_spacing(0, 1, 1001)[1:-1], dtype=self.dtype, device=self.device)
        x_z = self._maximize(
            lambda x: (sign * self.ordinate_at(x), sign * self.first_deriv_at(x), sign * self.second_deriv_at(x)),
            grid,
            self.batch_size,
        ).unsqueeze(-1)                                                    # [B, 1]
        return self._batch_output(torch.stack([x_z[:, 0], self.ordinate_at(x_z)[:, 0]], dim=-1))

    @property
    def crest_curvature(self) -> torch.Tensor:
        """Second derivative at the crest, k_z = y''(x_z) (PARSEC's k_z), shape [(B,)]."""
        crest = self.crest if self._batched else self.crest.unsqueeze(0)   # [B, 2]
        return self._batch_output(self.second_deriv_at(crest[:, :1])[:, 0])

    @property
    def parameters(self) -> torch.Tensor:
        """Return PARSEC surface parameters as a single tensor [(B,) 6].

        Derived from the coefficients (the crest by `crest`).

        Order:
            [ r_le, x_z, y_z, k_z, y_te, dy_te ]
        """
        crest = self.crest if self._batched else self.crest.unsqueeze(0)   # [B, 2]
        one = torch.ones(self.batch_size, 1, dtype=self.dtype, device=self.device)
        return self._batch_output(torch.stack(
            [
                0.5 * self._coefficients[:, 0] ** 2,
                crest[:, 0],
                crest[:, 1],
                self.second_deriv_at(crest[:, :1])[:, 0],
                self.ordinate_at(one)[:, 0],
                self.first_deriv_at(one)[:, 0],
            ],
            dim=-1,
        ))

    # The former names of the parameters (stored attributes before, derived now)
    r_le = leading_edge_radius

    @property
    def x_z(self) -> torch.Tensor:
        """Crest x-location, shape [(B,)]."""
        return self.crest[..., 0]

    @property
    def y_z(self) -> torch.Tensor:
        """Crest ordinate, shape [(B,)]."""
        return self.crest[..., 1]

    k_z = crest_curvature

    @property
    def y_te(self) -> torch.Tensor:
        """Trailing-edge ordinate y(1), shape [(B,)]."""
        return self.parameters[..., 4]

    @property
    def dy_te(self) -> torch.Tensor:
        """Trailing-edge slope y'(1), shape [(B,)]."""
        return self.parameters[..., 5]

    x_crest = x_z           # Alias for `x_z` (compatibility with earlier drafts)
    y_crest = y_z           # Alias for `y_z` (compatibility with earlier drafts)
    yxx_crest = crest_curvature  # Alias for `k_z` (compatibility with earlier drafts)

    @classmethod
    def from_numpy(cls, curve, device: Device = None) -> "PARSECCurve":
        """Build the torch curve from a NumPy `PARSECCurve` (float64)."""
        return cls(torch.as_tensor(np.asarray(curve.coefficients)), device=device)

    def to_numpy(self):
        """Return the NumPy `PARSECCurve` (a list of curves for a batch)."""
        from ..geometry.spline import PARSECCurve as NumpyPARSECCurve

        curves = [NumpyPARSECCurve(c) for c in self._coefficients.detach().cpu().double().numpy()]
        return curves if self._batched else curves[0]


class ParametricCurve(Curve):
    """Base class of parametric curves B(u) = [x(u), y(u)], u in [0, 1].

    Mirrors `numfoil.geometry.spline.ParametricCurve`. Subclasses
    (`Bezier`, `BSpline2D`) store control points [B, n, 2] and implement
    `evaluate_at`, `first_deriv_at` and `second_deriv_at`, each returning
    [(B,) X, 2] (or [(B,) 2] for a scalar u, as in NumPy). Tangent, normal,
    curvature and radius come from `Curve`. Adds `parameter_at_x`, which an
    airfoil needs to evaluate a parametric surface at given chordwise
    locations.
    """

    @property
    def control_points(self) -> torch.Tensor:
        """Control points [(B,) n, 2]."""
        return self._batch_output(self._control_points)

    @property
    def n_control_points(self) -> int:
        """Number of control points n."""
        return int(self._control_points.shape[-2])

    def _point_output(self, points: torch.Tensor, u: TensorLike) -> torch.Tensor:
        """Points or vectors [B, X, 2] in the output layout of NumPy: the
        location dimension is dropped for a scalar u."""
        if self._ndim(u) == 0:
            points = points[..., 0, :]
        return self._batch_output(points, u)

    def parameter_at_x(self, x: TensorLike, newton_steps: int = 6) -> torch.Tensor:
        """Curve parameter u at which the curve reaches the chordwise location x.

        Needs x(u) non-decreasing (true for airfoil surfaces running from the
        leading to the trailing edge). Same method as NumPy's
        `Bezier.parameter_at_x`, in three steps:

        1. Interpolate u on 1001 values of x(u).
        2. Refine by Newton steps on x(u) - x = 0, without gradient tracking.
        3. One last Newton step with gradient tracking, so that u is
           differentiable with respect to the control points and x
           (du/dx = 1 / x'(u)).

        Where x'(u) = 0 (a vertical tangent, e.g. at the nose of a `Bezier`
        surface), the step is skipped. Small decreases of x(u) on the grid
        (e.g. from end-point snapping of a B-spline) are ignored by taking
        the running maximum.

        Math:
            u <- clip(u - (x(u) - x) / x'(u), 0, 1)

        Args:
            x (TensorLike): Chordwise locations [X] or [B, X], within the
                x-range of the curve.
            newton_steps (int): Newton steps without gradient tracking.
                Defaults to 6.

        Returns:
            torch.Tensor: Curve parameters u in [0, 1], [(B,) X].
        """
        x_target = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        x_in = x_target
        if x_target.ndim == 0:
            x_target = x_target.reshape(1)
        if x_target.ndim == 1 or x_target.shape[0] == 1:
            x_target = x_target.reshape(-1, x_target.shape[-1]).expand(self.batch_size, -1)  # [B, X]

        with torch.no_grad():
            # Step 1: linear interpolation of u on the grid of x(u)
            u_grid = torch.linspace(0.0, 1.0, 1001, dtype=self.dtype, device=self.device)   # [G]
            x_grid = self.evaluate_at(u_grid.expand(self.batch_size, -1))[..., 0]          # [B, G]
            x_grid = torch.cummax(x_grid, dim=-1).values                                   # non-decreasing
            index = torch.searchsorted(x_grid.contiguous(), x_target.detach().contiguous()).clamp(1, 1000)
            x_low, x_high = torch.gather(x_grid, -1, index - 1), torch.gather(x_grid, -1, index)
            rising = x_high > x_low
            fraction = torch.where(rising, (x_target - x_low) / torch.where(rising, x_high - x_low, 1.0), 0.0)
            u = u_grid[index - 1] + fraction.clamp(0.0, 1.0) * (u_grid[index] - u_grid[index - 1])  # [B, X]

            # Step 2: Newton steps on x(u) - x = 0, skipped where x'(u) = 0
            for _ in range(newton_steps):
                residual = self.evaluate_at(u)[..., 0] - x_target
                slope = self.first_deriv_at(u)[..., 0]
                u = (u - torch.where(slope > 1e-12, residual / slope.clamp_min(1e-12), 0.0)).clamp(0.0, 1.0)

        # Step 3: the last Newton step with gradient tracking
        residual = self.evaluate_at(u)[..., 0] - x_target
        slope = self.first_deriv_at(u)[..., 0]
        step = torch.where(slope > 1e-12, residual / slope.clamp_min(1e-12), torch.zeros_like(residual))
        return self._batch_output((u - step).clamp(0.0, 1.0), x_in)

    def find_u(self, points: TensorLike) -> torch.Tensor:
        """Curve parameter of point(s) on the curve, from their x.

        NumPy searches the closest point of the curve; for points ON the
        curve (the use in `AirfoilBase`, e.g. a crest) that is the parameter
        where the curve reaches their x, which is what this returns
        (`parameter_at_x`).

        Args:
            points (TensorLike): Point(s) [..., 2] on the curve.

        Returns:
            torch.Tensor: Curve parameter(s) [...].
        """
        return self.parameter_at_x(torch.as_tensor(points, dtype=self.dtype, device=self.device)[..., 0])


class Bezier(ParametricCurve):
    """Bezier curve, batched and differentiable.

    Mirrors `numfoil.geometry.spline.Bezier`. A Bezier curve of degree n is
    defined by its n + 1 control points P_i, weighted by the Bernstein
    polynomials of the curve parameter u in [0, 1]. It starts at the first and
    ends at the last control point, tangent to the first and last leg of the
    control polygon. Its derivatives are Bezier curves of lower degree (the
    hodograph).

    Math:
        B(u) = sum_{i=0}^{n} b_{i,n}(u) P_i
        b_{i,n}(u) = binom(n, i) u^i (1 - u)^{n-i}
        B'(u) = n sum_{i=0}^{n-1} b_{i,n-1}(u) (P_{i+1} - P_i)

    Args:
        control_points (TensorLike): Control points [n + 1, 2] or
            [B, n + 1, 2].
        device (torch.device | str, optional): Target device.
    """

    _tensor_names = ("_control_points",)

    def __init__(self, control_points: TensorLike, device: Device = None):
        """Initialize a (batched) Bezier curve from its control points.

        Args:
            control_points (TensorLike): Control points [n + 1, 2] or
                [B, n + 1, 2].
            device (torch.device | str, optional): Target device.

        Returns:
            None: Attributes are stored on the instance.
        """
        self._control_points, self._batched = self._as_batched_tensor(
            control_points, 2, device=device, name="control_points"
        )
        if self._control_points.shape[-1] != 2 or self._control_points.shape[-2] < 2:
            raise ValueError("control_points must have shape [n + 1, 2], with at least 2 points")

    @property
    def degree(self) -> int:
        """Degree n = number of control points - 1."""
        return self.n_control_points - 1

    @staticmethod
    def bernstein_basis(u: torch.Tensor, degree: int) -> torch.Tensor:
        """Bernstein basis matrix of a Bezier curve.

        A static method, so the same matrix serves evaluation and `fit`.

        Math:
            M_ki = binom(n, i) u_k^i (1 - u_k)^{n-i}

        Args:
            u (torch.Tensor): Curve parameters [...].
            degree (int): Degree n.

        Returns:
            torch.Tensor: Basis [..., n + 1].
        """
        u = torch.as_tensor(u)
        u_column = u.unsqueeze(-1)                                         # [..., 1]
        i = torch.arange(degree + 1, dtype=u.dtype, device=u.device)       # [n + 1]
        binomial = torch.tensor([math.comb(degree, k) for k in range(degree + 1)], dtype=u.dtype, device=u.device)
        return binomial * u_column**i * (1.0 - u_column) ** (degree - i)   # [..., n + 1]

    def evaluate_at(self, u: TensorLike) -> torch.Tensor:
        """Evaluate the curve.

        Math:
            B(u) = sum_i b_{i,n}(u) P_i

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Points [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        basis = self.bernstein_basis(self._prepare_input(u), self.degree)                   # [1 or B, X, n+1]
        return self._point_output(basis @ self._control_points, u)                          # [B, X, 2]

    def first_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """First derivative: the hodograph, a Bezier curve of degree n - 1.

        Math:
            B'(u) = sum_{i=0}^{n-1} b_{i,n-1}(u) n (P_{i+1} - P_i)

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: dB/du [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        hodograph = self.degree * torch.diff(self._control_points, dim=-2)                  # [B, n, 2]
        basis = self.bernstein_basis(self._prepare_input(u), self.degree - 1)               # [1 or B, X, n]
        return self._point_output(basis @ hodograph, u)

    def second_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """Second derivative: a Bezier curve of degree n - 2 (zero for n = 1).

        Math:
            B''(u) = sum_{i=0}^{n-2} b_{i,n-2}(u) n (n - 1) (P_{i+2} - 2 P_{i+1} + P_i)

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: d2B/du2 [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        u_prepared = self._prepare_input(u)
        if self.degree < 2:
            return self._point_output(torch.zeros(*u_prepared.shape, 2, dtype=self.dtype, device=self.device), u)
        hodograph = self.degree * (self.degree - 1) * torch.diff(self._control_points, n=2, dim=-2)  # [B, n-1, 2]
        basis = self.bernstein_basis(u_prepared, self.degree - 2)
        return self._point_output(basis @ hodograph, u)

    def parameter_at_x(self, x: TensorLike, newton_steps: int = 6) -> torch.Tensor:
        """Curve parameter u at which the curve reaches x (see
        `ParametricCurve.parameter_at_x`). Requires non-decreasing control-point
        x, which makes x(u) non-decreasing (a Bezier curve does not oscillate
        more than its control polygon)."""
        if torch.any(torch.diff(self._control_points[..., 0], dim=-1) < 0.0):
            raise ValueError("parameter_at_x needs non-decreasing control-point x")
        return super().parameter_at_x(x, newton_steps=newton_steps)

    @classmethod
    def _least_squares_system(
        cls,
        points: torch.Tensor,
        control_x: torch.Tensor,
        fixed_y: Optional[dict],
        smoothing: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, list, dict]:
        """The damped linear least-squares system of `fit`, with the fixed
        y-values moved to the right-hand side.

        Separate from the solve so that `BezierAirfoil.fit` can couple the
        systems of both surfaces (``shared_leading_edge_radius``), as
        NumPy's `Bezier._least_squares_system`.

        Args:
            points (torch.Tensor): Data points [B, N, 2].
            control_x (torch.Tensor): Control-point x [n + 1], non-decreasing.
            fixed_y (dict, optional): {index: y} of control points that are
                not fitted; y a scalar or [B].
            smoothing (float): Weight of the second-difference penalty.

        Returns:
            tuple: (system of the free y-values [B, N + n - 1, F], right-hand
                side [B, N + n - 1], indices of the free control points (F),
                fixed y-values {index: [B]}).
        """
        dtype, device = points.dtype, points.device
        B, N, _ = points.shape
        degree = len(control_x) - 1

        # the curve parameter of every data point, from the control-point x alone
        x_curve = cls(torch.stack([control_x, torch.zeros_like(control_x)], dim=-1).expand(B, -1, -1))
        u = x_curve.parameter_at_x(points[..., 0])                                          # [B, N]

        # data rows (scaled by 1/sqrt(N): the mean squared residual) and penalty rows
        data_rows = cls.bernstein_basis(u, degree) / math.sqrt(N)                           # [B, N, n+1]
        penalty_rows = math.sqrt(smoothing) * torch.diff(torch.eye(degree + 1, dtype=dtype, device=device), n=2, dim=0)
        system = torch.cat([data_rows, penalty_rows.expand(B, -1, -1)], dim=1)             # [B, N+n-1, n+1]
        target = torch.cat(
            [points[..., 1] / math.sqrt(N), torch.zeros(B, degree - 1, dtype=dtype, device=device)], dim=1
        )                                                                                   # [B, N+n-1]

        # fixed values move to the right-hand side
        fixed = {
            index % (degree + 1): torch.as_tensor(value, dtype=dtype, device=device).reshape(-1).expand(B)
            for index, value in (fixed_y or {}).items()
        }                                                                                   # {index: [B]}
        free = [index for index in range(degree + 1) if index not in fixed]
        rhs = target
        for index, value in fixed.items():
            rhs = rhs - system[..., index] * value.unsqueeze(-1)
        return system[..., free], rhs, free, fixed

    @classmethod
    def fit(
        cls,
        points: TensorLike,
        control_point_x: TensorLike,
        fixed_y: Optional[dict] = None,
        smoothing: float = 0.0,
        free_x: bool = False,
        device: Device = None,
    ) -> "Bezier":
        """Fit the control-point y to data points by (batched) least squares.

        Same problem as NumPy's `Bezier.fit` with fixed control-point x. With
        the x-values fixed and non-decreasing, every data point has a known
        curve parameter u_k with x(u_k) = x_k (`parameter_at_x`), and the
        y-values of the control points enter linearly. ``smoothing``
        penalizes the second differences of the control-point y (it keeps
        high-degree fits from oscillating; weighted against the mean squared
        residual). Fixed y-values (e.g. the end points) move to the
        right-hand side. Differentiable with respect to the points.

        ``free_x`` (fitting the control-point x as well) is nonlinear and only
        available in NumPy (`numfoil.geometry.spline.Bezier.fit`); convert
        its result with `from_numpy`.

        Math:
            u_k: x(u_k) = x_k,  x(u) = sum_i b_{i,n}(u) X_i
            Y* = argmin_Y 1/N sum_k (sum_i b_{i,n}(u_k) Y_i - y_k)^2
                          + smoothing sum_i (Y_{i-1} - 2 Y_i + Y_{i+1})^2

        Args:
            points (TensorLike): Data points [N, 2] or [B, N, 2], with x in
                the range of ``control_point_x``.
            control_point_x (TensorLike): Control-point x [n + 1] (shared),
                non-decreasing.
            fixed_y (dict, optional): {index: y} of control points that are
                not fitted; y a scalar or [B]. Defaults to None.
            smoothing (float): Weight of the second-difference penalty.
                Defaults to 0.
            free_x (bool): Not supported in torch; raises if True.
            device (torch.device | str, optional): Target device.

        Returns:
            Bezier: Fitted curve, batched like ``points``.
        """
        if free_x:
            raise NotImplementedError(
                "free_x is only available in numfoil.geometry.spline.Bezier.fit; "
                "convert its result with numfoil.torch.Bezier.from_numpy."
            )
        points_batched, batched = cls._as_batched_tensor(points, 2, device=device, name="points")  # [B, N, 2]
        control_x = torch.as_tensor(control_point_x, dtype=points_batched.dtype, device=points_batched.device)
        if control_x.ndim != 1 or torch.any(torch.diff(control_x) < 0.0):
            raise ValueError("control_point_x must be a non-decreasing vector [n + 1]")
        degree = len(control_x) - 1
        B = points_batched.shape[0]

        system, rhs, free, fixed = cls._least_squares_system(points_batched, control_x, fixed_y, smoothing)

        # the free y-values by least squares, then all y-values in order
        solution = torch.linalg.lstsq(system, rhs.unsqueeze(-1)).solution.squeeze(-1)  # [B, F]
        fitted = dict(zip(free, solution.unbind(dim=-1)))
        y_control = torch.stack([fixed[i] if i in fixed else fitted[i] for i in range(degree + 1)], dim=-1)  # [B, n+1]

        control_points = torch.stack([control_x.expand(B, -1), y_control], dim=-1)
        return cls(control_points if batched else control_points[0])

    @classmethod
    def from_numpy(cls, curve, device: Device = None) -> "Bezier":
        """Build the torch curve from a NumPy `Bezier` (or a list of them, of
        the same degree, as a batch)."""
        if isinstance(curve, (list, tuple)):
            return cls(torch.as_tensor(np.stack([np.asarray(c.control_points) for c in curve])), device=device)
        return cls(torch.as_tensor(np.asarray(curve.control_points)), device=device)

    def to_numpy(self):
        """Return the NumPy `Bezier` (a list of curves for a batch)."""
        from ..geometry.spline import Bezier as NumpyBezier

        curves = [NumpyBezier(c) for c in self._control_points.detach().cpu().double().numpy()]
        return curves if self._batched else curves[0]


class BSpline2D(ParametricCurve):
    """Planar B-spline curve, batched and differentiable.

    Mirrors the evaluation of `numfoil.geometry.spline.BSpline2D`. The NumPy
    class is an interpolating spline through given points (``splprep``); the
    torch class evaluates such a spline from its knots and control points
    (``tck``), differentiably with respect to the control points. Make one
    from a NumPy spline with `from_numpy`.

    The basis is evaluated with the Cox-de Boor recursion; the derivatives
    are B-splines of one degree lower with the differenced control points.

    Math:
        B(u) = sum_i N_{i,p}(u) P_i
        N_{i,0}(u) = 1 if t_i <= u < t_{i+1} else 0
        N_{i,p}(u) = (u - t_i) / (t_{i+p} - t_i) N_{i,p-1}(u)
                     + (t_{i+p+1} - u) / (t_{i+p+1} - t_{i+1}) N_{i+1,p-1}(u)
        B'(u) = sum_i N_{i,p-1}(u) p (P_{i+1} - P_i) / (t_{i+p+1} - t_{i+1})
                (knots t_1 .. t_{m-1})

    Args:
        knots (TensorLike): Knot vector [m] (shared) or [B, m].
        control_points (TensorLike): Control points [m - p - 1, 2] or
            [B, m - p - 1, 2].
        degree (int): Degree p. Defaults to 3.
        device (torch.device | str, optional): Target device.
    """

    _tensor_names = ("_control_points", "_knots")

    def __init__(self, knots: TensorLike, control_points: TensorLike, degree: int = 3, device: Device = None):
        """Initialize a (batched) B-spline from knots and control points.

        Args:
            knots (TensorLike): Knot vector [m] or [B, m].
            control_points (TensorLike): Control points [n, 2] or [B, n, 2],
                n = m - degree - 1.
            degree (int): Spline degree. Defaults to 3 (cubic).
            device (torch.device | str, optional): Target device.

        Returns:
            None: Attributes are stored on the instance.
        """
        self._control_points, self._batched = self._as_batched_tensor(
            control_points, 2, device=device, name="control_points"
        )
        knots = torch.as_tensor(knots, dtype=self._control_points.dtype, device=self._control_points.device)
        self._knots = (knots.unsqueeze(0) if knots.ndim == 1 else knots).expand(self.batch_size, -1).contiguous()
        self._degree = int(degree)
        if self._knots.shape[-1] - self._degree - 1 != self.n_control_points:
            raise ValueError(
                f"{self.n_control_points} control points need {self.n_control_points + self._degree + 1} knots, "
                f"got {self._knots.shape[-1]}"
            )

    @property
    def degree(self) -> int:
        """Spline degree p."""
        return self._degree

    @property
    def knots(self) -> torch.Tensor:
        """Knot vector [(B,) m]."""
        return self._batch_output(self._knots)

    @staticmethod
    def bspline_basis(u: torch.Tensor, knots: torch.Tensor, degree: int) -> torch.Tensor:
        """B-spline basis functions by the Cox-de Boor recursion.

        The right end of the domain belongs to the last non-empty knot
        interval, so the curve reaches its last control point at u = t_end.
        Divisions by zero (repeated knots) count as zero.

        Math:
            see the class docstring

        Args:
            u (torch.Tensor): Curve parameters [1 or B, X].
            knots (torch.Tensor): Knot vectors [B, m].
            degree (int): Degree p.

        Returns:
            torch.Tensor: Basis [B, X, m - p - 1].
        """
        t = knots.unsqueeze(1)                                                              # [B, 1, m]
        u_column = u.unsqueeze(-1)                                                          # [1 or B, X, 1]

        # degree 0: 1 on the knot interval that holds u
        basis = ((t[..., :-1] <= u_column) & (u_column < t[..., 1:])).to(u.dtype)          # [B, X, m-1]

        # u at the end of the domain belongs to the last non-empty interval
        nonempty = knots[:, 1:] > knots[:, :-1]                                             # [B, m-1]
        last = (torch.arange(nonempty.shape[-1], device=u.device) * nonempty).argmax(dim=-1)  # [B]
        at_end = u_column >= torch.gather(knots, 1, (last + 1).unsqueeze(-1)).unsqueeze(1)  # [B, X, 1]
        last_interval = torch.nn.functional.one_hot(last, nonempty.shape[-1]).to(u.dtype).unsqueeze(1)
        basis = torch.where(at_end, last_interval, basis)

        # degree 1..p: the recursion, with 0 / 0 = 0 for repeated knots
        for p in range(1, degree + 1):
            left_denominator = t[..., p:-1] - t[..., : -p - 1]                              # t_{i+p} - t_i
            right_denominator = t[..., p + 1:] - t[..., 1:-p]                               # t_{i+p+1} - t_{i+1}
            left_nonzero, right_nonzero = left_denominator > 0, right_denominator > 0
            left = torch.where(
                left_nonzero, (u_column - t[..., : -p - 1]) / torch.where(left_nonzero, left_denominator, 1.0), 0.0
            )
            right = torch.where(
                right_nonzero, (t[..., p + 1:] - u_column) / torch.where(right_nonzero, right_denominator, 1.0), 0.0
            )
            basis = left * basis[..., :-1] + right * basis[..., 1:]
        return basis

    def evaluate_at(self, u: TensorLike) -> torch.Tensor:
        """Evaluate the curve.

        Math:
            B(u) = sum_i N_{i,p}(u) P_i

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: Points [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        basis = self.bspline_basis(self._prepare_input(u), self._knots, self._degree)      # [B, X, n]
        return self._point_output(basis @ self._control_points, u)

    def _derivative_spline(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Knots, control points and degree of the derivative B-spline
        (used by `first_deriv_at` and twice by `second_deriv_at`).

        Math:
            Q_i = p (P_{i+1} - P_i) / (t_{i+p+1} - t_{i+1}),  knots t_1 .. t_{m-1}
        """
        t, p = self._knots, self._degree
        span = (t[:, p + 1:-1] - t[:, 1:-p - 1]).unsqueeze(-1)                              # [B, n-1, 1]
        difference = torch.diff(self._control_points, dim=-2)
        control = torch.where(span > 0, p * difference / torch.where(span > 0, span, 1.0), 0.0)
        return t[:, 1:-1], control, p - 1

    def first_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """First derivative dB/du: a B-spline of degree p - 1.

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: dB/du [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        knots, control, degree = self._derivative_spline()
        basis = self.bspline_basis(self._prepare_input(u), knots, degree)
        return self._point_output(basis @ control, u)

    def second_deriv_at(self, u: TensorLike) -> torch.Tensor:
        """Second derivative d2B/du2: the derivative of the derivative spline.

        Args:
            u (TensorLike): Curve parameter(s) in [0, 1].

        Returns:
            torch.Tensor: d2B/du2 [(B,) X, 2], or [(B,) 2] for scalar ``u``.
        """
        u_prepared = self._prepare_input(u)
        if self._degree < 2:
            return self._point_output(torch.zeros(*u_prepared.shape, 2, dtype=self.dtype, device=self.device), u)
        knots, control, degree = self._derivative_spline()
        knots, control, degree = BSpline2D(knots, control, degree)._derivative_spline()
        basis = self.bspline_basis(u_prepared, knots, degree)
        return self._point_output(basis @ control, u)

    @classmethod
    def fit(
        cls,
        points: TensorLike,
        degree: int = 3,
        smoothing: float = 0.0,
        device: Device = None,
    ) -> "BSpline2D":
        """Interpolating B-spline through points, differentiable.

        The same spline as NumPy's `BSpline2D` (``scipy.interpolate.splprep``
        with s = 0, i.e. FITPACK's interpolation), built as one linear solve,
        so the curve is differentiable with respect to the points:

        1. The curve parameter of each point is its cumulative chord length,
           normalized to [0, 1].
        2. The knots are the end parameters, repeated p + 1 times, and in
           between the parameters of the points without the first and last
           (p + 1) / 2 ("not-a-knot" for a cubic).
        3. The control points solve N(u) P = points: the spline passes through
           every point.

        Math:
            u_i = sum_{j<=i} ||p_j - p_{j-1}|| / sum_j ||p_j - p_{j-1}||
            t = [u_0] * (p+1) + [u_h, ..., u_{m-1-h}] + [u_{m-1}] * (p+1),  h = (p+1)/2
            N(u) P = points

        Args:
            points (TensorLike): Points [N, 2] or [B, N, 2], without repeated
                consecutive points.
            degree (int): Odd spline degree p. Defaults to 3 (cubic).
            smoothing (float): Only 0 (interpolation); a smoothing spline is
                NumPy-only (`numfoil.geometry.spline.BSpline2D`).
            device (torch.device | str, optional): Target device.

        Returns:
            BSpline2D: The interpolating spline, batched like ``points``.
        """
        if smoothing != 0.0:
            raise NotImplementedError("Only interpolation (smoothing=0) in torch; use numfoil.geometry.spline.BSpline2D.")
        if degree % 2 == 0:
            raise NotImplementedError("Only odd degrees (the knot placement of FITPACK's interpolation).")
        points_batched, batched = cls._as_batched_tensor(points, 2, device=device, name="points")  # [B, N, 2]

        # 1. normalized cumulative chord length
        chord = torch.linalg.vector_norm(torch.diff(points_batched, dim=1), dim=-1)     # [B, N-1]
        u = torch.cat([torch.zeros_like(chord[:, :1]), torch.cumsum(chord, dim=-1)], dim=-1)
        u = u / u[:, -1:]                                                                # [B, N]

        # 2. knots: clamped ends, the inner point parameters in between
        half = (degree + 1) // 2
        knots = torch.cat(
            [u[:, :1].expand(-1, degree + 1), u[:, half:-half], u[:, -1:].expand(-1, degree + 1)], dim=-1
        )                                                                                # [B, N + p + 1]

        # 3. control points through every point
        collocation = cls.bspline_basis(u, knots, degree)                               # [B, N, N]
        control = torch.linalg.solve(collocation, points_batched)                       # [B, N, 2]
        return cls(knots if batched else knots[0], control if batched else control[0], degree)

    @classmethod
    def from_numpy(cls, curve, device: Device = None) -> "BSpline2D":
        """Build the torch curve from a NumPy `BSpline2D` (its ``spline``
        tck), or a list of them with knot vectors of equal length as a batch.

        Args:
            curve: A `numfoil.geometry.spline.BSpline2D` or a list of them.
            device (torch.device | str, optional): Target device.

        Returns:
            BSpline2D: The torch curve (float64).
        """
        curves = curve if isinstance(curve, (list, tuple)) else [curve]
        knots, controls, degrees = [], [], set()
        for c in curves:
            t, coefficients, k = c.spline
            knots.append(np.asarray(t, dtype=float))
            controls.append(np.stack([np.asarray(a, dtype=float) for a in coefficients], axis=-1)[: len(t) - k - 1])
            degrees.add(int(k))
        if len(degrees) != 1:
            raise ValueError("All splines of a batch must have the same degree")
        if isinstance(curve, (list, tuple)):
            return cls(torch.as_tensor(np.stack(knots)), torch.as_tensor(np.stack(controls)), degrees.pop(), device=device)
        return cls(torch.as_tensor(knots[0]), torch.as_tensor(controls[0]), degrees.pop(), device=device)


# Former torch names, kept so that existing scripts keep working.
TorchCSTCurve = CSTCurve
TorchPARSECCurve = PARSECCurve
