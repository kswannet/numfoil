from __future__ import annotations

from typing import TYPE_CHECKING, Literal
import numpy as np
import warnings

from numfoil.geometry.geom2d import Point2D
from numfoil.geometry.spline import BSpline2D

import scipy.interpolate as si
import scipy.optimize as opt

try:
    import torch
except ImportError:  # pragma: no cover - optional torch dependency
    torch = None

if TYPE_CHECKING:
    import torch as _torch


WeightingMode = Literal["symmetric", "edge_anchored"]


def repair_negative_thickness_points(
    upper_points: np.ndarray,
    lower_points: np.ndarray,
    min_thickness: float = None,
    weighting: WeightingMode = "edge_anchored",
    locality_sigma: float = 0.3,
    edge_power: float = 0.4,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair negative thickness with one centered correction (NumPy).

    This routine finds the minimum-thickness location per sample, computes the
    required opening there, and applies a single smooth correction field across
    chordwise points. Inputs are rank-agnostic over leading dimensions for
    shapes ``[..., N, 2]``.

    Args:
        upper_points (np.ndarray): Upper surface coordinates with shape
            ``[..., N, 2]``.
        lower_points (np.ndarray): Lower surface coordinates with shape
            ``[..., N, 2]`` and identical x-grid as ``upper_points``.
        min_thickness (float): Target minimum thickness. Use ``0.0`` to only
            remove overlap.
        weighting (WeightingMode):
            - ``"symmetric"``: Gaussian decay with mirrored smoothstep taper
                around the critical point.
            - ``"edge_anchored"``: Gaussian field multiplied by two smoothstep
                tapers to preserve both LE and TE.
        locality_sigma (float): Standard deviation of the Gaussian field.
        edge_power (float): Exponent controlling sharpness of the two-sided
            smoothstep taper in anchored modes.
        verbose (bool): Print how many samples were repaired and the range of
            their minimum thickness. Defaults to False.

    Returns:
        tuple[np.ndarray, np.ndarray]: Repaired ``(upper_points, lower_points)``
            with unchanged x-coordinates.

    Notes:
        - All modes use a smooth LE taper so correction influence decays to
            zero at the leading edge.
        - If the minimum-thickness index is at LE or TE and
          ``min_thickness == 0``, no correction is applied.
        - ``edge_anchored`` enforce zero influence at both LE and TE.
    """
    if min_thickness is not None and min_thickness < 0.0:
        raise ValueError("min_thickness must be >= 0.")
    if locality_sigma <= 0.0:
        raise ValueError("locality_sigma must be > 0.")
    if edge_power <= 0.0:
        raise ValueError("edge_power must be > 0.")
    if locality_sigma < 0.15 or locality_sigma > 0.3:
        warnings.warn(
            "Low locality_sigma values (<0.15) may cause overly localized "
            "corrections. High values (>0.3) may affect global geometry."
        )

    # Normalize/validate input geometry.
    upper = np.asarray(upper_points)
    lower = np.asarray(lower_points)
    if upper.shape != lower.shape:
        raise ValueError("upper_points and lower_points must have identical shape.")
    if upper.ndim < 2 or upper.shape[-1] != 2:
        raise ValueError("Expected shape [..., N, 2] for both inputs.")

    dtype = np.result_type(upper.dtype, lower.dtype)
    if not np.issubdtype(dtype, np.floating):
        dtype = np.float32
    upper = upper.astype(dtype, copy=False)
    lower = lower.astype(dtype, copy=False)

    x_upper = upper[..., 0]
    x_lower = lower[..., 0]
    if not np.allclose(x_upper, x_lower, atol=1e-8, rtol=1e-6):
        raise ValueError("upper_points and lower_points must share x-coordinates.")

    # get the leading dimensions and number of points for vectorized operations
    lead_shape = x_upper.shape[:-1]  # [..., N, 2], ... = leading dimensions
    n_points = x_upper.shape[-1]     # [..., N, 2], N = number of points
    n_samples = int(np.prod(lead_shape)) if lead_shape else 1

    # Flatten any leading dimensions to one sample axis for vectorized math.
    x = x_upper.reshape(n_samples, n_points)
    y_u = upper[..., 1].reshape(n_samples, n_points).copy()
    y_l = lower[..., 1].reshape(n_samples, n_points).copy()

    row_idx = np.arange(n_samples)
    eps = np.finfo(dtype).eps

    # Single-pass correction: find worst thickness once, then apply one field.
    thickness = y_u - y_l
    idx_min = np.argmin(thickness, axis=-1)
    t_min = thickness[row_idx, idx_min]
    x0 = x[row_idx, idx_min]

    # Only repair when there is an actual intersection (negative thickness).
    endpoint_contact = (idx_min == 0) | (idx_min == (n_points - 1))
    needs_fix = t_min < (-eps)
    if min_thickness == 0.0:
        needs_fix = needs_fix & (~endpoint_contact)
    elif min_thickness is None:
        min_thickness = np.abs(t_min)

    if verbose:
        print(
            f"Repairing {needs_fix.sum()} samples with min thickness in range [{t_min.min():.4e}, {t_min.max():.4e}]"
            f" Indeces: {np.where(needs_fix)[0].tolist()}"
        )

    # Required symmetric correction at x0.
    delta = 0.5 * np.clip(min_thickness - t_min, a_min=0.0, a_max=None)
    delta = np.where(needs_fix, delta, 0.0)

    # Build chordwise weights with w(x0)=1.
    weights = np.exp(-0.5 * ((x - x0[:, None]) / locality_sigma) ** 2)
    weights /= np.maximum(weights.max(axis=-1, keepdims=True), eps)

    # Left-side smoothstep taper: 0 at LE, 1 at x0.
    left_span = np.maximum(x0, eps)
    r_le = np.clip(x / left_span[:, None], 0.0, 1.0)
    left_taper = r_le**3 * (10.0 + r_le * (-15.0 + 6.0 * r_le))

    right_span = np.maximum(1.0 - x0, eps)

    match weighting:
        case "symmetric":
            # Mirror left-side smoothstep around x0 for symmetric tapering.
            x_mirror = 2.0 * x0[:, None] - x
            r_mirror = np.clip(x_mirror / left_span[:, None], 0.0, 1.0)
            right_mirror_taper = r_mirror**3 * (10.0 + r_mirror * (-15.0 + 6.0 * r_mirror))
            symmetric_taper = np.where(x <= x0[:, None], left_taper, right_mirror_taper)
            weights *= symmetric_taper
        case "edge_anchored":
            # Two-sided smoothstep taper: preserve both LE and TE.
            r_te = np.clip((1.0 - x) / right_span[:, None], 0.0, 1.0)
            right_taper = r_te**3 * (10.0 + r_te * (-15.0 + 6.0 * r_te))
            weights *= (left_taper * right_taper) ** edge_power
            weights[:, -1] = 0.0
        case _:
            raise ValueError(f"Unknown weighting mode: {weighting}")

    weights[:, 0] = 0.0

    # Apply symmetric opening once: upper up, lower down.
    y_u += delta[:, None] * weights
    y_l -= delta[:, None] * weights

    repaired_upper = upper.copy()
    repaired_lower = lower.copy()
    repaired_upper[..., 1] = y_u.reshape(lead_shape + (n_points,))
    repaired_lower[..., 1] = y_l.reshape(lead_shape + (n_points,))
    return repaired_upper, repaired_lower


def repair_negative_thickness_points_torch(
    upper_points: "_torch.Tensor",
    lower_points: "_torch.Tensor",
    min_thickness: float = None,  # 1e-3
    weighting: str = "edge_anchored",
    locality_sigma: float = 0.3,
    edge_power: float = 0.4,  # 0.9
    verbose: bool = False,
) -> tuple["_torch.Tensor", "_torch.Tensor"]:
    """Repair negative thickness with one centered correction (PyTorch).

    Torch counterpart of :func:`repair_negative_thickness_points`, operating on
    tensors shaped ``[..., N, 2]``.

    Args:
        upper_points (_torch.Tensor): Upper surface coordinates with shape
            ``[..., N, 2]``.
        lower_points (_torch.Tensor): Lower surface coordinates with shape
            ``[..., N, 2]`` and identical x-grid as ``upper_points``.
        min_thickness (float): Target minimum thickness. Use ``0.0`` to only
            remove overlap.
            If None, the minimum thickness will be the negative of the overlap.
            For values coming from spline evaluation this makes most sense,
            as the interpolating spline will likely have fit to the wrong points,
            simply inverting the thickness would correct this.
        weighting (str):
            - ``"symmetric"``: Gaussian decay with mirrored smoothstep taper
                around the critical point.
            - ``"edge_anchored"``: Gaussian field multiplied by two smoothstep
                tapers to preserve both LE and TE.
        locality_sigma (float): Standard deviation of the Gaussian field.
        edge_power (float): Exponent controlling sharpness of the two-sided
            smoothstep taper in anchored modes.
        verbose (bool): Print how many samples were repaired and the range of
            their minimum thickness. Defaults to False.

    Returns:
        tuple[_torch.Tensor, _torch.Tensor]: Repaired
            ``(upper_points, lower_points)`` with unchanged x-coordinates.

    Notes:
        - All modes use a smooth LE taper so correction influence decays to
          zero at the leading edge.
        - The correction field is :func:`negative_thickness_repair_weights_torch`.
    """
    if torch is None:
        raise ImportError(
            "PyTorch is not installed. Use repair_negative_thickness_points "
            "for NumPy arrays."
        )

    if min_thickness is not None and min_thickness < 0.0:
        raise ValueError("min_thickness must be >= 0.")
    if edge_power <= 0.0:
        raise ValueError("edge_power must be > 0.")

    # Validate shape and align dtype for stable numerical operations.
    if upper_points.shape != lower_points.shape:
        raise ValueError("upper_points and lower_points must have identical shape.")
    if upper_points.ndim < 2 or upper_points.shape[-1] != 2:
        raise ValueError("Expected shape [..., N, 2] for both inputs.")
    if locality_sigma <= 0.0:
        raise ValueError("locality_sigma must be > 0.")
    if locality_sigma < 0.15 or locality_sigma > 0.3:
        warnings.warn(
            "Low locality_sigma values (<0.15) may cause overly localized "
            "corrections. High values (>0.3) may affect global geometry."
        )

    dtype = torch.promote_types(upper_points.dtype, lower_points.dtype)
    if not torch.is_floating_point(torch.empty((), dtype=dtype)):
        dtype = torch.float32

    upper = upper_points.to(dtype=dtype)
    lower = lower_points.to(dtype=dtype)

    x_upper = upper[..., 0]
    x_lower = lower[..., 0]
    if not torch.allclose(x_upper, x_lower, atol=1e-8, rtol=1e-6):
        raise ValueError("upper_points and lower_points must share x-coordinates.")

    lead_shape = x_upper.shape[:-1]
    n_points = x_upper.shape[-1]
    n_samples = int(np.prod(lead_shape)) if lead_shape else 1

    # Flatten leading dims for vectorized sample-wise updates.
    x = x_upper.reshape(n_samples, n_points)
    y_u = upper[..., 1].reshape(n_samples, n_points).clone()
    y_l = lower[..., 1].reshape(n_samples, n_points).clone()

    row_idx = torch.arange(n_samples, device=x.device)
    eps = torch.finfo(dtype).eps

    # Single-pass correction: find worst thickness once, then apply one field.
    thickness = y_u - y_l
    t_min, idx_min = torch.min(thickness, dim=-1)
    x0 = x[row_idx, idx_min]

    endpoint_contact = (idx_min == 0) | (idx_min == (n_points - 1))
    needs_fix = t_min < (-eps)
    if min_thickness == 0.0:
        needs_fix = needs_fix & (~endpoint_contact)
    elif min_thickness is None:
        min_thickness = torch.abs(t_min)

    if verbose:
        print(
            f"Repairing {needs_fix.sum()} samples with min thickness in range [{t_min.min():.4e}, {t_min.max():.4e}]"
            f" Indeces: {torch.where(needs_fix)[0].tolist()}"
        )

    delta = 0.5 * (min_thickness - t_min).clamp_min(0.0)
    delta = torch.where(needs_fix, delta, torch.zeros_like(delta))

    weights = negative_thickness_repair_weights_torch(x, x0, weighting, locality_sigma, edge_power)

    # Symmetric opening once: upper up, lower down.
    y_u = y_u + delta.unsqueeze(-1) * weights
    y_l = y_l - delta.unsqueeze(-1) * weights

    repaired_upper = upper.clone()
    repaired_lower = lower.clone()
    repaired_upper[..., 1] = y_u.reshape(*lead_shape, n_points)
    repaired_lower[..., 1] = y_l.reshape(*lead_shape, n_points)
    return repaired_upper, repaired_lower


def negative_thickness_repair_weights_torch(
    x: "_torch.Tensor",
    x0: "_torch.Tensor",
    weighting: str = "edge_anchored",
    locality_sigma: float = 0.3,
    edge_power: float = 0.4,
) -> "_torch.Tensor":
    """Chordwise correction field of :func:`repair_negative_thickness_points_torch`.

    The surfaces are opened by ``delta * w(x)`` each. With ``"edge_anchored"``

        w(x) = G(x) * [S(x / x0) * S((1 - x) / (1 - x0))] ** edge_power,

    where G is a Gaussian of width ``locality_sigma`` centred on x0 and scaled
    to a maximum of 1 on the grid, and S(r) = 6 r^5 - 15 r^4 + 10 r^3 is the
    smootherstep (zero slope and curvature at r = 0 and 1). The two tapers
    make the correction vanish at the leading and trailing edge. Near x = 1,
    w decays like (1 - x) ** (3 * edge_power). w is set to 0 at the first and
    last grid point.

    Args:
        x (torch.Tensor): Chordwise grid, shape [S, N].
        x0 (torch.Tensor): Location of the most negative thickness, shape [S].
        weighting (str): ``"edge_anchored"`` or ``"symmetric"`` (see
            :func:`repair_negative_thickness_points_torch`).
        locality_sigma (float): Width of the Gaussian (chord).
        edge_power (float): Exponent of the two tapers.

    Returns:
        torch.Tensor: Weights, shape [S, N].
    """
    eps = torch.finfo(x.dtype).eps

    # Build chordwise weights with w(x0)=1.
    weights = torch.exp(-0.5 * ((x - x0.unsqueeze(-1)) / locality_sigma) ** 2)
    weights = weights / weights.max(dim=-1, keepdim=True).values.clamp_min(eps)

    # Left-side smoothstep taper: 0 at LE, 1 at x0.
    left_span = x0.clamp_min(eps)
    r_le = (x / left_span.unsqueeze(-1)).clamp(0.0, 1.0)
    left_taper = r_le.pow(3) * (10.0 + r_le * (-15.0 + 6.0 * r_le))

    right_span = (1.0 - x0).clamp_min(eps)

    match weighting:
        case "symmetric":
            # Mirror left-side smoothstep around x0 for symmetric tapering.
            x_mirror = 2.0 * x0.unsqueeze(-1) - x
            r_mirror = (x_mirror / left_span.unsqueeze(-1)).clamp(0.0, 1.0)
            right_mirror_taper = r_mirror.pow(3) * (10.0 + r_mirror * (-15.0 + 6.0 * r_mirror))
            symmetric_taper = torch.where(x <= x0.unsqueeze(-1), left_taper, right_mirror_taper)
            weights = weights * symmetric_taper
        case "edge_anchored":
            # Two-sided smoothstep taper: preserve both LE and TE.
            r_te = ((1.0 - x) / right_span.unsqueeze(-1)).clamp(0.0, 1.0)
            right_taper = r_te.pow(3) * (10.0 + r_te * (-15.0 + 6.0 * r_te))
            weights = weights * (left_taper * right_taper).pow(edge_power)
            weights[..., -1] = 0.0  # just in case
        case _:
            raise ValueError(f"Unknown weighting mode: {weighting}")

    weights[..., 0] = 0.0  # just in case
    return weights


def points_thickness(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Thickness of airfoil points, with straight lines between neighbouring points.

    The points are split at the smallest x (the nose point of the data, shared
    by both surfaces). The surfaces of an airfoil file rarely share x, so each
    surface is interpolated linearly at every x of either surface, within the
    x-range both cover. The thickness is negative where a point of one surface
    lies on the wrong side of the line between the neighbouring points of the
    other, i.e. where the points themselves cross. Comparing it with the
    thickness of a spline or fit through the points tells whether a crossing
    is in the data or was introduced by the curve (``docs/airfoil_repair.md``,
    case M).

    The split is at the smallest x rather than at a sign change of y (as in
    :func:`numfoil.util.split_upper_lower`): an out-of-place point near the
    nose (``goe451``) would otherwise move nose points to the wrong surface.

    Args:
        points (np.ndarray): Airfoil points [N, 2] in Selig order (trailing
            edge -> upper surface -> nose -> lower surface -> trailing edge),
            e.g. ``AirfoilNormalizer.normalize_points(AirfoilDataFile(path).points)``.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(x, thickness)``, x increasing.
    """
    points = np.asarray(points, dtype=float)
    i_nose = int(np.argmin(points[:, 0]))
    upper, lower = points[: i_nose + 1], points[i_nose:]
    upper = upper[np.argsort(upper[:, 0], kind="stable")]
    lower = lower[np.argsort(lower[:, 0], kind="stable")]
    x = np.union1d(upper[:, 0], lower[:, 0])
    x = x[(x >= max(upper[0, 0], lower[0, 0])) & (x <= min(upper[-1, 0], lower[-1, 0]))]
    return x, np.interp(x, *upper.T) - np.interp(x, *lower.T)


def is_selig(
    points: np.ndarray,
    strict: bool = True,
    verbose: bool = True,
    atol: float = 1e-8,
) -> np.ndarray | bool:
    """Check that points are in Selig order (TE -> upper -> LE -> lower -> TE).

    Selig order means x decreases from the trailing edge to the leading edge
    along the upper surface, then increases back to the trailing edge along
    the lower surface. Two rules test the order itself and always apply:

    1. x first decreases, then increases, each at least once. Consecutive
       points with equal x (within ``atol``) are allowed anywhere, so raw UIUC
       files with a blunt nose (``eiffel10``), a nose fold (``eh3012``) or a
       repeated point (``e337``) still count as Selig.
    2. The outline runs counter-clockwise, i.e. the upper surface comes first.
       Tested with the signed (shoelace) area, which must not be negative
       beyond ``atol``; a flat outline (area 0) passes. Unlike a pointwise
       "upper above lower" test, this needs no shared x between the surfaces
       and still passes airfoils whose surfaces cross locally.

    With ``strict=True`` the data must also be normalized:

    3. The first and last points are at x=1.
    4. The smallest x is 0.
    5. The point (0, 0) is present.

    The number of points, the position of the leading edge in the array and
    whether both surfaces share x are not part of Selig order and are not
    checked here; :func:`fix_swapped_points` checks the last two itself.

    Args:
        points (np.ndarray): Coordinates with shape ``[..., N, 2]``.
        strict (bool): Also require rules 3-5. Use ``False`` for raw,
            un-normalized data.
        verbose (bool): Warn about each violated rule (for batched input, with
            the number of airfoils that violate it).
        atol (float): Absolute tolerance for equal x, the area and the x=0,
            x=1 and (0, 0) checks.

    Returns:
        np.ndarray | bool: Mask over the leading dimensions. Returns a single
        ``bool`` when ``points`` has shape ``[N, 2]``.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim < 2 or points.shape[-1] != 2:
        raise ValueError("Expected points shape [..., N, 2].")
    if points.shape[-2] < 3:
        raise ValueError("Expected at least 3 coordinate points.")
    x, y = points[..., 0], points[..., 1]

    # Rule 1: ignoring steps smaller than atol, the x steps must all be
    # negative up to some point and all positive after it.
    dx = np.diff(x, axis=-1)
    down, up = dx < -atol, dx > atol
    last_down = dx.shape[-1] - 1 - np.argmax(down[..., ::-1], axis=-1)
    first_up = np.argmax(up, axis=-1)
    ordered = down.any(axis=-1) & up.any(axis=-1) & (last_down < first_up)

    # Rule 2: shoelace area of the closed outline, positive if counter-clockwise.
    x_next, y_next = np.roll(x, -1, axis=-1), np.roll(y, -1, axis=-1)
    area = 0.5 * np.sum(x * y_next - x_next * y, axis=-1)

    rules = [
        (ordered, "x does not decrease from the trailing edge to the leading "
                  "edge and then increase again"),
        (area >= -atol, "the outline runs clockwise (lower surface first)"),
    ]
    if strict:
        rules += [
            ((np.abs(x[..., 0] - 1) <= atol) & (np.abs(x[..., -1] - 1) <= atol),
             "the first and last points are not at x=1 (not normalized)"),
            (np.abs(x.min(axis=-1)) <= atol,
             "the smallest x is not 0 (not normalized)"),
            (np.all(np.abs(points) <= atol, axis=-1).any(axis=-1),
             "there is no leading-edge point (0, 0)"),
        ]

    answer = np.ones(points.shape[:-2], dtype=bool)
    for ok, message in rules:
        answer &= ok
        if verbose and not np.all(ok):
            count = f" ({ok.size - np.count_nonzero(ok)} of {ok.size})" if ok.ndim else ""
            warnings.warn(f"Not Selig{count}: {message}.")
    return bool(answer) if answer.ndim == 0 else answer


def fix_swapped_points(points: np.ndarray) -> Point2D:
    """Swap upper and lower points wherever the lower point lies above the
    upper point at the same x.

    Only works for the layout of :func:`numfoil.util.selig`: an odd number of
    points, the leading edge in the middle and both surfaces at the same x,
    so that the i-th point before the leading edge pairs with the i-th point
    after it.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("Expected points shape [N, 2].")

    if not is_selig(points):
        raise ValueError("Points do not satisfy Selig format requirements.")

    n_points = points.shape[-2]
    upper = points[: n_points // 2 + 1][::-1]
    lower = points[n_points // 2 :]
    if n_points % 2 == 0 or not np.array_equal(upper[:, 0], lower[:, 0]):
        raise ValueError(
            "Expected an odd number of points with the leading edge in the "
            "middle and both surfaces at the same x (see numfoil.util.selig)."
        )

    idxs = np.flatnonzero(upper[:, 1] < lower[:, 1])

    upper_fixed = upper.copy()
    lower_fixed = lower.copy()
    upper_fixed[idxs], lower_fixed[idxs] = lower[idxs], upper[idxs]

    return np.vstack([upper_fixed[::-1], lower_fixed[1:]]).view(Point2D)


def _blunt_nose_run(points: np.ndarray) -> np.ndarray | None:
    """Indices of a blunt nose drawn with one point per surface, or None.

    A blunt nose here means two or more consecutive points that all have the
    smallest x of the airfoil (equal within 1e-8, as in
    :func:`remove_consecutive_duplicates`) and whose y strictly decreases,
    i.e. they run from the upper surface down to the lower surface (Selig
    order) without a point at the nose itself in between. Examples:
    ``eiffel10`` (0, 0.0273), (0, 0); ``e297`` (5e-5, 0.00049),
    (5e-5, -0.00049). A run whose y goes up again is a fold (``eh3012``) and
    an exact duplicate does not decrease (``fxlv152``); neither is returned.
    """
    x = points[:, 0]
    lo = hi = int(np.argmin(x))
    while lo > 0 and np.isclose(x[lo] - x[lo - 1], 0):
        lo -= 1
    while hi < len(x) - 1 and np.isclose(x[hi + 1] - x[hi], 0):
        hi += 1
    if hi == lo or lo == 0 or hi == len(x) - 1:  # no run, or it touches the array ends
        return None
    if not np.all(np.diff(points[lo:hi + 1, 1]) < 0):
        return None
    return np.arange(lo, hi + 1)


def remove_consecutive_duplicates(
    points: Point2D | np.ndarray,
    keep: str = "inner",
    metric: str = "y",
    end_keep: str = "outer",
) -> np.ndarray:
    """Remove one point of every pair of consecutive points with equal x,
    except at a blunt nose.

    This is step 2 of the normalization pipeline (see
    ``AirfoilNormalizer.normalized_bspline`` and ``docs/airfoil_repair.md``).
    It runs on the raw file coordinates (Selig order: trailing edge -> upper
    surface -> nose -> lower surface -> trailing edge), before any spline is
    fitted.

    Why it exists:
        ``scipy.interpolate.splprep`` fails ("Invalid inputs") when two
        consecutive points are identical, and a parametric spline through
        several points stacked at the same x folds back on itself. Both happen
        at the nose of some UIUC files.

    What counts as a pair:
        Only points whose x differs by at most 1e-8 (``np.isclose`` with its
        default tolerance). Points that are merely *close*, such as the
        closure point (1, 0) next to (0.99893, 0.00743) in ``fx69274``, are not
        touched here. Those are handled by :func:`fix_trailing_edge`, which
        detects the spline overshoot they cause.

    Blunt nose, nothing removed:
        28 UIUC files draw the nose with one point per surface at the same,
        smallest x and no point in between: ``eiffel10`` (0, 0.0273), (0, 0);
        ``ag10``; ``e297``, ``e339`` and 24 more with one point either side of
        the chord (see :func:`_blunt_nose_run`). Both points are genuine
        surface points, so both are kept. The spline runs through both and
        rounds off between them; normalization (step 6) then finds the
        leading edge on that curve as the point farthest from the trailing
        edge and moves it to (0, 0). So the missing nose point is supplied by
        the spline, without inserting a data point (inserting it changes the
        result by a median 4e-7 chord, at most 1.6e-3 for ``eiffel10``). Dropping one of the two, as before,
        turned the 0.027-thick blunt nose of ``eiffel10`` into a sharp one
        (1e-2 chord change).

    Which point is removed otherwise (the ``|y|`` of the raw data is used, so
    the chord is assumed to lie roughly along y=0, which holds for the UIUC
    files):

    - Interior pairs (``keep``, default ``"inner"``): keep the point nearer
      the chord. Cases in ``UIUC_airfoils/original``:

      * Nose fold, three points at the same x: ``eh3012`` has (0, 0.00095),
        (0, 0), (0, 0.00095). Keeping the inner point keeps the nose (0, 0);
        keeping the outer one leaves the two identical points (0, 0.00095)
        next to each other and ``splprep`` fails.
      * Exact duplicate at the nose: ``fxlv152`` (0, 0) twice; one copy goes.
      * Exact duplicates or near-identical pairs mid-chord: ``e337``,
        ``e817``, ``wb140``. Both points lie on the same surface here, so a
        pair means a duplicate or a typo, not two surfaces.

    - Pairs that include the first or last point (``end_keep``, default
      ``"outer"``): keep the point farther from the chord. At the trailing
      edge a pair like (1, 0), (1, 0.002) means an open trailing edge
      (1, +-0.002) with a closure point (1, 0) added by hand. Keeping the
      inner point here would keep the artificial closure and delete the real
      trailing-edge point. No file in ``UIUC_airfoils/original`` has such a
      pair (all closures there have x=0.99893 or 0.99999 next to x=1).

    History: numfoil ``568c9b9`` kept the inner point everywhere; ``8f35bc6``
    switched to ``"outer"`` everywhere to handle the trailing-edge pair, which
    broke ``eh3012`` and changed 29 airfoils (28 noses and ``wb140``). The current rules give the
    ``568c9b9`` result for every UIUC file except the 28 blunt noses, which
    are now kept whole. To rebuild the ``568c9b9`` dataset exactly, check out
    that commit.

    Args:
        points (Point2D | np.ndarray): Array of 2D points, shape ``(N, 2)``.
        keep (str): Rule for interior pairs, ``"inner"`` (default) keeps the
            point nearer the chord, ``"outer"`` the one farther from it.
        metric (str): How "near the chord" is measured: ``"y"`` (default)
            uses ``|y|``, ``"norm"`` uses ``sqrt(x^2 + y^2)``.
        end_keep (str): Rule for pairs that include the first or last point,
            same options as ``keep``. Default ``"outer"``.

    Returns:
        np.ndarray: The points with one point of each pair removed.
    """
    for name, value in (("keep", keep), ("end_keep", end_keep)):
        if value not in {"inner", "outer"}:
            raise ValueError(f"Invalid {name!r}: {value!r}. Expected 'inner' or 'outer'.")

    match metric:
        case "y":
            values = np.abs(points[:, 1])
        case "norm":
            values = np.linalg.norm(points, axis=1)
        case _:
            raise ValueError(f"Invalid 'metric': {metric!r}. Expected 'y' or 'norm'.")

    idx = np.where(np.isclose(np.diff(points[:, 0]), 0))[0]  # pairs: points[idx] and points[idx + 1]

    # a blunt nose (one point per surface at the same x) is not a duplicate:
    # leave the pairs inside it alone
    nose = _blunt_nose_run(points)
    if nose is not None:
        idx = idx[~np.isin(idx, nose[:-1])]

    next_is_outer = values[idx + 1] > values[idx]

    # pairs touching the first or last point use ``end_keep``, all others ``keep``
    at_end = (idx == 0) | (idx == len(points) - 2)
    keep_outer = np.where(at_end, end_keep == "outer", keep == "outer")

    # keep inner -> remove the outer point; keep outer -> remove the inner point
    remove_next = np.where(keep_outer, ~next_is_outer, next_is_outer)

    mask = np.ones(len(points), dtype=bool)
    mask[idx + remove_next.astype(int)] = False

    return points[mask]


def remove_overshoots(points: np.ndarray) -> np.ndarray:
    """As used in AirfoilNormalizer.
    Removes points that are outside the range x=[0, 1].

    Not part of ``normalized_bspline`` itself. The ``AirfoilNormalizer`` copy
    is used after it: ``BsplineAirfoil.upper_surface`` / ``.lower_surface``
    sample 100 points per side from the normalized spline and drop those
    outside [0, 1] (the curve can reach slightly past x=0 when the leading
    edge, the point farthest from the trailing edge, is not the point with
    the smallest x), and ``BezierAirfoil`` uses it on its point data.
    """
    return points[(points[:, 0] >= 0) & (points[:, 0] <= 1)]


def fill_data_gaps(points: np.ndarray, gap_threshold: float = 0.15) -> np.ndarray:
    """Fill large x-gaps in airfoil coordinate data with interpolated points.

    This is step 3 of the normalization pipeline (case L in
    ``docs/airfoil_repair.md``).

    Why it exists:
        The interpolating spline of step 4 has nothing to follow across a
        large gap, so it can bulge or flatten there. Some files have whole
        sections missing: ``b707b`` (0.40), ``raf6prop_sm`` (0.44) and, the
        extreme case, ``cap21c``, which has no points between x=0.253 and
        x=0.976 on either surface. 11 UIUC files have a gap > 0.15.

    What it does:
        For every pair of consecutive points more than ``gap_threshold``
        apart in x, insert ``int(gap // 0.11)`` points evenly spaced in x
        (one per ~0.11 of gap) and give them the y of a pchip interpolant
        through the points next to the gap. pchip is monotone between data
        points, so it does not overshoot like a cubic spline would.

    Limitations:
        The filled section is invented (for ``cap21c`` 72% of the chord).
        pchip needs strictly monotone x in the flank points, so a gap whose
        flank reaches around the nose would raise; no UIUC file has one.

    Args:
        points (np.ndarray):
            Airfoil coordinate array with shape [N, 2]
        gap_threshold (float):
            Minimum gap size in x-coordinate to trigger filling (default: 0.15)

    Returns:
        np.ndarray: Points with the gaps filled.
    """
    if len(points) < 4:
        raise ValueError(
            "At least 4 points are required to detect and fill gaps."
        )
        # return points

    # Calculate gaps between consecutive x-coordinates
    x_diffs = np.abs(np.diff(points[:, 0]))
    gap_indices = np.where(x_diffs > gap_threshold)[0]

    if len(gap_indices) == 0:
        return points  # No gaps to fill

    # Work backwards through gaps to avoid index shifting when inserting
    filled_points = points.copy()
    for gap_idx in reversed(gap_indices):
        # number of infill points depends on the gap size
        gap_size = x_diffs[gap_idx]

        # add in one point per ~0.11 gap size
        n_fill = int(gap_size // 0.11)

        # use at least 3 points for the interpolant, more for larger gaps
        n_interp = max(3, int(gap_size // 0.11))

        # Points on either side of the gap
        pt1 = filled_points[gap_idx]
        pt2 = filled_points[gap_idx + 1]
        filler_x = np.linspace(pt1[0], pt2[0], num=n_fill + 2)[1:-1]  # n_fill points strictly inside the gap

        # flank points for the interpolant: n_interp points before the gap
        # (including pt1) and n_interp - 1 after it (including pt2)
        flank_pts = filled_points[
            min(gap_idx, max(0, gap_idx - n_interp + 1)) : min(len(filled_points), gap_idx + n_interp)
        ]
        # pchip needs increasing x: the upper surface runs from the trailing
        # edge to the nose (decreasing x) in Selig order, so flip it
        if np.all(np.diff(flank_pts[:, 0])<0):
            flank_pts = flank_pts[::-1]

        # Create interpolated midpoint
        # mid_x = 0.5 * (pt1[0] + pt2[0])
        # mid_y = 0.5 * (pt1[1] + pt2[1])  # Linear interpolation for y
        # mid_y = float(f_interp(mid_x))  # Use interpolator for y-coordinate
        # midpoint = np.array([mid_x, mid_y])

        # Insert midpoint after the first point of the gap
        # filled_points = np.insert(filled_points, gap_idx + 1, midpoint,
        # axis=0)

        filler_y = si.pchip_interpolate(flank_pts[:, 0], flank_pts[:, 1], filler_x)
        filler_points = np.column_stack((filler_x, filler_y))
        filled_points = np.insert(filled_points, gap_idx + 1, filler_points, axis=0)
    return filled_points

# ---------------------------------------------------------------------------
# Trailing-edge repair (step 5 of AirfoilNormalizer.normalized_bspline)
#
# Moved here from ``AirfoilNormalizer`` (numfoil/data/normalization.py), where
# aliases with the old names remain. See docs/airfoil_repair.md for the full
# workflow, the list of cases and figures.
# ---------------------------------------------------------------------------

# Overshoots smaller than this are fixed by nudging control points instead of
# removing data points (only ``dbln526`` in UIUC_airfoils/original).
NUDGE_MAX_OVERSHOOT = 1e-4
# Interior control points beyond the trailing edge are moved to this distance
# inside it (0.9995 for a trailing edge at x=1, as in the original code).
# Not 0, for the same reason as CLAMP_X below.
NUDGE_INSET = 5e-4
# A trailing-edge extension longer than this fraction of the chord means the
# data near the trailing edge is probably incomplete: warn about it.
# (UIUC_airfoils/original: only tsagi_r3a, 0.9% chord, and ua79sfm_BAD, 0.178 = 22%.)
EXTENSION_WARN_FRACTION = 0.005
# Step 7 moves interior control points beyond x=1 to this x.
# Why not exactly 1.0: if the clamped point is the neighbour of an end control
# point, the last control-polygon leg becomes vertical (dx = 0 up to rounding).
# force_trailing_edge_at_x1 extends the ends along that leg and divides by its
# dx. A vertical leg turns that into a division by rounding noise: the end point
# shoots off vertically and the overlap rule then snaps it onto the other end,
# closing the trailing edge, or the x-target assertion fails. This happens
# whenever the ends have to be moved again later: in the nudge (NUDGE_INSET,
# raw frame, before normalization rotates the ends apart), or when a normalized
# spline is normalized again. Checked on all 1622 UIUC airfoils with the end
# neighbours forced to x=1: re-normalizing closes the trailing edge or fails the
# assertion in 431 files (449 with the direction check in
# _check_trailing_edge_extension, which now raises instead); with 0.9995 no file
# is affected. Any inset well above rounding (1e-16) avoids this; 5e-4 keeps
# the leg's dx comfortably large.
CLAMP_X = 0.9995


def trailing_edge_key_locations(
    spline: BSpline2D,
) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    """Find the spline end points and the most aft point seen from each end.

    The most aft points are found by maximizing x, starting the search at
    u=0 (upper surface, Selig order) and at u=1 (lower surface). If a most
    aft point is not the end point, the spline runs past its end point and
    turns back ("overshoot"). :func:`fix_trailing_edge` uses this to decide
    which repair is needed.

    Formerly ``AirfoilNormalizer._get_key_locations``.

    Args:
        spline (BSpline2D): The spline object representing the airfoil.

    Returns:
        tuple[Point2D, Point2D, Point2D, Point2D]:
            The start and end control points of the spline, and the most
            aft points on the upper and lower surfaces.
    """
    upper_search_result = opt.minimize(
        lambda u: -spline.evaluate_at(u).x,
        0,  # search on upper surface (starting from the start of the spline)
        bounds=[(0, 1)],
        method="SLSQP",  # the default method fails too often
    )
    lower_search_result = opt.minimize(
        lambda u: -spline.evaluate_at(u).x,
        1,  # search on lower surface (starting form the end of the spline)
        bounds=[(0, 1)],
        method="SLSQP",
    )

    if not upper_search_result.success or not lower_search_result.success:
        raise RuntimeError(
            "Failed to find aft most spline points. \n" +
            "Search on upper surface: \n" +
            f"{str(upper_search_result)} \n" +
            "Search on lower surface: \n" +
            f"{str(lower_search_result)}"
        )

    # Verify spline endpoint consistency (control points should match evaluation)
    assert np.allclose(spline.evaluate_at(0), spline.control_points[0], rtol=0), \
        "The first control point does not coincide with u=0."
    assert np.allclose(spline.evaluate_at(1), spline.control_points[-1], rtol=0), \
        "The last control point does not coincide with u=1."

    # extract key points
    spline_start = spline.control_points[0]
    spline_end = spline.control_points[-1]
    upper_aft_pt = spline.evaluate_at(upper_search_result.x[0])
    lower_aft_pt = spline.evaluate_at(lower_search_result.x[0])
    return spline_start, spline_end, upper_aft_pt, lower_aft_pt


def fix_trailing_edge(
    spline: BSpline2D,
    max_removed_per_side: int = 5,
) -> BSpline2D:
    """Repair trailing-edge defects of a raw (not yet normalized) airfoil spline.

    The spline is an *interpolating* cubic spline: it passes through every
    data point. A misplaced or artificial point near the trailing edge
    therefore makes the curve run past the end point and turn back inwards to
    reach it ("overshoot"). Instead of guessing bad points from their
    coordinates, this function looks for that symptom: it finds the most aft
    point seen from each end (:func:`trailing_edge_key_locations`) and
    compares it with the end points.

    Cases (counts for the 1622 files in ``UIUC_airfoils/original``):

    1. No overshoot: the most aft points are the end points.

       a. Both ends at the same x (1531 files): nothing to do.
       b. Ends at different x (87 files, e.g. ``ag04``, ``tsagi_r3a``):
          one surface is missing its last point(s). The shorter end is
          extended by :func:`force_trailing_edge_at_x1` (called at the end).

    2. Symmetric overshoot on both sides and both ends at (1, 0)
       (``fx69274``, ``bw050209``). The data has an open trailing edge at
       (0.99893, +-t) (``bw050209``: (0.99999, +-0.001)) plus an extra point
       (1, 0) at both ends, most likely added by hand to close it. The spline
       overshoots x=1 to pass through both. Fix: drop the first and last
       point. The open trailing edge is restored; normalization later scales
       the chord so that it lies at x=1.

    3. Any other overshoot:

       - Overshoot below ``NUDGE_MAX_OVERSHOOT`` (``dbln526``): nudge the
         interior control points that lie beyond the trailing edge back to
         ``NUDGE_INSET`` inside it. No data points are removed, so a closed
         trailing edge stays closed.
       - Otherwise (``ah81k144wfKlappe``, where only the lower surface
         overshoots): drop the first and last point and refit, repeatedly,
         until the overshoot is gone (1 point per side for
         ``ah81k144wfKlappe``). This also removes points clustered close
         together near the trailing edge, as long as they cause an overshoot.
         Points are removed on both sides even if only one side overshoots,
         which gave cleaner results.

    Steep closures that do not overshoot (17 files, e.g. ``ah79k143``,
    ``kenmar``) are left alone: the spline reaches (1, 0) without turning
    back.

    Formerly ``AirfoilNormalizer.fix_trailing_edge``.

    Args:
        spline (BSpline2D): The raw airfoil spline (Selig order).
        max_removed_per_side (int): Case 3 gives up after removing this many
            points per side and raises. Default 5 (the data needs at most 1).

    Returns:
        BSpline2D: The repaired spline, with both ends moved to the same x
            by :func:`force_trailing_edge_at_x1` (``target="xmax"``).

    Raises:
        RuntimeError: If Case 2 finds an unexpected point layout, or Case 3
            still overshoots after ``max_removed_per_side`` removals.

    Note:
        Use np.isclose to avoid floating point issues.
        This is some janky a** code. It works (for now, I think, hard to
        tell whether there is some other stupid edgecase), but at what cost.
        Set method to slsqp because default one fails too often.
        Edit: it did in fact not work 100% of the time. Tried to fix again.
    """
    # **Core Detection**: Find maximum x-coordinates from both spline ends
    (
        spline_start,
        spline_end,
        upper_aft_pt,
        lower_aft_pt,
    ) = trailing_edge_key_locations(spline)

    # **Case 1: Well-defined or incomplete trailing edge**
    # If the found max x locations coincide with the spline end points, no
    # funky stuff going on, at most the trailing edge is missing data.
    if np.allclose(upper_aft_pt, spline_start, rtol=0) and np.allclose(lower_aft_pt, spline_end, rtol=0):
        # Sub-case 1a: both ends have the same x. All is good in the world, the
        # trailing edge is the midpoint between the start and end points.
        # Sub-case 1b: the ends have different x. The data is incomplete; the
        # shorter side is extended to the larger x by force_trailing_edge_at_x1
        # below (always called before the final return).
        pass

    # **Case 2: Overshoot with symmetric trailing edge**
    # ! this case might be redundant now, already covered in case 3
    # Maximum x-points are found interior to the spline (not at endpoints)
    # but show symmetric geometric properties indicating a well-defined TE
    elif (upper_aft_pt.x > 1.0 and lower_aft_pt.x > 1.0                         # Both sides overshoot x=1
        and np.isclose(upper_aft_pt.x, lower_aft_pt.x, rtol=1e-3, atol=1e-3)    # Approx same x for most aft points
        and np.isclose(upper_aft_pt.y, -lower_aft_pt.y, rtol=1e-3, atol=1e-3)   # Approx symmetric y-coordinates
        and np.allclose(spline_start, spline_end, rtol=1e-4, atol=1e-5)  # Spline Endpoints match
        and np.allclose(spline_start, np.array([1.0, 0.0]), rtol=1e-4, atol=1e-4)  # spline ends at (1,0)
        ):
        # This pattern occurs when the original airfoil had an open trailing
        # edge, (0.99893, y_upper) and (0.99893, y_lower) in fx69274, and a
        # point (1, 0) was added at both ends (suspect manually):
        #     [ [1, 0], [0.99893, y_upper], ..., [0.99893, y_lower], [1, 0] ]
        # The spline travels past x=1 to pass through both, then doubles back
        # to reach (1, 0). The symmetric max points are the overshoot peaks.
        # Example airfoils: fx69274, bw050209.
        #
        # The closure point must be the immediate neighbour of a point at
        # almost the same x (|dx| <~ 0.002); check this before deleting data.
        if np.isclose(spline.points.x[0], spline.points.x[1], rtol=1e-3, atol=1e-3) \
            and np.isclose(spline.points.x[-1], spline.points.x[-2], rtol=1e-3, atol=1e-3):
            # Now get rid of the problematic point that should never have
            # been there in the first place...
            spline = BSpline2D(spline.points[1:-1])
        else:
            raise RuntimeError(
                "Unexpected spline endpoint configuration detected: symmetric "
                "trailing-edge overshoot, but the end points are not next to "
                "points at (almost) the same x."
            )

    # **Case 3: Asymmetric overshoot, or anything else**
    else:
        # This handles:
        # 1. Asymmetric overshoot: one side overshoots (more than the other),
        #    example: ah81k144wfKlappe.
        # 2. Symmetric overshoot that didn't match the tolerances in Case 2.
        #    This step might make the previous case redundant, but oh well,
        #    better safe than sorry.
        # 3. Everything else.
        #
        # Strategy: remove overshooting endpoints until the spline ends at its
        # most aft points.
        # Note: this is a destructive operation and may remove valid data!
        # Initially, only points on the overshooting side were removed, but
        # removing points on both sides yields cleaner results overall.

        # * First try a gentle nudge if the overshoot is small (dbln526).
        # The overshoot is measured from the spline's own trailing edge x (the
        # original code used x=1, which only works for data already scaled to
        # chord 1). Only interior control points are moved: the end control
        # points are the trailing-edge data points themselves.
        x_end = max(spline_start.x, spline_end.x)
        if max(upper_aft_pt.x, lower_aft_pt.x) - x_end < NUDGE_MAX_OVERSHOOT:
            ctrl_pts = spline.control_points.copy()
            beyond_te = ctrl_pts.x - 1e-8 > x_end
            beyond_te[[0, -1]] = False
            ctrl_pts[beyond_te, 0] = x_end - NUDGE_INSET
            spline.control_points = ctrl_pts

        (  # recalculate key locations
            spline_start,
            spline_end,
            upper_aft_pt,
            lower_aft_pt,
        ) = trailing_edge_key_locations(spline)

        # * if not fixed yet, start removing points on both sides
        n_removed = 0
        while not (
            np.allclose(upper_aft_pt, spline_start, rtol=0)
            and np.allclose(lower_aft_pt, spline_end, rtol=0)
        ):
            if n_removed >= max_removed_per_side:
                raise RuntimeError(
                    f"Trailing edge still overshoots after removing "
                    f"{n_removed} points from each end; the data near the "
                    f"trailing edge needs a manual look (plot_te_debug)."
                )
            spline = BSpline2D(spline.points[1:-1])  # rebuild spline
            n_removed += 1
            (
                spline_start,
                spline_end,
                upper_aft_pt,
                lower_aft_pt,
            ) = trailing_edge_key_locations(spline)

    spline = force_trailing_edge_at_x1(spline, target="xmax")
    return spline


def _check_trailing_edge_extension(
    direction: np.ndarray,
    shift_x: float,
    chord: float,
    which: str,
) -> None:
    """Guard the straight-line extension in :func:`force_trailing_edge_at_x1`.

    The end control point is moved along the last control-polygon leg. That
    only makes sense if the leg points towards the trailing edge (positive x
    component). A leg that points vertically or back towards the leading edge
    would divide by ~0 or extend the surface backwards, so raise instead of
    producing a broken shape. Long extensions are allowed but reported, since
    they invent geometry where the data is missing.
    """
    if direction[0] <= 0:
        raise ValueError(
            f"Cannot extend the {which} end of the spline to the trailing "
            f"edge: its last control-polygon leg does not point towards the "
            f"trailing edge (dx = {direction[0]:.3g})."
        )
    if abs(shift_x) > EXTENSION_WARN_FRACTION * chord:
        warnings.warn(
            f"Trailing edge: {which} end of the spline moved by "
            f"{abs(shift_x):.4f} in x ({abs(shift_x) / chord:.1%} of chord) "
            f"along its last control-polygon leg; the data near the trailing "
            f"edge is probably incomplete."
        )


def force_trailing_edge_at_x1(spline: BSpline2D, target: str = "xmax") -> BSpline2D:
    """Move the spline end points to a common trailing-edge x.

    Used twice in the normalization pipeline:

    - ``target="xmax"`` (end of :func:`fix_trailing_edge`, raw data): if the
      two ends have different x (Case 1b, 87 UIUC files, e.g. ``ag04``), the
      shorter end is extended to the larger x. This is a repair of
      incomplete data.
    - ``target="1"`` (last step of ``AirfoilNormalizer.normalize_spline``,
      normalized data): both ends are moved to x=1 exactly, the trailing-edge
      gap is split symmetrically (+-gap/2), and any interior control point
      with x > 1 is moved to x=``CLAMP_X``=0.9995 (1 UIUC file,
      ``ah93w480b_unaltered``: x=1.00107 -> 0.9995). A B-spline lies inside
      the convex hull of its control points, so this guarantees the whole
      curve stays at x <= 1. The clamp is also applied when both ends are
      already at x=1 (the early return below).

    How the extension works: the end control point (which is also the end
    data point) is moved along the line through it and its neighbouring
    control point, i.e. the spline's end tangent, until it reaches the target
    x. If points are clustered close together at the end, this direction
    becomes unreliable; :func:`_check_trailing_edge_extension` raises if it
    points the wrong way and warns about extensions longer than 0.5% chord
    (UIUC: ``tsagi_r3a`` 0.9%, ``ua79sfm_BAD`` 22%).

    Formerly ``AirfoilNormalizer.force_trailing_edge_at_x1``.

    Args:
        spline (BSpline2D): The spline object representing the airfoil.
        target (str): The target x-coordinate for the trailing edge.
            - "xmax" to force the trailing edge at the maximum x found
            - "1" to force trailing edge at x=1.0

    Returns:
        BSpline2D: The adjusted spline with the trailing edge at the target
            x location.
    """
    if not target in ["xmax", "1"]:
        raise ValueError(
            f"Unknown target for trailing edge: {target}. " +
            "Must be either 'xmax' or '1'."
        )
    if not np.allclose(spline.evaluate_at(0), spline.control_points[0], rtol=0):
        raise ValueError(
            f"The first control point, ({spline.control_points[0]}), does not coincide with u=0."
        )
    if not np.allclose(spline.evaluate_at(1), spline.control_points[-1], rtol=0):
        raise ValueError(
            f"The last control point, ({spline.control_points[-1]}) does not coincide with u=1."
        )

    spline_start, spline_end = spline.control_points[0], spline.control_points[-1]

    # can't use match-case because of autoformatter incompatibility
    # change back later, but for now autoformatter is more useful
    if target == "xmax":
        x_trailing_edge = max(spline_start.x, spline_end.x)
    elif target == "1":
        x_trailing_edge = 1.0
    else:
        raise ValueError(
            f"Unknown target for trailing edge: {target}. " +
            "Must be either 'xmax' or '1'."
        )

    # If the spline already ends at the target trailing edge x-coordinate,
    # AND if the first control point is also at that same target (forming
    # nice loop), OR the spline starts in the origin (one side of the
    # airfoil), then the spline is assumed to be already complete.
    if spline_end.x == x_trailing_edge:                                 # last point already at target
        if spline_start.x == x_trailing_edge or spline_start.x == 0.0:  # first point also at target
            # No end point needs to move. With target "1" this happens for
            # 510 UIUC files (mostly closed trailing edges, whose end points
            # land exactly on (1, 0) after normalization). The x <= 1 clamp
            # below must still be applied to them, otherwise the guarantee
            # silently does not hold for a third of the dataset. (None of
            # these 510 files currently has an interior control point beyond
            # x=1, so this does not change any UIUC airfoil.)
            if target == "1":
                beyond = spline.control_points.x > 1.0
                if np.any(beyond):
                    clamped = spline.control_points.copy()
                    clamped[beyond, 0] = CLAMP_X
                    spline.control_points = clamped
            return spline

    # if the spline endpoints dont have matching x-coordinates,
    # the spline is incomplete, and the trailing edge is assumed to be
    # at the maximum x-value found, while the other side is missing data.
    adjusted_control_points = spline.control_points.copy()  # avoid modifying the original control points in place
    chord = np.ptp(adjusted_control_points[:, 0])  # rough chord, only for the size warning

    # check if first control point needs adjustment
    # (if the spline represents either the top or bottom side of an airfoil,
    # the first control point is at the leading edge, and is never adjusted)
    if spline_start.x != x_trailing_edge and spline_start.x != 0.0:
        # move the first control point along direction from point 1 to point
        # 0 to match the target x-coordinate.
        # IMPORTANT!!! on the top side, the curve is defined
        # backwards in selig format (from trailing to leading edge)
        direction = adjusted_control_points[0] - adjusted_control_points[1]             # vector from point 1 to point 0
        shift_x = x_trailing_edge - adjusted_control_points[0].x
        _check_trailing_edge_extension(direction, shift_x, chord, "first (upper)")
        magnitude = shift_x / direction[0]                                              # scaling factor to reach target x
        adjusted_control_points[0] += magnitude * direction

        # if the surfaces overlap after adjustment, meaning the upper point
        # was moved down too much, it is moved back up to match the lower
        # surface, keeping the x-coordinate the same.
        if adjusted_control_points[0].y < adjusted_control_points[-1].y:
            adjusted_control_points[0][1] = adjusted_control_points[-1][1]

    # check if last control point needs adjustment
    if spline_end.x != x_trailing_edge:
        # move the last control point along direction from point -2 to
        # point -1 to match the target x-coordinate.
        direction = adjusted_control_points[-1] - adjusted_control_points[-2]
        shift_x = x_trailing_edge - adjusted_control_points[-1].x
        _check_trailing_edge_extension(direction, shift_x, chord, "last (lower)")
        magnitude = shift_x / direction[0]
        adjusted_control_points[-1] += magnitude * direction

        # if the surfaces overlap after adjustment, the adjusted control
        # point is moved to the trailing edge point.
        if adjusted_control_points[-1].y > adjusted_control_points[0].y:
            adjusted_control_points[-1][1] = adjusted_control_points[0][1]

    # Finally, if the output should be a normalized spline, it is assumed
    # the provided spline was already normalized. Following the potential
    # adjustments above, the trailing edge is forced to be mirrored.
    # This is only done if the target is 1, and if the spline does not
    # start at the leading edge.
    if x_trailing_edge == 1.0 and target == "1" and spline_start.x != 0.0:
        gap = adjusted_control_points[0].y - adjusted_control_points[-1].y
        adjusted_control_points[0][1] = 0.5 * gap
        adjusted_control_points[-1][1] = - 0.5 * gap
        #! if any control points exceed x=1 after adjustment, move them just
        #! inside x=1 (CLAMP_X, not 1.0: see its comment). This is a really
        #! dirty fix, only as last resort.
        # Keeping every control point at x <= 1 keeps the whole curve at
        # x <= 1 (convex hull property of B-splines). The end control points
        # are exactly at x=1 here, so only interior ones can be moved.
        adjusted_control_points[adjusted_control_points.x > 1.0, 0] = CLAMP_X

    spline.control_points = adjusted_control_points

    # verify that the adjustement worked
    assert spline.control_points[-1].x == x_trailing_edge, \
        f"The last control points do not have the required x-coordinate after adjustment:\n" + \
        f"Last: {spline.control_points[-1]} instead of x={x_trailing_edge}."

    if spline_start.x != 0.0:
        assert spline.control_points[0].x == x_trailing_edge, \
            f"The first control point does not have have the required x-coordinate after adjustment:\n" + \
            f"Last: {spline.control_points[0]} instead of x={x_trailing_edge}."
        if target == "1":
            assert spline.control_points[0].y == -spline.control_points[-1].y, \
                "The first and last control points do not have the same y-coordinate after adjustment. "

    # Also verify that the adjusted control points are valid:
    assert np.allclose(spline.evaluate_at(0), spline.control_points[0], rtol=1e-4), \
        "The first control point does not coincide with u=0 after adjustment."
    assert np.allclose(spline.evaluate_at(1), spline.control_points[-1], rtol=1e-4), \
        "The last control point does not coincide with u=1 after adjustment."

    return spline
