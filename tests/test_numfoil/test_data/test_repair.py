import pytest
import numpy as np

from numfoil.data.repair import repair_negative_thickness_points
from numfoil.data.repair import fix_swapped_points, is_selig


def _build_points_from_thickness(x: np.ndarray, thickness: np.ndarray):
    upper = np.stack([x, 0.5 * thickness], axis=-1)
    lower = np.stack([x, -0.5 * thickness], axis=-1)
    return upper, lower


def test_repair_does_not_modify_valid_closed_edges_for_zero_target():
    """A valid closed-edge profile should remain unchanged when no repair is needed.

    If this fails, the repair routine is likely introducing correction even when
    all thickness values already satisfy the target, indicating an overly
    aggressive baseline correction or endpoint handling bug.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.05)
    thickness[0] = 0.0
    thickness[-1] = 0.0
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=0.0,
        weighting="symmetric",
        locality_sigma=0.3,
    )

    repaired_thickness = repaired_upper[:, 1] - repaired_lower[:, 1]
    # Exact match is expected: there was no deficit to fix.
    np.testing.assert_allclose(repaired_thickness, thickness, atol=1e-12)


def test_symmetric_repair_spreads_over_broader_region_for_smoothness():
    """Symmetric mode should distribute correction over many points.

    If this fails low, the correction is too localized (bump-prone). If it
    fails high in future variants, the correction may be spreading too globally.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.03)
    thickness[50] = -0.01
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=0.0,
        weighting="symmetric",
        locality_sigma=0.3,
    )

    delta = (repaired_upper[:, 1] - repaired_lower[:, 1]) - thickness
    changed_points = np.count_nonzero(np.abs(delta) > 1e-8)
    # Wide support helps avoid sharp local kinks.
    assert changed_points >= 40


def test_repair_is_centered_on_near_edge_violation_location():
    """Peak correction should align with the worst-thickness index.

    If this fails, the weighting center is drifting away from the actual
    violation location, which can distort nearby geometry.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.03)
    violation_idx = 3
    thickness[violation_idx] = -0.01
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=0.0,
        weighting="symmetric",
        locality_sigma=0.3,
    )

    delta = (repaired_upper[:, 1] - repaired_lower[:, 1]) - thickness
    peak_idx = int(np.argmax(delta))
    # The largest opening should occur exactly where thickness is minimal.
    assert peak_idx == violation_idx


def test_repair_preserves_endpoint_contact_for_zero_target():
    """Leading-edge value is preserved while interior deficits are repaired.

    If this fails, LE anchoring was broken or interior correction leaked into
    the endpoint.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.03)
    thickness[10] = -0.01
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=0.0,
        weighting="edge_anchored",
        locality_sigma=0.3,
        edge_power=1.0,
    )

    repaired_thickness = repaired_upper[:, 1] - repaired_lower[:, 1]
    # LE is always preserved exactly.
    assert np.isclose(repaired_thickness[0], thickness[0], atol=1e-12)
    assert np.all(repaired_thickness[1:] >= -1e-12)


def test_edge_anchored_keeps_trailing_edge_unchanged():
    """Edge-anchored mode should preserve existing trailing-edge thickness.

    If this fails, TE tapering is not correctly zeroing influence at the
    trailing-edge point.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.03)
    thickness[70] = -0.01
    thickness[-1] = 0.004
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=0.0,
        weighting="edge_anchored",
        locality_sigma=0.3,
        edge_power=1.0,
    )

    repaired_thickness = repaired_upper[:, 1] - repaired_lower[:, 1]
    # TE value is a strict anchor in edge_anchored mode.
    assert np.isclose(repaired_thickness[-1], thickness[-1], atol=1e-12)


def test_repair_meets_minimum_thickness_at_critical_point():
    """Repair must lift the critical point to at least the requested minimum.

    If this fails, the computed correction magnitude is insufficient or numeric
    masking around the critical point is suppressing the applied delta.
    """
    x = np.linspace(0.0, 1.0, 101)
    thickness = np.full_like(x, 0.01)
    thickness[40] = -0.02
    target_min = 0.005
    upper, lower = _build_points_from_thickness(x, thickness)

    repaired_upper, repaired_lower = repair_negative_thickness_points(
        upper,
        lower,
        min_thickness=target_min,
        weighting="symmetric",
        locality_sigma=0.3,
    )

    repaired_thickness = repaired_upper[:, 1] - repaired_lower[:, 1]
    # Core contract: the worst point is repaired up to the target threshold.
    assert repaired_thickness[40] >= (target_min - 1e-12)


def test_is_selig_accepts_valid_selig_ordering():
    x = np.array([1.0, 0.8, 0.4, 0.0, 0.3, 0.7, 1.0])
    y = np.array([0.0, 0.02, 0.04, 0.0, -0.03, -0.01, 0.0])
    points = np.stack([x, y], axis=-1)

    assert is_selig(points)


def test_is_selig_rejects_non_selig_ordering():
    x = np.array([0.0, 0.2, 0.5, 1.0])
    y = np.zeros_like(x)
    points = np.stack([x, y], axis=-1)

    assert not is_selig(points)


def test_is_selig_supports_batched_inputs():
    valid_x = np.array([1.0, 0.7, 0.2, 0.0, 0.6, 1.0])
    invalid_x = np.array([1.0, 0.5, 0.2, 0.0, 0.4, 0.3])
    y = np.zeros_like(valid_x)

    valid = np.stack([valid_x, y], axis=-1)
    invalid = np.stack([invalid_x, y], axis=-1)
    batch = np.stack([valid, invalid], axis=0)

    np.testing.assert_array_equal(is_selig(batch), np.array([True, False]))


def _selig_diamond():
    """Normalized, odd-length, shared-x outline in Selig order."""
    x = np.array([1.0, 0.5, 0.0, 0.5, 1.0])
    y = np.array([0.0, 0.05, 0.0, -0.05, 0.0])
    return np.stack([x, y], axis=-1)


def test_is_selig_requires_the_point_origin_not_any_zero_coordinate():
    """(0, 0.01) and (1, 0) each contain a zero, but (0, 0) is missing."""
    points = np.array([[1.0, 0.0], [0.5, 0.05], [0.0, 0.01], [0.5, -0.05], [1.0, 0.0]])
    with pytest.warns(UserWarning, match=r"\(0, 0\)"):
        assert not is_selig(points)


def test_is_selig_rejects_clockwise_outline():
    """Lower surface first: x order is fine, orientation is not."""
    points = _selig_diamond() * [1.0, -1.0]
    with pytest.warns(UserWarning, match="clockwise"):
        assert not is_selig(points)


def test_is_selig_non_strict_accepts_raw_data_with_equal_x():
    """Raw data: not normalized, blunt nose with two points at the same x."""
    points = np.array(
        [[1.002, 0.001], [0.5, 0.06], [0.01, 0.02], [0.01, -0.01], [0.5, -0.04], [1.002, -0.001]]
    )
    assert is_selig(points, strict=False)
    with pytest.warns(UserWarning, match="not normalized"):
        assert not is_selig(points, strict=True)


def test_fix_swapped_points_swaps_crossed_pair():
    """Surfaces cross near the trailing edge (as in fx63147): at x=0.9 the
    lower point lies above the upper point."""
    x = np.array([1.0, 0.9, 0.5, 0.0, 0.5, 0.9, 1.0])
    y = np.array([0.0, -0.002, 0.06, 0.0, -0.04, 0.002, 0.0])
    fixed = np.asarray(fix_swapped_points(np.stack([x, y], axis=-1)))
    np.testing.assert_array_equal(fixed[:, 0], x)
    np.testing.assert_array_equal(fixed[:, 1], [0.0, 0.002, 0.06, 0.0, -0.04, -0.002, 0.0])


def test_fix_swapped_points_rejects_surfaces_at_different_x():
    points = _selig_diamond()
    points[3, 0] = 0.4
    with pytest.raises(ValueError, match="same x"):
        fix_swapped_points(points)


# --- remove_consecutive_duplicates -----------------------------------------
# Synthetic Selig-ordered airfoils (trailing edge -> upper -> nose -> lower ->
# trailing edge). See docs/airfoil_repair.md, cases A-E.

from numfoil.data.repair import remove_consecutive_duplicates


def _pts(*rows):
    return np.array(rows, dtype=float)


def test_duplicates_leading_edge_fold_keeps_nose():
    """Case A (eh3012): three points at x=0, the middle one is the nose."""
    pts = _pts(
        (1, 0), (0.5, 0.06), (0.01, 0.01),
        (0, 0.001), (0, 0), (0, 0.001),
        (0.01, -0.01), (0.5, -0.04), (1, 0),
    )
    out = remove_consecutive_duplicates(pts)
    assert np.sum(np.isclose(out[:, 0], 0)) == 1
    assert [0.0, 0.0] in out.tolist()
    assert np.all(np.linalg.norm(np.diff(out, axis=0), axis=1) > 0)


def test_duplicates_outer_rule_breaks_leading_edge_fold():
    """Documents the 8f35bc6 regression: keeping the outer point at the nose
    leaves two identical neighbours, which splprep cannot fit."""
    pts = _pts(
        (1, 0), (0.5, 0.06), (0.01, 0.01),
        (0, 0.001), (0, 0), (0, 0.001),
        (0.01, -0.01), (0.5, -0.04), (1, 0),
    )
    out = remove_consecutive_duplicates(pts, keep="outer")
    assert np.any(np.all(np.diff(out, axis=0) == 0, axis=1))


def test_duplicates_blunt_nose_keeps_both_points():
    """Case C (eiffel10): a blunt nose drawn with one point per surface at the
    same x. Both are surface points, so both stay."""
    pts = _pts((1, 0), (0.5, 0.06), (0.02, 0.03), (0, 0.0273), (0, 0),
               (0.02, -0.02), (0.5, -0.04), (1, 0))
    np.testing.assert_array_equal(remove_consecutive_duplicates(pts), pts)


def test_duplicates_blunt_nose_either_side_of_chord_keeps_both():
    """Case C (e297): one point either side of the chord, none at y=0."""
    pts = _pts((1, 0), (0.5, 0.06), (0.01, 0.01), (5e-5, 0.00049), (5e-5, -0.00049),
               (0.01, -0.01), (0.5, -0.04), (1, 0))
    np.testing.assert_array_equal(remove_consecutive_duplicates(pts), pts)


def test_duplicates_exact_duplicate_at_nose():
    """Case B (fxlv152): (0, 0) twice is a duplicate, not a blunt nose."""
    pts = _pts((1, 0), (0.5, 0.06), (0.02, 0.03), (0, 0), (0, 0),
               (0.02, -0.02), (0.5, -0.04), (1, 0))
    out = remove_consecutive_duplicates(pts)
    assert len(out) == len(pts) - 1
    assert np.all(np.linalg.norm(np.diff(out, axis=0), axis=1) > 0)


def test_duplicates_exact_duplicate_mid_chord():
    """Case D (e337, e817): an exact duplicate leaves one copy."""
    pts = _pts((1, 0), (0.5, 0.05), (0.5, 0.05), (0, 0), (0.5, -0.04), (1, 0))
    out = remove_consecutive_duplicates(pts)
    np.testing.assert_array_equal(out, _pts((1, 0), (0.5, 0.05), (0, 0), (0.5, -0.04), (1, 0)))


def test_duplicates_trailing_edge_closure_at_both_ends_is_dropped():
    """Case E: closure point (1, 0) next to an open trailing edge (1, +-t)
    with exactly the same x. The closure goes, the real points stay."""
    pts = _pts((1, 0), (1, 0.002), (0.5, 0.05), (0, 0), (0.5, -0.04), (1, -0.002), (1, 0))
    out = remove_consecutive_duplicates(pts)
    np.testing.assert_array_equal(out[0], [1, 0.002])
    np.testing.assert_array_equal(out[-1], [1, -0.002])
    assert len(out) == len(pts) - 2


def test_duplicates_no_equal_x_is_unchanged():
    pts = _pts((1, 0), (0.99893, 0.0074), (0.5, 0.05), (0, 0), (0.5, -0.04), (0.99893, -0.0069), (1, 0))
    np.testing.assert_array_equal(remove_consecutive_duplicates(pts), pts)


def test_duplicates_rejects_unknown_rule():
    pts = _pts((1, 0), (0, 0), (1, 0))
    with pytest.raises(ValueError):
        remove_consecutive_duplicates(pts, keep="middle")
    with pytest.raises(ValueError):
        remove_consecutive_duplicates(pts, end_keep="middle")


# --- thickness of point sets and correction weights (docs/airfoil_repair.md, case M) ---

import torch  # noqa: E402

from numfoil.data.repair import (  # noqa: E402
    negative_thickness_repair_weights_torch,
    points_thickness,
    repair_negative_thickness_points_torch,
)


def test_points_thickness_interpolates_each_surface_at_all_x():
    # Selig order: TE -> upper -> nose -> lower -> TE, different x per surface
    points = np.array([[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.25, -0.05], [0.75, 0.2], [1.0, 0.0]])
    x, t = points_thickness(points)
    np.testing.assert_allclose(x, [0.0, 0.25, 0.5, 0.75, 1.0])
    # upper at 0.25 is 0.05, at 0.75 is 0.05; lower at 0.5 is 0.075
    np.testing.assert_allclose(t, [0.0, 0.1, 0.025, -0.15, 0.0])


def test_points_thickness_uses_only_the_common_x_range():
    points = np.array([[0.9, 0.02], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1], [1.0, 0.0]])
    x, _ = points_thickness(points)
    assert x.min() == 0.0 and x.max() == 0.9


def test_points_thickness_splits_at_the_nose_despite_a_point_below_zero():
    """An out-of-place upper point near the nose (like goe451) must stay on the
    upper surface: the split is at the smallest x, not at a sign change of y."""
    points = np.array([[1.0, 0.0], [0.05, 0.03], [0.025, -0.001], [0.0, 0.0],
                       [0.025, -0.01], [0.05, -0.015], [1.0, 0.0]])
    x, t = points_thickness(points)
    np.testing.assert_allclose(t[x == 0.025], [0.009])


def test_repair_prints_only_when_verbose(capsys):
    x = torch.linspace(0, 1, 50, dtype=torch.float64)
    thickness = 0.1 * torch.sin(torch.pi * x) - 0.02 * torch.exp(-((x - 0.7) / 0.05) ** 2) * 6
    upper = torch.stack([x, thickness / 2], -1)[None]
    lower = torch.stack([x, -thickness / 2], -1)[None]
    repair_negative_thickness_points_torch(upper, lower)
    assert capsys.readouterr().out == ""
    repair_negative_thickness_points_torch(upper, lower, verbose=True)
    assert "Repairing 1 samples" in capsys.readouterr().out


def test_repair_opens_by_the_weight_field():
    """The correction applied by the point repair is delta * w(x) per surface,
    with w from negative_thickness_repair_weights_torch."""
    x = torch.linspace(0, 1, 101, dtype=torch.float64)
    thickness = 0.1 * torch.sin(torch.pi * x) - 0.12 * torch.exp(-((x - 0.7) / 0.05) ** 2)
    upper = torch.stack([x, thickness / 2], -1)[None]
    lower = torch.stack([x, -thickness / 2], -1)[None]
    new_upper, _ = repair_negative_thickness_points_torch(upper, lower, min_thickness=None)
    t_min, i = thickness.min(), int(thickness.argmin())
    delta = -t_min  # 0.5 * (|t| - t)
    w = negative_thickness_repair_weights_torch(x[None], x[i:i + 1])[0]
    torch.testing.assert_close(new_upper[0, :, 1] - upper[0, :, 1], delta * w)
    assert w[i] == 1.0 and w[0] == 0.0 and w[-1] == 0.0
