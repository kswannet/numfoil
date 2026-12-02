"""End-to-end tests of the airfoil repair + normalization pipeline.

Each data file in ``data/`` is a UIUC airfoil that triggers one of the repair
cases documented in ``docs/airfoil_repair.md``. Expected values were taken
from numfoil 568c9b9, the version the trained models' dataset was built with;
the full 1622-airfoil comparison gives identical surfaces.
"""
import os
import warnings

import numpy as np
import pytest

from numfoil.data import repair
from numfoil.data.normalization import AirfoilNormalizer
from numfoil.geometry.airfoil import AirfoilDataFile, BsplineAirfoil
from numfoil.geometry.geom2d import Point2D
from numfoil.geometry.spline import BSpline2D

DATA = os.path.join(os.path.dirname(__file__), "data")


def _path(name: str) -> str:
    return os.path.join(DATA, f"{name}.dat")


def _load(name: str) -> BSpline2D:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BsplineAirfoil.from_file(_path(name)).surface_curve


@pytest.mark.parametrize(
    "name, n_raw, n_kept, half_gap",
    [
        ("fx69274", 97, 95, 0.007153),           # case 2: closure at both ends removed
        ("bw050209", 47, 45, 0.001),             # case 2
        ("ah81k144wfKlappe", 97, 95, 0.002837),  # case 3: removal loop, 1 point per side
        ("dbln526", 45, 45, 0.0),                # case 3: nudge, closed TE kept
        ("ag04", 180, 180, 0.00067),             # case 1b: shorter end extended
        ("ah93w480b_unaltered", 113, 113, 0.114957),  # case K: control point clamped to x <= 1
    ],
)
def test_trailing_edge_cases(name, n_raw, n_kept, half_gap):
    spline = _load(name)
    cp = np.asarray(spline.control_points)
    assert len(AirfoilDataFile(_path(name)).points) == n_raw
    assert len(spline.points) == n_kept
    assert cp[0, 0] == 1.0 and cp[-1, 0] == 1.0
    np.testing.assert_allclose([cp[0, 1], cp[-1, 1]], [half_gap, -half_gap], atol=1e-6)
    assert np.all(cp[:, 0] <= 1.0)


@pytest.mark.parametrize("name", ["eh3012", "ag10", "eiffel10"])
def test_leading_edge_nose_point_is_kept(name):
    """Cases A and C: the point (0, 0) survives duplicate removal and the
    normalized leading edge sits at the origin."""
    spline = _load(name)
    assert [0.0, 0.0] in np.asarray(spline.points).tolist()
    np.testing.assert_allclose(np.asarray(spline.leading_edge), [0.0, 0.0], atol=1e-6)


def test_blunt_nose_points_are_both_kept():
    """Case C: eiffel10's nose (0, 0.0273), (0, 0) is a blunt nose; both points
    reach the spline and the leading edge lies on the curve between them."""
    spline = _load("eiffel10")
    pts = np.asarray(spline.points).tolist()
    assert [0.0, 0.0273] in pts and [0.0, 0.0] in pts
    assert len(pts) == len(AirfoilDataFile(_path("eiffel10")).points)


def test_long_trailing_edge_extension_warns():
    """Case J: tsagi_r3a's lower surface is extended by 0.9% chord."""
    with pytest.warns(UserWarning, match="Trailing edge: last"):
        BsplineAirfoil.from_file(_path("tsagi_r3a"))


def test_extension_along_backwards_leg_raises():
    """A last control leg pointing back towards the leading edge cannot be
    extended to the trailing edge."""
    pts = np.asarray(AirfoilDataFile(_path("fx69274")).points)[1:-1]
    pts = np.vstack([pts, [0.995, -0.0060]])  # lower surface hooks back
    with pytest.raises(ValueError, match="does not point towards"):
        repair.force_trailing_edge_at_x1(BSpline2D(pts), target="xmax")


def test_overshoot_removal_loop_gives_up(monkeypatch):
    """Case 3 stops after max_removed_per_side removals instead of stripping
    points until splprep fails."""
    def always_overshoots(spline):
        start, end = spline.control_points[0], spline.control_points[-1]
        upper = (start + np.array([0.01, 0.05])).view(Point2D)
        lower = (end + np.array([0.01, -0.2])).view(Point2D)
        return start, end, upper, lower

    monkeypatch.setattr(repair, "trailing_edge_key_locations", always_overshoots)
    spline = BSpline2D(np.asarray(AirfoilDataFile(_path("fx69274")).points))
    with pytest.raises(RuntimeError, match="still overshoots"):
        repair.fix_trailing_edge(spline, max_removed_per_side=3)


def test_step7_clamps_when_ends_already_at_x1():
    """Step 7 used to return before the x <= 1 clamp when both ends were
    already at x=1 (510 UIUC files reach step 7 like that)."""
    spline = BSpline2D(np.asarray(AirfoilDataFile(_path("dbln526")).points))
    cp = np.asarray(spline.control_points).copy()
    cp[0] = cp[-1] = [1.0, 0.0]
    cp[2, 0] = 1.002
    spline.control_points = cp
    out = np.asarray(repair.force_trailing_edge_at_x1(spline, target="1").control_points)
    assert out[2, 0] == repair.CLAMP_X
    assert np.all(out[:, 0] <= 1.0)


def test_normalizer_aliases_point_to_repair_functions():
    assert AirfoilNormalizer.fix_trailing_edge is repair.fix_trailing_edge
    assert AirfoilNormalizer.force_trailing_edge_at_x1 is repair.force_trailing_edge_at_x1
    assert AirfoilNormalizer._get_key_locations is repair.trailing_edge_key_locations


def test_normalize_points_handles_leading_edge_fold():
    """normalize_points now removes duplicates too (it used to fail on eh3012)."""
    pts = np.asarray(AirfoilDataFile(_path("eh3012")).points)
    out = AirfoilNormalizer.normalize_points(pts)
    assert out.shape == pts.shape
