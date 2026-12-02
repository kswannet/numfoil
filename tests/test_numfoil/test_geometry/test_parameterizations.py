"""One airfoil structure for every parameterization (numfoil.geometry.airfoil).

Every parameterization (B-spline, Kulfan/CST, Bezier, PARSEC) keeps the
normalized data B-spline as ``surface_curve`` and shares the geometry of
``AirfoilBase``; only the fit and the parameter constructors differ.
"""
import os
import warnings

import numpy as np
import pytest
import torch

from numfoil.geometry.airfoil import (
    BezierAirfoil,
    BsplineAirfoil,
    KulfanAirfoil,
    PARSECAirfoil,
)
from numfoil.geometry.spline import Bezier, BSpline2D, PARSECCurve
from numfoil.torch.airfoil import TorchPARSECAirfoil
from numfoil.util import cosine_spacing

DATA = os.path.join(os.path.dirname(__file__), "data")
X = cosine_spacing(0, 1, 100)
PARAMETERIZATIONS = [BsplineAirfoil, KulfanAirfoil, BezierAirfoil, PARSECAirfoil]
FILES = {"naca2412": 0.12, "naca0018": 0.18}  # name: maximum thickness
PARSEC_PARAMS = dict(
    r_le=0.0155, x_z_u=0.30, y_z_u=0.065, k_z_u=-0.45, x_z_l=0.35, y_z_l=-0.045, k_z_l=0.6,
    y_te=0.0, t_te=0.002, theta_te=-0.05, gamma_te=0.2,
)


@pytest.fixture(scope="module")
def airfoils():
    """Every parameterization fitted to the same files (the Bezier fits take ~1 s each)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            (cls, name): cls.from_file(os.path.join(DATA, f"{name}.dat"))
            for cls in PARAMETERIZATIONS for name in FILES
        }


@pytest.mark.parametrize("cls", PARAMETERIZATIONS)
@pytest.mark.parametrize("name", FILES)
def test_every_parameterization_keeps_the_data_bspline(airfoils, cls, name):
    airfoil = airfoils[(cls, name)]
    reference = airfoils[(BsplineAirfoil, name)]
    assert isinstance(airfoil.surface_curve, BSpline2D)
    np.testing.assert_array_equal(airfoil.surface_curve.control_points, reference.surface_curve.control_points)
    assert airfoil.data_points.shape == (35, 2)
    assert airfoil.name == name


@pytest.mark.parametrize("cls", PARAMETERIZATIONS)
@pytest.mark.parametrize("name", FILES)
def test_fit_is_close_to_the_data_bspline(airfoils, cls, name):
    airfoil = airfoils[(cls, name)]
    reference = airfoils[(BsplineAirfoil, name)]
    deviation = max(
        np.abs(airfoil.upper_surface_at(X) - reference.upper_surface_at(X)).max(),
        np.abs(airfoil.lower_surface_at(X) - reference.lower_surface_at(X)).max(),
    )
    assert deviation < 1e-3


@pytest.mark.parametrize("cls", PARAMETERIZATIONS)
@pytest.mark.parametrize("name", FILES)
def test_shared_geometry_is_consistent(airfoils, cls, name):
    """Crests on their own surface, maximum thickness at (x, t), and a positive
    trailing-edge wedge for a normal airfoil; the same for every parameterization."""
    airfoil = airfoils[(cls, name)]
    x_t, t_max = airfoil.max_thickness
    assert t_max == pytest.approx(FILES[name], abs=2e-3)
    assert 0.25 < x_t < 0.35
    assert airfoil.upper_crest[1] > 0.0
    assert airfoil.lower_crest[1] < 0.0  # was a point on the upper surface
    assert airfoil.upper_crest_curvature < 0.0 < airfoil.lower_crest_curvature
    assert 0.0 < airfoil.trailing_edge_wedge_angle < np.radians(30)
    assert airfoil.points.shape == (199, 2)


@pytest.mark.parametrize("cls", [KulfanAirfoil, PARSECAirfoil])
@pytest.mark.parametrize("name", FILES)
def test_leading_edge_radius_of_explicit_curves(airfoils, cls, name):
    """NACA 4-digit: r_le = 1.1019 t^2."""
    assert airfoils[(cls, name)].leading_edge_radius == pytest.approx(1.1019 * FILES[name] ** 2, rel=0.12)


def test_explicit_surface_ordinates_are_the_curves_themselves(airfoils):
    airfoil = airfoils[(KulfanAirfoil, "naca2412")]
    assert airfoil.upper_surface_at is airfoil.upper_surface
    np.testing.assert_allclose(airfoil.upper_surface_at(X), airfoil.upper_surface.evaluate_at(X)[:, 1])


def test_negative_trailing_edge_wedge_has_negative_wedge_angle():
    """A Kulfan fit with a_u[-1] < a_l[-1] crosses up to the trailing edge
    (docs/airfoil_repair.md, case M); its wedge angle is negative."""
    camber = 0.04 * np.sin(np.pi * X)
    for tail, sign in [(1.1, -1.0), (0.5, 1.0)]:
        thickness = 0.12 * np.sqrt(X) * (1 - X) * (1 - tail * X**6)
        airfoil = KulfanAirfoil.fit(
            np.column_stack([X, camber + thickness / 2]), np.column_stack([X, camber - thickness / 2]),
        )
        assert np.sign(airfoil.trailing_edge_wedge_angle) == sign


def test_parsec_parameter_round_trip():
    airfoil = PARSECAirfoil.from_parsec_params(**PARSEC_PARAMS)
    np.testing.assert_allclose(airfoil.parameters, list(PARSEC_PARAMS.values()), atol=1e-7)


def test_parsec_wedge_angle_is_the_shared_wedge_angle():
    """gamma_te is positive for a normal airfoil, the same definition as
    AirfoilBase.trailing_edge_wedge_angle."""
    airfoil = PARSECAirfoil.from_parsec_params(**PARSEC_PARAMS)
    assert airfoil.parameters[-1] > 0.0
    assert airfoil.trailing_edge_wedge_angle == pytest.approx(airfoil.parameters[-1], abs=1e-6)


def test_parsec_matches_the_torch_implementation():
    numpy_airfoil = PARSECAirfoil.from_parsec_params(**PARSEC_PARAMS)
    # TorchPARSECAirfoil still uses the opposite sign for the wedge angle
    torch_params = dict(PARSEC_PARAMS, gamma_te=-PARSEC_PARAMS["gamma_te"])
    torch_airfoil = TorchPARSECAirfoil.from_parsec_params(
        **{key: torch.tensor([value], dtype=torch.float64) for key, value in torch_params.items()},
        device="cpu",
    )
    y_u, y_l = (y.reshape(-1).double().numpy() for y in torch_airfoil.forward(torch.tensor(X, dtype=torch.float64)))
    # TorchPARSECAirfoil.from_parsec works in float32
    np.testing.assert_allclose(numpy_airfoil.upper_surface_at(X), y_u, atol=5e-6)
    np.testing.assert_allclose(numpy_airfoil.lower_surface_at(X), y_l, atol=5e-6)


def test_parsec_fit_shares_the_leading_edge_radius_and_keeps_the_trailing_edge(airfoils):
    airfoil = airfoils[(PARSECAirfoil, "naca2412")]
    reference = airfoils[(BsplineAirfoil, "naca2412")]
    assert airfoil.upper_surface.leading_edge_radius == pytest.approx(airfoil.lower_surface.leading_edge_radius)
    assert airfoil.upper_surface_at(1.0) == pytest.approx(reference.upper_surface_at(1.0), abs=1e-6)
    assert airfoil.lower_surface_at(1.0) == pytest.approx(reference.lower_surface_at(1.0), abs=1e-6)
    assert airfoil.parameters.shape == (11,)


def test_parsec_curve_derivatives():
    curve = PARSECCurve.from_parameters(0.0155, 0.3, 0.065, -0.45, 0.0005, -0.2, "upper")
    x, h = np.array([0.1, 0.5, 0.9]), 1e-6
    np.testing.assert_allclose(curve.first_deriv_at(x), (curve(x + h) - curve(x - h)) / (2 * h), atol=1e-6)
    np.testing.assert_allclose(
        curve.second_deriv_at(x), (curve(x + 1e-4) - 2 * curve(x) + curve(x - 1e-4)) / 1e-8, atol=1e-4
    )


def test_bezier_control_point_round_trip():
    x = cosine_spacing(0, 1, 8)
    upper = np.column_stack([x, 0.1 * np.sin(np.pi * x) + 0.001 * x])
    lower = np.column_stack([x, -0.05 * np.sin(np.pi * x) - 0.001 * x])
    control_points = np.vstack([upper[::-1], lower[1:]])
    airfoil = BezierAirfoil.from_control_points(control_points)
    np.testing.assert_array_equal(airfoil.upper_surface.control_points, upper)
    np.testing.assert_array_equal(airfoil.lower_surface.control_points, lower)
    np.testing.assert_array_equal(airfoil.control_points, control_points)


def test_high_degree_bezier_derivatives():
    """The hodograph derivatives match finite differences, also at degree 13
    (a 13-point BezierAirfoil side), where FITPACK's derivatives crashed."""
    x = np.linspace(0, 1, 14)
    curve = Bezier(np.column_stack([x, 0.1 * np.sin(np.pi * x)]))
    u, h = np.array([0.2, 0.5, 0.8]), 1e-6
    finite = (curve.evaluate_at(u + h) - curve.evaluate_at(u - h)) / (2 * h)
    np.testing.assert_allclose(curve.first_deriv_at(u), finite, atol=1e-6)
    finite2 = (curve.evaluate_at(u + 1e-4) - 2 * curve.evaluate_at(u) + curve.evaluate_at(u - 1e-4)) / 1e-8
    np.testing.assert_allclose(curve.second_deriv_at(u), finite2, atol=1e-3)


def test_bspline_fit_interpolates_the_points(airfoils):
    reference = airfoils[(KulfanAirfoil, "naca2412")]
    upper = np.column_stack([X, reference.upper_surface_at(X)])
    lower = np.column_stack([X, reference.lower_surface_at(X)])
    airfoil = BsplineAirfoil.fit(upper, lower)
    np.testing.assert_allclose(airfoil.surface_curve.evaluate_at(np.linspace(0, 1, 5))[[0, -1]],
                               [upper[-1], lower[-1]], atol=1e-12)
    np.testing.assert_allclose(airfoil.upper_surface_at(X), upper[:, 1], atol=1e-4)


def test_bezier_fit_recovers_a_bezier_curve():
    """With the control-point x-values given, the least-squares fit of points
    on a Bezier curve returns its control points."""
    control_points = np.array([[0, 0], [0, 0.03], [0.1, 0.06], [0.35, 0.07], [0.7, 0.03], [1.0, 0.001]])
    points = Bezier(control_points).evaluate_at(np.linspace(0, 1, 300))
    curve = Bezier.fit(points, control_points[:, 0], fixed_y={0: 0.0, 5: 0.001})
    np.testing.assert_allclose(curve.control_points, control_points, atol=1e-8)


def test_bezier_surfaces_leave_the_leading_edge_vertically(airfoils):
    airfoil = airfoils[(BezierAirfoil, "naca2412")]
    for curve, sign in [(airfoil.upper_surface, 1.0), (airfoil.lower_surface, -1.0)]:
        np.testing.assert_array_equal(curve.control_points[:2, 0], [0.0, 0.0])
        np.testing.assert_allclose(np.asarray(curve.tangent_at(0.0)).reshape(-1), [0.0, sign], atol=1e-12)


def test_bezier_nose_control_point_stays_on_its_side():
    """Data whose lower surface leaves the leading edge upwards would put the
    lower nose control point above the chord (a cusp); it is held at y = -0.002."""
    x_control = np.concatenate([[0.0], cosine_spacing(0, 1, 13)])
    upper_y = 0.06 * np.sin(np.pi * np.sqrt(x_control))
    upper_y[1] = 0.02  # right side
    upper = Bezier(np.column_stack([x_control, upper_y]))
    lower_y = -0.03 * np.sin(np.pi * np.sqrt(x_control))
    lower_y[1] = 0.003  # wrong side
    lower = Bezier(np.column_stack([x_control, lower_y]))
    u = np.linspace(0, 1, 200)
    airfoil = BezierAirfoil.fit(upper.evaluate_at(u), lower.evaluate_at(u))
    assert airfoil.lower_surface.control_points[1, 1] == pytest.approx(-0.002)
    np.testing.assert_allclose(airfoil.upper_surface.control_points, upper.control_points, atol=1e-6)
