"""One airfoil structure for every parameterization (numfoil.geometry.airfoil).

Every parameterization (B-spline, CST, Kulfan, Bezier, PARSEC) keeps the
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
    CSTAirfoil,
    KulfanAirfoil,
    PARSECAirfoil,
)
from numfoil.geometry.spline import Bezier, BSpline2D, CSTCurve, KulfanModifiedCST, PARSECCurve
from numfoil.torch.airfoil import TorchPARSECAirfoil
from numfoil.util import cosine_spacing

DATA = os.path.join(os.path.dirname(__file__), "data")
X = cosine_spacing(0, 1, 100)
PARAMETERIZATIONS = [BsplineAirfoil, CSTAirfoil, KulfanAirfoil, BezierAirfoil, PARSECAirfoil]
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
def test_distance_to_is_the_normal_distance(airfoils, cls):
    """Zero for points on the surface curves, the offset for points moved
    along the surface normal (also near the nose, where y at fixed x is not)."""
    airfoil = airfoils[(cls, "naca2412")]
    u = np.linspace(0.002, 0.998, 40)
    on_surface = np.vstack([airfoil.upper_surface.evaluate_at(u), airfoil.lower_surface.evaluate_at(u)])
    assert airfoil.distance_to(on_surface).max() < 2e-7
    for parameter in (0.01, 0.5):
        point = airfoil.upper_surface.evaluate_at(np.array([parameter])).reshape(-1)
        tangent = airfoil.upper_surface.tangent_at(np.array([parameter])).reshape(-1)
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        distance = airfoil.distance_to((point + 1e-3 * normal)[np.newaxis])
        np.testing.assert_allclose(distance, 1e-3, rtol=1e-3)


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


@pytest.mark.parametrize("cls", [CSTAirfoil, KulfanAirfoil, PARSECAirfoil])
@pytest.mark.parametrize("name", FILES)
def test_leading_edge_radius_of_explicit_curves(airfoils, cls, name):
    """NACA 4-digit: r_le = 1.1019 t^2."""
    assert airfoils[(cls, name)].leading_edge_radius == pytest.approx(1.1019 * FILES[name] ** 2, rel=0.12)


def test_explicit_surface_ordinates_are_the_curves_themselves(airfoils):
    airfoil = airfoils[(KulfanAirfoil, "naca2412")]
    assert airfoil.upper_surface_at is airfoil.upper_surface
    np.testing.assert_allclose(airfoil.upper_surface_at(X), airfoil.upper_surface.evaluate_at(X)[:, 1])


def test_kulfan_airfoil_is_a_cst_airfoil_with_a_leading_edge_modification():
    upper, lower = np.array([0.2, 0.25, 0.2, 0.18]), np.array([-0.15, -0.1, -0.05, 0.0])
    cst = CSTAirfoil.from_cst_params(upper, lower, t_te=0.004)
    kulfan = KulfanAirfoil.from_cst_params(upper, lower, t_te=0.004)
    assert issubclass(KulfanAirfoil, CSTAirfoil)
    assert kulfan.upper_surface.leading_edge_weight == 0.0
    np.testing.assert_allclose(kulfan.points, cst.points, atol=1e-15)
    modified = KulfanAirfoil.from_kulfan_params(upper, lower, w_le=0.1, t_te=0.004)
    assert np.abs(modified.points - cst.points).max() > 1e-3


def test_cst_parameter_round_trip():
    airfoil = CSTAirfoil.from_cst_params([0.2, 0.25, 0.2], [-0.15, -0.1, -0.05], t_te=0.003)
    np.testing.assert_allclose(airfoil.parameters, [0.2, 0.25, 0.2, -0.15, -0.1, -0.05, 0.003])
    np.testing.assert_array_equal(CSTAirfoil.from_tensor(airfoil.parameters).points, airfoil.points)
    assert airfoil.upper_surface_at(np.array([1.0]))[0] == pytest.approx(0.0015)


@pytest.mark.parametrize("trailing_edge_solution", ["data", "fit"])
def test_cst_fit_recovers_a_cst_airfoil_with_a_blunt_trailing_edge(trailing_edge_solution):
    reference = CSTAirfoil.from_cst_params([0.2, 0.25, 0.2, 0.18, 0.2], [-0.15, -0.1, -0.05, 0.0, 0.05], t_te=0.004)
    upper = reference.upper_surface.evaluate_at(X)
    lower = reference.lower_surface.evaluate_at(X)
    airfoil = CSTAirfoil.fit(upper, lower, n_coefficients=5, trailing_edge_solution=trailing_edge_solution)
    np.testing.assert_allclose(airfoil.parameters, reference.parameters, atol=1e-10)
    assert type(airfoil.upper_surface) is CSTCurve


def test_cst_curve_trailing_edge_term():
    """y = C S + x dy_te; for a Kulfan curve dy_te = +-t_te/2 with the
    leading-edge modification on top."""
    x = np.linspace(0.01, 0.99, 50)
    closed = CSTCurve([0.2, 0.3, 0.25], trailing_edge_offset=0.0)
    open_ = CSTCurve([0.2, 0.3, 0.25], trailing_edge_offset=0.002)
    np.testing.assert_allclose(open_.ordinate_at(x), closed.ordinate_at(x) + 0.002 * x)
    np.testing.assert_allclose(open_.first_deriv_at(x), closed.first_deriv_at(x) + 0.002)
    np.testing.assert_allclose(open_.second_deriv_at(x), closed.second_deriv_at(x))
    assert open_.ordinate_at(1.0)[0] == pytest.approx(0.002)
    lower = KulfanModifiedCST([-0.2, -0.1, 0.0], leading_edge_weight=0.1, trailing_edge_thickness=0.004, surface_type="lower")
    assert lower.trailing_edge_offset == pytest.approx(-0.002)
    base = CSTCurve([-0.2, -0.1, 0.0])
    np.testing.assert_allclose(lower.ordinate_at(x), base.ordinate_at(x) + 0.1 * x * (1 - x) ** 2.5 - 0.002 * x)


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
    airfoil = BezierAirfoil.fit(upper.evaluate_at(u), lower.evaluate_at(u), smoothing=0.0)
    assert airfoil.lower_surface.control_points[1, 1] == pytest.approx(-0.002)
    np.testing.assert_allclose(airfoil.upper_surface.control_points, upper.control_points, atol=1e-6)


def test_bezier_parameter_at_x_inverts_x_of_u():
    """Also at the vertical tangent of the leading edge (two control points at x = 0)."""
    x_control = np.concatenate([[0.0], cosine_spacing(0, 1, 13)])
    curve = Bezier(np.column_stack([x_control, 0.06 * np.sin(np.pi * np.sqrt(x_control))]))
    x = np.concatenate([[0.0, 1e-6], cosine_spacing(0, 1, 300)[1:]])
    u = curve.parameter_at_x(x)
    np.testing.assert_allclose(curve.evaluate_at(u)[:, 0], x, atol=1e-12)
    assert u[0] == 0.0 and u[-1] == pytest.approx(1.0)


def test_bezier_smoothing_keeps_the_control_points_near_the_surface():
    """Without smoothing, 18 control points per surface reach |y| > 1 on
    naca2412 (thickness 0.12); smoothing 1e-7 keeps them below 0.2 while the
    fit stays close to the data."""
    path = os.path.join(DATA, "naca2412.dat")
    plain = BezierAirfoil.from_file(path, n_control_points=18, smoothing=0.0)
    smooth = BezierAirfoil.from_file(path, n_control_points=18, smoothing=1e-7)
    assert np.abs(plain.control_points[:, 1]).max() > 1.0
    assert np.abs(smooth.control_points[:, 1]).max() < 0.2
    reference = BsplineAirfoil.from_file(path)
    assert np.abs(smooth.upper_surface_at(X) - reference.upper_surface_at(X)).max() < 5e-4
    assert np.abs(smooth.lower_surface_at(X) - reference.lower_surface_at(X)).max() < 5e-4


def test_bezier_free_x_recovers_the_control_points():
    """Started from cosine-spaced x, the fit with free x finds the control
    points of the curve the data lies on; the first two and the last x stay."""
    control_points = np.array([[0, 0], [0, 0.03], [0.05, 0.06], [0.2, 0.08], [0.5, 0.07], [0.8, 0.03], [1.0, 0.001]])
    points = Bezier(control_points).evaluate_at(np.linspace(0, 1, 300))
    start = np.concatenate([[0.0], cosine_spacing(0, 1, 6)])
    fixed = Bezier.fit(points, start, fixed_y={0: 0.0, 6: 0.001})
    free = Bezier.fit(points, start, fixed_y={0: 0.0, 6: 0.001}, free_x=True)
    assert np.abs(fixed.control_points - control_points).max() > 1e-2
    np.testing.assert_allclose(free.control_points, control_points, atol=1e-6)
