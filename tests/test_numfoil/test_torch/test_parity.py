"""The torch parameterizations agree with the NumPy ones (numfoil.torch).

For every parameterization the torch class of the same name is built from the
NumPy object in float64 and compared method by method:

- tolerance ~1e-12 where both compute the same expression;
- ~1e-6 where NumPy interpolates (the ordinates of parametric surfaces, the
  camber line) or uses an optimizer (crests, maximum thickness and camber).

Also checked: the fits, round trips, the batch rule ("batched in, batched
out"), dtype and device, gradients (gradcheck) and the former torch names.
"""
import os
import warnings

import numpy as np
import pytest
import torch

import numfoil.geometry.airfoil as npa
import numfoil.geometry.spline as nps
import numfoil.torch as nft
from numfoil.util import cosine_spacing

DATA = os.path.join(os.path.dirname(__file__), os.pardir, "test_geometry", "data")
NAMES = ["naca2412", "naca0018", "naca4412"]
CLASSES = ["BsplineAirfoil", "CSTAirfoil", "KulfanAirfoil", "BezierAirfoil", "PARSECAirfoil"]
EXPLICIT = ["CSTAirfoil", "KulfanAirfoil", "PARSECAirfoil"]
X = cosine_spacing(0, 1, 100)
X_INNER = np.linspace(0.01, 0.99, 41)  # away from the nose singularity of y'
EXACT = dict(rtol=1e-10, atol=1e-12)
PARSEC_PARAMS = dict(
    r_le=0.0155, x_z_u=0.30, y_z_u=0.065, k_z_u=-0.45, x_z_l=0.35, y_z_l=-0.045, k_z_l=0.6,
    y_te=0.0, t_te=0.002, theta_te=-0.05, gamma_te=0.2,
)


def as_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value, dtype=float)


def assert_close(torch_value, numpy_value, rtol=1e-10, atol=1e-12):
    np.testing.assert_allclose(as_numpy(torch_value), np.asarray(numpy_value, dtype=float), rtol=rtol, atol=atol)


@pytest.fixture(scope="module")
def numpy_airfoils():
    """Every NumPy parameterization fitted to the same files."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            (cls, name): getattr(npa, cls).from_file(os.path.join(DATA, f"{name}.dat"))
            for cls in CLASSES for name in NAMES
        }


@pytest.fixture(scope="module")
def torch_airfoils(numpy_airfoils):
    return {key: getattr(nft, key[0]).from_numpy(airfoil) for key, airfoil in numpy_airfoils.items()}


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
CURVE_METHODS = {
    "ExplicitCurve": ["ordinate_at", "evaluate_at", "find_u", "tangent_at", "normal_at", "curvature_at", "radius_at",
                      "distance_to"],
    "CSTCurve": ["leading_edge_radius", "trailing_edge_offset", "n_coefficients", "degree", "k", "n", "fitted_points", "binomial_weights",
                 "class_function", "bernstein_basis", "weighted_basis_matrix", "shape_function", "C", "S", "B", "M",
                 "fit", "class_first_derivative", "class_second_derivative", "shape_first_derivative",
                 "shape_second_derivative", "class_first_deriv", "class_second_deriv", "shape_first_deriv",
                 "shape_second_deriv", "dC", "d2C", "dS", "d2S", "first_deriv_at", "second_deriv_at",
                 "first_derivative_at", "second_derivative_at"],
    "KulfanModifiedCST": ["infer_surface_type", "te_sign", "trailing_edge_offset", "parameters", "params",
                          "leading_edge_mod", "trailing_edge_mod", "leading_edge_mod_first_derivative",
                          "leading_edge_mod_second_derivative", "trailing_edge_mod_first_derivative",
                          "trailing_edge_mod_second_derivative", "dLE_mod", "d2LE_mod", "dTE_mod", "d2TE_mod",
                          "consistent_surface_type", "fit"],
    "PARSECCurve": ["from_parameters", "basis", "surface_type", "leading_edge_radius", "crest", "crest_curvature",
                    "parameters"],
    "Bezier": ["leading_edge_radius", "control_points", "degree", "bernstein_basis", "evaluate_at", "first_deriv_at", "second_deriv_at",
               "parameter_at_x", "fit", "tangent_at", "normal_at", "curvature_at", "radius_at", "find_u"],
    "BSpline2D": ["leading_edge_radius", "control_points", "knots", "degree", "n_control_points", "evaluate_at", "first_deriv_at",
                  "second_deriv_at"],
}
AIRFOIL_METHODS = [
    "upper_surface", "lower_surface", "surface", "camber_line", "thickness_distribution", "upper_surface_at",
    "lower_surface_at", "camber_at", "thickness_at", "max_thickness", "max_camber", "area", "leading_edge_radius",
    "upper_crest", "lower_crest", "upper_crest_curvature", "lower_crest_curvature", "trailing_edge",
    "trailing_edge_thickness", "leading_edge", "trailing_edge_upper_vector", "trailing_edge_lower_vector",
    "trailing_edge_vector", "leading_edge_vector", "trailing_edge_wedge_angle", "trailing_edge_angle",
    "leading_edge_angle", "points", "distance_to", "plot", "t_max", "c_max", "r_le", "z_u", "z_l", "k_z_u", "k_z_l",
    "t_te", "trailing_edge_gap",
]


@pytest.mark.parametrize("cls", list(CURVE_METHODS))
def test_curve_names_match_numpy(cls):
    for method in CURVE_METHODS[cls]:
        assert hasattr(getattr(nps, cls), method), f"NumPy {cls} has no {method} (test list outdated)"
        assert hasattr(getattr(nft, cls), method), f"torch {cls} has no {method}"


@pytest.mark.parametrize("cls", CLASSES)
def test_airfoil_names_match_numpy(cls):
    extra = {
        "CSTAirfoil": ["from_tensor", "from_cst_params", "fit", "parameters", "params", "evaluate_at", "coordinates_at"],
        "KulfanAirfoil": ["from_tensor", "from_cst_params", "from_kulfan_params", "from_points", "fit", "parameters"],
        "BezierAirfoil": ["from_control_points", "fit", "control_points"],
        "PARSECAirfoil": ["from_parsec_params", "fit", "parameters", "params"],
        "BsplineAirfoil": [],
    }[cls]
    for method in AIRFOIL_METHODS + extra:
        assert hasattr(getattr(npa, cls), method), f"NumPy {cls} has no {method} (test list outdated)"
        assert hasattr(getattr(nft, cls), method), f"torch {cls} has no {method}"


def test_former_torch_names_are_aliases():
    assert nft.TorchKulfanAirfoil is nft.KulfanAirfoil
    assert nft.TorchPARSECAirfoil is nft.PARSECAirfoil
    assert nft.TorchCSTCurve is nft.CSTCurve
    assert nft.TorchPARSECCurve is nft.PARSECCurve
    for alias in ("forward", "first_derivative_at", "second_derivative_at", "params"):
        assert hasattr(nft.KulfanModifiedCST, alias)
    for alias in ("parsec_params", "from_parsec_tensor", "from_parsec"):
        assert hasattr(nft.PARSECAirfoil, alias)
    for alias in ("x_crest", "y_crest", "yxx_crest", "r_le", "x_z", "y_z", "k_z", "y_te", "dy_te"):
        assert hasattr(nft.PARSECCurve, alias)
    for alias in ("forward", "params", "wiggliness", "num", "shape", "_least_squares_system", "thickness_rows",
                  "wedge_row", "least_squares_without_crossing", "_force_positive_thickness"):
        assert hasattr(nft.KulfanAirfoil, alias)


def test_classes_are_not_modules():
    """Plain classes: the `parameters` property does not clash with nn.Module.parameters()."""
    airfoil = nft.KulfanAirfoil.from_tensor(torch.rand(18))
    assert not isinstance(airfoil, torch.nn.Module)
    assert torch.is_tensor(airfoil.parameters) and torch.is_tensor(airfoil.upper_surface.parameters)


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def explicit_curves(numpy_airfoils):
    curves = []
    for name in NAMES:
        for cls in EXPLICIT:
            airfoil = numpy_airfoils[(cls, name)]
            curves += [airfoil.upper_surface, airfoil.lower_surface]
    curves.append(nps.CSTCurve([0.2, 0.3, 0.1, 0.25], n1=0.5, n2=1.0, trailing_edge_offset=0.003))
    return curves


def test_explicit_curve_evaluation(explicit_curves):
    for curve in explicit_curves:
        torch_curve = getattr(nft, type(curve).__name__).from_numpy(curve)
        for method in ("ordinate_at", "evaluate_at", "first_deriv_at", "second_deriv_at", "tangent_at", "normal_at",
                       "curvature_at", "radius_at", "__call__"):
            assert_close(getattr(torch_curve, method)(torch.as_tensor(X_INNER)), getattr(curve, method)(X_INNER), **EXACT)
        # including the nose and trailing edge for the ordinates
        assert_close(torch_curve.ordinate_at(torch.as_tensor(X)), curve.ordinate_at(X), **EXACT)
        assert_close(torch_curve.normal_at(torch.as_tensor(X_INNER), "inward"), curve.normal_at(X_INNER, "inward"), **EXACT)
        # scalar input keeps NumPy's shapes
        assert torch_curve(0.3).ndim == 0 and torch_curve.tangent_at(0.3).shape == (2,)
        assert torch_curve.ordinate_at(0.3).shape == (1,) and torch_curve.evaluate_at(0.3).shape == (1, 2)


def test_cst_curve_terms(explicit_curves):
    for curve in explicit_curves:
        if not isinstance(curve, nps.CSTCurve):
            continue
        torch_curve = getattr(nft, type(curve).__name__).from_numpy(curve)
        x = torch.as_tensor(X_INNER)
        for method in ("class_function", "bernstein_basis", "weighted_basis_matrix", "shape_function",
                       "class_first_derivative", "class_second_derivative", "shape_first_derivative",
                       "shape_second_derivative"):
            assert_close(getattr(torch_curve, method)(x), getattr(curve, method)(X_INNER), **EXACT)
        assert_close(torch_curve.binomial_weights, curve.binomial_weights, **EXACT)
        assert_close(torch_curve.trailing_edge_offset, curve.trailing_edge_offset, **EXACT)
        if isinstance(curve, nps.KulfanModifiedCST):
            for method in ("leading_edge_mod", "trailing_edge_mod", "leading_edge_mod_first_derivative",
                           "leading_edge_mod_second_derivative", "trailing_edge_mod_first_derivative"):
                assert_close(getattr(torch_curve, method)(x), getattr(curve, method)(X_INNER), **EXACT)
            assert_close(torch_curve.parameters, curve.parameters, **EXACT)
            assert torch_curve.surface_type == curve.surface_type and torch_curve.te_sign == curve.te_sign
            assert torch_curve.consistent_surface_type() == curve.consistent_surface_type()


def test_autograd_mode_matches_analytic(explicit_curves):
    for curve in explicit_curves:
        torch_curve = getattr(nft, type(curve).__name__).from_numpy(curve)
        x = torch.as_tensor(X_INNER)
        for method in ("first_deriv_at", "second_deriv_at", "curvature_at"):
            assert_close(getattr(torch_curve, method)(x, mode="autograd"), getattr(torch_curve, method)(x), rtol=1e-9)


def test_parsec_curve_parameters(numpy_airfoils):
    for name in NAMES:
        for side in ("upper_surface", "lower_surface"):
            curve = getattr(numpy_airfoils[("PARSECAirfoil", name)], side)
            torch_curve = nft.PARSECCurve.from_numpy(curve)
            assert torch_curve.surface_type == curve.surface_type
            assert_close(torch_curve.leading_edge_radius, curve.leading_edge_radius, **EXACT)
            # NumPy's bounded scalar search stops at xatol 1e-10
            assert_close(torch_curve.crest, curve.crest[0], rtol=0, atol=1e-8)
            assert_close(torch_curve.parameters, curve.parameters, rtol=1e-7, atol=1e-8)
            # from_parameters reproduces the coefficients
            rebuilt = nft.PARSECCurve.from_parameters(*torch_curve.parameters, surface_type=curve.surface_type)
            assert_close(rebuilt.coefficients, curve.coefficients, rtol=1e-8, atol=1e-10)


@pytest.fixture(scope="module")
def parametric_curves(numpy_airfoils):
    curves = []
    for name in NAMES:
        for cls in ("BezierAirfoil", "BsplineAirfoil"):
            airfoil = numpy_airfoils[(cls, name)]
            curves += [airfoil.upper_surface, airfoil.lower_surface]
    return curves


def test_parametric_curve_evaluation(parametric_curves):
    u = np.linspace(0.0, 1.0, 57)
    for curve in parametric_curves:
        torch_curve = getattr(nft, type(curve).__name__).from_numpy(curve)
        for method in ("evaluate_at", "first_deriv_at", "second_deriv_at", "tangent_at", "normal_at", "curvature_at"):
            numpy_value = np.asarray(getattr(curve, method)(u))
            assert_close(getattr(torch_curve, method)(torch.as_tensor(u)), numpy_value,
                         rtol=1e-9, atol=1e-9 * max(1.0, np.abs(numpy_value).max()))
        assert torch_curve.evaluate_at(0.5).shape == (2,)


def test_bezier_parameter_at_x(parametric_curves):
    for curve in parametric_curves:
        if isinstance(curve, nps.Bezier):
            torch_curve = nft.Bezier.from_numpy(curve)
            assert_close(torch_curve.parameter_at_x(torch.as_tensor(X)), curve.parameter_at_x(X), rtol=0, atol=1e-10)


# --------------------------------------------------------------------------- #
# Airfoil geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("name", NAMES)
def test_airfoil_geometry(numpy_airfoils, torch_airfoils, cls, name):
    numpy_airfoil, torch_airfoil = numpy_airfoils[(cls, name)], torch_airfoils[(cls, name)]
    explicit = cls in EXPLICIT
    # NumPy interpolates parametric surfaces (PCHIP, 200 points) and the camber (B-spline)
    surface = EXACT if explicit else dict(rtol=0, atol=1e-5)
    x = torch.as_tensor(X)
    assert_close(torch_airfoil.upper_surface_at(x), numpy_airfoil.upper_surface_at(X), **surface)
    assert_close(torch_airfoil.lower_surface_at(x), numpy_airfoil.lower_surface_at(X), **surface)
    assert_close(torch_airfoil.thickness_at(x), numpy_airfoil.thickness_at(X), **surface)
    assert_close(torch_airfoil.camber_at(x), numpy_airfoil.camber_at(X), rtol=0, atol=1e-5)
    assert_close(torch_airfoil.points, numpy_airfoil.points, **surface)
    assert_close(torch_airfoil.area, numpy_airfoil.area, rtol=1e-6 if not explicit else 1e-10)
    assert_close(torch_airfoil.trailing_edge_thickness, numpy_airfoil.trailing_edge_thickness, rtol=0, atol=1e-9)
    assert_close(torch_airfoil.trailing_edge, numpy_airfoil.trailing_edge, rtol=0, atol=1e-9)
    # maxima: NumPy's scipy.optimize stops up to ~1e-3 from the maximum (a value
    # error of ~1e-6), torch refines to machine precision
    for prop in ("upper_crest", "lower_crest", "max_thickness", "max_camber"):
        torch_point, numpy_point = as_numpy(getattr(torch_airfoil, prop)), np.ravel(getattr(numpy_airfoil, prop))
        assert abs(torch_point[1] - numpy_point[1]) < 5e-6, prop
        if prop.endswith("crest"):  # NumPy maximizes the surface itself (not a spline through samples)
            assert abs(torch_point[1]) >= abs(numpy_point[1]) - 1e-12, prop
        if abs(torch_point[1]) > 1e-4:  # the location of zero camber is ill-defined
            assert abs(torch_point[0] - numpy_point[0]) < 2e-3, prop
    for prop in ("upper_crest_curvature", "lower_crest_curvature"):  # at the respective crest locations
        assert_close(getattr(torch_airfoil, prop), getattr(numpy_airfoil, prop), rtol=1e-3, atol=1e-4)
    assert_close(torch_airfoil.leading_edge_radius, numpy_airfoil.leading_edge_radius, rtol=1e-9)
    for prop in ("trailing_edge_upper_vector", "trailing_edge_lower_vector", "trailing_edge_wedge_angle"):
        assert_close(getattr(torch_airfoil, prop), getattr(numpy_airfoil, prop), rtol=0, atol=1e-6)
    # NumPy takes the end tangents of its camber spline through 200 samples
    assert_close(torch_airfoil.trailing_edge_angle, numpy_airfoil.trailing_edge_angle, rtol=0, atol=1e-4)
    # The camber slope at a round nose is singular (sqrt(x) term) unless both
    # surfaces have the same nose term, so the leading-edge angle depends on its
    # approximation: torch takes the first sample interval, NumPy its spline's
    # end tangent (up to 0.3 rad apart). Only the sign is compared.
    assert np.sign(as_numpy(torch_airfoil.leading_edge_angle).round(8)) == np.sign(round(numpy_airfoil.leading_edge_angle, 8))
    points = numpy_airfoil.data_points
    assert_close(torch_airfoil.distance_to(torch.as_tensor(points)), numpy_airfoil.distance_to(points), rtol=0, atol=1e-8)


@pytest.mark.parametrize("cls", ["CSTAirfoil", "KulfanAirfoil", "PARSECAirfoil", "BezierAirfoil"])
def test_parameters_and_round_trip(numpy_airfoils, torch_airfoils, cls):
    for name in NAMES:
        numpy_airfoil, torch_airfoil = numpy_airfoils[(cls, name)], torch_airfoils[(cls, name)]
        if cls == "BezierAirfoil":
            assert_close(torch_airfoil.control_points, numpy_airfoil.control_points, **EXACT)
            rebuilt = nft.BezierAirfoil.from_control_points(torch_airfoil.control_points)
            assert_close(rebuilt.control_points, numpy_airfoil.control_points, **EXACT)
        elif cls == "PARSECAirfoil":
            assert_close(torch_airfoil.parameters, numpy_airfoil.parameters, rtol=1e-6, atol=1e-8)
        else:
            assert_close(torch_airfoil.parameters, numpy_airfoil.parameters, **EXACT)
            rebuilt = getattr(nft, cls).from_tensor(torch_airfoil.parameters)
            assert_close(rebuilt.points, numpy_airfoil.points, **EXACT)
        back = torch_airfoil.to_numpy()
        assert type(back) is type(numpy_airfoil)
        np.testing.assert_allclose(back.points, numpy_airfoil.points, rtol=1e-10, atol=1e-12)


def test_parsec_from_parameters_matches_numpy():
    numpy_airfoil = npa.PARSECAirfoil.from_parsec_params(**PARSEC_PARAMS)
    torch_airfoil = nft.PARSECAirfoil.from_parsec_params(**{k: torch.tensor(v, dtype=torch.float64) for k, v in PARSEC_PARAMS.items()})
    assert_close(torch_airfoil.upper_surface.coefficients, numpy_airfoil.upper_surface.coefficients, **EXACT)
    assert_close(torch_airfoil.lower_surface.coefficients, numpy_airfoil.lower_surface.coefficients, **EXACT)
    # the 11 parameters come back, gamma_te with the NumPy sign
    assert_close(torch_airfoil.parameters, list(PARSEC_PARAMS.values()), rtol=1e-7, atol=1e-8)
    assert_close(torch_airfoil.trailing_edge_wedge_angle, PARSEC_PARAMS["gamma_te"], rtol=0, atol=1e-6)
    # degrees and the 11-entry tensor give the same airfoil
    degrees = dict(PARSEC_PARAMS, theta_te=np.degrees(PARSEC_PARAMS["theta_te"]), gamma_te=np.degrees(PARSEC_PARAMS["gamma_te"]))
    in_degrees = nft.PARSECAirfoil.from_parsec_params(**{k: torch.tensor(v, dtype=torch.float64) for k, v in degrees.items()},
                                                      angles_in_degrees=True)
    from_tensor = nft.PARSECAirfoil.from_parsec_tensor(torch.tensor(list(PARSEC_PARAMS.values()), dtype=torch.float64))
    for other in (in_degrees, from_tensor):
        assert_close(other.points, torch_airfoil.points, **EXACT)


# --------------------------------------------------------------------------- #
# Leading-edge radius
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", EXPLICIT)
def test_leading_edge_radius_of_round_explicit_noses(numpy_airfoils, torch_airfoils, cls):
    """r = a^2 / 2 per surface (a: the coefficient of sqrt(x)), the limit of the
    curvature formula; the airfoil value is the harmonic mean of both sides."""
    for name in NAMES:
        numpy_airfoil, torch_airfoil = numpy_airfoils[(cls, name)], torch_airfoils[(cls, name)]
        radii = []
        for side in ("upper_surface", "lower_surface"):
            curve = getattr(numpy_airfoil, side)
            radius = curve.leading_edge_radius
            assert radius == pytest.approx(0.5 * curve.coefficients[0] ** 2, rel=1e-14)
            # the curvature formula converges to it like sqrt(x): ~1e-6 at x = 1e-12
            assert 1.0 / abs(curve.curvature_at(1e-12)[0]) == pytest.approx(radius, rel=2e-5)
            assert_close(getattr(torch_airfoil, side).leading_edge_radius, radius, **EXACT)
            radii.append(radius)
        harmonic = 2.0 * radii[0] * radii[1] / (radii[0] + radii[1])
        assert numpy_airfoil.leading_edge_radius == pytest.approx(harmonic, rel=1e-14)
        assert_close(torch_airfoil.leading_edge_radius, harmonic, **EXACT)
        # float32: only the rounding of the coefficients (formerly ~9e-4 off)
        radius_32 = torch_airfoil.to(dtype=torch.float32).leading_edge_radius.item()
        assert radius_32 == pytest.approx(harmonic, rel=1e-6)


def test_leading_edge_radius_of_parsec_is_its_parameter():
    numpy_airfoil = npa.PARSECAirfoil.from_parsec_params(**PARSEC_PARAMS)
    torch_airfoil = nft.PARSECAirfoil.from_parsec_params(**{k: torch.tensor(v, dtype=torch.float64) for k, v in PARSEC_PARAMS.items()})
    assert numpy_airfoil.leading_edge_radius == pytest.approx(PARSEC_PARAMS["r_le"], rel=1e-14)
    assert torch_airfoil.leading_edge_radius.item() == pytest.approx(PARSEC_PARAMS["r_le"], rel=1e-14)


def test_leading_edge_radius_of_bezier_noses(numpy_airfoils, torch_airfoils):
    """A Bezier nose P0 = (0, 0), P1 = (0, h), P2 = (x2, y2) of degree n has
    curvature (n - 1)/n |(P1 - P0) x (P2 - P1)| / |P1 - P0|^3 at u = 0."""
    for name in NAMES:
        numpy_airfoil = numpy_airfoils[("BezierAirfoil", name)]
        for side in ("upper_surface", "lower_surface"):
            curve = getattr(numpy_airfoil, side)
            P, n = np.asarray(curve.control_points), curve.degree
            h, x2 = abs(P[1, 1]), P[2, 0]
            expected = n / (n - 1) * h**2 / x2
            assert curve.leading_edge_radius == pytest.approx(expected, rel=1e-12)
            torch_curve = getattr(torch_airfoils[("BezierAirfoil", name)], side)
            assert torch_curve.leading_edge_radius.item() == pytest.approx(expected, rel=1e-12)


def test_kulfan_surfaces_must_share_the_modifiers():
    upper = nft.KulfanModifiedCST(torch.tensor([0.2, 0.1, 0.1]), leading_edge_weight=0.1, trailing_edge_thickness=0.002)
    for w_le, t_te in ((0.2, 0.002), (0.1, 0.004)):
        lower = nft.KulfanModifiedCST(torch.tensor([-0.2, -0.1, -0.1]), leading_edge_weight=w_le, trailing_edge_thickness=t_te)
        with pytest.raises(ValueError, match="must share"):
            nft.KulfanAirfoil(upper, lower)


# --------------------------------------------------------------------------- #
# Thickness and camber curves
# --------------------------------------------------------------------------- #
CURVE_TYPES = {  # the exact thickness/camber curve of each class (the fallback for B-spline)
    "CSTAirfoil": ("CSTCurve", "CSTCurve"),
    "KulfanAirfoil": ("CSTCurve", "KulfanModifiedCST"),
    "PARSECAirfoil": ("PARSECCurve", "PARSECCurve"),
    "BezierAirfoil": ("Bezier", "Bezier"),
    "BsplineAirfoil": ("BSpline2D", "BSpline2D"),
}


@pytest.mark.parametrize("cls", CLASSES)
def test_thickness_and_camber_curves(numpy_airfoils, torch_airfoils, cls):
    """Exact curves of the airfoil's own family (B-spline: the interpolating
    B-spline through 200 samples), in NumPy and torch."""
    for name in NAMES:
        numpy_airfoil, torch_airfoil = numpy_airfoils[(cls, name)], torch_airfoils[(cls, name)]
        curves = {
            "numpy": (numpy_airfoil.thickness_distribution, numpy_airfoil.camber_line),
            "torch": (torch_airfoil.thickness_distribution, torch_airfoil.camber_line),
        }
        for thickness, camber in curves.values():
            assert (type(thickness).__name__, type(camber).__name__) == CURVE_TYPES[cls]
        thickness, camber = curves["torch"]
        if cls == "BsplineAirfoil":  # interpolation through samples
            u = torch.linspace(0, 1, 501, dtype=torch.float64)
            points = thickness.evaluate_at(u)
            assert_close(points[:, 1], torch_airfoil.thickness_at(points[:, 0]), rtol=0, atol=2e-5)
            # NumPy samples the surfaces by interpolation (PCHIP), torch exactly: ~1e-6 apart
            # (BSpline2D.fit itself equals splprep: test_bspline_fit_matches_splprep...)
            numpy_points = np.asarray(numpy_airfoil.thickness_distribution.evaluate_at(u.numpy()))
            assert_close(points, numpy_points, rtol=0, atol=1e-5)
        elif cls == "BezierAirfoil":  # same curve parameter on both surfaces
            u = torch.linspace(0, 1, 501, dtype=torch.float64)
            upper, lower = torch_airfoil.upper_surface.evaluate_at(u), torch_airfoil.lower_surface.evaluate_at(u)
            assert_close(thickness.evaluate_at(u)[:, 1], upper[:, 1] - lower[:, 1], **EXACT)
            assert_close(camber.evaluate_at(u)[:, 1], (upper[:, 1] + lower[:, 1]) / 2, **EXACT)
            assert_close(thickness.evaluate_at(u)[:, 0], upper[:, 0], **EXACT)
        else:  # explicit: equal to y_u -+ y_l at every x
            x = torch.as_tensor(X_INNER)
            assert_close(thickness.ordinate_at(x), torch_airfoil.thickness_at(x), **EXACT)
            assert_close(camber.ordinate_at(x), torch_airfoil.camber_at(x), **EXACT)
            numpy_thickness, numpy_camber = curves["numpy"]
            assert_close(thickness.ordinate_at(x), numpy_thickness.ordinate_at(X_INNER), **EXACT)
            assert_close(camber.ordinate_at(x), numpy_camber.ordinate_at(X_INNER), **EXACT)
        # the maxima come from these curves; for explicit curves the value is exact:
        # at least the largest value on a fine grid, and within its spacing
        if cls in EXPLICIT:
            grid_max = torch_airfoil.thickness_at(torch.linspace(0.2, 0.4, 20001, dtype=torch.float64)).max().item()
            t_max = torch_airfoil.max_thickness[1].item()
            assert grid_max - 1e-15 <= t_max <= grid_max + 1e-10


def test_free_x_bezier_uses_the_fallback():
    """With free control-point x the surfaces' x differ: no exact Bezier thickness."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        numpy_airfoil = npa.BezierAirfoil.from_file(os.path.join(DATA, "naca4412.dat"), n_control_points=6, free_x=True)
    torch_airfoil = nft.BezierAirfoil.from_numpy(numpy_airfoil)
    for airfoil in (numpy_airfoil, torch_airfoil):
        assert type(airfoil.thickness_distribution).__name__ == "BSpline2D"
        assert type(airfoil.camber_line).__name__ == "BSpline2D"
    x = torch.as_tensor(X_INNER)
    u = torch.linspace(0, 1, 501, dtype=torch.float64)
    points = torch_airfoil.thickness_distribution.evaluate_at(u)
    assert_close(points[:, 1], torch_airfoil.thickness_at(points[:, 0]), rtol=0, atol=2e-5)
    del x


def test_symmetric_kulfan_camber_line():
    """a_u = -a_l: the camber coefficients are zero (no nose term), which fits either surface type."""
    a = np.array([0.17, 0.15, 0.16, 0.14, 0.15, 0.14, 0.13, 0.12])
    numpy_airfoil = npa.KulfanAirfoil.from_kulfan_params(a, -a, w_le=0.0, t_te=0.002)
    assert np.all(numpy_airfoil.camber_line.ordinate_at(X) == 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning either
        torch_airfoil = nft.KulfanAirfoil.from_kulfan_params(torch.as_tensor(a), torch.as_tensor(-a), t_te=0.002)
        assert torch.all(torch_airfoil.camber_line.ordinate_at(torch.as_tensor(X)) == 0.0)


def test_bspline_fit_matches_splprep_and_is_differentiable():
    x = cosine_spacing(0, 1, 60)
    points = np.column_stack([x, 0.12 * np.sqrt(x) * (1 - x) * (1 + 0.3 * x)])
    reference = nps.BSpline2D(points)
    fitted = nft.BSpline2D.fit(torch.as_tensor(points))
    assert_close(fitted.knots, reference.spline[0], rtol=0, atol=1e-15)
    u = np.linspace(0, 1, 301)
    assert_close(fitted.evaluate_at(torch.as_tensor(u)), np.asarray(reference.evaluate_at(u)), rtol=0, atol=1e-13)
    sparse = torch.as_tensor(points[::6]).clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda p: nft.BSpline2D.fit(p).evaluate_at(torch.linspace(0, 1, 7, dtype=torch.float64)), (sparse,))


# --------------------------------------------------------------------------- #
# Fits
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def samples(numpy_airfoils):
    """The fit input of from_coordinate_array: 100 cosine-spaced samples of the
    data B-spline per surface, rounded to 1e-6."""
    out = {}
    for name in NAMES:
        bspline = numpy_airfoils[("BsplineAirfoil", name)]
        out[name] = (
            np.column_stack([X, bspline.upper_surface_at(X)]).round(6),
            np.column_stack([X, bspline.lower_surface_at(X)]).round(6),
        )
    return out


@pytest.mark.parametrize("cls,kwargs,tolerance", [
    ("CSTAirfoil", {}, EXACT),
    ("CSTAirfoil", {"trailing_edge_solution": "fit"}, EXACT),
    # NumPy clips x to [eps, 1 - eps] in the Kulfan fit, the torch fit does not
    ("KulfanAirfoil", {}, dict(rtol=1e-8, atol=1e-10)),
    ("KulfanAirfoil", {"trailing_edge_solution": "fit"}, dict(rtol=1e-8, atol=1e-10)),
    ("KulfanAirfoil", {"use_kulfan_modifiers": False}, EXACT),
    ("PARSECAirfoil", {}, dict(rtol=1e-7, atol=1e-9)),
    ("BezierAirfoil", {"n_control_points": 9}, dict(rtol=1e-7, atol=1e-9)),
    ("BezierAirfoil", {"n_control_points": 13, "smoothing": 1e-7}, dict(rtol=1e-7, atol=1e-9)),
])
def test_fit_matches_numpy(samples, cls, kwargs, tolerance):
    for name, (upper, lower) in samples.items():
        numpy_airfoil = getattr(npa, cls).fit(upper, lower, **kwargs)
        torch_airfoil = getattr(nft, cls).fit(torch.as_tensor(upper), torch.as_tensor(lower), **kwargs)
        if cls == "BezierAirfoil":
            assert_close(torch_airfoil.control_points, numpy_airfoil.control_points, **tolerance)
        elif cls == "PARSECAirfoil":
            assert_close(torch_airfoil.upper_surface.coefficients, numpy_airfoil.upper_surface.coefficients, **tolerance)
            assert_close(torch_airfoil.lower_surface.coefficients, numpy_airfoil.lower_surface.coefficients, **tolerance)
        else:
            assert_close(torch_airfoil.parameters, numpy_airfoil.parameters, **tolerance)
        assert torch_airfoil.dtype == torch.float64 and not torch_airfoil.is_batched


def test_bezier_nose_bound_matches_numpy(samples):
    """A fit with the nose control point on the wrong side is refitted at |y| = 0.002."""
    upper, lower = samples["naca0018"]
    lower = lower.copy()
    lower[1:8, 1] = 0.0005  # lower surface pushed above the chord near the nose
    numpy_airfoil = npa.BezierAirfoil.fit(upper, lower, n_control_points=9)
    torch_airfoil = nft.BezierAirfoil.fit(torch.as_tensor(upper), torch.as_tensor(lower), n_control_points=9)
    assert_close(torch_airfoil.control_points, numpy_airfoil.control_points, rtol=1e-7, atol=1e-9)
    assert torch_airfoil.lower_surface.control_points[1, 1] == pytest.approx(-0.002)


# shared_leading_edge_radius (opt-in): a_l,0 = -a_u,0, or Y_l,1 = -Y_u,1 for Bezier
SHARED_FITS = [
    ("CSTAirfoil", {}, EXACT),
    ("CSTAirfoil", {"trailing_edge_solution": "fit"}, EXACT),
    ("KulfanAirfoil", {}, dict(rtol=1e-8, atol=1e-10)),
    ("KulfanAirfoil", {"use_kulfan_modifiers": False}, EXACT),
    ("BezierAirfoil", {"n_control_points": 9}, dict(rtol=1e-7, atol=1e-9)),
]


def _nose_terms(airfoil, cls):
    """The tied nose terms (upper, lower): a_0 per surface, or Y_1 for Bezier."""
    if cls == "BezierAirfoil":
        return airfoil.upper_surface.control_points[..., 1, 1], airfoil.lower_surface.control_points[..., 1, 1]
    return airfoil.upper_surface.coefficients[..., 0], airfoil.lower_surface.coefficients[..., 0]


@pytest.mark.parametrize("cls,kwargs,tolerance", SHARED_FITS)
def test_shared_leading_edge_radius_matches_numpy(samples, cls, kwargs, tolerance):
    """One leading-edge radius for both surfaces, the same fit in NumPy and torch."""
    for name, (upper, lower) in samples.items():
        numpy_airfoil = getattr(npa, cls).fit(upper, lower, shared_leading_edge_radius=True, **kwargs)
        torch_airfoil = getattr(nft, cls).fit(
            torch.as_tensor(upper), torch.as_tensor(lower), shared_leading_edge_radius=True, **kwargs
        )
        for airfoil in (numpy_airfoil, torch_airfoil):
            nose_upper, nose_lower = _nose_terms(airfoil, cls)
            assert nose_lower == -nose_upper
            assert float(airfoil.upper_surface.leading_edge_radius) == pytest.approx(
                float(airfoil.lower_surface.leading_edge_radius), rel=1e-12
            )
        if cls == "BezierAirfoil":
            assert_close(torch_airfoil.control_points, numpy_airfoil.control_points, **tolerance)
        else:
            assert_close(torch_airfoil.parameters, numpy_airfoil.parameters, **tolerance)


@pytest.mark.parametrize("cls,kwargs,tolerance", SHARED_FITS)
def test_shared_leading_edge_radius_batch_equals_single_fits(samples, cls, kwargs, tolerance):
    names = list(samples)
    upper = torch.stack([torch.as_tensor(samples[name][0]) for name in names])
    lower = torch.stack([torch.as_tensor(samples[name][1]) for name in names])
    batch = getattr(nft, cls).fit(upper, lower, shared_leading_edge_radius=True, **kwargs)
    assert batch.is_batched
    for i in range(len(names)):
        single = getattr(nft, cls).fit(upper[i], lower[i], shared_leading_edge_radius=True, **kwargs)
        assert_close(batch.points[i], single.points, rtol=1e-12, atol=1e-14)


def test_shared_leading_edge_radius_bezier_nose_bound_matches_numpy(samples):
    """The nose bound holds Y_1 at +-0.002 on both sides at once."""
    upper, lower = samples["naca0018"]
    upper, lower = upper.copy(), lower.copy()
    upper[1:8, 1] = -0.0005  # upper surface pushed below the chord near the nose
    lower[1:8, 1] = 0.0005   # lower surface pushed above it
    numpy_airfoil = npa.BezierAirfoil.fit(upper, lower, n_control_points=9, shared_leading_edge_radius=True)
    torch_airfoil = nft.BezierAirfoil.fit(
        torch.as_tensor(upper), torch.as_tensor(lower), n_control_points=9, shared_leading_edge_radius=True
    )
    assert_close(torch_airfoil.control_points, numpy_airfoil.control_points, rtol=1e-7, atol=1e-9)
    assert torch_airfoil.upper_surface.control_points[1, 1] == pytest.approx(0.002)
    assert torch_airfoil.lower_surface.control_points[1, 1] == pytest.approx(-0.002)
    with pytest.raises(NotImplementedError):
        npa.BezierAirfoil.fit(upper, lower, free_x=True, shared_leading_edge_radius=True)


@pytest.mark.parametrize("cls,kwargs", [
    ("CSTAirfoil", {}),
    ("KulfanAirfoil", {}),
    ("KulfanAirfoil", {"use_kulfan_modifiers": False}),
    ("BezierAirfoil", {"n_control_points": 9}),
])
def test_shared_leading_edge_radius_off_is_the_default(samples, cls, kwargs):
    upper, lower = samples["naca4412"]
    default = getattr(npa, cls).fit(upper, lower, **kwargs)
    off = getattr(npa, cls).fit(upper, lower, shared_leading_edge_radius=False, **kwargs)
    shared = getattr(npa, cls).fit(upper, lower, shared_leading_edge_radius=True, **kwargs)
    assert np.array_equal(default.points, off.points)
    assert not np.allclose(default.points, shared.points)  # naca4412: the free radii differ


@pytest.mark.parametrize("cls,kwargs", [
    ("CSTCurve", {"num_coefficients": 6}),
    ("KulfanModifiedCST", {"n_coefficients": 8}),
    ("KulfanModifiedCST", {"n_coefficients": 8, "trailing_edge_solution": "data"}),
])
def test_curve_fit_matches_numpy(samples, cls, kwargs):
    upper, _ = samples["naca2412"]
    numpy_curve = getattr(nps, cls).fit(upper, **kwargs)
    torch_curve = getattr(nft, cls).fit(torch.as_tensor(upper), **kwargs)
    assert_close(torch_curve.coefficients, numpy_curve.coefficients, rtol=1e-8, atol=1e-10)
    assert_close(torch_curve.fitted_points, upper, **EXACT)


def test_bezier_curve_fit_matches_numpy(samples):
    upper, _ = samples["naca4412"]
    control_x = np.concatenate([[0.0], cosine_spacing(0, 1, 10)])
    fixed = {0: 0.0, 10: upper[-1, 1]}
    numpy_curve = nps.Bezier.fit(upper, control_x, fixed_y=fixed, smoothing=1e-8)
    torch_curve = nft.Bezier.fit(torch.as_tensor(upper), torch.as_tensor(control_x), fixed_y=fixed, smoothing=1e-8)
    assert_close(torch_curve.control_points, numpy_curve.control_points, rtol=1e-7, atol=1e-9)
    with pytest.raises(NotImplementedError):
        nft.Bezier.fit(torch.as_tensor(upper), torch.as_tensor(control_x), free_x=True)


# --------------------------------------------------------------------------- #
# Batches, dtype and device
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", CLASSES)
def test_batch_members_equal_single_airfoils(numpy_airfoils, cls):
    singles = [numpy_airfoils[(cls, name)] for name in NAMES]
    if cls == "BsplineAirfoil":  # the data splines have different numbers of knots
        singles = [npa.BsplineAirfoil.from_file(os.path.join(DATA, f"{name}.dat")) for name in ("naca2412", "naca4412")]
        if len({len(a.upper_surface.spline[0]) for a in singles}) != 1:
            pytest.skip("knot vectors of different length cannot be batched")
    batch = getattr(nft, cls).from_numpy(singles)
    assert batch.is_batched and len(batch) == len(singles) and batch.name == [a.name for a in singles]
    x = torch.as_tensor(X)
    thickness = batch.thickness_at(x)
    assert thickness.shape == (len(singles), len(X)) and batch.points.shape == (len(singles), 199, 2)
    for i, single in enumerate(singles):
        torch_single = getattr(nft, cls).from_numpy(single)
        assert_close(thickness[i], torch_single.thickness_at(x), **EXACT)
        assert_close(batch.max_thickness[i], torch_single.max_thickness, rtol=1e-9, atol=1e-12)
        assert_close(batch[i].points, torch_single.points, **EXACT)
        assert batch[i].name == single.name


def test_batched_in_batched_out():
    parameters = torch.rand(18, dtype=torch.float64) * 0.2
    parameters[8:16] *= -1
    single = nft.KulfanAirfoil.from_tensor(parameters)
    batch_of_one = nft.KulfanAirfoil.from_tensor(parameters.unsqueeze(0))
    x = torch.linspace(0, 1, 7, dtype=torch.float64)
    assert single.points.shape == (199, 2) and batch_of_one.points.shape == (1, 199, 2)
    assert single.parameters.shape == (18,) and batch_of_one.parameters.shape == (1, 18)
    assert single.max_camber.shape == (2,) and batch_of_one.max_camber.shape == (1, 2)
    assert single.wiggliness.shape == () and batch_of_one.wiggliness.shape == (1,)
    assert single.coordinates_at(x).shape == (13, 2) and batch_of_one.coordinates_at(x).shape == (1, 13, 2)
    assert_close(batch_of_one.points[0], single.points, **EXACT)
    # per-airfoil locations [B, X] keep the batch dimension
    assert single.thickness_at(x.unsqueeze(0)).shape == (1, 7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_follows_input(dtype):
    parameters = torch.tensor([0.2, 0.3, 0.2, -0.15, -0.1, -0.05, 0.1, 0.002], dtype=dtype)
    airfoil = nft.KulfanAirfoil.from_tensor(parameters)
    for value in (airfoil.points, airfoil.thickness_at(torch.linspace(0, 1, 5)), airfoil.max_thickness, airfoil.parameters):
        assert value.dtype == dtype and value.device.type == "cpu"
    # Python floats in from_kulfan_params are not rounded through float32
    exact = nft.KulfanAirfoil.from_kulfan_params(torch.tensor([0.2], dtype=torch.float64), torch.tensor([-0.2], dtype=torch.float64),
                                                 w_le=0.1234567890123, t_te=0.0012345678901)
    assert exact.parameters[-2].item() == 0.1234567890123 and exact.parameters[-1].item() == 0.0012345678901


def test_to_and_getitem():
    airfoil = nft.KulfanAirfoil.from_tensor(torch.rand(3, 18, dtype=torch.float64) * torch.tensor([1.0] * 8 + [-1.0] * 8 + [1.0, 1.0]))
    as_float = airfoil.to(dtype=torch.float32)
    assert as_float.points.dtype == torch.float32 and airfoil.points.dtype == torch.float64
    assert not airfoil[1].is_batched and airfoil[1:].batch_size == 2 and airfoil[[0, 2]].batch_size == 2
    assert_close(airfoil[-1].parameters, airfoil.parameters[-1], **EXACT)


# --------------------------------------------------------------------------- #
# Gradients
# --------------------------------------------------------------------------- #
def test_gradcheck_kulfan_from_tensor():
    parameters = torch.tensor([0.2, 0.25, 0.2, 0.18, -0.15, -0.1, -0.05, -0.02, 0.1, 0.002], dtype=torch.float64,
                              requires_grad=True)
    x = torch.linspace(0, 1, 9, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda p: nft.KulfanAirfoil.from_tensor(p).points, (parameters,))
    assert torch.autograd.gradcheck(lambda p: nft.KulfanAirfoil.from_tensor(p).thickness_at(x), (parameters,))
    assert torch.autograd.gradcheck(lambda p: nft.KulfanAirfoil.from_tensor(p).max_thickness, (parameters,))
    assert torch.autograd.gradcheck(lambda p: nft.KulfanAirfoil.from_tensor(p).upper_crest, (parameters,))


def test_gradcheck_parsec_and_bezier():
    values = torch.tensor(list(PARSEC_PARAMS.values()), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p: nft.PARSECAirfoil.from_parsec_tensor(p).points, (values,))
    assert torch.autograd.gradcheck(lambda p: nft.PARSECAirfoil.from_parsec_tensor(p).parameters, (values,))
    # the control-point y (perturbing the x of the two nose points, both at x = 0,
    # would make the control-point x decrease)
    control_x = torch.tensor([1.0, 0.6, 0.2, 0.0, 0.0, 0.0, 0.3, 0.7, 1.0], dtype=torch.float64)
    control_y = torch.tensor([0.002, 0.05, 0.06, 0.03, 0.0, -0.02, -0.04, -0.01, -0.002], dtype=torch.float64,
                             requires_grad=True)
    from_y = lambda y: nft.BezierAirfoil.from_control_points(torch.stack([control_x, y], dim=-1))
    assert torch.autograd.gradcheck(lambda y: from_y(y).points, (control_y,))
    assert torch.autograd.gradcheck(lambda y: from_y(y).max_thickness, (control_y,))


def test_gradcheck_fits(samples):
    # with respect to the y of the points (x lies on [0, 1], with points at both ends);
    # Kulfan in "fit" mode: the "data" mode rounds the trailing-edge thickness (zero gradient)
    upper, lower = (torch.as_tensor(p[::4]) for p in samples["naca2412"])
    y_upper, y_lower = upper[:, 1].clone().requires_grad_(True), lower[:, 1].clone().requires_grad_(True)
    points = lambda x, y: torch.stack([x, y], dim=-1)
    for fit in (
        lambda u, l: nft.KulfanAirfoil.fit(points(upper[:, 0], u), points(lower[:, 0], l), trailing_edge_solution="fit").parameters,
        lambda u, l: nft.CSTAirfoil.fit(points(upper[:, 0], u), points(lower[:, 0], l)).parameters,
        lambda u, l: nft.PARSECAirfoil.fit(points(upper[:, 0], u), points(lower[:, 0], l)).upper_surface.coefficients,
        lambda u, l: nft.BezierAirfoil.fit(points(upper[:, 0], u), points(lower[:, 0], l), n_control_points=6).control_points,
    ):
        assert torch.autograd.gradcheck(fit, (y_upper, y_lower), atol=1e-6)
