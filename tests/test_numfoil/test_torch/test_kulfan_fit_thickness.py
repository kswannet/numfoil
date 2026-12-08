"""Negative-thickness repair in TorchKulfanAirfoil.fit (docs/airfoil_repair.md, R4)."""
import warnings

import numpy as np
import pytest
import torch

from numfoil.torch.airfoil import TorchKulfanAirfoil
from numfoil.util import cosine_spacing

X = cosine_spacing(0, 1, 100)
X_CHECK = torch.cat([torch.linspace(0, 1, 2001)[1:-1], 1 - torch.logspace(-7, -1, 200)])
# A plain float32 fit already differs by up to ~1e-6 between calls (torch.linalg.lstsq),
# so "unchanged" is checked to this tolerance.
ATOL = 1e-5  # a real repair changes parameters by ~1e-2


def _points(thickness_tail: float):
    """Cambered airfoil with a closed trailing edge. thickness_tail > 1 makes
    the thickness negative for x > thickness_tail ** (-1 / 6), like the
    aft-loaded UIUC airfoils mh150 and naca63206."""
    camber = 0.04 * np.sin(np.pi * X)
    thickness = 0.12 * np.sqrt(X) * (1 - X) * (1 - thickness_tail * X**6)
    upper = np.stack([X, camber + thickness / 2], axis=-1)
    lower = np.stack([X, camber - thickness / 2], axis=-1)
    return upper, lower


def _batch(*tails):
    pts = [_points(t) for t in tails]
    upper = torch.tensor(np.stack([p[0] for p in pts]), dtype=torch.float32)
    lower = torch.tensor(np.stack([p[1] for p in pts]), dtype=torch.float32)
    return upper, lower


def test_zero_te_wedge_makes_last_coefficients_equal():
    upper, lower = _batch(1.1, 0.5)
    airfoil = TorchKulfanAirfoil.fit(upper, lower, device="cpu", zero_te_wedge=True)
    coeffs_u = airfoil.upper_surface.coefficients
    coeffs_l = airfoil.lower_surface.coefficients
    torch.testing.assert_close(coeffs_u[:, -1], coeffs_l[:, -1])


def test_repair_removes_crossing_at_closed_trailing_edge_only_where_needed():
    upper, lower = _batch(1.1, 0.5)
    plain = TorchKulfanAirfoil.fit(upper, lower, device="cpu", name=["crossed", "fine"])
    assert plain.thickness_at(X_CHECK)[0].min() < 0
    assert plain.thickness_at(X_CHECK)[1].min() >= 0

    with pytest.warns(RuntimeWarning, match=r"1 fitted airfoil\(s\) \(crossed\)"):
        repaired = TorchKulfanAirfoil.fit(
            upper, lower, device="cpu", name=["crossed", "fine"], repair_negative_thickness=True
        )
    assert repaired.thickness_at(X_CHECK).min() >= 0
    torch.testing.assert_close(repaired.parameters[1], plain.parameters[1], rtol=0, atol=ATOL)


def test_repair_leaves_single_valid_airfoil_unchanged():
    upper, lower = _batch(0.5)
    plain = TorchKulfanAirfoil.fit(upper[0], lower[0], device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no repair warning: nothing was repaired
        repaired = TorchKulfanAirfoil.fit(upper[0], lower[0], device="cpu", repair_negative_thickness=True)
    torch.testing.assert_close(repaired.parameters, plain.parameters, rtol=0, atol=ATOL)


# --- constrained repair (thickness_repair="constrained") and its building blocks ---

def test_least_squares_system_reproduces_fit():
    upper, lower = _batch(0.5)
    plain = TorchKulfanAirfoil.fit(upper, lower, device="cpu")
    M, y, te_thickness = TorchKulfanAirfoil._least_squares_system(upper, lower)
    c = torch.linalg.lstsq(M, y).solution[..., 0]
    # a batch of one airfoil keeps its batch dimension ("batched in, batched out")
    torch.testing.assert_close(c[0], plain.parameters[0, :-1], rtol=0, atol=ATOL)
    torch.testing.assert_close(te_thickness[0, 0], plain.parameters[0, -1])


def test_thickness_rows_give_the_thickness_of_a_fit():
    upper, lower = _batch(0.5)
    airfoil = TorchKulfanAirfoil.fit(upper[0], lower[0], device="cpu")
    params = airfoil.parameters.double().numpy()
    x = np.linspace(0.001, 0.999, 300)
    T, t0 = TorchKulfanAirfoil.thickness_rows(x, params[-1])
    expected = airfoil.thickness_at(torch.as_tensor(x, dtype=torch.float32)).reshape(-1).double().numpy()
    np.testing.assert_allclose(T @ params[:-1] + t0, expected, atol=1e-6)
    wedge = TorchKulfanAirfoil.wedge_row() @ params[:-1]
    assert wedge == pytest.approx(params[7] - params[15])


def test_constrained_repair_equals_zero_wedge_at_a_closed_trailing_edge():
    """For a crossing caused by a negative wedge, the least-squares fit with
    thickness >= 0 is the zero-wedge fit (step 9a)."""
    upper, lower = _batch(1.1, 0.5)
    with pytest.warns(RuntimeWarning, match=r"1 fitted airfoil\(s\)"):
        local = TorchKulfanAirfoil.fit(upper, lower, device="cpu", repair_negative_thickness=True)
    with pytest.warns(RuntimeWarning, match=r"1 fitted airfoil\(s\)"):
        constrained = TorchKulfanAirfoil.fit(
            upper, lower, device="cpu", repair_negative_thickness=True, thickness_repair="constrained"
        )
    assert constrained.thickness_at(X_CHECK).min() >= -1e-7
    torch.testing.assert_close(constrained.parameters, local.parameters, rtol=0, atol=ATOL)


def test_constrained_repair_removes_a_mid_chord_crossing():
    """Points that cross between x = 0.46 and 0.57 only; the trailing-edge
    wedge of the fit is positive, so only thickness constraints are added."""
    camber = 0.04 * np.sin(np.pi * X)
    thickness = 0.12 * np.sqrt(X) * (1 - X) - 0.06 * np.exp(-(((X - 0.5) / 0.1) ** 2))
    upper = torch.tensor(np.stack([X, camber + thickness / 2], -1), dtype=torch.float32)
    lower = torch.tensor(np.stack([X, camber - thickness / 2], -1), dtype=torch.float32)
    plain = TorchKulfanAirfoil.fit(upper, lower, device="cpu")
    t_plain = plain.thickness_at(X_CHECK).reshape(-1)
    assert t_plain.min() < -1e-3
    assert X_CHECK[t_plain < 0].min() > 0.4 and X_CHECK[t_plain < 0].max() < 0.6
    wedge = plain.upper_surface.coefficients.reshape(-1)[-1] - plain.lower_surface.coefficients.reshape(-1)[-1]
    assert wedge > 0
    with pytest.warns(RuntimeWarning, match="repaired and refitted"):
        repaired = TorchKulfanAirfoil.fit(
            upper, lower, device="cpu", repair_negative_thickness=True, thickness_repair="constrained"
        )
    assert repaired.thickness_at(X_CHECK).min() >= -1e-7
    wedge = repaired.upper_surface.coefficients.reshape(-1)[-1] - repaired.lower_surface.coefficients.reshape(-1)[-1]
    assert wedge > 0


def test_constrained_repair_needs_data_trailing_edge():
    upper, lower = _batch(1.1)
    with pytest.raises(ValueError, match="trailing_edge_solution"):
        TorchKulfanAirfoil.fit(upper, lower, device="cpu", repair_negative_thickness=True,
                               thickness_repair="constrained", trailing_edge_solution="fit")
    with pytest.raises(ValueError, match="thickness_repair"):
        TorchKulfanAirfoil.fit(upper, lower, device="cpu", thickness_repair="other")


# --- the constrained solver on a parameterization that is not Kulfan ---

def _two_polynomial_surfaces(x, degree=3):
    """A parameterization that is not Kulfan: each surface is a polynomial in
    x with its own coefficients, c = [u_0..u_d, l_0..l_d]."""
    basis = np.vander(x, degree + 1, increasing=True)
    zeros = np.zeros_like(basis)
    return np.block([[basis, zeros], [zeros, basis]]), np.hstack([basis, -basis])


def test_least_squares_without_crossing_leaves_a_fit_that_does_not_cross():
    x = np.linspace(0, 1, 40)
    M, T = _two_polynomial_surfaces(x)
    y = np.concatenate([0.05 + 0.1 * x, -0.05 - 0.1 * x])
    c, active = TorchKulfanAirfoil.least_squares_without_crossing(M, y, T, np.zeros(len(x)))
    np.testing.assert_allclose(c, np.linalg.lstsq(M, y, rcond=None)[0])
    assert active == []


def test_least_squares_without_crossing_on_a_non_kulfan_parameterization():
    """Data whose upper surface lies 0.005 below the lower one everywhere.
    The closest fit that does not cross puts both surfaces halfway."""
    x = np.linspace(0, 1, 40)
    M, T = _two_polynomial_surfaces(x)
    y = np.concatenate([np.full_like(x, -0.005), np.zeros_like(x)])
    c, active = TorchKulfanAirfoil.least_squares_without_crossing(M, y, T, np.zeros(len(x)))
    assert (T @ c).min() >= -1e-10
    np.testing.assert_allclose(c, [-0.0025, 0, 0, 0, -0.0025, 0, 0, 0], atol=1e-10)
    assert 0 < len(active) <= 4  # at most as many constraints as thickness unknowns


def test_least_squares_without_crossing_holds_a_minimum_thickness():
    x = np.linspace(0, 1, 40)
    M, T = _two_polynomial_surfaces(x)
    y = np.concatenate([np.full_like(x, -0.005), np.zeros_like(x)])
    c, _ = TorchKulfanAirfoil.least_squares_without_crossing(M, y, T, np.zeros(len(x)), bound=0.001)
    assert (T @ c).min() >= 0.001 - 1e-10


# --- shared leading-edge radius (shared_leading_edge_radius=True) ---

@pytest.mark.parametrize("kwargs", [
    {"zero_te_wedge": True},
    {"repair_negative_thickness": True},
    {"repair_negative_thickness": True, "thickness_repair": "constrained"},
])
def test_shared_leading_edge_radius_survives_wedge_and_repair(kwargs):
    """a_l,0 = -a_u,0 (one nose radius) also with the zero wedge and after
    both thickness repairs, which refit the crossed airfoil."""
    upper, lower = _batch(1.1, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the repair warning
        airfoil = TorchKulfanAirfoil.fit(upper, lower, device="cpu", shared_leading_edge_radius=True, **kwargs)
    coeffs_u = airfoil.upper_surface.coefficients
    coeffs_l = airfoil.lower_surface.coefficients
    assert torch.equal(coeffs_l[:, 0], -coeffs_u[:, 0])
    assert torch.equal(airfoil.upper_surface.leading_edge_radius, airfoil.lower_surface.leading_edge_radius)
    if kwargs.get("zero_te_wedge"):
        torch.testing.assert_close(coeffs_u[:, -1], coeffs_l[:, -1])
    if kwargs.get("repair_negative_thickness"):
        assert airfoil.thickness_at(X_CHECK).min() >= -1e-7
