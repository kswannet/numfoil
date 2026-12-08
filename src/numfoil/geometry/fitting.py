"""Least-squares tools shared by the airfoil fits.

Only functions with more than one user live here; a fit used by a single
parameterization is a method of its class.
"""
import numpy as np


def equality_constrained_lstsq(
    M: np.ndarray, y: np.ndarray, G: np.ndarray, h: np.ndarray
) -> np.ndarray:
    """Least squares with linear equality constraints (null-space method).

    With the QR decomposition of G^T, every c with G c = h is written as
    c = c_p + Z w, where G c_p = h and the columns of Z span the null space of
    G (G Z = 0). The constrained problem then becomes a plain least-squares
    problem in w. Used by the PARSEC fit (`PARSECAirfoil.fit`: shared
    leading-edge radius and trailing-edge ordinates) and by the constrained
    thickness repair (`numfoil.torch.airfoil.KulfanAirfoil.least_squares_without_crossing`).

    Math:
        c* = argmin_c ||M c - y||_2  subject to  G c = h
        G^T = Q R,  c_p = Q_1 R_1^{-T} h,  Z = Q_2
        w* = argmin_w ||M Z w - (y - M c_p)||_2,  c* = c_p + Z w*

    Args:
        M (np.ndarray): Design matrix [N, P].
        y (np.ndarray): Targets [N].
        G (np.ndarray): Constraint matrix [K, P], K < P, full row rank.
        h (np.ndarray): Constraint values [K].

    Returns:
        np.ndarray: Coefficients c* with shape [P].
    """
    k = G.shape[0]
    Q, R = np.linalg.qr(G.T, mode="complete")
    c_p = Q[:, :k] @ np.linalg.solve(R[:k].T, h)
    Z = Q[:, k:]
    return c_p + Z @ np.linalg.lstsq(M @ Z, y - M @ c_p, rcond=None)[0]
