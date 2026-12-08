"""PyTorch versions of the numfoil parameterizations: batched, differentiable.

Same class and method names as the NumPy classes in `numfoil.geometry`
(see the docstring of `numfoil.torch.curve` for the conventions). The former
torch names are kept as aliases.
"""

from .curve import (
    BSpline2D,
    Bezier,
    CSTCurve,
    Curve,
    ExplicitCurve,
    KulfanModifiedCST,
    PARSECCurve,
    ParametricCurve,
    TorchCSTCurve,
    TorchPARSECCurve,
)
from .airfoil import (
    AirfoilBase,
    BezierAirfoil,
    BsplineAirfoil,
    CSTAirfoil,
    KulfanAirfoil,
    PARSECAirfoil,
    TorchKulfanAirfoil,
    TorchPARSECAirfoil,
)
from .parameterization import PARSEC

__all__ = [
    # curves
    "Curve",
    "ExplicitCurve",
    "CSTCurve",
    "KulfanModifiedCST",
    "PARSECCurve",
    "ParametricCurve",
    "Bezier",
    "BSpline2D",
    # airfoils
    "AirfoilBase",
    "BsplineAirfoil",
    "BezierAirfoil",
    "CSTAirfoil",
    "KulfanAirfoil",
    "PARSECAirfoil",
    # parameter container
    "PARSEC",
    # former names
    "TorchCSTCurve",
    "TorchPARSECCurve",
    "TorchKulfanAirfoil",
    "TorchPARSECAirfoil",
]
