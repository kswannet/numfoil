import torch
import numpy as np
from typing import Optional, Tuple, Literal
from dataclasses import dataclass


# (The former ``Kulfan`` container was removed: its ``from_tensor`` returned
# None, it was fixed to 6 coefficients per side and nothing used it. Kulfan
# parameter vectors are handled by `KulfanAirfoil.from_tensor` and
# `KulfanAirfoil.parameters`.)


@dataclass(frozen=True)
class PARSEC:
    """Container for PARSEC airfoil parameters (with a safe default convention).

    This dataclass exists to:
      1) centralize parsing of 10- vs 11-parameter vectors,
      2) enforce the convention y_te = 0 by default (TE at (1,0) in chord-line coords),
      3) provide utilities to move parameters to device/dtype and to convert back to tensors.

    Nomenclature (requested symbols and subscripts):
        r_le       : leading edge radius
        x_z_u,y_z_u: upper crest (z) coordinates
        k_z_u      : upper crest curvature parameter (typically y''_u(x_z_u))
        x_z_l,y_z_l: lower crest (z) coordinates
        k_z_l      : lower crest curvature parameter (typically y''_l(x_z_l))
        y_te       : camber-line trailing-edge ordinate (a.k.a. z_te); default 0
        t_te       : trailing edge thickness (gap)
        theta_te   : trailing edge camber-line angle (theta; alpha reserved for AoA)
        gamma_te   : trailing edge wedge angle (gamma), positive for a normal
                     airfoil (as in NumPy's `PARSECAirfoil`)

    Notes:
        - `frozen=True` makes instances immutable. This is useful because these
          objects represent “input parameters”; immutability prevents accidental
          in-place modification. Methods like `.to(...)` return a new instance.
        - The fields are 0-d tensors for one airfoil and [B] for a batch; the
          dtype follows the input (no longer always float32).
    """

    r_le: torch.Tensor
    x_z_u: torch.Tensor
    y_z_u: torch.Tensor
    k_z_u: torch.Tensor
    x_z_l: torch.Tensor
    y_z_l: torch.Tensor
    k_z_l: torch.Tensor
    y_te: torch.Tensor = torch.tensor(0.0)
    t_te: torch.Tensor = torch.tensor(0.0)
    theta_te: torch.Tensor = torch.tensor(0.0)
    gamma_te: torch.Tensor = torch.tensor(0.0)

    @classmethod
    def validate_params(cls, parameters: torch.Tensor) -> None:
        """Validate that the given parameters tensor has a correct shape."""
        if parameters.ndim not in (1, 2) or parameters.shape[-1] not in (10, 11):
            raise ValueError(
                "PARSEC tensor must have shape [10] or [B, 10] (preferred), "
                "or legacy [11]/[B, 11]; "
                f"got {tuple(parameters.shape)}."
            )
        pass

    @classmethod
    def from_tensor(cls, parameters: torch.Tensor | np.ndarray) -> "PARSEC":
        """Parse a 10- or 11-parameter tensor into a named `PARSEC`.

        Supported layouts:
            Preferred 10-parameter layout (omits y_te and assumes y_te=0):
                [ r_le,
                  x_z_u, y_z_u, k_z_u,
                  x_z_l, y_z_l, k_z_l,
                  t_te, theta_te, gamma_te ]

            Classic 11-parameter layout:
                [ r_le,
                  x_z_u, y_z_u, k_z_u,
                  x_z_l, y_z_l, k_z_l,
                  y_te, t_te, theta_te, gamma_te ]

        Shape:
            - [P] or [B, P], where P in {10, 11}

        Returns:
            PARSEC where each field has shape [B] (0-d for [P] input).
        """
        # the dtype follows the input (formerly always float32)
        params = torch.as_tensor(parameters)
        if not params.is_floating_point():
            params = params.to(torch.get_default_dtype())
        # (formerly any length other than 10 was read as 11, and [P] became [1, P])
        cls.validate_params(params)

        if params.shape[-1] == 10:
            (
                r_le,
                x_z_u, y_z_u, k_z_u,
                x_z_l, y_z_l, k_z_l,
                t_te, theta_te, gamma_te,
            ) = params.unbind(dim=-1)
            y_te = torch.zeros_like(r_le)
        else:
            (
                r_le,
                x_z_u, y_z_u, k_z_u,
                x_z_l, y_z_l, k_z_l,
                y_te, t_te, theta_te, gamma_te,
            ) = params.unbind(dim=-1)

        return cls(
            r_le=r_le,
            x_z_u=x_z_u, y_z_u=y_z_u, k_z_u=k_z_u,
            x_z_l=x_z_l, y_z_l=y_z_l, k_z_l=k_z_l,
            y_te=y_te, t_te=t_te, theta_te=theta_te, gamma_te=gamma_te,
        )

    @classmethod
    def from_values(
        cls,
        *,
        r_le: torch.Tensor | np.ndarray | float,
        x_z_u: torch.Tensor | np.ndarray | float,
        y_z_u: torch.Tensor | np.ndarray | float,
        k_z_u: torch.Tensor | np.ndarray | float,
        x_z_l: torch.Tensor | np.ndarray | float,
        y_z_l: torch.Tensor | np.ndarray | float,
        k_z_l: torch.Tensor | np.ndarray | float,
        y_te: torch.Tensor | np.ndarray | float = 0.0,
        t_te: torch.Tensor | np.ndarray | float = 0.0,
        theta_te: torch.Tensor | np.ndarray | float = 0.0,
        gamma_te: torch.Tensor | np.ndarray | float = 0.0,
        device: Optional[torch.device] = None,
    ) -> "PARSEC":
        """Build a `PARSEC` from explicit named values (keyword-only).

        The dtype is the widest dtype of the tensor and array values (Python
        numbers follow it), or torch's default dtype if all are numbers
        (formerly always float32); the device that of the first tensor.
        """
        values = (r_le, x_z_u, y_z_u, k_z_u, x_z_l, y_z_l, k_z_l, y_te, t_te, theta_te, gamma_te)
        dtype = None
        for value in values:
            if isinstance(value, (torch.Tensor, np.ndarray, np.generic)) and torch.as_tensor(value).is_floating_point():
                value_dtype = torch.as_tensor(value).dtype
                dtype = value_dtype if dtype is None else torch.promote_types(dtype, value_dtype)
        dtype = dtype or torch.get_default_dtype()
        if device is None:
            device = next((value.device for value in values if torch.is_tensor(value)), None)

        def cast(x: torch.Tensor | np.ndarray | float) -> torch.Tensor:
            return torch.as_tensor(x, dtype=dtype, device=device)

        return cls(
            r_le=cast(r_le),
            x_z_u=cast(x_z_u),
            y_z_u=cast(y_z_u),
            k_z_u=cast(k_z_u),
            x_z_l=cast(x_z_l),
            y_z_l=cast(y_z_l),
            k_z_l=cast(k_z_l),
            y_te=cast(y_te),
            t_te=cast(t_te),
            theta_te=cast(theta_te),
            gamma_te=cast(gamma_te),
        )

    def to(self, *, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> "PARSEC":
        """Return a new `PARSEC` moved/cast to (device, dtype); None keeps
        the current one (the dtype was float32 by default before)."""
        def _cast(t: torch.Tensor) -> torch.Tensor:
            return torch.as_tensor(t).to(device=device, dtype=dtype)

        return PARSEC(
            r_le=_cast(self.r_le),
            x_z_u=_cast(self.x_z_u),
            y_z_u=_cast(self.y_z_u),
            k_z_u=_cast(self.k_z_u),
            x_z_l=_cast(self.x_z_l),
            y_z_l=_cast(self.y_z_l),
            k_z_l=_cast(self.k_z_l),
            y_te=_cast(self.y_te),
            t_te=_cast(self.t_te),
            theta_te=_cast(self.theta_te),
            gamma_te=_cast(self.gamma_te),
        )

    def as_tensor11(self) -> torch.Tensor:
        """Return the classic 11-parameter PARSEC tensor (shape [B, 11])."""
        return torch.stack(
            # broadcast: the defaults (y_te, t_te, ...) are 0-d when the others are [B]
            torch.broadcast_tensors(
                self.r_le,
                self.x_z_u, self.y_z_u, self.k_z_u,
                self.x_z_l, self.y_z_l, self.k_z_l,
                self.y_te, self.t_te,
                self.theta_te, self.gamma_te,
            ),
            dim=-1,
        )
