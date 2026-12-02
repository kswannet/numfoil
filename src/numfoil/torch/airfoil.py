import torch
import torch.nn as nn
import numpy as np
import warnings

from .curve import TorchCSTCurve, KulfanModifiedCST, TorchPARSECCurve
from ..data import datafile, normalization
from ..data.repair import repair_negative_thickness_points_torch as fix_t
from ..geometry.fitting import equality_constrained_lstsq
from .parameterization import PARSEC #, KulfanCST

from typing import Optional, Tuple, Literal
from functools import cached_property

import matplotlib.pyplot as plt


from ..util import cosine_spacing


# TODO : make airfoil class with dependcy injection of curve types, a truly
# generic airfoil class with CST, Bezier, etc curve support and universal fit
# method.

class TorchKulfanAirfoil(nn.Module):
    """
    Batched Kulfan (CST) airfoil with comprehensive geometric analysis.

    Automatically handles both single airfoils and batches. All geometric
    properties are computed on the MODIFIED surfaces (including LE/TE adjustments).

    Parameter layout: [upper_coeffs | lower_coeffs | le_weight | te_thickness]
    """

    def __init__(
        self,
        upper_surface: KulfanModifiedCST,
        lower_surface: KulfanModifiedCST,
        name: Optional[str | list[str]] = None,
        device: Optional[torch.device | str] = None,
    ) -> "TorchKulfanAirfoil":

        super().__init__()

        self.device = torch.device(device) if device is not None else \
            torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.upper_surface = upper_surface
        self.lower_surface = lower_surface
        self.name = name

        # # ensure non-negative TE thickness
        # # perhaps clamp AND abs is a bit overkill, but whatever, better be sure
        # t_te = torch.clamp(t_te.abs(), min=0.0) if torch.is_tensor(t_te) else np.abs(t_te)

        self.eps = self.upper_surface.eps

        self._validate_curves()

    def _validate_curves(self):
        # if self.upper_surface.n_coefficients != self.lower_surface.n_coefficients:
        if self.upper_surface.parameters.shape != self.lower_surface.parameters.shape:
            # TODO : I don't think they really need to have the same number of
            # TODO | coefficients, but it's good to be consistent
            raise ValueError(
                "Mismatched upper and lower surface parameter shapes: "
                f"Upper and lower surfaces must have the same number of CST coefficients, "
                f"got {self.upper_surface.parameters.shape} and {self.lower_surface.parameters.shape}, "
            )
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces must have the same batch size, "
                f"got {self.upper_surface.batch_size} and {self.lower_surface.batch_size}"
            )
        if self.upper_surface.leading_edge_weight.shape != self.lower_surface.leading_edge_weight.shape:
            raise ValueError(
                "Upper and lower surfaces must have the same leading edge weight shape, "
                f"got {self.upper_surface.leading_edge_weight.shape} and "
                f"{self.lower_surface.leading_edge_weight.shape}"
            )
        if (
            self.upper_surface.trailing_edge_thickness.shape
            != self.lower_surface.trailing_edge_thickness.shape
        ):
            raise ValueError(
                "Upper and lower surfaces must have the same trailing edge thickness defined."
                f"got {self.upper_surface.trailing_edge_thickness.shape} and "
                f"{self.lower_surface.trailing_edge_thickness.shape}"
            )
        # # ! some way to turn this off? always turn this off? but then no validation?
        # if self.thickness_at(torch.linspace(0, 1, 200)).min() < 0:
        #     raise ValueError(
        #         "Negative thickness detected in airfoil. Check parameters or increase tolerance."
        #         f" Problematic airfoil indices: {torch.argwhere(self.thickness_at(torch.linspace(0, 1, 200))[...,:].amin(dim=-1)<0).squeeze()}"
        #     )


    def __getitem__(self, idx: int) -> "TorchKulfanAirfoil":
        """Get a single airfoil from the batch.
        Should make indexing possible.

        Args:
            idx (int): Index of the airfoil to retrieve.
        Returns:
            TorchKulfanAirfoil: A new instance containing only the selected airfoil.
        """
        if not self.is_batched:
            raise IndexError("Cannot index into a non-batched airfoil. Batch size is 1.")
        return TorchKulfanAirfoil(
            upper_surface=self.upper_surface[idx],
            lower_surface=self.lower_surface[idx],
            name=self.name[idx] if self.name is not None else None,
            device=self.device,
        )

    @classmethod
    def from_tensor(
        cls,
        parameters: torch.Tensor | np.ndarray,
        name: Optional[str | list[str]] = None,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
    ) -> "TorchKulfanAirfoil":
        """Create airfoil from Kulfan parameter tensor.
        This measns a tensor of shape [batch, 2*n_coeffs + 2], where the batch
        dimension is optional, and the number of CST coefficients should be the
        same for upper and lower surfaces.

        The parameters should be ordered as:
            - upper CST coefficients
            - lower CST coefficients
            - leading edge weight
            - trailing edge thickness

        Args:
            parameters (torch.Tensor | np.ndarray, shape [batch, 2*n_coeffs + 2]):
                tensor of upper and lower CST coefficients concatenated
                with leading edge weight and trailing edge thickness.
            name (Optional[str | list[str]]): Airfoil name(s) or generic label.
            n1 (float): CST exponent n1, default 0.5
            n2 (float): CST exponent n2, default 1.0
            device (Optional[torch.device | str]): Torch device

        Returns:
            TorchKulfanAirfoil instance

        Note:
            This method is just a convenience wrapper around
            `from_kulfan_params`. The difference being that `from_kulfan_params`
            requires separate tensors for upper and lower coefficients, leading
            edge weight, and trailing edge thickness, while this method accepts
            a single tensor of parameters which is split internally, before
            passing the components to `from_kulfan_params`.
        """
        # first some validation
        if parameters.ndim > 2:
            raise ValueError(
                f"Parameters tensor must be 2D (batch, n_params), got shape {parameters.shape}"
            )
        n_params = parameters.shape[-1]
        if n_params < 4:
            raise ValueError(
                f"Need at least 4 parameters (1 upper, 1 lower, w_le, t_te), got {n_params}"
            )
        if n_params % 2 != 0:
            raise ValueError(
                f"Number of CST parameters must be even (2*n_coeffs + 2), got {n_params}"
            )
        n_coeffs = (n_params - 2) // 2

        upper_coeffs = parameters[..., :n_coeffs]
        lower_coeffs = parameters[..., n_coeffs:-2]
        w_le = parameters[..., -2]
        t_te = parameters[..., -1]

        return cls(
            KulfanModifiedCST(
                upper_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="upper",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            KulfanModifiedCST(
                lower_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="lower",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            name=name,
            device=device,
        )

    @classmethod
    def from_kulfan_params(
        cls,
        upper_coeffs: torch.Tensor | np.ndarray,
        lower_coeffs: torch.Tensor | np.ndarray,
        w_le: torch.Tensor | np.ndarray = 0.0,
        t_te: torch.Tensor | np.ndarray = 0.0,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
        name: Optional[str | list[str]] = None,
        ) -> "TorchKulfanAirfoil":
        t_te = abs(t_te)  # ensure non-negative TE thickness
        # return cls(
        #     upper_coeffs=upper_coeffs,
        #     lower_coeffs=lower_coeffs,
        #     w_le=w_le,
        #     t_te=t_te,
        #     device=device,
        # )
        return cls(
            KulfanModifiedCST(
                upper_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="upper",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            KulfanModifiedCST(
                lower_coeffs,
                leading_edge_weight=w_le,
                trailing_edge_thickness=t_te,
                surface_type="lower",
                validate_surface_type=False,
                n1=n1,
                n2=n2,
                device=device,
            ),
            name=name,
        )

    @property
    def parameters(self) -> torch.Tensor:
        """Get Kulfan parameters as a single tensor.

        Returns:
            torch.Tensor, shape [batch, 2*n_coeffs + 2]
        """
        return torch.cat([
            self.upper_surface.coefficients,             # [B, n_coeffs]
            self.lower_surface.coefficients,             # [B, n_coeffs]
            self.upper_surface.leading_edge_weight,      # [B, 1]
            self.upper_surface.trailing_edge_thickness,  # [B, 1]
        ], dim=-1).squeeze()

    params = parameters

    @property
    def wiggliness(self) -> torch.Tensor:
        """Get wiggliness (x^n1 * (1-x)^n2) evaluated at 200 points.

        Returns:
            torch.Tensor, shape [200]
        """
        return self.upper_surface.wiggliness + self.lower_surface.wiggliness

    @property
    def batch_size(self) -> int:
        # sanity check, shouldn't trigger due to earlier validation, but just in case
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces have different batch sizes: "
                f"{self.upper_surface.batch_size} and {self.lower_surface.batch_size}"
            )
        return self.upper_surface.batch_size

    @property
    def is_batched(self) -> bool:
        return self.batch_size > 1

    @property
    def shape(self) -> Tuple[int, int]:
        return self.params.shape

    @property
    def num(self) -> Tuple[int, int]:
        """Number of airfoils included"""
        return self.params.shape[0]

    @property
    def __len__(self) -> int:
        return self.batch_size

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate upper and lower surfaces.

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            (y_upper, y_lower), both shape (batch, n_points)
        """
        return self.upper_surface_at(x), self.lower_surface_at(x)

    def coordinates_at(self, x: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        """
        Get airfoil coordinates in Selig format at given chordwise locations.

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            Coordinates, shape (batch, 2*n_points-1, 2)
        """
        y_upper = self.upper_surface(x).to(dtype=dtype)  # [B>1, n_points]
        y_lower = self.lower_surface(x).to(dtype=dtype)  # [B>1, n_points]

        if self.is_batched:
            x = x.unsqueeze(0).expand(self.batch_size, -1)  # [B, n_points]

        return torch.cat([
            torch.stack([x, y_upper], dim=-1).flip(dims=[-2]),  # [B, n_points, 2] reversed
            torch.stack([x, y_lower], dim=-1)[..., 1:, :],      # [B, n_points-1, 2] skip LE
            ], dim=-2
        ).to(dtype=dtype).squeeze() # [B>1, 2*n_points-1, 2]

    @property
    def points(self) -> torch.Tensor:
        """
        Get airfoil points at cosine-spaced locations in Selig format.
        100 points per side, 199 total.

        Convenience method;
        This is the same as `coordinates_at(cosine_spacing(0, 1, 100))`

        Returns:
            torch.float32: Coordinates, shape [batch, 199, 2]
        """
        n_points = 100  # default number of points per surface, 199 total
        x = torch.as_tensor(
            cosine_spacing(0, 1, n_points),
            device=self.device,
            dtype=torch.float32,
        )

        return self.coordinates_at(x, dtype=torch.float32)

    def upper_surface_at(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate upper surface at given x locations.

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            y_upper: Upper surface y-coordinates, shape (batch, n_points)
        """
        return self.upper_surface(x)

    def lower_surface_at(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate lower surface at given x locations.

        Args:
            x: Chordwise locations, shape (n_points,)

        Returns:
            y_lower: Lower surface y-coordinates, shape (batch, n_points)
        """
        return self.lower_surface(x)

    @property
    def surface(self) -> None:
        raise NotImplementedError(
            "Torch based Kulfan CST parameterization does not support a single unified surface curve representation."
            " Use upper_surface and lower_surface separately."
        )

    def thickness_at(self, x: torch.Tensor) -> torch.Tensor:
        """Local thickness t(x) = y_upper(x) - y_lower(x)"""
        y_upper, y_lower = self.forward(x)
        return y_upper - y_lower

    def camber_at(self, x: torch.Tensor) -> torch.Tensor:
        """Local camber c(x) = (y_upper(x) + y_lower(x)) / 2

        Args:
            x: Chordwise locations, shape (n_points,)
        Returns:
            c: Camber values, shape (batch, n_points)
        """
        y_upper, y_lower = self.forward(x)
        return (y_upper + y_lower) / 2

    # TODO fix trailing edge thickness during fit
    @property
    def thickness_distribution(self) -> KulfanModifiedCST:
        return KulfanModifiedCST.fit(
            self.thickness_at(torch.linspace(0, 1, 200, device=self.device)),
            trailing_edge_solution="data",
            surface_type="upper",  # thickness is always positive, so "upper" type is appropriate
            n_coefficients=self.upper_surface.n_coefficients,  # use same number of coeffs as upper surface
        )

    @property
    def camber_line(self) -> KulfanModifiedCST:
        return KulfanModifiedCST.fit(
            self.camber_at(torch.linspace(0, 1, 200, device=self.device)),
            trailing_edge_solution="data",
            n_coefficients=self.upper_surface.n_coefficients,  # use same number of coeffs as upper surface
        )

    @property
    def max_thickness(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find maximum thickness and its location.

        Returns:
            (t_max, x_max), both shape (batch,)
        """
        x = torch.linspace(0, 1, 2000, device=self.device)

        t = self.thickness_at(x)
        t_max, idx = torch.max(t, dim=-1)
        x_max = x[idx]

        return t_max, x_max

    @property
    def max_camber(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find maximum camber and its location.

        Returns:
            (c_max, x_max), both shape (batch,)
        """
        x = torch.linspace(0, 1, 2000, device=self.device)

        c = self.camber_at(x)
        c_abs = torch.abs(c)
        c_max, idx = torch.max(c_abs, dim=-1)
        x_max = x[idx]

        # Preserve sign
        c_max = c[torch.arange(self.batch_size), idx]

        return c_max, x_max

    @property
    def leading_edge_radius(self) -> torch.Tensor:
        """
        Estimate leading edge radius using curvature at x=0.

        r_LE ≈ 1 / |κ(0)|

        Returns:
            LE radius, shape (batch,)
        """
        x_le = torch.tensor([1e-8], device=self.device)  # Very close to LE

        # Average curvature of upper and lower surfaces
        kappa_upper = self.upper.curvature(x_le, mode="analytic").squeeze(-1)
        kappa_lower = self.lower.curvature(x_le, mode="analytic").squeeze(-1)

        kappa_avg = (torch.abs(kappa_upper) + torch.abs(kappa_lower)) / 2

        return 1.0 / (kappa_avg + self.eps)  # Avoid division by zero

    @property
    def trailing_edge_angle(self) -> torch.Tensor:
        """
        Compute trailing edge wedge angle in degrees.

        Returns:
            TE angle, shape (batch,)
        """
        x_te = torch.tensor([0.99], device=self.device)

        dy_upper = self.upper_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)
        dy_lower = self.lower_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)

        # Angle between surfaces
        angle_rad = torch.atan(dy_upper) - torch.atan(dy_lower)
        return torch.abs(angle_rad) * 180 / torch.pi

    @property
    def trailing_edge_thickness(self) -> torch.Tensor:
        """
        Actual trailing edge thickness at x=1.

        Returns:
            TE thickness, shape (batch,)
        """
        x_te = torch.tensor([1.0], device=self.device)
        return self.thickness_at(x_te).squeeze(-1)

    @property
    def trailing_edge_wedge_angle(self) -> torch.Tensor:
        """
        Compute trailing edge wedge angle in degrees.

        Returns:
            TE wedge angle, shape (batch,)
        """
        x_te = torch.tensor([1.0 - 1e-8], device=self.device)

        dy_upper = self.upper_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)
        dy_lower = self.lower_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)

        # Angle between surfaces
        angle_rad = torch.atan(dy_upper) - torch.atan(dy_lower)
        return torch.abs(angle_rad) * 180 / torch.pi

    @property
    def upper_crest(self) -> torch.Tensor:
        """
        Find upper crest point (max y) and its x-location.

        Returns:
            torch.Tensor: (y_crest, x_crest), both shape (batch,)
        """
        x = torch.linspace(0, 1, 2000, device=self.device)
        y_upper = self.upper_surface_at(x)

        y_crest, idx = torch.max(y_upper, dim=-1)
        x_crest = x[idx]

        return x_crest, y_crest

    @property
    def lower_crest(self) -> torch.Tensor:
        """
        Find lower crest point (min y) and its x-location.

        Returns:
            torch.Tensor: (y_crest, x_crest), both shape (batch,)
        """
        x = torch.linspace(0, 1, 2000, device=self.device)
        y_lower = self.lower_surface_at(x)

        y_crest, idx = torch.min(y_lower, dim=-1)
        x_crest = x[idx]

        return x_crest, y_crest

    @property
    def upper_crest_curvature(self) -> torch.Tensor:
        """
        Compute curvature at upper crest point.

        Returns:
            Curvature at upper crest, shape (batch,)
        """
        x_crest, _ = self.upper_crest
        return self.upper_surface.curvature(x_crest, mode="analytic").squeeze(-1)

    @property
    def lower_crest_curvature(self) -> torch.Tensor:
        """
        Compute curvature at lower crest point.

        Returns:
            Curvature at lower crest, shape (batch,)
        """
        x_crest, _ = self.lower_crest
        return self.lower_surface.curvature(x_crest, mode="analytic").squeeze(-1)

    @property
    def parsec(self) -> PARSEC:
        """Get PARSEC parameterization of the airfoil.

        Returns:
            PARSEC instance with parameters for the airfoil.
        """
        x_z_u, y_z_u = self.upper_crest
        x_z_l, y_z_l = self.lower_crest

        return PARSEC.from_values(
            r_le=self.leading_edge_radius,
            x_z_u=x_z_u,
            y_z_u=y_z_u,
            k_z_u=self.upper_crest_curvature,
            x_z_l=x_z_l,
            y_z_l=y_z_l,
            k_z_l=self.lower_crest_curvature,
            y_te=0.0,
            t_te=self.trailing_edge_thickness,
            theta_te=self.trailing_edge_angle,
            gamma_te=self.trailing_edge_wedge_angle,
            device=self.device,
        )

    @property
    def area(self, n_points: int = 1000) -> torch.Tensor:
        """
        Compute airfoil cross-sectional area using numerical integration.

        Args:
            n_points: Number of chordwise points for integration.

        Returns:
            Airfoil area, shape (batch,)
        """
        x = torch.linspace(0, 1, n_points, device=self.device)
        t = self.thickness_at(x)  # shape (batch, n_points)

        # Numerical integration using the trapezoidal rule
        area = torch.trapz(t, x, dim=-1)  # shape (batch,)

        return area

    def _validate_thickness(self) -> bool:
        """
        Check if thickness stays positive along the chord.

        Args:
            x (torch.Tensor, optional): Evaluation points. Defaults to cosine spacing.

        Returns:
            bool: True if all sampled thickness values exceed tolerance.
        """
        beta = torch.linspace(0.0, torch.pi, 512, device=self.device)
        x = 0.5 * (1.0 - torch.cos(beta))
        return torch.all(self.thickness_at(x) >= 0).item()

    def plot(
        self,
        idx: int = 0,
        title: Optional[str] = None,
        color: Optional[str] = None,
        num_points: int = 2000,
        save_dir: Optional[str] = None,
        fig=None, ax=None,
    ) -> "plt.Figure":
        """Plot airfoil using matplotlib.

        Args:
            idx (int): Index of airfoil to plot in batch.
            title (Optional[str]): Title for the plot.
            num_points (int): Number of points to evaluate along the chord for a smooth plot.
            save_dir (Optional[str]): Directory to save the plot.
                Default None, does not save.

        Returns:
            Tuple[plt.Figure, plt.Axes]
        """
        x = torch.linspace(0, 1, num_points, device=self.device)
        y_upper, y_lower = self.forward(x)

        if not self.is_batched:
            y_upper = y_upper.unsqueeze(0)
            y_lower = y_lower.unsqueeze(0)

        x = x.detach().cpu().numpy()
        y_upper = y_upper.detach().cpu().numpy()
        y_lower = y_lower.detach().cpu().numpy()

        figsize = (10, 6) #if not self.is_batched else (10, 4)

        if fig is None or ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y_upper[idx], color or 'b-', label='Upper Kulfan Surface')
        ax.plot(x, y_lower[idx], color or 'r-', label='Lower Kulfan Surface')
        ax.fill_between(x, y_lower[idx], y_upper[idx], color=color or 'lightgray', alpha=0.2 if color is not None else 1)
        ax.axis('equal')
        ax.set_title(title or self.name or 'Kulfan Airfoil')
        ax.set_xlabel('x/c')
        ax.set_ylabel('y/c')
        ax.axis('equal')
        ax.grid(True)
        ax.legend()
        ax.set_facecolor("white")
        plt.tight_layout()

        # if there is only one airfoil, display parameters
        if not self.is_batched:
            # Get parameters for the selected airfoil (idx)
            upper_coeffs = self.upper_surface.coefficients[idx].detach().cpu().numpy().round(4)
            lower_coeffs = self.lower_surface.coefficients[idx].detach().cpu().numpy().round(4)
            w_le = self.upper_surface.leading_edge_weight[idx].item()
            t_te = self.upper_surface.trailing_edge_thickness[idx].item()

            # # Format the textbox text
            # textstr = (f"Upper coeffs: {upper_coeffs.round(4)}\n"
            #     f"Lower coeffs: {lower_coeffs.round(4)}\n"
            #     f"LE weight:       {w_le:.4f}\n"
            #     f"TE thickness:    {t_te:.4f}")

            # # Add textbox under the plot
            # plt.subplots_adjust(bottom=0.225, top=0.9)  # Adjust bottom margin to create space
            # plt.figtext(0.2, 0.03, textstr, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))

            # Format as aligned columns (monospace helps alignment)
            row_format = "{:<14} " + " ".join(["{:>8.4f}"] * len(upper_coeffs))

            textstr = (
                row_format.format("Upper coeffs:", *upper_coeffs) + "\n" +
                row_format.format("Lower coeffs:", *lower_coeffs) + "\n" +
                f"{'LE weight:':<15} {w_le:>8.4f}\n"
                f"{'TE thickness:':<14} {t_te:>8.4f}"
            )
            plt.subplots_adjust(bottom=0.245, top=0.925)  # Adjust bottom margin to create space
            plt.figtext(
                0.1, 0.0275, textstr, fontsize=10,
                # fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white"),
                linespacing=1.5,
            )

        if save_dir is not None:
            filepath = f"{save_dir}"
            fig.savefig(filepath, )
        return fig, ax

    @staticmethod
    def _cst_design_matrix(x: torch.Tensor, n_coefficients: int, n1: float, n2: float) -> torch.Tensor:
        """CST basis C(x) * binom(n, k) * x^k * (1 - x)^(n - k) with class
        function C(x) = x^n1 * (1 - x)^n2; x [B, N] -> [B, N, K]."""
        dtype, device = x.dtype, x.device
        k = torch.arange(n_coefficients, device=device, dtype=dtype)  # [K]
        n = n_coefficients - 1
        n_plus_1 = torch.full((n_coefficients,), n + 1.0, dtype=dtype, device=device)
        binom = torch.exp(
            torch.lgamma(n_plus_1)
            - torch.lgamma(k + 1.0)
            - torch.lgamma(n_plus_1 - k)
        ).unsqueeze(0)  # [1, K]
        Cx = torch.pow(x, n1) * torch.pow(1.0 - x, n2)  # [B, N]
        Bx = torch.pow(x.unsqueeze(-1), k) * torch.pow(1.0 - x.unsqueeze(-1), n - k)  # [B, N, K]
        return Cx.unsqueeze(-1) * Bx * binom  # [B, N, K]

    @classmethod
    def _least_squares_system(
        cls,
        upper_points: torch.Tensor,
        lower_points: torch.Tensor,
        n_coefficients: int = 8,
        n1: float = 0.5,
        n2: float = 1.0,
        trailing_edge_solution: Literal["fit", "data"] = "data",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """The joint least-squares problem M c = y that :meth:`fit` solves with
        Kulfan modifiers (see the equation in its docstring).

        Args:
            upper_points (torch.Tensor): Upper surface points [B, N_u, 2].
            lower_points (torch.Tensor): Lower surface points [B, N_l, 2].
            n_coefficients (int): CST coefficients per surface, K.
            n1 (float): Class exponent near x=0.
            n2 (float): Class exponent near x=1.
            trailing_edge_solution (Literal["fit", "data"]): With ``"data"``
                the trailing-edge thickness is taken from the data and moved
                to the right-hand side; with ``"fit"`` it is an unknown.

        Returns:
            Tuple: ``M`` [B, N_u + N_l, 2K+1 (+1 for "fit")], ``y``
            [B, N_u + N_l, 1] and the trailing-edge thickness taken from the
            data [B, 1] (None for ``"fit"``). Unknowns c = [a_u (K), a_l (K),
            w_le (, t_te)].
        """
        x_upper = upper_points[..., 0]  # [B, N_u]
        x_lower = lower_points[..., 0]  # [B, N_l]
        y_upper = upper_points[..., 1]  # [B, N_u]
        y_lower = lower_points[..., 1]  # [B, N_l]

        batch_size = upper_points.shape[0]
        dtype = upper_points.dtype
        device = upper_points.device
        n = n_coefficients - 1

        Mx_upper = cls._cst_design_matrix(x_upper, n_coefficients, n1, n2)  # [B, N_upper, K]
        Mx_lower = cls._cst_design_matrix(x_lower, n_coefficients, n1, n2)  # [B, N_lower, K]

        # Shared LE modifier weights
        le_mod_upper = x_upper * torch.pow(1.0 - x_upper, n + 0.5)  # [N_upper]
        le_mod_lower = x_lower * torch.pow(1.0 - x_lower, n + 0.5)  # [N_lower]

        # TE modifier weights (with sign for surface)
        te_mod_upper = x_upper / 2.0  # [1, N_upper] (positive for upper)
        te_mod_lower = -x_lower / 2.0  # [1, N_lower] (negative for lower)

        te_thickness = None
        # If using data-driven TE solution to avoid negative solution, move
        # known TE contribution to RHS by subtracting it from the targets
        if trailing_edge_solution == "data":
            # Pre-determine trailing edge thickness from data
            te_thickness = (
                y_upper[..., -1] - y_lower[..., -1]
            ).round(decimals=6).clamp_min(0.0).unsqueeze(-1)  # [B, 1]

            # Known TE contribution moved to RHS, so subtract here:
            # upper uses +x/2 * t_te, lower uses -x/2 * t_te
            y_upper = y_upper - te_mod_upper * te_thickness
            y_lower = y_lower - te_mod_lower * te_thickness

        # Zeros for the off-diagonal blocks
        # zeros_upper: [B, N_upper, K]
        zeros_upper = torch.zeros(
            batch_size, x_upper.size(-1), n_coefficients, device=device, dtype=dtype,
        )
        # zeros_lower: [B, N_lower, K]
        zeros_lower = torch.zeros(
            batch_size, x_lower.size(-1), n_coefficients, device=device, dtype=dtype
        )

        # Construct the Upper Block: [Mx_upper | 0 | le_mod]
        # Dimensions: [B, N_upper, K + K + 1] = [B, N_upper, 2K+1]
        M_upper = torch.cat(
            [
                Mx_upper,                     # Upper coeffs basis
                zeros_upper,                  # Lower coeffs basis (zeros)
                le_mod_upper.unsqueeze(-1),   # Shared LE weight basis
                # te_mod_upper.unsqueeze(-1),   # Shared TE thickness basis, moved to RHS
            ],
            dim=-1,
        )  # [B, N_upper, 2K+1]

        # Construct the Lower Block: [0 | Mx_lower | le_mod]
        # Dimensions: [B, N_lower, 2K+1]
        M_lower = torch.cat(
            [
                zeros_lower,                  # Upper coeffs basis (zeros)
                Mx_lower,                     # Lower coeffs basis
                le_mod_lower.unsqueeze(-1),   # Shared LE weight basis
                # te_mod_lower.unsqueeze(-1),   # Shared TE thickness basis, moved to RHS
            ],
            dim=-1,
        )  # [B, N_lower, 2K+1]

        # If solving for TE thickness, add TE modifier to design matrix
        if trailing_edge_solution == "fit":
            # [Mx_upper | 0 | le_mod | te_mod]
            M_upper = torch.cat(
                [
                    M_upper,
                    te_mod_upper.unsqueeze(-1)  # Shared TE thickness basis
                ],
                dim=-1
            )  # [B, N_upper, 2K+2]
            # [Mx_lower | 0 | le_mod | te_mod]
            M_lower = torch.cat(
                [
                    M_lower,
                    te_mod_lower.unsqueeze(-1)  # Shared TE thickness basis
                ],
                dim=-1
            )  # [B, N_lower, 2K+2]

        # Combined design matrix and targets
        M_combined = torch.cat([M_upper, M_lower], dim=1)  # [1, N_upper + N_lower, 2*K+1(2)]
        y_combined = torch.cat([y_upper, y_lower], dim=1).unsqueeze(-1)  # [1, N_total, 1] adjusted for known TE contribution
        return M_combined, y_combined, te_thickness

    @classmethod
    def thickness_rows(
        cls,
        x: np.ndarray,
        te_thickness: float = 0.0,
        n_coefficients: int = 8,
        n1: float = 0.5,
        n2: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Thickness as a linear function of the unknowns of :meth:`fit`.

        With Kulfan modifiers and ``trailing_edge_solution="data"`` the
        unknowns are c = [a_u (K), a_l (K), w_le], and

            t(x) = y_upper(x) - y_lower(x) = T(x) c + t0(x),
            T(x) = [B(x), -B(x), 0],  t0(x) = t_te * x,

        with B the CST basis. The leading-edge modifier is shared by both
        surfaces and cancels. This is the Kulfan part of
        `least_squares_without_crossing`.

        Args:
            x (np.ndarray): Chordwise check points [N].
            te_thickness (float): Trailing-edge thickness t_te.
            n_coefficients (int): CST coefficients per surface, K.
            n1 (float): Class exponent near x=0.
            n2 (float): Class exponent near x=1.

        Returns:
            Tuple[np.ndarray, np.ndarray]: ``T`` [N, 2K+1] and ``t0`` [N], float64.
        """
        x = torch.as_tensor(np.asarray(x, dtype=np.float64)).reshape(1, -1)
        basis = cls._cst_design_matrix(x, n_coefficients, n1, n2)[0].numpy()  # [N, K]
        T = np.hstack([basis, -basis, np.zeros((basis.shape[0], 1))])
        return T, te_thickness * x[0].numpy()

    @staticmethod
    def wedge_row(n_coefficients: int = 8) -> np.ndarray:
        """The trailing-edge wedge a_u[-1] - a_l[-1] as a row in the unknowns
        of :meth:`thickness_rows`. Near a closed trailing edge the thickness
        is (1 - x) times this wedge."""
        row = np.zeros(2 * n_coefficients + 1)
        row[n_coefficients - 1], row[2 * n_coefficients - 1] = 1.0, -1.0
        return row

    @staticmethod
    def least_squares_without_crossing(
        M: np.ndarray,
        y: np.ndarray,
        T: np.ndarray,
        t0: np.ndarray,
        wedge_row: np.ndarray | None = None,
        bound: np.ndarray | float = 0.0,
        max_iter: int = 30,
        tol: float = 1e-10,
    ) -> tuple[np.ndarray, list]:
        """Least-squares fit whose surfaces do not cross.

        Solves ``min ||M c - y||`` subject to ``T c + t0 >= bound``, for any
        parameterization whose fit is linear least squares in c and whose
        thickness is linear in c: t(x) = T(x) c + t0(x). Without a crossing the
        plain least-squares solution is returned, so a fit that does not cross is
        unchanged. Otherwise the result is the fit closest to the data (in the
        least-squares sense) among those with t >= bound at every row of T.

        Active-set method:

        1. Solve without constraints.
        2. If the thickness at the row closest to the trailing edge (the last
           row of T) is negative and ``wedge_row @ c < 0``, add the constraint
           ``wedge_row @ c >= 0``. A crossing caused by a negative trailing-edge
           wedge reaches a closed trailing edge, and no finite set of thickness
           rows can hold it there.
        3. Otherwise add ``t >= bound`` at the most negative row.
        4. Solve with the active constraints as equalities
           (:func:`equality_constrained_lstsq`); drop the constraint with the
           most negative Lagrange multiplier while any is negative.
        5. Repeat from 2 until nothing crosses.

        The parameterization supplies only M, y, T, t0 and the wedge row; for
        Kulfan CST these come from `_least_squares_system`, `thickness_rows`
        and `wedge_row`. The solver itself knows nothing about Kulfan. It is a
        method of this class while the Kulfan repair is its only user; it moves
        to `numfoil.geometry.fitting` when another parameterization uses it.

        Args:
            M (np.ndarray): Design matrix [N_data, P].
            y (np.ndarray): Targets [N_data].
            T (np.ndarray): Thickness rows [N_check, P], at check points ordered
                by increasing x, without the leading and trailing edge points.
            t0 (np.ndarray): Thickness offset [N_check].
            wedge_row (np.ndarray, optional): Trailing-edge wedge as a row [P];
                only for a closed trailing edge.
            bound (np.ndarray | float): Minimum thickness per check point.
            max_iter (int): Maximum number of constraints added.
            tol (float): Thickness below ``bound - tol`` counts as crossing.

        Returns:
            tuple[np.ndarray, list]: Coefficients [P] and the active constraints
                (row indices of T, and ``"wedge"``).
        """
        M, y, T, t0 = (np.asarray(a, dtype=np.float64) for a in (M, y, T, t0))
        bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), t0.shape)
        c = np.linalg.lstsq(M, y, rcond=None)[0]
        rows, rhs, active = [], [], []
        for _ in range(max_iter):
            gap = T @ c + t0 - bound
            i = int(np.argmin(gap))
            if gap[i] >= -tol:
                return c, active
            if wedge_row is not None and "wedge" not in active and wedge_row @ c < 0 and gap[-1] < 0:
                rows.append(np.asarray(wedge_row, dtype=np.float64)); rhs.append(0.0); active.append("wedge")
            else:
                rows.append(T[i]); rhs.append(bound[i] - t0[i]); active.append(i)
            while True:
                G, h = np.array(rows), np.array(rhs)
                c = equality_constrained_lstsq(M, y, G, h)
                # KKT: M^T (M c - y) = G^T lam; a negative multiplier means the
                # constraint pushes the wrong way and is not needed.
                lam = np.linalg.lstsq(G.T, M.T @ (M @ c - y), rcond=None)[0]
                if len(rows) == 1 or lam.min() >= -1e-12:
                    break
                j = int(np.argmin(lam))
                rows.pop(j); rhs.pop(j); active.pop(j)
        warnings.warn(f"least_squares_without_crossing: still crossing after {max_iter} constraints.")
        return c, active

    @classmethod
    def fit(
        cls,
        upper_points: torch.Tensor | np.ndarray,
        lower_points: torch.Tensor | np.ndarray,
        n_coefficients: int = 8,
        *,
        use_kulfan_modifiers: bool = True,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        name: Optional[str | list[str]] = None,
        n1: float = 0.5,
        n2: float = 1.0,
        device: Optional[torch.device | str] = None,
        rcond: Optional[float] = None,
        repair_negative_thickness: bool = False,
        zero_te_wedge: bool = False,
        thickness_repair: Literal["local", "constrained"] = "local",
    ) -> "TorchKulfanAirfoil":
        """Jointly fit upper and lower surfaces to Selig-format coordinates with
        shared Kulfan modifiers for leading and trailing edge.

        ! MAKE SURE THE INPUT DATA IS CLEANED AND NORMALIZED FFS!

        This method solves a single least squares problem for both surfaces,
        ensuring the leading-edge weight and trailing-edge thickness are shared.
        The design matrix stacks upper and lower bases vertically, with shared
        LE/TE columns.

        The least-squares system solves, for each batch element, the block-linear
        problem:

        :math:`\begin{bmatrix} M_{upper} & w_{le,upper} & t_{te,upper} \\
                  M_{lower} & w_{le,lower} & t_{te,lower} \end{bmatrix}
         \begin{bmatrix} a_u \\ a_l \\ w_{le} \\ t_{te} \end{bmatrix}
         = \begin{bmatrix} y_{upper} \\ y_{lower} \end{bmatrix}`,

         or simpler:
            M θ = y,
            θ = [a_u, a_l, w_le, t_te]^T,

         where:
            - a_u ∈ R^{K} are the upper CST coefficients,
            - a_l ∈ R^{K} are the lower CST coefficients,
            - w_le is the shared leading-edge weight,
            - t_te is the shared trailing-edge thickness magnitude (sign handled
              via the row construction: +x/2 for the upper rows, -x/2 for the lower rows).

        Args:
            upper_points (torch.Tensor | np.ndarray):
                Upper surface points [(B,) N, 2].
            lower_points (torch.Tensor | np.ndarray):
                Lower surface points [(B,) N, 2].
            n_coefficients (int):
                Number of CST coefficients per surface.
            use_kulfan_modifiers (bool):
                Fit KulfanModifiedCST when True.
            n1 (float):
                Class exponent near x=0.
            n2 (float):
                Class exponent near x=1.
            device (torch.device | str, optional):
                Target device.
            rcond (float, optional):
                Cutoff for least squares.
            trailing_edge_solution (Literal["fit", "data"]):
                Whether to fit the trailing edge or use data-driven approach.
            repair_negative_thickness (bool):
                If True, airfoils whose fit has negative thickness are repaired
                locally and refitted (see :meth:`_force_positive_thickness`).
                All other airfoils are unaffected.
            zero_te_wedge (bool):
                If True, constrain the last upper and lower CST coefficients to
                be equal, i.e. a zero trailing-edge wedge angle (only with
                ``use_kulfan_modifiers``). Used by the thickness repair.
            thickness_repair (Literal["local", "constrained"]):
                How ``repair_negative_thickness`` repairs a crossing fit (see
                :meth:`_force_positive_thickness`). ``"local"`` (default):
                zero-wedge refit, then local corrections and refits.
                ``"constrained"``: the least-squares fit to the data with
                thickness >= 0 (opt-in, not used for the GADes datasets).

        Returns:
            TorchKulfanAirfoil: Fitted model.

        Raises:
            ValueError: If insufficient points or surfaces overlap.

        NOTE: Solving for all parameters resulted in the trailing edge being
        unconstraint, allowing negative values. To fix this, the trailing edge
        thickness is first determined from the data (distance between upper and
        lower surfaces at x=1), and then the fit is performed with this value
        fixed, solving only for the CST coefficients and leading edge weight.
        The alternative is just taking the absolute value of the solution for
        t_te, but this changes the geometry slightly. Differences are small, but
        present nonetheless.
        """
        target_device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if upper_points.ndim > 3 or upper_points.shape[-1] != 2 or \
           lower_points.ndim > 3 or lower_points.shape[-1] != 2:
            raise ValueError(
                "coordinates must have shape [N, 2], but got:\n"
                f" upper_points.shape={upper_points.shape}, "
                f" lower_points.shape={lower_points.shape}"
            )

        if zero_te_wedge and not use_kulfan_modifiers:
            raise ValueError("zero_te_wedge requires use_kulfan_modifiers=True.")
        if thickness_repair not in ("local", "constrained"):
            raise ValueError(
                f"Invalid thickness_repair: {thickness_repair}. Must be 'local' or 'constrained'."
            )

        if trailing_edge_solution not in ("fit", "data"):
            raise ValueError(
                f"Invalid trailing_edge_solution: {trailing_edge_solution}. "
                "Must be 'fit' or 'data'."
            )

        # todo: this one needs work
        # if not (
        #         torch.all(  # all x in [0, 1]
        #             (0 <= pts[..., 0])     # x >= 0
        #             & (pts[..., 0] <= 1)   # x <= 1
        #         )
        #     or
        #         torch.all(  # all x1 in (0, eps)
        #             all(0 < pts[..., 0, 0].item() < eps)
        #         )
        #     or
        #         torch.all(  # all x1 in (0, eps)
        #             all(eps < pts[..., -1, 1].item() < 1)
        #         )
        #     ) for pts in (upper_points, lower_points):
        #     raise ValueError("x-coordinates must be in [0, 1] and endpoints should be at x = 0 and 1.")

        def _ensure_batched(points: torch.Tensor, name: str) -> torch.Tensor:
            pts = torch.as_tensor(points, dtype=torch.float32, device=target_device)
            if pts.ndim == 2:
                pts = pts.unsqueeze(0)
            if pts.ndim != 3 or pts.shape[-1] != 2:
                raise ValueError(
                    f"{name} must have shape [N, 2] or [B, N, 2]; received {tuple(points.shape)}"
                )
            return pts  # [B, N, 2]

        upper_points = _ensure_batched(upper_points, "upper_points")
        lower_points = _ensure_batched(lower_points, "lower_points")
        if upper_points.shape[0] != lower_points.shape[0]:
            raise ValueError(
                "Upper and lower surfaces must share the same batch size; "
                f"got {upper_points.shape[0]} and {lower_points.shape[0]}."
            )
        min_samples = n_coefficients + (2 if use_kulfan_modifiers else 0)
        if upper_points.shape[-2] < min_samples or lower_points.shape[-2] < min_samples:
            raise ValueError(
                "Insufficient points to fit requested order. "
                f"Need at least {min_samples} points per surface for "
                f"{n_coefficients} coefficients, got "
                f"{upper_points.shape[-2]} and {lower_points.shape[-2]}."
            )

        dtype = upper_points.dtype
        eps = torch.finfo(dtype).eps

        if use_kulfan_modifiers:
            M_combined, y_combined, te_thickness = cls._least_squares_system(
                upper_points, lower_points, n_coefficients, n1, n2, trailing_edge_solution
            )

            if zero_te_wedge:
                # Equality constraint a_u[-1] = a_l[-1]: merge the two columns
                # into one shared coefficient, solve, then copy it back.
                i_u, i_l = n_coefficients - 1, 2 * n_coefficients - 1
                M_combined = torch.cat(
                    [
                        M_combined[..., :i_u],
                        M_combined[..., i_u:i_u + 1] + M_combined[..., i_l:i_l + 1],
                        M_combined[..., i_u + 1:i_l],
                        M_combined[..., i_l + 1:],
                    ],
                    dim=-1,
                )

            # Solve joint least squares
            solution = torch.linalg.lstsq(M_combined, y_combined, rcond=rcond).solution.squeeze()  # [B>1, 2*K+1(2)]
            if zero_te_wedge:
                solution = torch.cat(
                    [solution[..., :i_l], solution[..., i_u:i_u + 1], solution[..., i_l:]], dim=-1
                )

            # Extract parameters
            upper_coeffs = solution[..., :n_coefficients]
            lower_coeffs = solution[..., n_coefficients : 2 * n_coefficients]

            if trailing_edge_solution == "fit":
                # te_thickness = torch.abs(solution[..., -1])
                te_thickness = solution[..., -1].clamp_min(0.0)
                # Ensure TE thickness is positive
                le_weight = solution[..., -2]
            else:
                te_thickness = te_thickness.squeeze(-1)  # [B]
                le_weight = solution[..., -1]

            # first coefficient on either side must be clamped
            upper_coeffs[..., 0] = torch.clamp(upper_coeffs[..., 0], min=eps)
            lower_coeffs[..., 0] = torch.clamp(lower_coeffs[..., 0], max=-eps)

            upper_curve = KulfanModifiedCST(
                coefficients=upper_coeffs,
                leading_edge_weight=le_weight,
                trailing_edge_thickness=te_thickness,
                surface_type="upper",
                n1=n1,
                n2=n2,
                device=target_device,
            )
            lower_curve = KulfanModifiedCST(
                coefficients=lower_coeffs,
                leading_edge_weight=le_weight,
                trailing_edge_thickness=te_thickness,
                surface_type="lower",
                n1=n1,
                n2=n2,
                device=target_device,
            )
        else:
            # Plain CST: no shared modifiers
            Mx_upper = cls._cst_design_matrix(upper_points[..., 0], n_coefficients, n1, n2)  # [B, N_u, K]
            Mx_lower = cls._cst_design_matrix(lower_points[..., 0], n_coefficients, n1, n2)  # [B, N_l, K]
            y_upper, y_lower = upper_points[..., 1], lower_points[..., 1]
            M_combined = torch.cat([Mx_upper, Mx_lower], dim=0)
            y_combined = torch.cat([y_upper, y_lower], dim=0).unsqueeze(-1)
            solution = torch.linalg.lstsq(M_combined, y_combined, rcond=rcond).solution.squeeze(-1)
            upper_coeffs = solution[:n_coefficients]
            lower_coeffs = solution[n_coefficients:]
            le_weight = torch.tensor(0.0, device=target_device, dtype=dtype)
            te_thickness = torch.tensor(0.0, device=target_device, dtype=dtype)

            upper_curve = TorchCSTCurve(upper_coeffs, n1=n1, n2=n2, device=target_device)
            lower_curve = TorchCSTCurve(lower_coeffs, n1=n1, n2=n2, device=target_device)

        airfoil = cls(
            upper_surface=upper_curve,
            lower_surface=lower_curve,
            device=target_device,
            name=name,
        )
        if repair_negative_thickness:
            airfoil._force_positive_thickness(
                upper_points, lower_points,
                trailing_edge_solution=trailing_edge_solution, rcond=rcond,
                method=thickness_repair,
            )
        return airfoil

    def _force_positive_thickness(
        self,
        upper_points: Optional[torch.Tensor] = None,
        lower_points: Optional[torch.Tensor] = None,
        n_points: int = 512,
        max_passes: int = 5,
        locality_sigma: float = 0.3,
        edge_power: float = 0.4,
        trailing_edge_solution: Literal["fit", "data"] = "data",
        rcond: Optional[float] = None,
        method: Literal["local", "constrained"] = "local",
    ) -> None:
        """Remove negative thickness from fitted airfoils.

        A least-squares fit can cross its surfaces near a thin trailing edge
        even when the points it was fitted to do not cross (UIUC ``mh150`` and
        ``naca63206``: -1e-4 and -3e-4 chord at x > 0.98, after the point repair
        in ``GADes.KulfanAirfoilDataset``). Only airfoils whose thickness is
        negative somewhere between the leading and trailing edge (checked on a
        cosine grid of ``n_points``) are changed; all others keep their
        parameters exactly.

        1. **Crossing at a closed trailing edge.** Near x=1 the thickness is
           ``t_te * x + (1 - x) * (a_u[-1] - a_l[-1])``, so with ``t_te = 0``
           a last upper CST coefficient below the last lower one (a negative
           wedge angle) crosses the surfaces all the way to x=1. If the data
           points are given, such airfoils are refitted with
           ``a_u[-1] = a_l[-1]`` (zero wedge angle). This is the least-squares
           fit to the data among fits with a non-negative wedge angle: with a
           single violated linear constraint, the optimum lies on its boundary.
        2. **Any crossing left.** Sample both fitted surfaces, open the worst
           crossing with
           :func:`numfoil.data.repair.repair_negative_thickness_points_torch`
           (``min_thickness=None``: the most negative thickness t becomes
           +|t|, with a smooth correction that is zero at the leading and
           trailing edge; same settings as the point repair in GADes), refit
           the samples, and repeat at most ``max_passes`` times. This step
           alone cannot remove a crossing at a closed trailing edge, because
           its correction vanishes at x=1 faster than the crossing does.

        With ``method="constrained"`` (opt-in) neither step runs. Each crossing
        airfoil is refitted to its data with the constraint thickness >= 0, by
        `least_squares_without_crossing` on
        :meth:`_least_squares_system`, :meth:`thickness_rows` and
        :meth:`wedge_row`, checked at 4001 cosine-spaced x plus 400 points
        close to x=1. The result is the least-squares fit to the data that
        does not cross. For a crossing caused by a negative wedge it is the
        zero-wedge fit of step 1; for a crossing elsewhere it adds the fewest
        thickness constraints needed, instead of a correction field.

        Args:
            upper_points (torch.Tensor, optional): Data the airfoils were
                fitted to, ``[B, N, 2]``. Needed for step 1.
            lower_points (torch.Tensor, optional): Same, lower surface.
            n_points (int): Number of cosine-spaced chordwise samples.
            max_passes (int): Maximum repair-and-refit passes in step 2.
            locality_sigma (float): Gaussian width of the correction (chord).
            edge_power (float): Sharpness of the leading/trailing-edge tapers.
            trailing_edge_solution (Literal["fit", "data"]): TE handling for refit.
            rcond (float, optional): Cutoff for least squares in the refits.
            method (Literal["local", "constrained"]): Steps 1 and 2 (default),
                or the constrained least-squares refit, which needs the data
                points and ``trailing_edge_solution="data"``.

        Returns:
            None. Updates this instance in place.
        """
        if method not in ("local", "constrained"):
            raise ValueError(f"Invalid method: {method}. Must be 'local' or 'constrained'.")
        if method == "constrained" and (upper_points is None or lower_points is None):
            raise ValueError('method="constrained" needs the data points.')
        if method == "constrained" and trailing_edge_solution != "data":
            raise ValueError('method="constrained" needs trailing_edge_solution="data".')
        dtype = self.upper_surface.coefficients.dtype
        x = torch.as_tensor(cosine_spacing(0, 1, n_points), dtype=dtype, device=self.device)
        n1 = float(getattr(self.upper_surface, "n1", 0.5))
        n2 = float(getattr(self.upper_surface, "n2", 1.0))
        names = self.name if isinstance(self.name, list) else [self.name] * self.batch_size
        fit_kwargs = dict(
            n_coefficients=self.upper_surface.coefficients.shape[-1],
            use_kulfan_modifiers=True,
            trailing_edge_solution=trailing_edge_solution,
            n1=n1,
            n2=n2,
            device=self.device,
            rcond=rcond,
            repair_negative_thickness=False,
        )

        def negative() -> torch.Tensor:
            thickness = self.thickness_at(x).reshape(-1, n_points)
            return torch.where(thickness[:, 1:-1].amin(dim=-1) < 0)[0]

        def replace(idx: torch.Tensor, refit: "TorchKulfanAirfoil") -> None:
            params = self.parameters.reshape(self.batch_size, -1).clone()
            params[idx] = refit.parameters.reshape(len(idx), -1).to(params.dtype)
            new = type(self).from_tensor(
                params if self.is_batched else params.squeeze(0),
                name=self.name, n1=n1, n2=n2, device=self.device,
            )
            self.upper_surface = new.upper_surface
            self.lower_surface = new.lower_surface

        bad = negative()
        if len(bad) == 0:
            return
        repaired = bad.tolist()

        if method == "constrained":
            n_coefficients = fit_kwargs["n_coefficients"]
            eps = torch.finfo(dtype).eps
            x_check = np.unique(np.concatenate(
                [cosine_spacing(0, 1, 4001), 1.0 - np.logspace(-6, -2, 400)]
            ))[1:-1]  # without the leading and trailing edge points
            T, x_te = type(self).thickness_rows(x_check, 1.0, n_coefficients, n1, n2)  # t0 = t_te * x
            params = []
            for i in repaired:
                M, y, te_thickness = type(self)._least_squares_system(
                    upper_points[i:i + 1].to(torch.float64), lower_points[i:i + 1].to(torch.float64),
                    n_coefficients, n1, n2, "data",
                )
                te_thickness = float(te_thickness.reshape(-1)[0])
                c, _ = type(self).least_squares_without_crossing(
                    M[0].cpu().numpy(), y[0, :, 0].cpu().numpy(), T, te_thickness * x_te,
                    wedge_row=type(self).wedge_row(n_coefficients) if te_thickness == 0.0 else None,
                )
                # first coefficient on either side clamped, as in fit
                c[0], c[n_coefficients] = max(c[0], eps), min(c[n_coefficients], -eps)
                params.append(np.append(c, te_thickness))
            replace(bad, type(self).from_tensor(
                torch.tensor(np.array(params), dtype=dtype, device=self.device),
                n1=n1, n2=n2, device=self.device,
            ))
            bad = negative()
            max_passes = 0  # no local passes after the constrained refit

        # Step 1: negative trailing-edge wedge angle -> refit the data with zero wedge.
        if method == "local" and upper_points is not None and lower_points is not None:
            a_u = self.upper_surface.coefficients.reshape(self.batch_size, -1)[bad, -1]
            a_l = self.lower_surface.coefficients.reshape(self.batch_size, -1)[bad, -1]
            wedge = bad[a_u < a_l]
            if len(wedge):
                replace(wedge, type(self).fit(
                    upper_points=upper_points[wedge],
                    lower_points=lower_points[wedge],
                    zero_te_wedge=True,
                    **fit_kwargs,
                ))
                bad = negative()

        # Step 2: local repair of the fitted samples and refit.
        for _ in range(max_passes):
            if len(bad) == 0:
                break
            y_u, y_l = self.forward(x)
            y_u, y_l = y_u.reshape(-1, n_points)[bad], y_l.reshape(-1, n_points)[bad]
            x_b = x.expand(len(bad), -1)
            upper_fixed, lower_fixed = fix_t(
                upper_points=torch.stack([x_b, y_u], dim=-1),
                lower_points=torch.stack([x_b, y_l], dim=-1),
                min_thickness=None,
                weighting="edge_anchored",
                locality_sigma=locality_sigma,
                edge_power=edge_power,
            )
            replace(bad, type(self).fit(
                upper_points=upper_fixed, lower_points=lower_fixed, **fit_kwargs
            ))
            bad = negative()

        label = ", ".join(str(names[i] if names[i] is not None else i) for i in repaired)
        warnings.warn(
            f"TorchKulfanAirfoil.fit: negative thickness in {len(repaired)} fitted "
            f"airfoil(s) ({label}); repaired and refitted.",
            RuntimeWarning,
        )
        if len(bad):
            label = ", ".join(str(names[i] if names[i] is not None else i) for i in bad.tolist())
            warnings.warn(
                f"TorchKulfanAirfoil.fit: negative thickness left after repair in: {label}.",
                RuntimeWarning,
            )


class TorchPARSECAirfoil(nn.Module):
    """Batched PARSEC airfoil (upper + lower surface).

    This class supports the classic PARSEC trailing-edge ordinate `y_te`, but
    defaults to the common *chord-line* convention where the camber-line
    trailing edge lies on the x-axis.

    PARSEC nomenclature used here (requested symbols):
        - `r_le`  : leading edge radius
        - `x_z_u`, `y_z_u` : upper crest ("z") location and ordinate
        - `k_z_u` : upper crest curvature, $k := y''_u(x_z_u)$
        - `x_z_l`, `y_z_l` : lower crest location and ordinate
        - `k_z_l` : lower crest curvature, $k := y''_l(x_z_l)$
        - `y_te`  : camber-line trailing-edge ordinate (a.k.a. `z_te`)
        - `t_te`  : trailing edge thickness (gap)
        - `theta_te` : trailing edge camber-line angle (theta; alpha reserved)
        - `gamma_te` : trailing edge wedge angle (gamma)

    Coordinate convention (important):
        The chord line is defined to be the x-axis from (0,0) → (1,0).
        Under this convention, the *default* is `y_te = 0`, i.e. the camber-line
        trailing edge is at (1, 0).

        If you pass a nonzero `y_te`, the airfoil is still well-defined: it
        simply shifts the camber-line trailing edge to (1, y_te).

    Trailing edge relations used to translate airfoil-level parameters into
    per-surface PARSEC constraints:

        $$
        y_{te}^u = y_{te} + \frac{t_{te}}{2},\quad
        y_{te}^l = y_{te} - \frac{t_{te}}{2}
        $$

        $$
        \left.\frac{dy_u}{dx}\right|_{x=1} = \tan\left(\theta_{te}+\frac{\gamma_{te}}{2}\right),\quad
        \left.\frac{dy_l}{dx}\right|_{x=1} = \tan\left(\theta_{te}-\frac{\gamma_{te}}{2}\right)
        $$

    Curvature definition (surface-level):

        $$
        \kappa(x) = \frac{y''(x)}{\left(1 + (y'(x))^2\right)^{3/2}}
        $$

    Args:
        upper_surface [TorchPARSECCurve]: PARSEC upper surface curve.
        lower_surface [TorchPARSECCurve]: PARSEC lower surface curve.
        device [Optional[torch.device | str]]: Target device.
    """

    def __init__(
        self,
        upper_surface: TorchPARSECCurve,
        lower_surface: TorchPARSECCurve,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.upper_surface = upper_surface.to(device=self.device)
        self.lower_surface = lower_surface.to(device=self.device)
        self.eps = getattr(self.upper_surface, "eps", torch.finfo(torch.float32).eps)
        self._validate_curves()

    def _validate_curves(self) -> None:
        if self.upper_surface.batch_size != self.lower_surface.batch_size:
            raise ValueError(
                "Upper and lower surfaces must have the same batch size, "
                f"got {self.upper_surface.batch_size} and {self.lower_surface.batch_size}."
            )

        # Similar to `TorchKulfanAirfoil`, certain airfoil-level quantities must be
        # shared between upper and lower surfaces. For PARSEC this includes a
        # single leading-edge radius.
        if not torch.allclose(
            self.upper_surface.r_le,
            self.lower_surface.r_le,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                "PARSEC airfoil requires a shared leading-edge radius `r_le` "
                "between upper and lower surfaces."
            )

    @property
    def batch_size(self) -> int:
        return self.upper_surface.batch_size

    @property
    def is_batched(self) -> bool:
        return self.batch_size > 1

    @classmethod
    def from_parsec_tensor(
        cls,
        parameters: torch.Tensor | np.ndarray,
        *,
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> "TorchPARSECAirfoil":
        """Create PARSEC airfoil from a parameter tensor.

        This now delegates parsing/defaulting to `ParsecParams.from_tensor(...)`.
        """
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        parsec = PARSEC.from_tensor(parameters).to(device=target_device, dtype=torch.float32)
        return cls.from_parsec(parsec, angles_in_degrees=angles_in_degrees, device=target_device)


    @classmethod
    def from_parsec(
        cls,
        params: PARSEC,
        *,
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> "TorchPARSECAirfoil":
        """Construct a PARSEC airfoil directly from a `PARSEC` object.

        This is the “clean core” constructor: all unpacking/defaulting lives in
        `PARSEC`, while this method focuses only on the PARSEC geometry
        relations and surface construction.
        """
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        p = params.to(device=target_device, dtype=torch.float32)

        # Enforce non-negative thickness (gap).
        t_te = torch.abs(p.t_te)

        # Convert angles if needed.
        theta = p.theta_te
        gamma = p.gamma_te
        if angles_in_degrees:
            theta = theta * torch.pi / 180.0
            gamma = gamma * torch.pi / 180.0

        # Per-surface TE ordinates (upper/lower).
        y_te_u = p.y_te + t_te / 2.0
        y_te_l = p.y_te - t_te / 2.0

        # Per-surface TE slopes.
        dy_te_u = torch.tan(theta + gamma / 2.0)
        dy_te_l = torch.tan(theta - gamma / 2.0)

        upper = TorchPARSECCurve(
            r_le=p.r_le,
            x_z=p.x_z_u,
            y_z=p.y_z_u,
            k_z=p.k_z_u,
            y_te=y_te_u,
            dy_te=dy_te_u,
            surface_type="upper",
            device=target_device,
        )
        lower = TorchPARSECCurve(
            r_le=p.r_le,
            x_z=p.x_z_l,
            y_z=p.y_z_l,
            k_z=p.k_z_l,
            y_te=y_te_l,
            dy_te=dy_te_l,
            surface_type="lower",
            device=target_device,
        )
        return cls(upper, lower, device=target_device)

    @classmethod
    def from_parsec_params(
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
        angles_in_degrees: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> "TorchPARSECAirfoil":
        """Construct a PARSEC airfoil from named parameters (keyword-only).

        This remains for backwards compatibility, but is now implemented via
        `ParsecParams.from_values(...)` + `from_parsec(...)`.
        """
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        parsec = PARSEC.from_values(
            r_le=r_le,
            x_z_u=x_z_u, y_z_u=y_z_u, k_z_u=k_z_u,
            x_z_l=x_z_l, y_z_l=y_z_l, k_z_l=k_z_l,
            y_te=y_te, t_te=t_te,
            theta_te=theta_te, gamma_te=gamma_te,
            device=target_device,
        )
        return cls.from_parsec(parsec, angles_in_degrees=angles_in_degrees, device=target_device)

    @classmethod
    def fit(
        cls,
        coordinates: torch.Tensor | np.ndarray,
        n_fit_points: int = 200,
        max_iter: int = 300,
        *,
        device: Optional[torch.device | str] = None,
        lr: float = 1.0,
        n_te_points: int = 16,
        n_le_points: int = 16,
        n_crest_points: int = 21,
    ) -> "TorchPARSECAirfoil":
        """Fit a PARSEC airfoil to Selig-format coordinates.

        Input must be one airfoil coordinate set in standard counterclockwise
        Selig format (TE → LE on upper, then LE → TE on lower). The coordinates
        are first normalized using the existing `AirfoilNormalizer` pipeline
        (via `BsplineAirfoil.from_coordinate_array(..., normalize=True)`), then
        the 11 classic PARSEC parameters are *measured* from the normalized
        spline representation.

        This method intentionally does **not** expose parameter overrides:
        the parameters are determined from the geometry.

        Notes:
            - Shared parameters (`r_le`, `y_te`, `t_te`, `theta_te`, `gamma_te`)
              are measured once at the airfoil-level and are therefore shared
              by construction.
            - `n_fit_points`, `max_iter`, `lr`, and the `n_*` args are accepted
              for backwards compatibility but are not used by this
              deterministic fitter.

        Returns:
            TorchPARSECAirfoil: fitted airfoil.
        """
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        if isinstance(coordinates, torch.Tensor):
            pts = coordinates.detach().cpu().numpy()
        else:
            pts = np.asarray(coordinates)

        if pts.ndim != 2 or pts.shape[-1] != 2:
            raise ValueError(
                "coordinates must have shape [N, 2] in Selig format; "
                f"got {pts.shape}."
            )
        if pts.shape[0] < 20:
            raise ValueError("Need at least ~20 points to fit a PARSEC airfoil.")

        # Normalize + build a robust spline representation using the existing geometry pipeline.
        # This enforces the chordline convention (0,0)->(1,0) used throughout this repo.
        airfoil = BSplineAirfoil.from_coordinate_array(pts, normalize=True)

        # --- LE radius (shared) ---
        # u_le = float(getattr(airfoil.surface, "u_leading_edge", 0.5))
        # r_le = float(np.abs(airfoil.surface.radius_at(u_le)))
        r_le = float(airfoil.leading_edge_radius)

        # --- Trailing edge ordinates and slopes (shared -> theta/gamma) ---
        y_te = float(airfoil.trailing_edge[..., 1])
        t_te = float(airfoil.trailing_edge_gap)

        u_te = 1.0 - 1e-6
        du_u = np.asarray(airfoil.upper_surface.first_deriv_at(u_te), dtype=float).reshape(-1)
        du_l = np.asarray(airfoil.lower_surface.first_deriv_at(u_te), dtype=float).reshape(-1)
        dxdu_u, dydu_u = float(du_u[0]), float(du_u[1])
        dxdu_l, dydu_l = float(du_l[0]), float(du_l[1])
        if abs(dxdu_u) < 1e-12 or abs(dxdu_l) < 1e-12:
            raise RuntimeError("Degenerate trailing-edge tangent (dx/du≈0).")

        dy_dx_u = dydu_u / dxdu_u
        dy_dx_l = dydu_l / dxdu_l
        alpha_u = float(np.arctan(dy_dx_u))
        alpha_l = float(np.arctan(dy_dx_l))
        theta_te = 0.5 * (alpha_u + alpha_l)
        gamma_te = (alpha_u - alpha_l)

        x_z_u, y_z_u = airfoil.upper_crest
        k_z_u = float(airfoil.upper_crest_curvature)
        x_z_l, y_z_l = airfoil.lower_crest
        k_z_l = float(airfoil.lower_crest_curvature)

        parsec = PARSEC.from_values(
            r_le=r_le,
            x_z_u=x_z_u,
            y_z_u=y_z_u,
            k_z_u=k_z_u,
            x_z_l=x_z_l,
            y_z_l=y_z_l,
            k_z_l=k_z_l,
            y_te=y_te,
            t_te=t_te,
            theta_te=theta_te,
            gamma_te=gamma_te,
            device=target_device,
        )
        return cls.from_parsec(parsec, angles_in_degrees=False, device=target_device)

    # @classmethod
    # def from_parsec_tensor(
    #     cls,
    #     parameters: torch.Tensor | np.ndarray,
    #     *,
    #     angles_in_degrees: bool = False,
    #     device: Optional[torch.device | str] = None,
    # ) -> "TorchPARSECAirfoil":
    #     """Create PARSEC airfoil from a parameter tensor.
    #     For a tensor which contains all parameters in correct order, unpacks
    #     the values and calls `from_parsec_params`.

    #     Supported layouts:
    #         - Preferred: 10-parameter layout omitting `y_te` (assumes `y_te=0`)
    #         - Convenience: classic 11-parameter PARSEC layout
    #     Preference goes to the 10-parameter layout for convention consistency.

    #     Args:
    #         parameters:
    #             Tensor of shape [11] or [B, 11] with ordering:
    #                 [ r_le,
    #                   x_z_u, y_z_u, k_z_u,
    #                   x_z_l, y_z_l, k_z_l,
    #                   y_te, t_te,
    #                   theta_te, gamma_te ]

    #             For shape [10] or [B, 10], the ordering is the same but with
    #             `y_te` omitted (it is assumed to be 0).
    #         angles_in_degrees: If True, input angles are in degrees.
    #         device: Target device.

    #     """
    #     params = torch.as_tensor(parameters, dtype=torch.float32)
    #     if params.ndim == 1:
    #         params = params.unsqueeze(0)
    #     if params.ndim != 2 or params.shape[-1] not in (10, 11):
    #         raise ValueError(
    #             "PARSEC tensor must have shape [10] or [B, 10] (preferred), "
    #             "or legacy [11]/[B, 11]; "
    #             f"got {tuple(params.shape)}."
    #         )

    #     if params.shape[-1] == 10:
    #         (
    #             r_le,
    #             x_z_u,
    #             y_z_u,
    #             k_z_u,
    #             x_z_l,
    #             y_z_l,
    #             k_z_l,
    #             t_te,
    #             theta_te,
    #             gamma_te,
    #         ) = params.unbind(dim=-1)
    #         y_te = torch.zeros_like(r_le)
    #     else:
    #         (
    #             r_le,
    #             x_z_u,
    #             y_z_u,
    #             k_z_u,
    #             x_z_l,
    #             y_z_l,
    #             k_z_l,
    #             y_te,
    #             t_te,
    #             theta_te,
    #             gamma_te,
    #         ) = params.unbind(dim=-1)

    #     return cls.from_parsec_params(
    #         r_le=r_le,
    #         x_z_u=x_z_u,
    #         y_z_u=y_z_u,
    #         k_z_u=k_z_u,
    #         x_z_l=x_z_l,
    #         y_z_l=y_z_l,
    #         k_z_l=k_z_l,
    #         y_te=y_te,
    #         t_te=t_te,
    #         theta_te=theta_te,
    #         gamma_te=gamma_te,
    #         angles_in_degrees=angles_in_degrees,
    #         device=device,
    #     )

    # @classmethod
    # def from_parsec_params(
    #     cls,
    #     *,
    #     r_le: torch.Tensor | np.ndarray | float,
    #     x_z_u: torch.Tensor | np.ndarray | float,
    #     y_z_u: torch.Tensor | np.ndarray | float,
    #     k_z_u: torch.Tensor | np.ndarray | float,
    #     x_z_l: torch.Tensor | np.ndarray | float,
    #     y_z_l: torch.Tensor | np.ndarray | float,
    #     k_z_l: torch.Tensor | np.ndarray | float,
    #     y_te: torch.Tensor | np.ndarray | float = 0.0,
    #     t_te: torch.Tensor | np.ndarray | float = 0.0,
    #     theta_te: torch.Tensor | np.ndarray | float = 0.0,
    #     gamma_te: torch.Tensor | np.ndarray | float = 0.0,
    #     angles_in_degrees: bool = False,
    #     device: Optional[torch.device | str] = None,
    # ) -> "TorchPARSECAirfoil":
    #     """Construct a PARSEC airfoil from named parameters.
    #     Requires all parameters to be passed as keyword arguments, with trailing
    #     edge default to closed at (1, 0), and angles default to 0.
    #     Preferably y_te is left at default 0 to respect convention.

    #     Args (nomenclature):
    #         r_le: leading-edge radius.
    #         x_z_u, y_z_u: upper crest (z) position and ordinate.
    #         k_z_u: upper crest curvature (k), i.e. y''_u(x_z_u).
    #         x_z_l, y_z_l: lower crest position and ordinate.
    #         k_z_l: lower crest curvature, i.e. y''_l(x_z_l).
    #         y_te: camber-line trailing edge ordinate (defaults to 0 for TE at (1,0)).
    #         t_te: trailing edge thickness (>= 0).
    #         theta_te: trailing edge camber-line angle.
    #         gamma_te: trailing edge wedge angle.
    #         angles_in_degrees: interpret theta_te/gamma_te as degrees if True.
    #         device: target torch device.

    #     Returns:
    #         TorchPARSECAirfoil

    #     Notes:
    #         If you keep the chord line as (0,0)→(1,0), the most common choice is
    #         `y_te = 0`. This method keeps `y_te` available so the classic
    #         11-parameter PARSEC definition remains possible.
    #     """
    #     target_device = (
    #         torch.device(device)
    #         if device is not None
    #         else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #     )

    #     r_le = torch.as_tensor(r_le, dtype=torch.float32, device=target_device)
    #     x_z_u = torch.as_tensor(x_z_u, dtype=torch.float32, device=target_device)
    #     y_z_u = torch.as_tensor(y_z_u, dtype=torch.float32, device=target_device)
    #     k_z_u = torch.as_tensor(k_z_u, dtype=torch.float32, device=target_device)

    #     x_z_l = torch.as_tensor(x_z_l, dtype=torch.float32, device=target_device)
    #     y_z_l = torch.as_tensor(y_z_l, dtype=torch.float32, device=target_device)
    #     k_z_l = torch.as_tensor(k_z_l, dtype=torch.float32, device=target_device)
    #     y_te = torch.as_tensor(y_te, dtype=torch.float32, device=target_device)

    #     # Enforce non-negative thickness.
    #     t_te = torch.abs(torch.as_tensor(t_te, dtype=torch.float32, device=target_device))

    #     theta = torch.as_tensor(theta_te, dtype=torch.float32, device=target_device)
    #     gamma = torch.as_tensor(gamma_te, dtype=torch.float32, device=target_device)
    #     if angles_in_degrees:
    #         theta = theta * torch.pi / 180.0
    #         gamma = gamma * torch.pi / 180.0

    #     # Per-surface TE ordinates.
    #     y_te_u = y_te + t_te / 2.0
    #     y_te_l = y_te - t_te / 2.0

    #     # Per-surface TE slope constraints.
    #     dy_te_u = torch.tan(theta + gamma / 2.0)
    #     dy_te_l = torch.tan(theta - gamma / 2.0)

    #     upper = TorchPARSECCurve(
    #         r_le=r_le,
    #         x_z=x_z_u,
    #         y_z=y_z_u,
    #         k_z=k_z_u,
    #         y_te=y_te_u,
    #         dy_te=dy_te_u,
    #         surface_type="upper",
    #         device=target_device,
    #     )
    #     lower = TorchPARSECCurve(
    #         r_le=r_le,
    #         x_z=x_z_l,
    #         y_z=y_z_l,
    #         k_z=k_z_l,
    #         y_te=y_te_l,
    #         dy_te=dy_te_l,
    #         surface_type="lower",
    #         device=target_device,
    #     )
    #     return cls(upper, lower, device=target_device)

    @property
    def parsec_params(self) -> torch.Tensor:
        """Return the classic 11-parameter PARSEC tensor.

        Parameter order:
            [ r_le,
              x_z_u, y_z_u, k_z_u,
              x_z_l, y_z_l, k_z_l,
              y_te, t_te,
              theta_te, gamma_te ]

        Notes:
            For airfoils constructed with default `y_te=0`, this returns
            `y_te ≈ 0` (exact up to numerical/broadcast effects).
        """

        r_le, x_z_u, y_z_u, k_z_u, y_te_u, dy_te_u = self.upper_surface.parameters
        _, x_z_l, y_z_l, k_z_l, y_te_l, dy_te_l = self.lower_surface.parameters

        # Camber-line TE ordinate and TE thickness from per-surface ordinates.
        y_te = (y_te_u + y_te_l) / 2.0
        t_te = torch.abs(y_te_u - y_te_l)

        # Recover theta_te and gamma_te from slopes:
        # dy_u = tan(theta + gamma/2), dy_l = tan(theta - gamma/2)
        theta = (torch.atan(dy_te_u) + torch.atan(dy_te_l)) / 2.0
        gamma = torch.atan(dy_te_u) - torch.atan(dy_te_l)

        return torch.stack(
            [
                r_le,
                x_z_u, y_z_u, k_z_u,
                x_z_l, y_z_l, k_z_l,
                y_te, t_te,
                theta, gamma
            ],
            dim=-1,
        ).squeeze()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate (y_u(x), y_l(x)) at chordwise locations x ∈ [0,1]."""
        return self.upper_surface(x), self.lower_surface(x)

    def coordinates_at(self, x: torch.Tensor) -> torch.Tensor:
        """Return airfoil coordinates in standard counterclockwise (Selig-like) order.

        Returns points: TE (upper) -> LE -> TE (lower), with the LE point not duplicated.

        Args:
            x: 1D chordwise locations, shape [X].

        Returns:
            Tensor of shape:
              - [2*X-1, 2] for a single airfoil, or
              - [B, 2*X-1, 2] for a batch.
        """
        y_upper, y_lower = self.forward(x)
        x_full = torch.cat([x.flip(0), x[1:]])
        y_full = torch.cat([y_upper.flip(-1), y_lower[..., 1:]], dim=-1)
        x_batched = x_full.unsqueeze(0).expand(self.batch_size, -1)
        return torch.stack([x_batched, y_full], dim=-1).squeeze()

    def points(self, n_points: int = 100, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Convenience: cosine-spaced Selig-format coordinates.

        Args:
            n_points: number of points per surface (upper/lower).
            dtype: output dtype.

        Returns:
            Coordinates in counterclockwise order, shape [2*n_points-1, 2] or [B, 2*n_points-1, 2].
        """
        x = torch.as_tensor(
            cosine_spacing(0, 1, n_points),
            device=self.device,
            dtype=dtype,
        )
        return self.coordinates_at(x).to(dtype=dtype)

    def thickness_at(self, x: torch.Tensor) -> torch.Tensor:
        y_u, y_l = self.forward(x)
        return y_u - y_l

    def camber_at(self, x: torch.Tensor) -> torch.Tensor:
        y_u, y_l = self.forward(x)
        return (y_u + y_l) / 2.0

    def trailing_edge_thickness(self) -> torch.Tensor:
        x_te = torch.tensor([1.0], device=self.device, dtype=self.upper_surface.coefficients.dtype)
        return self.thickness_at(x_te).squeeze(-1)

    def trailing_edge_angle(self) -> torch.Tensor:
        x_te = torch.tensor([1.0], device=self.device, dtype=self.upper_surface.coefficients.dtype)
        dy_u = self.upper_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)
        dy_l = self.lower_surface.first_derivative_at(x_te, mode="analytic").squeeze(-1)
        angle_rad = torch.atan(dy_u) - torch.atan(dy_l)
        return torch.abs(angle_rad) * 180.0 / torch.pi

    def leading_edge_radius(self) -> torch.Tensor:
        return self.upper_surface.leading_edge_radius

    def max_thickness(
        self,
        x: Optional[torch.Tensor] = None,
        n_points: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            beta = torch.linspace(0.0, torch.pi, n_points, device=self.device)
            x = 0.5 * (1.0 - torch.cos(beta))
        t = self.thickness_at(x)
        t_max, idx = torch.max(t, dim=-1)
        x_max = x[idx]
        return t_max, x_max

    def max_camber(
        self,
        x: Optional[torch.Tensor] = None,
        n_points: int = 1024,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            beta = torch.linspace(0.0, torch.pi, n_points, device=self.device)
            x = 0.5 * (1.0 - torch.cos(beta))
        c = self.camber_at(x)
        c_abs = torch.abs(c)
        c_max_abs, idx = torch.max(c_abs, dim=-1)
        x_max = x[idx]
        if c.ndim == 1:
            c_max = c[idx]
        else:
            c_max = c[torch.arange(self.batch_size, device=self.device), idx]
        return c_max, x_max

# Example usage
if __name__ == "__main__":
    batch_size = 32
    n_coeffs = 8
    nn_output = torch.randn(batch_size, 2 * n_coeffs + 2)

    airfoils = TorchKulfanAirfoil(nn_output)

    # Evaluate geometry
    x = torch.linspace(0, 1, 100)
    y_upper, y_lower = airfoils(x)
    print(f"Surfaces: {y_upper.shape}")

    # Geometric properties
    t_max, x_t_max = airfoils.max_thickness()
    print(f"Max thickness: {t_max.shape}, at x={x_t_max.shape}")

    c_max, x_c_max = airfoils.max_camber()
    print(f"Max camber: {c_max.shape}, at x={x_c_max.shape}")

    r_le = airfoils.leading_edge_radius()
    print(f"LE radius: {r_le.shape}")

    te_angle = airfoils.trailing_edge_angle()
    print(f"TE angle: {te_angle.shape}")

    # Curvature on modified surfaces
    kappa_upper = airfoils.upper.curvature(x)
    print(f"Upper curvature: {kappa_upper.shape}")
