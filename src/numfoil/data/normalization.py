import numpy as np
import scipy.interpolate as si
import scipy.optimize as opt
import os

from tqdm import tqdm

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset

from ..geometry.spline import BSpline2D
from ..geometry.geom2d import Point2D, Geom2D
from .repair import (
    remove_consecutive_duplicates,
    fill_data_gaps,
    fix_trailing_edge,
    force_trailing_edge_at_x1,
    trailing_edge_key_locations,
)


class AirfoilNormalizer:
    """
    Normalizes airfoil data — either raw points or a BSpline2D — and returns a
    spline with transformed control points containing transformation metadata.

    Airfoil data, especially from the UIUC database, sucks. It is messy,
    inconsistent (varying number of points, trailing edges from closed to
    gigantic gaps), contains errors (misplaced points), missing leading and
    trailing edge points, and is a pain to work with. Instead of filtering out
    any airfoil which causes issues (which wouldn't leave many usable ones),
    this class tries to normalize the data as best as possible. Like the data,
    this process is messy, trying to deal with all the different edge cases, and
    is far from flawless. But it kinda works. There are probably better ways to
    deal with this, but those are outside my capabilities.

    The full workflow, every repair case with example airfoils, and figures
    are documented in ``docs/airfoil_repair.md``.
    """
    # The trailing-edge repair functions live in ``numfoil.data.repair``.
    # These aliases keep the old names working (scripts, notebooks).
    fix_trailing_edge = staticmethod(fix_trailing_edge)
    force_trailing_edge_at_x1 = staticmethod(force_trailing_edge_at_x1)
    _get_key_locations = staticmethod(trailing_edge_key_locations)

    @classmethod
    def normalize_points(cls, points: np.ndarray) -> np.ndarray:
        """Normalizes raw airfoil coordinate data points.
        Similar to ``normalized_bspline``, but returns the normalized points
        instead of a spline object.

        !!! Note: DO NOT USE THIS unless you really want the original points.
        Instead, use ``normalized_bspline`` to get a normalized spline object
        with transformation metadata and complete normalized surface bspline.

        Args:
            points (np.ndarray): The airfoil coordinate data points.

        Returns:
            np.ndarray: The normalized airfoil coordinate data points.
        """
        # breakpoint() # ! reconsider... please...
        if points.ndim != 2 or points.shape[-1] != 2:
            raise ValueError("Input points must be a 2D array with shape (N, 2).")
        # same preprocessing as normalized_bspline (steps 2-3), otherwise
        # splprep fails on files like eh3012 (identical consecutive points)
        points_temp = fill_data_gaps(remove_consecutive_duplicates(points))
        spline = cls.fix_trailing_edge(BSpline2D(points_temp))
        leading_edge, trailing_edge, _ = cls.find_leading_trailing_edges(spline)
        scale, translation, rotation = cls.compute_normalization_transformation(leading_edge, trailing_edge)
        return cls.apply_transformation(points, scale, translation, rotation).T

    @classmethod
    def normalized_bspline(cls, data: np.ndarray | BSpline2D) -> BSpline2D:
        """Normalizes airfoil data and returns it as a BSpline2D object.

        This is the path every airfoil takes (``BsplineAirfoil.from_file`` ->
        ``from_coordinate_array`` -> here). Steps, with the defect each one
        repairs (details and figures in ``docs/airfoil_repair.md``):

        1. Input: raw coordinates in Selig order (trailing edge -> upper
           surface -> nose -> lower surface -> trailing edge), as parsed by
           ``AirfoilDataFile.points``.
        2. ``repair.remove_consecutive_duplicates``: points at exactly the
           same x. Keeps a blunt nose drawn with one point per surface whole
           (``eiffel10``, ``e297``), keeps the nose point of a fold
           (``eh3012``), removes exact duplicates (``fxlv152``) and drops
           artificial closure points at the array ends.
        3. ``repair.fill_data_gaps``: x-gaps larger than 0.15 get
           pchip-interpolated points (``b707b``).
        4. ``BSpline2D``: cubic spline through every point (``splprep``,
           s=0).
        5. ``repair.fix_trailing_edge``: spline overshoot at the trailing
           edge caused by artificial closure points or clustered points
           (``fx69274``, ``bw050209``, ``ah81k144wfKlappe``, ``dbln526``),
           then ``repair.force_trailing_edge_at_x1(target="xmax")`` extends
           a shorter surface to the same x (``ag04``, ``tsagi_r3a``).
        6. Normalize (``normalize_spline``): trailing edge = midpoint of the
           two ends, leading edge = point farthest from it; the control
           points are scaled, rotated and translated so the chord runs from
           (0, 0) to (1, 0). A B-spline transforms with its control points,
           so the curve is transformed exactly.
        7. ``repair.force_trailing_edge_at_x1(target="1")``: ends at x=1
           exactly, gap split symmetrically, control points clamped to
           x <= 1 (``ah93w480b_unaltered``).

        Note: ``spline.points`` keeps the raw input points of step 4; only
        the control points (``spline.spline[1]``) are normalized.

        Args:
            data (np.ndarray | BSpline2D):
                The airfoil data to be normalized, either as raw coordinate points
                or as a BSpline2D object.

        Returns:
            BSpline2D:
                The normalized airfoil as a BSpline2D object.
        """
        # create an initial spline from the given points
        if isinstance(data, np.ndarray):
            if data.ndim != 2 or data.shape[-1] != 2:
                raise ValueError(
                    "Input points must be a 2D array with shape (N, 2)"
                )
            points = remove_consecutive_duplicates(data)  # step 2
            points = fill_data_gaps(points)                # step 3
            data = BSpline2D(points)                       # step 4

        if not isinstance(data, BSpline2D):
            raise TypeError("Input must be a numpy array or BSpline2D.")

        return cls.normalize_spline(data)

    @classmethod
    def normalize_spline(cls, spline: BSpline2D) -> BSpline2D:
        """Normalizes a BSpline2D airfoil spline (steps 5-7 of
        ``normalized_bspline``).

        The trailing edge is repaired first because steps 6 and 7 depend on
        it: the trailing edge is the midpoint of the two spline ends, and the
        leading edge is the point farthest from it. An overshooting or
        incomplete trailing edge would tilt and scale the whole airfoil.

        Args:
            spline (BSpline2D): The airfoil spline to be normalized.
        Returns:
            BSpline2D: The normalized airfoil spline with transformation metadata.
        """
        # step 5: first fix potential trailing edge issues
        spline = cls.fix_trailing_edge(spline)

        # step 6: get the transformation parameters
        leading_edge, trailing_edge, u_leading_edge = cls.find_leading_trailing_edges(spline)
        scale, translation, rotation = cls.compute_normalization_transformation(leading_edge, trailing_edge)

        # apply the transformation to the spline control points
        spline.spline[1] = cls.apply_transformation(
            spline.spline[1], scale, translation, rotation
        )

        # step 7: ensure the trailing edge is correct after rotation
        spline = cls.force_trailing_edge_at_x1(spline, target="1")

        # recompute: step 7 moved the end points, so the trailing edge and the
        # leading edge (farthest point from it) can shift slightly (up to
        # 3e-4 for ua79sff); the stored values describe the final curve
        leading_edge, trailing_edge, u_leading_edge = cls.find_leading_trailing_edges(spline)

        # append additional information
        spline.leading_edge = leading_edge
        spline.trailing_edge = trailing_edge
        spline.u_leading_edge = u_leading_edge
        return spline

    @staticmethod
    def apply_transformation(points: np.ndarray, scale: float, translation: np.ndarray, rotation: np.ndarray | float) -> np.ndarray:
        """Applies the transformation to an array of points.
        Args:
            points (np.ndarray): The points to be transformed.
            scale (float): The scaling factor.
            translation (np.ndarray): The translation vector.
            rotation (np.ndarray | float): The rotation matrix or angle in radians.
        Returns:
            np.ndarray(2, N): The transformed points.
        """
        points = np.asarray(points)
        # return (rotation @ ((points + translation) * scale).T).T.view(Point2D)
        if isinstance(rotation, float):
            rotation = np.array([
                [np.cos(rotation), -np.sin(rotation)],
                [np.sin(rotation),  np.cos(rotation)]
            ])
        elif rotation.shape != (2, 2):
            raise ValueError("Rotation must be a 2x2 matrix or a rotation angle in radians.")

        if points.ndim == 2 and points.shape[0] != 2:
            points = points.T

        if translation.ndim == 1:
            translation = translation[:, np.newaxis]

        return TransformedArray(
            rotation @ ((points + translation) * scale),
            (scale, translation, rotation)
        )


    @staticmethod
    def remove_overshoots(points: np.ndarray) -> np.ndarray:
        """Removes points that are outside the range x=[0, 1]."""
        return points[(points[:, 0] >= 0) & (points[:, 0] <= 1)]

    @classmethod
    def _trailing_edge(cls, spline: BSpline2D,) -> tuple[np.ndarray, np.ndarray]:
        """The simplest possible trailing edge finder: midpoint of endpoints.
        This assumes `fix_trailing_edge()` has already been called."""
        return 0.5 * (spline.evaluate_at(0) + spline.evaluate_at(1))

    @staticmethod
    def plot_te_debug(
        spline: BSpline2D,
        save_path: str = "te_debug",
        title: str = "Trailing Edge Debugging",
    ) -> plt.Figure:
        """Plot an airfoil spline with zooms on its leading and trailing edge.

        Shows the spline, its input points, the spline start and end, the
        most aft point found from each end (as in
        ``repair.trailing_edge_key_locations``), the selected trailing edge
        (midpoint of the ends) and leading edge (farthest point from it), and
        the control polygon near the trailing edge. A most aft point that is
        not at the spline end means the spline overshoots and turns back.

        Typical use, to see what the repair does to a new airfoil::

            pts = AirfoilDataFile("my_airfoil.dat").points
            raw = BSpline2D(fill_data_gaps(remove_consecutive_duplicates(pts)))
            AirfoilNormalizer.plot_te_debug(raw, "before.png")
            AirfoilNormalizer.plot_te_debug(fix_trailing_edge(raw), "after.png")

        Note: ``spline.points`` are plotted as they are. For a spline that
        went through ``normalize_spline`` they are still the raw,
        un-normalized input points, so plot splines from before step 6.

        Args:
            spline (BSpline2D): The spline to plot.
            save_path (str): Output file. The format follows the extension;
                without an extension the figure is saved as PDF.
            title (str): Title of the middle (full airfoil) panel.

        Returns:
            The figure and the axes (leading-edge zoom, full, trailing-edge zoom).
        """
        res1 =opt.minimize(lambda u: -np.linalg.norm(spline.evaluate_at(u).x), 0, bounds=[(0, 1)], method="SLSQP")
        res2 = opt.minimize(lambda u: -np.linalg.norm(spline.evaluate_at(u).x), 1, bounds=[(0, 1)], method="SLSQP")
        # res1 = opt.minimize(lambda u: -spline.evaluate_at(u)[0][0], 0, bounds=[(0, 1)])
        # res2 = opt.minimize(lambda u: -spline.evaluate_at(u)[0][0], 1, bounds=[(0, 1)])
        if not res1.success or not res2.success:
            raise RuntimeError(
                "Failed to find trailing edge. \n" +
                "Search on upper surface: \n" +
                f"{str(res1)} \n" +
                "Search on lower surface: \n" +
                f"{str(res2)}"
            )
        # spline_start, spline_end = spline.evaluate_at(0), spline.evaluate_at(1)
        spline_start, spline_end = spline.control_points[0], spline.control_points[-1]
        upper_aft_pt, lower_aft_pt = spline.evaluate_at(res1.x[0]), spline.evaluate_at(res2.x[0])
        trailing_edge = AirfoilNormalizer._trailing_edge(spline)
        leading_edge = AirfoilNormalizer.find_leading_edge(spline, trailing_edge=trailing_edge)[0]

        fig, (ax_le_zoom, ax, ax_te_zoom) = plt.subplots(
            1, 3, figsize=(15, 6), gridspec_kw={"width_ratios": [4, 7, 4]},
            sharey=False, #constrained_layout=True
        )
        fig.subplots_adjust(wspace=-0.1)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax_te_zoom.set_facecolor("white")
        ax_le_zoom.set_facecolor("white")

        # --- Full Airfoil Plot ---
        xx, yy = spline.evaluate_at(np.linspace(0, 1, 10000)).T

        ax.plot(xx, yy, 'k', label="spline")
        ax.plot(*spline.points.T, 'bo', markersize=4, label="points")
        ax.plot(*spline_start, 'o', markersize=3)#, label="spline start")
        ax.plot(*spline_end, 'o', markersize=3)#, label="spline end")
        ax.plot(*upper_aft_pt, '*')#, label="res1 TE")
        ax.plot(*lower_aft_pt, '*')#, label="res2 TE")
        ax.plot(*trailing_edge, 'rx')#, label="trailing edge")
        # ax.plot(*spline.control_points.T, 'go-', markersize=4, label="control points")

        ax.set_title(title)
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.axis("equal")
        ax.legend(fontsize="small")

        # --- Zoomed TE Region ---
        x_min = min(upper_aft_pt.x, lower_aft_pt.x, trailing_edge.x, spline.points.x[0], spline.points.x[-1], spline.control_points.x[1], spline.control_points.x[-2]) - 0.005
        x_max = max(upper_aft_pt.x, lower_aft_pt.x, trailing_edge.x, spline.points.x[0], spline.points.x[-1], spline.control_points.x[1], spline.control_points.x[-2]) + 0.0005
        y_min = min(upper_aft_pt.y, lower_aft_pt.y, trailing_edge.y, spline.points.y[0], spline.points.y[-1], spline.control_points.y[1], spline.control_points.y[-2])*1.3 - 0.001
        y_max = max(upper_aft_pt.y, lower_aft_pt.y, trailing_edge.y, spline.points.y[0], spline.points.y[-1], spline.control_points.y[1], spline.control_points.y[-2])*1.3 + 0.001

        ax_te_zoom.plot(xx, yy, 'k', linewidth=1,)
        ax_te_zoom.plot(*spline_start, 'o', markersize=6, label="spline start")
        ax_te_zoom.plot(*spline_end, 'o', markersize=5, label="spline end")
        ax_te_zoom.plot(*spline.points.T, 'bo', markersize=4, label="points")
        ax_te_zoom.plot(*upper_aft_pt, '*', markersize=6, label="upper TE solution")
        ax_te_zoom.plot(*lower_aft_pt, '*', markersize=5, label="lower TE solution")
        ax_te_zoom.plot(*trailing_edge, '*', color="orange", label="Selected trailing edge")
        ax_te_zoom.plot(*spline.control_points.T, 'go-', markersize=1, linewidth=0.5, label="control points")

        ax_te_zoom.set_xlim(x_min, x_max)
        ax_te_zoom.set_ylim(y_min, y_max)
        ax_te_zoom.set_title("Trailing Edge Zoom")
        # ax_te_zoom.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax_te_zoom.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))#, useOffset=True)

        # Clean look
        ax_te_zoom.grid(True, linestyle="--", alpha=0.4)
        ax_te_zoom.yaxis.tick_right()
        ax_te_zoom.yaxis.set_label_position("right")
        ax_te_zoom.legend(loc="center left", fontsize="small")

        mark_inset(ax, ax_te_zoom, loc1=2, loc2=3, fc="none", ec="0.5")

        # --- Zoomed LE Region ---
        le_x_min = min(0.0, leading_edge.x, min(xx)) - 0.0002
        le_x_max = max(0.0, leading_edge.x) + 0.0005
        le_y_min = min(0.0, leading_edge.y) - 0.007
        le_y_max = max(0.0, leading_edge.y) + 0.007

        ax_le_zoom.plot(xx, yy, 'k', linewidth=1)
        ax_le_zoom.plot(0,0, 'ro', markersize=6, label="Origin")
        ax_le_zoom.plot(*spline.points.T, 'bo', markersize=4, label="points")

        ax_le_zoom.plot(*leading_edge, '*', color="orange", markersize=8, label="leading edge")

        ax_le_zoom.set_xlim(le_x_min, le_x_max)
        ax_le_zoom.set_ylim(le_y_min, le_y_max)
        ax_le_zoom.set_title("Leading Edge Zoom")
        # ax_le_zoom.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1e"))
        ax_le_zoom.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax_le_zoom.grid(True, linestyle="--", alpha=0.4)

        ax_le_zoom.legend(loc="lower left", fontsize="small")

        mark_inset(ax, ax_le_zoom, loc1=1, loc2=4, fc="none", ec="0.5")

        # --- Save ---
        fig.tight_layout()
        # format follows the file extension; PDF if there is none
        file_format = os.path.splitext(save_path)[1].lstrip(".") or "pdf"
        fig.savefig(save_path, transparent=False, format=file_format)
        return fig, (ax_le_zoom, ax, ax_te_zoom)

    @staticmethod
    def find_leading_edge(spline: BSpline2D, trailing_edge: Point2D) -> tuple[np.ndarray, np.ndarray]:
        """
        Finds the leading edge of the airfoil by maximizing the distance from
        the trailing edge. This is done by minimizing the negative L2 norm of
        the distance between the trailing edge and the spline points.

        Args:
            spline (BSpline2D):
                spline object representing the airfoil.
            trailing_edge (Point2D):
                The trailing edge point coordinates.

        Returns:
            tuple[np.ndarray, float]:
                The leading edge point and the parameter ``u`` at which it occurs.
        """
        def objective(u):
            return -np.linalg.norm(trailing_edge - spline.evaluate_at(u))

        res = opt.minimize(objective, 0.5, bounds=[(0, 1)], method="SLSQP")  # slsqp because it simply proved most robust
        if not res.success:
            raise RuntimeError("Failed to find leading edge. \n" + str(res))
        return spline.evaluate_at(res.x[0]), res.x[0]

    @classmethod
    def find_leading_trailing_edges(cls, spline: BSpline2D,) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Simply combines the two methods for leading and trailing edge in
        a single function. just for convenience.

        Args:
            spline (BSpline2D):
                The spline object representing the airfoil.
            find_trailing_edge (bool):
                Whether to solve for the trailing edge.

        Returns:
            tuple[np.ndarray, np.ndarray, float]:
                leading edge point, trailing edge point, and the parameter ``u``
                at which the leading edge occurs.
        """
        trailing_edge = cls._trailing_edge(spline)
        leading_edge, u_leading_edge = cls.find_leading_edge(spline, trailing_edge)
        return leading_edge, trailing_edge, u_leading_edge

    @staticmethod
    def compute_normalization_transformation(leading_edge, trailing_edge):
        """Transformation that maps the leading edge to (0, 0) and the
        trailing edge to (1, 0) (step 6): translate by -leading_edge, scale
        by 1/chord, rotate by minus the chord angle. ``apply_transformation``
        applies it in that order.

        Returns:
            tuple: (scale, translation (2, 1), rotation matrix (2, 2)).
        """
        chord = trailing_edge - leading_edge
        scale = 1.0 / np.linalg.norm(chord)
        translation = -leading_edge[:, np.newaxis]

        angle = -np.arctan2(chord[1], chord[0])
        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle),  np.cos(angle)]
        ])
        return (scale, translation, rotation)


class TransformedArray(Point2D):
    """
    Numpy Array subclass to store transformed points in a 2D array and retain
    the transformation applied during normalization.
    """
    def __new__(cls, input_array, transformation):
        obj = np.asarray(input_array).view(cls)
        obj.transformation = transformation
        return obj

    def __array_finalize__(self, obj):
        if obj is None: return
        self.transformation = getattr(obj, 'transformation', None)

    @property
    def scale(self):
        """Returns the scaling factor which was applied."""
        return self.transformation[0]

    @property
    def translation(self):
        """Returns the applied translation vector."""
        return self.transformation[1]

    @property
    def rotation(self) -> float:
        """Returns the applied rotation angle in radians."""
        return self.transformation[2]


def normalize_airfoil_dir(original_dir: str = "UIUC_airfoils/original", output_dir: str = "UIUC_airfoils/smoothed"):
    from numfoil.geometry.airfoil import BezierAirfoil
    """Smoothens and normalizes given airfoil coordinate data.
    Nornalizes the data using an interpolating Bspline, then smoothens by
    fitting Bezier curves with as high a number of control points as
    possible. if fitting falls, the number of control points is reduced until
    a fit is found or the number of control points is reduced to 6, after which
    point this function (and I) gives up.

    Args:
        original_dir (str): Directory containing the original airfoil data files.
        output_dir (str): Directory where the converted Bezier airfoil files will be saved.
    """
    if not os.path.exists(original_dir):
        raise FileNotFoundError(f"Original directory {original_dir} does not exist.")
    if not os.path.isdir(original_dir):
        raise NotADirectoryError(f"Original directory {original_dir} is not a directory.")
    os.makedirs(output_dir, exist_ok=True)

    files = os.listdir(original_dir)

    for idx, file in enumerate(tqdm(files, total=len(files), ncols=100, unit="file", desc="Loading Airfoils")):
        success = False
        curvefit_kwargs = {
            "n_control_points": 20,
        }
        while not success:
            try:
                airfoil = BezierAirfoil.from_file(
                    os.path.join(original_dir, file),
                    curvefit_kwargs=curvefit_kwargs
                )
                filename = os.path.join(output_dir, f"{airfoil.name}.dat")
                np.savetxt(filename, airfoil.points, fmt="%.6f", header=airfoil.description, comments="")
                success = True

            except Exception:
                print(f"\nFailed to fit {file} with n={curvefit_kwargs['n_control_points']}, trying with n={curvefit_kwargs['n_control_points'] - 1}")
                if curvefit_kwargs["n_control_points"] < 6:
                    print(f"\nFailed to fit {file} with n={curvefit_kwargs['n_control_points']}, giving up.")
                    break
                curvefit_kwargs = {
                    "n_control_points": curvefit_kwargs["n_control_points"] - 1,
                }
