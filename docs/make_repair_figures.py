"""Regenerate the figures in docs/airfoil_repair.md.

Usage (from the numfoil repository root):

    python docs/make_repair_figures.py

Each figure is made with ``AirfoilNormalizer.plot_te_debug`` (left zoom |
full airfoil | trailing-edge zoom) for one example airfoil. The left panel
zooms on the leading edge unless a ``zoom`` window is given (used for defects
away from the leading edge). "Before" figures show the spline the step
receives, "after" figures the spline it returns. The airfoil files are the
UIUC copies in tests/test_numfoil/test_data/data/ (used by the tests too);
the remaining-issue figures read UIUC_airfoils/original in the AAP repository.
Case M (crossing surfaces) is repaired after normalization, on the sampled
points and the Kulfan fit, so its figures show those instead of a spline. They
take the samples and fits from GADes ``KulfanAirfoilDataset`` (the training-data
pipeline), so they need the AAP checkout with GADes installed.
"""
import contextlib
import copy
import io
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from numfoil.data import repair  # noqa: E402
from numfoil.data.normalization import AirfoilNormalizer  # noqa: E402
from numfoil.geometry.airfoil import AirfoilDataFile, BsplineAirfoil  # noqa: E402
from numfoil.geometry.geom2d import Point2D  # noqa: E402
from numfoil.geometry.spline import BSpline2D  # noqa: E402
from numfoil.util import cosine_spacing  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "test_numfoil", "test_data", "data")
UIUC = os.path.join(os.path.dirname(ROOT), "UIUC_airfoils", "original")  # AAP checkout
OUT = os.path.join(ROOT, "docs", "figures", "repair")
plt.rcParams.update({"savefig.dpi": 80, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "savefig.transparent": False})


def raw_points(name: str) -> np.ndarray:
    path = os.path.join(DATA, f"{name}.dat")
    if not os.path.exists(path):
        path = os.path.join(UIUC, f"{name}.dat")
    return np.asarray(AirfoilDataFile(path).points, dtype=float)


@contextlib.contextmanager
def old_nose_rule():
    """Step 2 as in numfoil 568c9b9 / 8f35bc6: blunt noses are treated like any
    other equal-x pair, so one of their points is dropped. Only for the
    comparison figures of case C; the library itself has no such option."""
    original = repair._blunt_nose_run
    repair._blunt_nose_run = lambda points: None
    try:
        yield
    finally:
        repair._blunt_nose_run = original


def prepared_spline(name: str, keep: str = "inner", dedup: bool = True, fill: bool = True) -> BSpline2D:
    """Steps 1-4: parse, remove duplicates, fill gaps, fit the spline.
    ``dedup=False`` / ``fill=False`` skip step 2 / 3 for "before" figures."""
    pts = raw_points(name)
    if dedup:
        pts = repair.remove_consecutive_duplicates(pts, keep=keep)
    if fill:
        pts = repair.fill_data_gaps(pts)
    return BSpline2D(pts)


def normalized(spline: BSpline2D) -> BSpline2D:
    """Steps 5-6 on a prepared spline, returning the spline that step 7
    receives. ``spline.points`` stay raw in the library (only the control
    points are transformed), so transform them here for plotting."""
    spline = repair.fix_trailing_edge(spline)
    le, te, _ = AirfoilNormalizer.find_leading_trailing_edges(spline)
    scale, translation, rotation = AirfoilNormalizer.compute_normalization_transformation(le, te)
    spline.spline[1] = AirfoilNormalizer.apply_transformation(spline.spline[1], scale, translation, rotation)
    spline.points = np.asarray(
        AirfoilNormalizer.apply_transformation(spline.points, scale, translation, rotation)
    ).T.view(Point2D)
    spline.plot_transform = (scale, translation, rotation)  # for to_plot()
    return spline


def to_plot(spline: BSpline2D, raw_xy) -> np.ndarray:
    """Raw-file coordinates -> the normalized frame of a ``normalized`` spline."""
    pts = np.atleast_2d(np.asarray(raw_xy, dtype=float))
    return np.asarray(AirfoilNormalizer.apply_transformation(pts, *spline.plot_transform)).T


def final(name: str, **kw) -> BSpline2D:
    """The full pipeline (steps 1-7), with the points transformed for plotting.
    ``kw`` goes to ``prepared_spline``."""
    return repair.force_trailing_edge_at_x1(normalized(prepared_spline(name, **kw)), target="1")


def zoom_in_frame(spline: BSpline2D, zoom) -> tuple:
    """A zoom window (x0, x1, y0, y1) given in raw-file coordinates, moved to
    the normalized frame of a ``final``/``normalized`` spline."""
    corners = np.array([[zoom[0], zoom[2]], [zoom[1], zoom[2]], [zoom[0], zoom[3]], [zoom[1], zoom[3]]])
    c = np.vstack([to_plot(spline, p) for p in corners])
    return (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max())


def save(spline: BSpline2D, filename: str, title: str, zoom=None, highlight=None) -> None:
    """plot_te_debug, optionally re-targeting the left panel to ``zoom``
    (x0, x1, y0, y1) and marking ``highlight`` = (points (N, 2), label)."""
    fig, (ax_left, ax, ax_te) = AirfoilNormalizer.plot_te_debug(
        spline, os.path.join(OUT, filename), title=title
    )
    if highlight is not None:
        pts, label = highlight
        pts = np.atleast_2d(pts)
        for a in (ax_left, ax, ax_te):
            a.plot(*pts.T, "o", mfc="none", mec="red", ms=10, mew=1.5, label=label)
        ax_left.legend(loc="lower left", fontsize="small")
    if zoom is not None:
        ax_left.set_xlim(*zoom[:2])
        ax_left.set_ylim(*zoom[2:])
        ax_left.set_title("Zoom")
    if zoom is not None or highlight is not None:
        fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)
    print("wrote", filename)


def trailing_edge_case(name: str, label: str) -> None:
    """Before/after repair.fix_trailing_edge (step 5) on the raw spline."""
    save(prepared_spline(name), f"{name}_before.png", f"{name}: {label}, before fix_trailing_edge")
    save(repair.fix_trailing_edge(prepared_spline(name)), f"{name}_after.png",
         f"{name}: after fix_trailing_edge")


def before_after_pipeline(name: str, label: str, after_label: str, **kw) -> None:
    """Raw spline (steps 1-4) and the final normalized spline (steps 1-7)."""
    save(prepared_spline(name), f"{name}_before.png", f"{name}: {label}, raw spline", **kw)
    save(final(name), f"{name}_after.png", f"{name}: {after_label}", **kw)


def clamp_case(name: str) -> None:
    """Before/after step 7 (force_trailing_edge_at_x1, target="1")."""
    spline = normalized(prepared_spline(name))
    save(copy.deepcopy(spline), f"{name}_before.png",
         f"{name}: normalized, before force_trailing_edge_at_x1('1')")
    save(repair.force_trailing_edge_at_x1(spline, target="1"), f"{name}_after.png",
         f"{name}: after force_trailing_edge_at_x1('1')")


def exact_closure_case() -> None:
    """Case E has no UIUC example: build one from fx69274 by moving its
    trailing-edge points (0.99893, +-t) to x=1, next to the closure (1, 0)."""
    pts = raw_points("fx69274")
    pts[1, 0] = pts[-2, 0] = 1.0
    save(BSpline2D(pts), "exact_closure_before.png",
         "constructed: closure (1, 0) next to (1, +-t), original points")
    save(BSpline2D(repair.remove_consecutive_duplicates(pts)), "exact_closure_after.png",
         "constructed: after step 2, closure points removed")


def gap_case(name: str, filename: str, title_before: str, title_after: str) -> None:
    """Before/after repair.fill_data_gaps (step 3), inserted points circled."""
    raw = repair.remove_consecutive_duplicates(raw_points(name))
    filled = repair.fill_data_gaps(raw)
    inserted = np.array([p for p in filled if not np.any(np.all(np.isclose(raw, p), axis=1))])
    i = int(np.argmax(np.abs(np.diff(raw[:, 0]))))
    x0, x1 = sorted([raw[i, 0], raw[i + 1, 0]])
    y = np.r_[raw[i:i + 2, 1], inserted[:, 1]]
    zoom = (x0 - 0.05, x1 + 0.05, y.min() - 0.03, y.max() + 0.03)
    save(BSpline2D(raw), f"{filename}_before.png", title_before, zoom=zoom)
    save(BSpline2D(filled), f"{filename}_after.png", title_after, zoom=zoom,
         highlight=(inserted, "inserted (pchip)"))


def dat_path(name: str) -> str:
    """The test-data copy of an airfoil file if there is one, else the UIUC original."""
    path = os.path.join(DATA, f"{name}.dat")
    return path if os.path.exists(path) else os.path.join(UIUC, f"{name}.dat")


def gades_dataset(names: list, repair_negative_thickness: bool = True):
    """GADes ``KulfanAirfoilDataset`` (the training-data pipeline) on these
    airfoils only; it reads a folder, so the files are linked into a temporary
    one. Needs the AAP checkout, where GADes is installed."""
    import tempfile
    from GADes.data.airfoilDataset import KulfanAirfoilDataset

    folder = tempfile.mkdtemp()
    for name in names:
        os.symlink(dat_path(name), os.path.join(folder, f"{name}.dat"))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return KulfanAirfoilDataset(folder, device="cpu", repair_negative_thickness=repair_negative_thickness)


def crossing_figure(filename: str, title: str, name: str, x, y_u, y_l, curve_label: str,
                    points=None, points_label: str = "", zoom=(0.9, 1.0)) -> None:
    """Full airfoil | trailing-edge zoom | thickness near the trailing edge.
    The curve (x, y_u, y_l) is labelled ``curve_label``. Every panel also shows
    the .dat points of ``name`` and its final B-spline, so that it is visible
    whether a crossing comes from the data, the spline or the curve.
    ``points`` = (upper, lower) [N, 2], e.g. the samples a fit was given."""
    x, y_u, y_l = (np.asarray(a, dtype=float).ravel() for a in (x, y_u, y_l))
    points = data_points(name)
    x_d, t_d = repair.points_thickness(points)
    s_u, s_l = spline_surfaces(name, x)
    fig, (ax_full, ax_zoom, ax_t) = plt.subplots(
        1, 3, figsize=(15, 5.0), layout="constrained", gridspec_kw=dict(width_ratios=[2, 1, 1]))
    file_style = dict(ls="none", marker="o", mfc="none", mec="k", ms=4.5, mew=0.9)
    for ax in (ax_full, ax_zoom):
        ax.plot(x, s_u, "-", color="0.6", lw=1.0, label="B-spline through the .dat points")
        ax.plot(x, s_l, "-", color="0.6", lw=1.0)
        ax.plot(*points.T, label=".dat file points (raw data)", **file_style)
        ax.plot(x, y_u, "-", color="C0", lw=1.2, label=f"{curve_label}, upper")
        ax.plot(x, y_l, "-", color="C1", lw=1.2, label=f"{curve_label}, lower")
        if points is not None:
            for pts, c, label in zip(points, ("C0", "C1"), (points_label, None)):
                pts = np.asarray(pts, dtype=float).reshape(-1, 2)
                ax.plot(*pts.T, ".", color="k", ms=4, label=label)
    ax_full.set_aspect("equal")
    ax_full.set_title("Airfoil")
    in_zoom = (x >= zoom[0]) & (x <= zoom[1])
    lo, hi = min(y_u[in_zoom].min(), y_l[in_zoom].min()), max(y_u[in_zoom].max(), y_l[in_zoom].max())
    pad = 0.1 * (hi - lo)
    ax_zoom.set_xlim(*zoom)
    ax_zoom.set_ylim(lo - pad, hi + pad)
    ax_zoom.set_title("Trailing edge")
    t = y_u - y_l
    ax_t.plot(x, s_u - s_l, "-", color="0.6", lw=1.0)
    ax_t.plot(x_d, t_d, **file_style)
    ax_t.plot(x, t, "-", color="k", lw=1.2, label=f"thickness: {curve_label}")
    ax_t.axhline(0, color="grey", lw=0.8)
    ax_t.fill_between(x, t, 0, where=t < 0, color="red", alpha=0.4, label="negative thickness")
    ax_t.set_xlim(*zoom)
    t_zoom = np.concatenate([t[in_zoom], (s_u - s_l)[in_zoom]])
    span = t_zoom.max() - min(t_zoom.min(), 0)
    ax_t.set_ylim(min(t_zoom.min(), 0) - 0.1 * span, t_zoom.max() + 0.1 * span)
    ax_t.set_title(f"Thickness (min {t[(x > 0) & (x < 1)].min():.1e})")
    for ax in (ax_full, ax_zoom, ax_t):
        ax.grid(True, lw=0.3)
    handles = [h for h in [*ax_zoom.lines, *ax_t.lines] if not h.get_label().startswith("_")]
    if (t < 0).any():
        handles += ax_t.collections
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize="small", frameon=False)
    fig.suptitle(title)
    fig.savefig(os.path.join(OUT, filename), dpi=110)
    plt.close(fig)
    print("wrote", filename)


CROSSING_FILES = ["vr8", "fx63147", "fx62k131", "e340", "goe451", "strand", "e378", "mh150",
                  "fx38153", "e341", "fx72ls160", "n63210", "fx72150b", "fx66182"]


def data_points(name: str) -> np.ndarray:
    """The file's own points in the normalized frame, in file (Selig) order:
    ``AirfoilNormalizer.normalize_points``, the step 5-6 transform of the
    file's spline. Step 7 moves the spline ends by less than 1e-4 chord."""
    return AirfoilNormalizer.normalize_points(AirfoilDataFile(dat_path(name)).points)


def spline_surfaces(name: str, x: np.ndarray):
    """Upper and lower surface of the final BsplineAirfoil (steps 1-7) at x."""
    af = BsplineAirfoil.from_file(dat_path(name))
    return af.upper_surface_at(x), af.lower_surface_at(x)


def crossing_window(x: np.ndarray, t: np.ndarray) -> tuple:
    """x-window around the negative part of the thickness t(x)."""
    neg = x[t < 0]
    a, b = neg.min(), neg.max()
    pad = max(b - a, 0.005)
    return (max(a - pad, 0.0), 1.0 if b > 0.99 else min(b + pad, 1.0))


def data_vs_spline_figure(name: str, filename: str, title: str, zoom: tuple) -> None:
    """The file's points with the final spline: full airfoil | zoom | thickness
    of the spline (line, negative shaded) and of the data (dots)."""
    points = data_points(name)
    x = cosine_spacing(0, 1, 4001)
    y_u, y_l = spline_surfaces(name, x)
    x_d, t_d = repair.points_thickness(points)
    fig, (ax_full, ax_zoom, ax_t) = plt.subplots(
        1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[2, 1, 1]))
    for ax in (ax_full, ax_zoom):
        ax.plot(x, y_u, "-", color="C0", lw=1.0, label="spline, upper")
        ax.plot(x, y_l, "-", color="C1", lw=1.0, label="spline, lower")
        ax.plot(*points.T, "o", mfc="none", mec="k", ms=4, label="file points")
    ax_full.set_aspect("equal")
    ax_full.set_title("Airfoil")
    ax_zoom.legend(loc="upper right", fontsize="small")
    in_zoom = (x >= zoom[0]) & (x <= zoom[1])
    pts = points
    pts = pts[(pts[:, 0] >= zoom[0]) & (pts[:, 0] <= zoom[1])]
    ys = np.concatenate([y_u[in_zoom], y_l[in_zoom], pts[:, 1]])
    pad = 0.08 * (ys.max() - ys.min())
    ax_zoom.set_xlim(*zoom)
    ax_zoom.set_ylim(ys.min() - pad, ys.max() + pad)
    ax_zoom.set_title("Zoom")
    t = y_u - y_l
    ax_t.plot(x, t, "-", color="k", lw=1.2, label="spline")
    ax_t.fill_between(x, t, 0, where=t < 0, color="red", alpha=0.4, label="spline: negative")
    ax_t.plot(x_d, t_d, "o--", color="C2", ms=4, lw=0.8, label="file points")
    ax_t.axhline(0, color="grey", lw=0.8)
    ax_t.set_xlim(*zoom)
    in_d = (x_d >= zoom[0]) & (x_d <= zoom[1])
    lo = min(t[in_zoom].min(), t_d[in_d].min() if in_d.any() else 0.0, 0.0)
    hi = max(t[in_zoom].max(), t_d[in_d].max() if in_d.any() else 0.0)
    ax_t.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    ax_t.set_title(f"Thickness (min: spline {t[1:-1].min():.1e}, file {t_d[1:-1].min():.1e})",
                   fontsize="medium")
    ax_t.legend(loc="upper right", fontsize="small")
    for ax in (ax_full, ax_zoom, ax_t):
        ax.grid(True, lw=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=110)
    plt.close(fig)
    print("wrote", filename)


def data_vs_spline_overview(filename: str) -> list:
    """Thickness of the final spline and of the file's points around the
    crossing, for all 14 files of case M. Returns (name, data min, spline min)."""
    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    rows = []
    for ax, name in zip(axes.flat, CROSSING_FILES):
        x_d, t_d = repair.points_thickness(data_points(name))
        x = np.linspace(1e-4, 1.0, 20001)
        y_u, y_l = spline_surfaces(name, x)
        t = y_u - y_l
        t_data = t_d[1:-1].min()
        rows.append((name, t_data, t[:-1].min()))
        x0, x1 = crossing_window(x[:-1], t[:-1])
        w = (x >= x0) & (x <= x1)
        wd = (x_d >= x0) & (x_d <= x1)
        ax.plot(x[w], t[w], "-", color="k", lw=1.2, label="spline")
        ax.fill_between(x[w], t[w], 0, where=t[w] < 0, color="red", alpha=0.4, label="spline: negative")
        ax.plot(x_d, t_d, "o--", color="C2", ms=4, lw=0.8, label="file points")
        ax.axhline(0, color="grey", lw=0.8)
        neg = -min(t[w].min(), t_d[wd].min() if wd.any() else 0.0)
        ax.set_xlim(x0, x1)
        ax.set_ylim(-1.3 * neg, 4 * neg)
        source = "file points cross" if t_data < 0 else "only the spline crosses"
        ax.set_title(f"{name}: {source}", fontsize="medium",
                     color="C3" if t_data >= 0 else "black")
        ax.grid(True, lw=0.3)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for ax in axes.flat[len(CROSSING_FILES):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper left", fontsize="small")
    fig.suptitle("Case M: thickness around the crossing, final spline (line) and the file's points (dots)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=90)
    plt.close(fig)
    print("wrote", filename)
    return rows


def crossing_cases() -> None:
    """Case M: where the crossing comes from (file points or spline), the
    point repair in GADes (vr8) and the fit repair (mh150)."""
    data_vs_spline_figure("vr8", "vr8_data_vs_spline.png",
                          "vr8: file points and final spline; only the spline crosses", zoom=(0.93, 1.0))
    data_vs_spline_figure("fx63147", "fx63147_data_vs_spline.png",
                          "fx63147: file points and final spline; the file points already cross",
                          zoom=(0.97, 1.0))
    for name, t_data, t_spline in data_vs_spline_overview("crossing_data_vs_spline.png"):
        print(f"  {name:10s} file {t_data: .1e}  spline {t_spline: .1e}")

    dataset = gades_dataset(["vr8", "mh150"])  # steps 1-9
    i = dataset.index("vr8")
    for points, filename, title, label in [
        (dataset.bspline_surface_points, "vr8_points_before.png",
         "vr8: spline samples, as the Kulfan fit would get them without repair", "100 spline samples"),
        (dataset.repaired_surface_points, "vr8_points_after.png",
         "vr8: spline samples after the point repair (fix_t, step 8), as the Kulfan fit gets them",
         "Spline samples after step 8"),
    ]:
        u, l = points[0][i], points[1][i]
        crossing_figure(filename, title, "vr8", u[:, 0], u[:, 1], l[:, 1],
                        f"{label} (straight lines between them)",
                        points=(u, l), points_label=label.lower())

    i = dataset.index("mh150")
    upper, lower = dataset.repaired_surface_points[0][i], dataset.repaired_surface_points[1][i]
    # steps 1-8; two files, because find() fails on a one-airfoil dataset (fit drops the batch dimension)
    plain = gades_dataset(["vr8", "mh150"], repair_negative_thickness=False).find("mh150")
    repaired = dataset.find("mh150")
    x = torch.as_tensor(cosine_spacing(0, 1, 2001), dtype=torch.float32)
    for airfoil, filename, title, label in [
        (plain, "mh150_fit_before.png",
         "mh150: Kulfan fit to the step-8 spline samples, surfaces cross up to x=1", "Kulfan fit"),
        (repaired, "mh150_fit_after.png",
         "mh150: Kulfan fit to the same samples with a zero trailing-edge wedge angle (step 9a)",
         "Kulfan fit, zero wedge"),
    ]:
        with torch.no_grad():
            y_u, y_l = airfoil.forward(x)
        crossing_figure(filename, title, "mh150", x, y_u, y_l, label, points=(upper, lower),
                        points_label="spline samples after step 8 (Kulfan fit input)", zoom=(0.95, 1.0))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    warnings.simplefilter("ignore")

    # --- Cases A-E: duplicate removal (step 2) ---
    save(prepared_spline("eh3012", dedup=False), "eh3012_before.png",
         "eh3012: nose fold (0, 0.00095), (0, 0), (0, 0.00095), no step 2")
    save(prepared_spline("eh3012"), "eh3012_after.png",
         "eh3012: nose fold, duplicates removed with keep='inner'")
    # same zoom for all three, so the extra point (0, 0.0273) and the nose (0, 0) are both visible
    # case B (fxlv152) has no figure: the removed copy leaves no visible trace
    # case C: blunt nose, one point per surface at the same x
    eiffel10_zoom = (-0.008, 0.016, -0.008, 0.036)  # raw-file coordinates
    save(prepared_spline("eiffel10"), "eiffel10_before.png",
         "eiffel10: original file, nose (0, 0.0273) and (0, 0)", zoom=eiffel10_zoom)
    after = final("eiffel10")
    save(after, "eiffel10_after.png", "eiffel10: after the pipeline, both kept, leading edge at (0, 0)",
         zoom=zoom_in_frame(after, eiffel10_zoom))
    with old_nose_rule():  # alternatives that were considered, not used
        remove_outer, remove_inner = final("eiffel10"), final("eiffel10", keep="outer")
    save(remove_outer, "eiffel10_remove_outer.png", "eiffel10, not used: remove the outer point (0, 0.0273)",
         zoom=zoom_in_frame(remove_outer, eiffel10_zoom))
    save(remove_inner, "eiffel10_remove_inner.png", "eiffel10, not used: remove the inner point (0, 0)",
         zoom=zoom_in_frame(remove_inner, eiffel10_zoom))
    e297_zoom = (-0.0005, 0.003, -0.002, 0.002)
    save(prepared_spline("e297"), "e297_before.png",
         "e297: original file, nose (5e-5, +-0.00049)", zoom=e297_zoom)
    after = final("e297")
    save(after, "e297_after.png", "e297: after the pipeline, both kept, leading edge at (0, 0)",
         zoom=zoom_in_frame(after, e297_zoom))
    wb140_zoom = (0.15, 0.20, -0.046, -0.036)
    save(prepared_spline("wb140", dedup=False), "wb140_before.png",
         "wb140: (0.175, -0.04075) and (0.175, -0.0405), no step 2", zoom=wb140_zoom)
    save(prepared_spline("wb140"), "wb140_after.png",
         "wb140: step 2 keeps one point", zoom=wb140_zoom)
    exact_closure_case()

    # --- Cases F-J: trailing edge (step 5) ---
    trailing_edge_case("fx69274", "closure points (1, 0)")
    trailing_edge_case("ah81k144wfKlappe", "closure points, lower side overshoots")
    trailing_edge_case("dbln526", "overshoot < 1e-4")
    before_after_pipeline("ah79k143", "steep closure, no overshoot",
                          "normalized, closure kept (nothing to repair)")
    before_after_pipeline("ah93w480b", "points clustered at a blunt trailing edge",
                          "normalized, cluster unchanged (no overshoot)")
    trailing_edge_case("tsagi_r3a", "lower surface shorter")
    trailing_edge_case("fxlv152", "lower surface ends at x=0.99891")

    # --- Case K: control points beyond x=1 after normalization (step 7) ---
    clamp_case("ah93w480b_unaltered")

    # --- Case L: gaps (step 3) ---
    gap_case("b707b", "b707b", "b707b: gap of 0.40 in x, no step 3", "b707b: after fill_data_gaps")

    # --- Case M: crossing surfaces (after normalization, in the Kulfan dataset) ---
    crossing_cases()

    # --- Remaining issues (not repaired) ---
    save(final("fx79w470a_unaltered"), "fx79w470a_unaltered_issue.png",
         "fx79w470a_unaltered: hook at the trailing edge (final spline)")
    save(final("fx79w470a"), "fx79w470a_issue.png",
         "fx79w470a: points on the rounded trailing-edge base (final spline)")
    stcyr = final("stcyr171")
    save(stcyr, "stcyr171_issue.png", "stcyr171: lower point at x=0.5 out of place (final spline)",
         zoom=(0.3, 0.7, -0.08, 0.0), highlight=(to_plot(stcyr, [0.5, -0.018]), "suspect point"))
    naca = final("naca63206")
    save(naca, "naca63206_issue.png", "naca63206: x typo, 0.60020 instead of ~0.650 (final spline)",
         zoom=(0.5, 0.75, 0.015, 0.05), highlight=(to_plot(naca, [0.6002, 0.03012]), "suspect point"))
    cap = final("cap21c")
    save(cap, "cap21c_issue.png", "cap21c: upper point near the trailing edge out of place (final spline)",
         zoom=(0.97, 1.0, -0.003, 0.003), highlight=(to_plot(cap, [0.993844, 0.000397]), "suspect point"))
    gap_case("cap21c", "cap21c_gap", "cap21c: no data between x=0.253 and 0.976, no step 3",
             "cap21c: after fill_data_gaps (72% of the chord interpolated)")


if __name__ == "__main__":
    main()
