# Airfoil repair and normalization

Coordinate files, especially those from the UIUC database, are messy. They have different numbers of points, trailing edges from closed to wide open, misplaced or duplicated points, and points added by hand. numfoil does not throw these airfoils away. Instead it repairs them while building the normalized spline that every `BsplineAirfoil` uses.

This page explains:

- each repair step and why it exists;
- which airfoils trigger it;
- how the behaviour changed between versions.

All counts refer to the 1622 files in `UIUC_airfoils/original`.

## The workflow

`BsplineAirfoil.from_file` → `from_coordinate_array` → `AirfoilNormalizer.normalized_bspline` runs these steps:

| Step | Function | What it does |
|---|---|---|
| 1 | `AirfoilDataFile.points` | Parse the coordinates in file order. UIUC files use Selig order: trailing edge → upper surface → nose → lower surface → trailing edge (all files except `ua79sfm_BAD`). |
| 2 | `repair.remove_consecutive_duplicates` | Remove one point of each pair with *exactly* the same x (≤1e-8), except at a blunt nose drawn with one point per surface, which is kept whole. Cases A–E. |
| 3 | `repair.fill_data_gaps` | Fill x-gaps larger than 0.15 with pchip-interpolated points. Case L. |
| 4 | `BSpline2D` | Fit a cubic spline through every point (`scipy.interpolate.splprep`, s=0, chord-length parameter). |
| 5 | `repair.fix_trailing_edge` | Detect and remove a trailing-edge overshoot (cases F, G, I), then `repair.force_trailing_edge_at_x1(target="xmax")` extends a shorter surface (case J). |
| 6 | `AirfoilNormalizer.normalize_spline` | Trailing edge = midpoint of the two spline ends; leading edge = the point farthest from it. Scale, rotate and translate the control points so the chord runs from (0, 0) to (1, 0). A B-spline transforms with its control points, so this is exact. |
| 7 | `repair.force_trailing_edge_at_x1(target="1")` | Ends at x=1 exactly, trailing-edge gap split symmetrically (±gap/2), interior control points clamped to x ≤ 1, also when both ends are already at x=1. Case K. |

The repair functions live in `numfoil/data/repair.py`. `AirfoilNormalizer.fix_trailing_edge`, `.force_trailing_edge_at_x1` and `._get_key_locations` remain as aliases.

Building the Kulfan dataset (GADes `KulfanAirfoilDataset.airfoils`) adds two steps after the spline:

| Step | Function | What it does |
|---|---|---|
| 8 | `repair.repair_negative_thickness_points_torch` | Sample both surfaces at 100 cosine-spaced x (rounded to 1e-6) and open any place where the upper surface lies below the lower one. Case M. |
| 9 | `TorchKulfanAirfoil.fit(..., repair_negative_thickness=True)`, which ends by calling `TorchKulfanAirfoil._force_positive_thickness` | Least-squares Kulfan (CST) fit. A fit that crosses although its points do not is refitted with a zero trailing-edge wedge angle (`fit(..., zero_te_wedge=True)`). Case M. |

Steps 2 and 5 handle different things:

- **Step 2** only sees points with *identical* x, which occur almost only at the nose.
- **Step 5** handles everything at the trailing edge that makes the spline misbehave, using the spline itself rather than the point coordinates.

Every case below has:

- a **Files** row listing the UIUC files it applies to, so you can check them yourself (at most 30 names, then "and n more");
- a before and an after figure, except case B, where there is nothing to see. "Before" is the original file, or the spline the step receives; "after" is what the step, or the whole pipeline, returns.

How the behaviour changed between numfoil versions is kept separate, in [Version history](#version-history). Defects that no step repairs yet are collected in [Remaining issues](#remaining-issues-not-repaired-yet).

## Cases

### A. Nose fold: three points at the same x

| | |
|---|---|
| Files | 1 file: `eh3012` |
| Pattern | `eh3012`: (0, 0.00095), (0, 0), (0, 0.00095) |
| Symptom | The curve folds back on itself at the nose. |
| Fix | Step 2 keeps the point nearest the chord at interior pairs, which is the nose (0, 0). Keeping an outer point instead would leave the two identical points (0, 0.00095) next to each other, and `splprep` fails with "Invalid inputs". |

Before (original file): the spline runs up to (0, 0.00095), down to (0, 0) and back up:

![eh3012 before](figures/repair/eh3012_before.png)

After step 2:

![eh3012 after](figures/repair/eh3012_after.png)

### B. Exact duplicate at the nose

| | |
|---|---|
| Files | 1 file: `fxlv152` |
| Pattern | (0, 0) twice in a row |
| Fix | Step 2 removes one copy. Without it, `splprep` cannot fit the file ("Invalid inputs"). |

No figure: the original file cannot be fitted, and after step 2 the removed copy leaves nothing to see. `fxlv152` has an unrelated defect at the trailing edge, shown under [case J](#j-ends-at-different-x-incomplete-trailing-edge).

### C. Blunt nose: one point per surface at the same x, no point in between

| | |
|---|---|
| Files | 28 files (largest change first): `eiffel10`, `e339`, `e855`, `e551`, `e333`, `e547`, `e540`, `ag10`, `e407`, `e553`, `e541`, `ht14`, `e398`, `ah93157`, `ht21`, `e297`, `e520`, `ht08`, `e521`, `e585`, `e330`, `e549`, `e485`, `e582`, `w1011`, `e328`, `w1015`, `e555` |
| Pattern | Two consecutive points at the smallest x of the file, one on each surface, and no point at the nose itself. `eiffel10`: (0.0125, 0.0296), (0, 0.0273), (0, 0), (0.0125, 0.0032), a blunt nose 0.027 thick. `ag10`: (0, 0.00119), (0, 0). `e297` and 25 others have one point either side of the chord, e.g. (5e-5, ±0.00049). |
| Detection | `repair._blunt_nose_run`: two or more consecutive points at the smallest x whose y strictly decreases, i.e. running from the upper surface down to the lower one in Selig order. A fold (case A) or an exact duplicate (case B) does not qualify. |
| Fix | Step 2 keeps both points. They are genuine surface points; only the nose point between them is missing. The spline runs through both and rounds off between them. Step 6 then finds the leading edge on that curve, as the point farthest from the trailing edge, and moves it to (0, 0). The missing nose point is therefore supplied by the spline rather than inserted as a data point. Inserting one, taken from the spline, changes the result by a median of 4e-7 chord (at most 1.6e-3, for `eiffel10`), so it is left out. |

The `eiffel10` figures share one zoom, so both nose points are in view. Before (the original file):

![eiffel10 before](figures/repair/eiffel10_before.png)

After the pipeline: both points are kept, and the leading edge (star) sits at (0, 0) on the rounded nose between them:

![eiffel10 after](figures/repair/eiffel10_after.png)

`e297` before (the original file) and after the pipeline:

![e297 before](figures/repair/e297_before.png)
![e297 after](figures/repair/e297_after.png)

**Alternatives considered, not used.** For `eiffel10`, dropping one of the two nose points instead (both after the full pipeline):

- **Remove the outer point (0, 0.0273):** the blunt nose turns sharp. It
  arguably looks better, but it discards a measured point. Note that this is the
  non-standard approach, as normally the inner point is kept (with the exception
  of the trailing edge).
- **Remove the inner point (0, 0):** the nose rounds off smoothly between (0, 0.0273) and (0.0125, 0.0032).

Neither choice is objective, so the pipeline keeps both points.

![eiffel10 remove outer](figures/repair/eiffel10_remove_outer.png)
![eiffel10 remove inner](figures/repair/eiffel10_remove_inner.png)


### D. Duplicate or near-identical pair mid-chord

| | |
|---|---|
| Files | 3 files: `e337`, `e817`, `wb140` |
| Pattern | `e337` (0.10258, 0.07317) and `e817` (0.3741, −0.0381) twice; `wb140` (0.175, −0.04075) and (0.175, −0.0405), most likely a typo |
| Fix | Step 2 keeps the point nearer the chord. Both points lie on the same surface, so a pair means a duplicate or a typo, not two surfaces. |

Before (original file): the spline has to go through both points at x=0.175, so it dives to y=−0.045 and turns vertically (left panel):

![wb140 before](figures/repair/wb140_before.png)

After step 2:

![wb140 after](figures/repair/wb140_after.png)

### E. Trailing-edge closure point with exactly the same x

| | |
|---|---|
| Files | none in `UIUC_airfoils/original` (all closures there sit next to a point at x=0.99893 or 0.99999; that is case F) |
| Pattern | (1, 0), (1, t), ..., (1, −t), (1, 0): an open trailing edge at (1, ±t), closed by hand with an extra point (1, 0) at both ends. |
| Fix | For pairs that include the first or last point, step 2 keeps the point *farther* from the chord, so the closure point goes and the real trailing-edge point stays. |

The figures use a constructed example: `fx69274` with its trailing-edge points (0.99893, ±t) moved to x=1. Before (the constructed file): the spline overshoots past x=1 to reach the closure (1, 0):

![constructed closure before](figures/repair/exact_closure_before.png)

After step 2: the closure points are gone, and the open trailing edge (1, ±t) remains:

![constructed closure after](figures/repair/exact_closure_after.png)

### F. Trailing-edge closure point that makes the spline overshoot

| | |
|---|---|
| Files | 3 files: `fx69274`, `bw050209`, `ah81k144wfKlappe` |
| Pattern | `fx69274`: (1, 0), (0.99893, 0.00743), ..., (0.99893, −0.00686), (1, 0) |
| Symptom | The spline passes through (0.99893, ±t), runs past x=1 and turns back inwards to reach (1, 0). |
| Detection | `repair.trailing_edge_key_locations` searches from each spline end for the point with the largest x. If that point is not the spline end, the spline overshoots. |
| Fix, Case 2 | Symmetric overshoot on both sides with both ends at (1, 0) (`fx69274`, `bw050209`): drop the first and last point. |
| Fix, Case 3 | Any other overshoot. `ah81k144wfKlappe` overshoots on the lower side only. Drop the first and last point and refit until the overshoot is gone: 1 point per side here; the function gives up after 5. |
| Result | The open trailing edge (0.99893, ±t) is restored. Step 6 puts the trailing edge at the midpoint of these two points, stretching the chord by 0.1%, and step 7 sets x=1 exactly. Final trailing edges: `fx69274` (1, ±0.00715), `ah81k144wfKlappe` (1, ±0.00284), `bw050209` (1, ±0.001). |

The trailing-edge zoom shows the overshoot: the stars mark the most aft points, beyond the spline end at (1, 0).

![fx69274 before](figures/repair/fx69274_before.png)
![fx69274 after](figures/repair/fx69274_after.png)
![ah81k144wfKlappe before](figures/repair/ah81k144wfKlappe_before.png)
![ah81k144wfKlappe after](figures/repair/ah81k144wfKlappe_after.png)

### G. Very small overshoot

| | |
|---|---|
| Files | 1 file: `dbln526` |
| Pattern | The closure point (1, 0) next to (0.9875, 0.036) and (0.9875, −0.021); the overshoot is below 1e-4. |
| Fix | The Case 3 "nudge": interior control points beyond the trailing edge are moved to 0.0005 inside it (`repair.NUDGE_INSET`, not 0 for the reason given under case K). No data point is removed, so the closed trailing edge stays closed. |
| Note | This is a choice. Removing the closure point here would follow the rule of case F but would change this airfoil. |

![dbln526 before](figures/repair/dbln526_before.png)
![dbln526 after](figures/repair/dbln526_after.png)

### H. Steep closure without overshoot

| | |
|---|---|
| Files | 17 files (steepest closure first): `marsden`, `kenmar`, `fx76mp140`, `fx75193`, `fx73cl2152`, `fx73k170`, `ah79k143`, `fx73170`, `fx75141`, `fx73170a`, `fx74080`, `fx76mp160`, `fx75vg166`, `fx78k140a20`, `ah81k144`, `august160`, `fx80080` |
| Pattern | A closed trailing edge at (1, 0) whose neighbouring points lie within 0.002 of x=1 (typically x=0.99893), with the steeper of the two closing segments above 45°. This is the same closure as case F, but the spline does not overshoot. |
| Behaviour | Left alone. The spline reaches (1, 0) without turning back, so there is no symptom to repair. A detector based on angle or spacing would open these too; see [R1](#r1-clustered-points-and-corners-at-blunt-trailing-edges). |

Before (original file) and after (the whole pipeline): the closure stays, and so does the sharp bend into it.

![ah79k143 before](figures/repair/ah79k143_before.png)
![ah79k143 after](figures/repair/ah79k143_after.png)

### I. Points clustered near the trailing edge

| | |
|---|---|
| Files | removal loop: 1 file: `ah81k144wfKlappe` (figures in case F). Clusters left in place: 3 files: `ah93w480b`, `ah93w480b_unaltered`, `fx79w470a_unaltered` (see R1) |
| Symptom | Closely spaced points at the end make a parametric spline wiggle, and make the end direction used in case J unreliable. |
| Behaviour | No step targets clusters directly. The Case 3 removal loop strips them only if they cause an overshoot. |

Clusters that do *not* cause an overshoot stay in. `ah93w480b` (blunt trailing edge, 0.23 thick) has two points about 6e-4 apart at each corner: (1, 0.1099), (0.99991, 0.11047) and (0.99966, −0.12444), (1, −0.12402). Before (original file) and after (the whole pipeline):

![ah93w480b before](figures/repair/ah93w480b_before.png)
![ah93w480b after](figures/repair/ah93w480b_after.png)

The airfoil loads fine, and the cluster only affects the last 0.5% of chord, so it is acceptable for now. But the cluster is tolerated, not repaired:

- the spline makes a sharp turn over 6e-4;
- the end tangents that step 7 extends along are set by these tiny last segments;
- in the final spline, the two lower corner points lie beyond the curve end, because step 7 moved the ends by ±0.001.

A dedicated rule for end clusters would clean this up; [R1](#r1-clustered-points-and-corners-at-blunt-trailing-edges) lists the affected airfoils and suggests rules.

### J. Ends at different x (incomplete trailing edge)

| | |
|---|---|
| Files | 87 files (longest extension first): `ua79sfm_BAD`, `tsagi_r3a`, `ste87151`, `ste87391`, `stf86361`, `bacnlf`, `s4096`, `sp4721bs`, `s4095`, `sp4721la`, `fxlv152`, `hor12`, `sp4621hp`, `s4094`, `ui1720`, `naca6412`, `ah94145`, `ah95160`, `fx6617ai`, `ht22`, `esa40`, `ag45c03`, `ag46c03`, `naca23012`, `ag47c03`, `hor07`, `ag10`, `hor04`, `ht23`, `giiia` and 57 more |
| Pattern | One surface stops short of the other. |
| Fix | `force_trailing_edge_at_x1(target="xmax")` moves the shorter end control point (which is also the last data point) along the line through it and its neighbouring control point, i.e. along the spline's end tangent, until it reaches the larger x. |
| Guards | Raises if that line does not point towards the trailing edge, since the extension would run backwards or divide by zero. Warns when the extension is longer than 0.5% chord: 2 files: `ua79sfm_BAD`, `tsagi_r3a` (0.178 and 0.0089; `ua79sfm_BAD` is an incomplete file whose upper surface stops at x=0.81). |

`tsagi_r3a`, the longest extension that still has a complete file (0.0089):

![tsagi_r3a before](figures/repair/tsagi_r3a_before.png)
![tsagi_r3a after](figures/repair/tsagi_r3a_after.png)

`fxlv152`: the upper surface starts at (1, 0), but the lower surface ends at
(0.99891, −0.0004) without a final point at x=1. Before, the two ends of the
spline are 0.0011 apart in x; after, the lower end is extended to x=1 (perhaps
this one should also trigger the rule to have its last point on the upper side removed instead?):

![fxlv152 before](figures/repair/fxlv152_before.png)
![fxlv152 after](figures/repair/fxlv152_after.png)

### K. Control points beyond x=1 after normalization

| | |
|---|---|
| Files | 1 file: `ah93w480b_unaltered` (blunt trailing edge; one interior control point at x=1.00107 after normalization) |
| Fix | Step 7 moves interior control points with x > 1 to x=0.9995 (shift 1.6e-3). A B-spline lies inside the convex hull of its control points, so this keeps the whole curve at x ≤ 1. The clamp also runs when both ends are already at x=1, which is how 510 files reach step 7 (none of them needs it). |
| Why 0.9995 and not 1.0 | Clamping the neighbour of an end point to exactly x=1 would make the end leg of the control polygon vertical. The ends are extended along that leg, dividing by its x-component, so any later extension would divide by rounding noise: the end point shoots off vertically and is snapped onto the other end, closing the trailing edge, or an assertion fails. With the end neighbours forced to x=1, normalizing the normalized airfoils a second time breaks 431 of the 1622 files this way; with 0.9995, none. The value is `repair.CLAMP_X`. |

In the after figure, the two lower-surface data points beyond x=1 are no longer on the curve, because step 7 also moves the end point back to x=1 along its end tangent.

![ah93w480b_unaltered before](figures/repair/ah93w480b_unaltered_before.png)
![ah93w480b_unaltered after](figures/repair/ah93w480b_unaltered_after.png)

### L. Large gaps in the data

| | |
|---|---|
| Files | 11 files (largest gap first): `cap21c`, `raf6prop_sm`, `b707b`, `e49`, `b707c`, `b737c`, `du861372`, `n8h12`, `goe711`, `b737a`, `b737b` |
| Pattern | Neighbouring points more than 0.15 apart in x (`cap21c` 0.72, `raf6prop_sm` 0.44, `b707b` 0.40). |
| Fix | Step 3 inserts one pchip-interpolated point per ~0.11 of gap. Unlike the cubic spline, pchip does not overshoot between its data points. |

Before (original file): the spline has only the points at x=0.6 and x=1 to follow on both surfaces, and the surfaces cross around x=0.9:

![b707b before](figures/repair/b707b_before.png)

After step 3 (inserted points circled):

![b707b after](figures/repair/b707b_after.png)

### M. Surfaces cross (negative thickness)

| | |
|---|---|
| Files | Crossing in the spline, repaired in step 8: 14 files (most negative first): `vr8`, `fx63147`, `fx62k131`, `e340`, `goe451`, `strand`, `e378`, `mh150`, `fx38153`, `e341`, `fx72ls160`, `n63210`, `fx72150b`, `fx66182`. Crossing in the fit, repaired in step 9: 2 files: `naca63206`, `mh150`. |
| Pattern | The upper surface lies below the lower one. The first three figures below show whether the file's points already cross or only the spline does. **The file points cross in 8 files**: 7 in the last 3% of the chord (`fx63147`, `fx62k131`, `e340`, `mh150`, `fx38153`, `fx72ls160`, `fx72150b`; heavily aft-loaded airfoils whose surfaces meet at the trailing edge and cross through coordinate rounding), and `e378` between x=0.68 and 0.76. **Only the spline crosses in 6 files**: 5 in the last 3% of the chord (`vr8`, `strand`, `e341`, `n63210`, `fx66182`; see R4), and `goe451` at x=0.03, where the spline dips around a typo (R2). |
| Where | Not in the spline pipeline: the `BsplineAirfoil` of these files still crosses. The repair runs when GADes builds the Kulfan dataset, in `KulfanAirfoilDataset.airfoils`. It samples the B-splines (`KulfanAirfoilDataset.bspline_surface_points`), opens crossings in the samples with `repair.repair_negative_thickness_points_torch` (step 8, `KulfanAirfoilDataset.repaired_surface_points`), then calls `TorchKulfanAirfoil.fit(..., repair_negative_thickness=True)` (`True` is the default of `KulfanAirfoilDataset`). After its least-squares fit, `fit` calls `TorchKulfanAirfoil._force_positive_thickness` on the fitted airfoils (step 9). |
| Fix, step 8 | At the most negative thickness t, the upper surface moves up and the lower surface down by \|t\| each, so the thickness there becomes +\|t\|. The correction decays smoothly away from that point (Gaussian, σ = 0.3 chord) and is zero at the leading and trailing edge. Shift per surface: 1.0e-3 chord for `vr8`, 5.4e-4 for `fx63147`, 4.8e-4 or less for the others. |
| Fix, step 9 | A least-squares fit can cross even when its points do not. `TorchKulfanAirfoil._force_positive_thickness` samples each fitted airfoil at 512 cosine-spaced x and changes only those with negative thickness between the leading and trailing edge; all others keep their parameters exactly. It runs steps 9a and 9b, then warns with the names of the airfoils it repaired, and of any that still cross. |
| Step 9a, closed trailing edge | Near a closed trailing edge the fitted thickness is (1 − x)(a_u[-1] − a_l[-1]), with a_u[-1] and a_l[-1] the last upper and lower CST coefficients. For `naca63206` and `mh150`, a_u[-1] < a_l[-1] (a negative wedge angle), so the fits cross from x ≈ 0.98 all the way to x=1 (−3.1e-4 and −1.0e-4 chord). Every crossing airfoil with a_u[-1] < a_l[-1] is refitted to the same data points with a_u[-1] = a_l[-1], by `fit(..., zero_te_wedge=True)`, which adds the two coefficients' columns of the least-squares matrix into one. That is the least-squares fit closest to the data among fits with a non-negative wedge angle: with one violated linear constraint, the optimum lies on its boundary. The shape changes by at most 4.1e-4 (`naca63206`) and 1.7e-4 chord (`mh150`), and both no longer cross. |
| Step 9b, anything left | The earlier approach of `_force_positive_thickness`: sample the fitted surfaces, open the worst crossing with step 8's correction (same settings as step 8), and refit to the corrected samples, up to five passes. On its own it cannot remove a crossing that reaches a closed trailing edge, because the correction is zero at x=1 and the refit brings the negative wedge back. Each pass only shrinks the crossing: after five passes `naca63206` still has −1.2e-5 (−8.5e-5 with the earlier settings, σ = 0.02 and a minimum thickness of 1e-6), and `mh150` −5.9e-6 (−3.7e-5). After step 9a nothing is left for it in the UIUC data, so it is only a fallback, for example for a crossing away from the trailing edge. |
| Result | No fitted airfoil has negative thickness (checked on 4001 points along the chord plus 400 points close to x=1). The fits of the other 1620 airfoils are unchanged. |
| Opt-in alternative to step 9 | `fit(..., repair_negative_thickness=True, thickness_repair="constrained")` replaces steps 9a and 9b: each crossing airfoil is refitted to its data as a least-squares problem with the constraint thickness ≥ 0 at the check points, by `TorchKulfanAirfoil.least_squares_without_crossing`. The solver knows nothing about Kulfan; `TorchKulfanAirfoil` supplies its least-squares system, `thickness_rows(x)` and `wedge_row()`. It adds the wedge constraint a_u[-1] ≥ a_l[-1] when the crossing reaches a closed trailing edge with a negative wedge (which gives the fit of step 9a), otherwise a thickness constraint at the most negative point, and repeats until nothing crosses. The result is the least-squares fit to the data that does not cross. For the UIUC data it gives the same fits as the default (`mh150` and `naca63206` within float32 noise, no other airfoil changed). It is not the default; `numfoil/docs/thickness_repair_demo.ipynb` compares it with steps 9a and 9b. |

**File points or spline?** These figures show the file's own points (`AirfoilNormalizer.normalize_points`) with the final spline. The thickness of the file points (`repair.points_thickness`) is the distance between straight lines through each surface's points, at every file x. It is negative where a point of one surface lies on the wrong side of the other surface, i.e. where the data themselves cross.

`vr8`: the lower surface has points at x = 0.945, 0.96 and 0.965, then jumps to the trailing edge at x=1. On that long segment the spline rises to y=0.002 and lies above the upper surface from x=0.982 to 1. The file points are 2.5e-3 apart at x=0.98 and do not cross, so the crossing comes from the spline:

![vr8 file points and spline](figures/repair/vr8_data_vs_spline.png)

`fx63147`: the file points themselves cross from x=0.990 on (−4.7e-4 at x=0.996), and the spline follows them:

![fx63147 file points and spline](figures/repair/fx63147_data_vs_spline.png)

All 14 files, thickness around the crossing. Green titles mark the 6 files where only the spline crosses:

![crossing: file points or spline](figures/repair/crossing_data_vs_spline.png)

Step 8, before: the 100 spline samples of `vr8` (dots, joined by straight lines), with the file's own points (circles) and the B-spline (grey). The lower surface bulges above the upper surface between x=0.98 and 1; the file points do not cross:

![vr8 points before](figures/repair/vr8_points_before.png)

Step 8, after: the samples are opened by 1e-3 at x=0.991. The bulge is still there, now just below the upper surface (R4); the B-spline itself is unchanged and still crosses:

![vr8 points after](figures/repair/vr8_points_after.png)

Step 9, before: the Kulfan fit of `mh150` to its step-8 spline samples (dots) crosses from x=0.983 to the trailing edge. The file's own points (circles) cross slightly too, at x=0.986 and 0.996 (down to −8.2e-5):

![mh150 fit before](figures/repair/mh150_fit_before.png)

Step 9, after: the Kulfan fit to the same samples with a zero trailing-edge wedge angle (step 9a). The thickness goes to zero at x=1 without crossing:

![mh150 fit after](figures/repair/mh150_fit_after.png)

## Version history

The cases above describe the current code. This section covers how the behaviour changed. The commits that matter are:

- numfoil `568c9b9`, the version the trained models' dataset was built with;
- `8f35bc6`, the one that broke dataset loading;
- the current code.

| Case | `568c9b9` | `8f35bc6` | Current |
|---|---|---|---|
| A nose fold | nose kept | **`eh3012` fails to load** | nose kept |
| B exact duplicate at the nose | one copy kept | one copy kept | one copy kept |
| C blunt nose | outer point removed (`eiffel10` turns sharp) | **inner point removed** | **both kept** (28 airfoils change) |
| D mid-chord pair | one kept | one kept (`wb140` keeps the other one) | same as `568c9b9` |
| E exact-x closure | closure kept, real trailing-edge point dropped | closure dropped | closure dropped |
| F overshooting closure | removed in `fix_trailing_edge` | same | same (moved to `repair.py`) |
| G small overshoot | nudge | nudge | nudge, measured from the spline's own trailing edge; end points never moved |
| I clustered points | removal loop | same | same, stops after 5 points per side |
| J incomplete trailing edge | silent extension | same | same, with direction check and warning |
| K clamp | skipped for the 510 files whose ends are already at x=1 (none needed it) | same | always applied |
| M crossing surfaces | step 8 only (in GADes since 2026-03-30); the fits of `naca63206` and `mh150` cross | same | step 9 added: those two fits are refitted |

**Step 2.** `568c9b9` kept the point nearer the chord for every equal-x pair. `8f35bc6` switched to the point farther from it everywhere, to handle case E. Case E never occurs in the UIUC data, so the switch only changed the noses:

- it made `eh3012` (case A) fail to load;
- it removed the inner point of the 28 blunt noses instead of the outer one, and kept the other point of `wb140` (case D): 29 airfoils changed in total.

The current rules are:

- blunt noses are kept whole;
- other interior pairs keep the inner point;
- pairs at the array ends keep the outer point.

For `eiffel10`, the `568c9b9` and `8f35bc6` results are the "remove the outer point" and "remove the inner point" figures under case C.

**Case E.** With the `568c9b9` rule, the hand-made closure (1, 0) would be kept and the real trailing-edge point (1, t) deleted. No UIUC file has this pattern, so no airfoil changed.

**Comparison with `568c9b9`.** All 1622 airfoils were loaded with `568c9b9` and with the current code, and their upper and lower surfaces sampled at 100 cosine-spaced x positions. All 1622 load with both versions. The surfaces are identical (maximum difference 0.0) except for the 28 blunt noses of case C, which changed on purpose: `eiffel10` by 1.0e-2 chord, `e339` by 1.5e-3, the others by 3.3e-4 or less (median 7e-5).

So the dataset behind the trained models is unchanged apart from those 28 airfoils. To rebuild the old dataset exactly, use numfoil `568c9b9`.

The guards added to steps 5 and 7 change no current file:

- the iteration limit;
- the direction check;
- the nudge measured from the spline's own trailing edge (it gives the same result for `dbln526`);
- the clamp on the early-return path.

The extension warning only reports `tsagi_r3a` and `ua79sfm_BAD`.

**Kulfan dataset (case M).** Step 9 was meant to exist before: `fit` had a `repair_negative_thickness` option that retried after a "Negative thickness detected" error. That check was commented out, so the retry never ran. Its repair also acted on the input points, which do not cross for these two airfoils, so it could not have helped. `TorchKulfanAirfoil._force_positive_thickness` existed too, but nothing called it and it would have failed (it passed an argument that `repair_negative_thickness_points_torch` does not accept). It sampled the fit, opened the crossing with that function (σ = 0.02, minimum thickness 1e-6) and refitted once, for every airfoil in the batch. That approach is now step 9b, with four changes:

- only airfoils that cross are refitted, so all others keep their parameters exactly;
- it uses step 8's settings (σ = 0.3, t → +|t|, edge_power 0.4);
- it makes up to five passes instead of one;
- it runs after the new step 9a, which is the step that repairs `naca63206` and `mh150`.

`fit` now calls this method for step 9. The current step 9 changes the Kulfan parameters of exactly 2 airfoils, `naca63206` and `mh150`. The other 1620 were identical in a full rebuild of the dataset. Pass `repair_negative_thickness=False` to `KulfanAirfoilDataset` to get the old fits back.

## Debugging a new airfoil

```python
import numpy as np
from numfoil.data import repair
from numfoil.data.normalization import AirfoilNormalizer
from numfoil.geometry.airfoil import AirfoilDataFile
from numfoil.geometry.spline import BSpline2D

pts = np.asarray(AirfoilDataFile("my_airfoil.dat").points)
raw = BSpline2D(repair.fill_data_gaps(repair.remove_consecutive_duplicates(pts)))
AirfoilNormalizer.plot_te_debug(raw, "before.png")                            # steps 1-4
AirfoilNormalizer.plot_te_debug(repair.fix_trailing_edge(raw), "after.png")   # step 5
```

**Reading the figure:**

- **Middle panel:** the full airfoil.
- **Left panel:** zoom on the leading edge. The orange star is the leading edge found as the point farthest from the trailing edge.
- **Right panel:** zoom on the trailing edge, with:
  - the spline start and end;
  - the most aft point found from each end (stars) — a star away from the spline end means an overshoot;
  - the selected trailing edge (midpoint of the ends);
  - the control polygon (green).

`spline.points` are the raw input points, even after normalization. Plot splines from before step 6, or transform the points as `docs/make_repair_figures.py` does.

Regenerate the figures on this page with `python docs/make_repair_figures.py`.

## Remaining issues (not repaired yet)

These defects pass through the pipeline unrepaired. None of them stops an airfoil from loading. They were found with a scan of all 1622 files; the detection criteria are given per issue so the scan can be repeated.

Nothing below is implemented yet: each fix changes the geometry of the airfoils it touches, and with that the dataset. They are documented here for later.

They share a root cause. The spline of step 4 interpolates (`s=0`), so it passes through every point, and a bad point becomes a bad shape. Approximating fits, with fewer control points than data points (the Bézier and CST fits), smooth part of this out. That is why most of these have not caused visible problems.

| | Issue | Examples | How many | Effect on the final spline | Priority |
|---|---|---|---|---|---|
| R1 | Clustered points and corners at blunt trailing edges | `ah93w480b`, `fx79w470a` (and their `_unaltered` versions) | 3 files with a clustered end point, 2 with a steep rounded base | Sharp turn or hook in the last 0.5% of chord; end data points off the curve after step 7 | low to medium |
| R2 | Out-of-place points (typos) | `stcyr171`, `naca63206`, `naca63a210`, `cap21c` | 7 files above 1e-2 chord, 15 above 3e-3, 44 above 1e-3 (not every flag is a typo) | Bumps and loops of up to 0.03 chord | high for the worst few |
| R3 | Large gaps filled by interpolation | `cap21c` (72% of the chord, plus misplaced points near the trailing edge), `raf6prop_sm`, `b707b` | 11 files | The shape in the gap is invented (smooth) | medium for `cap21c` |
| R4 | Spline bulges at the trailing edge | `vr8`, `strand` | 5 files | The surfaces cross in the spline; case M removes the crossing in the Kulfan dataset, the bulge stays | low |

### R1. Clustered points and corners at blunt trailing edges

**What happens.** Thick airfoils with a blunt trailing edge sometimes have extra points on the corner between the surface and the base, or on a rounded base:

- **`ah93w480b` and `ah93w480b_unaltered`:** two points 6e-4 apart at each corner (figures in [case I](#i-points-clustered-near-the-trailing-edge)).
- **`fx79w470a_unaltered`:** the upper surface ends with (0.99572, 0.06893), (0.99893, 0.02975), (1, 0.03209). The middle point lies below the end point, so the spline drops almost vertically and hooks back to reach the end. `fx79w470a` is a cleaned copy of the same file without that point.
- **`fx79w470a`:** the last two points on each side lie on the rounded base, at slopes of about 80°. The "trailing edge" at x=1 is therefore 0.064 thick, while the airfoil is 0.13 thick at x=0.996.

On top of this, for a thick blunt trailing edge the chord line (leading edge to the midpoint of the ends) is not perpendicular to the base. After step 6 the two ends sit at different x: 0.99898 and 1.00102 for `ah93w480b`, 0.99974 and 1.00026 for `fx79w470a`. Step 7 then moves them to x=1 along end tangents that these short, steep segments define. The end data points end up off the curve, as the trailing-edge zooms show.

![fx79w470a_unaltered](figures/repair/fx79w470a_unaltered_issue.png)
![fx79w470a](figures/repair/fx79w470a_issue.png)

**Detection.** The ratio |P1 − P0| / |P2 − P1| < 0.1 at either end (an end segment shorter than 10% of the next one) flags exactly:

- `bw050209`, already removed as case F;
- `ah93w480b`;
- `ah93w480b_unaltered`;
- `fx79w470a_unaltered`.

A turning angle above about 60° between the last two segments also catches the rounded base of `fx79w470a`. But it catches the 17 case H closures and the case F files too.

**Affected files.**

- Clustered end point: 3 files: `ah93w480b`, `ah93w480b_unaltered`, `fx79w470a_unaltered`.
- Steep rounded base (last segment steeper than 60°, not a case G or H closure): 2 files: `fx79w470a`, `fx79w660a`.

**Suggested fix.** Add a rule to step 5, before the overshoot check:

- **(a)** If the end segment is shorter than 10% of the next one, drop the end point's neighbour and keep the end point, which is the corner. This changes 3 files. For `fx79w470a_unaltered` it reproduces the hand-cleaned `fx79w470a`.
- **(b)** Optionally, cut at a corner (a turn above about 60° in the last 1% of chord) and treat the points beyond it as the base, so the trailing-edge gap is measured between the two corners. This also opens the case H closures, so decide on both together.

### R2. Out-of-place points (typos)

**What happens.** A single point has a wrong digit, and the interpolating spline goes through it anyway.

- **`stcyr171`:** the lower surface has (0.5, −0.0180) between (0.4, −0.0538) and (0.6, −0.0410). This makes a bump of 0.03 chord.
- **`naca63206`:** the upper surface has (0.60020, 0.03012) next to (0.60015, 0.03338). The x is most likely 0.65020: the spacing there is 0.05, and y = 0.03012 lies between the values at x=0.6 and x=0.7. The spline loops between y=0.012 and y=0.042.
- **`naca63a210`:** (0.55012, 0.05637), (0.50012, 0.05637), (0.49994, 0.05943). The x=0.5 point repeats the y of the line before it.
- **`goe388`:** the upper surface has (0.04933, 0.02789) between (0.02455, 0.03254) and (0.07416, 0.06003). The y is most likely 0.04789.
- **`goe451`:** the upper surface has (0.02495, 0.0) between (0.01246, 0.01204) and (0.04991, 0.02915); the y is missing (about 0.021 expected). The spline dips below the lower surface there, which case M repairs in the Kulfan dataset.
- **`cap21c`:** misplaced points near the trailing edge. Its last points form a straight wedge, so y / (1 − x) is constant along each surface:
  - **Upper surface:** y / (1 − x) is 0.113 for every point from x=0.976 to 1, except (0.993844, 0.000397), where it is 0.0645. On the line, y would be about 0.000696, so a wrong digit is likely. The error is 3e-4, but that is about a quarter of the local thickness (0.0013). The spline dips through the point and swings up on both sides, which makes the S-shape between x=0.989 and x=0.996 in the figure.
  - **Lower surface:** the point (0.991627, −0.000707) is off by about 6e-5 (0.084 instead of 0.092). This surface also mixes 5- and 8-digit coordinates, so its points probably come from two sources.

![stcyr171](figures/repair/stcyr171_issue.png)
![naca63206](figures/repair/naca63206_issue.png)
![cap21c](figures/repair/cap21c_issue.png)

**Detection.** Leave-one-out: refit the interpolating spline without point j and measure the distance from point j to the new curve. On smooth data the distance is small; a point that does not belong gives a large distance.

Counting points with 0.02 < x < 0.98 whose distance is more than 20× the median for that airfoil:

| Distance above | Files |
|---|---|
| 1e-3 chord | 44 |
| 3e-3 chord | 15 |
| 1e-2 chord | 7 |

The 7 above 1e-2 are `stcyr171`, `goe388`, `naca63a210`, `eiffel371`, `goe481`, `goe451` and `naca63206`.

**Affected files** (above 1e-3): 44 files (largest distance first): `stcyr171`, `goe388`, `naca63a210`, `eiffel371`, `goe481`, `goe451`, `naca63206`, `nacam12`, `ea81006`, `n2h15`, `n1h15`, `naca633218`, `n11h9`, `rc1064c`, `clarkk`, `fx3`, `fx79w660a`, `dsma523a`, `dsma523b`, `b737a`, `m23`, `goe711`, `griffith30SymSuction`, `naca64209`, `hh02`, `m20`, `n64212ma`, `ah88k136`, `gu255118`, `vr8` and 14 more. `cap21c` is not in this list; see below.

A flag is not proof of a typo, so check the file before changing it.

`cap21c`'s points stay below these absolute thresholds. Near the trailing edge the surfaces are nearly straight and the airfoil is thin, so a check there should compare the distance to the local thickness. Another option is the wedge test above: y / (1 − x) changing abruptly between neighbouring points over the last few percent of chord.

**Suggested fix.** Either of these:

- Run the leave-one-out test as a new step between 3 and 4. Drop the points above a threshold (for example 3e-3 chord and 20× the median) and report them.
- Keep a short, hand-checked correction list for the clear typos, like the existing `_unaltered` pairs.

Leaving a point out is safer than guessing its correct value. Excluding these airfoils from the next dataset version is the simplest option.

### R3. Large gaps filled by interpolation

**What happens.** `cap21c` (38 points) has points only for x < 0.253 and x > 0.976, on both surfaces. Step 3 fills the remaining 72% of the chord with pchip. The result is smooth and plausible, but it is not data.

The gap is not `cap21c`'s only problem. The data it does have contains misplaced points on the upper surface near the trailing edge, and a smaller one on the lower surface (details in [R2](#r2-out-of-place-points-typos)). The interpolated middle section is fitted to the points next to the gap, which are correct. But the dent at x=0.994 goes straight into the final spline:

![cap21c misplaced trailing-edge point](figures/repair/cap21c_issue.png)

Other files with large gaps:

- `raf6prop_sm`: gap of 0.44;
- `b707b`: gap of 0.40 (case L);
- `e49`: 24 points, six gaps of up to 0.34.

**Affected files** (the same as case L): 11 files (largest gap first): `cap21c`, `raf6prop_sm`, `b707b`, `e49`, `b707c`, `b737c`, `du861372`, `n8h12`, `goe711`, `b737a`, `b737b`.

![cap21c before step 3](figures/repair/cap21c_gap_before.png)
![cap21c after step 3](figures/repair/cap21c_gap_after.png)

**Suggested fix.** Step 3 itself does not need to change. Instead, record the interpolated fraction of the chord for each airfoil and exclude airfoils above a threshold (for example 20%) from the dataset. `cap21c` combines a 72% gap with misplaced points, so excluding it, or replacing it from a better source, is the simplest fix for both.

### R4. Spline bulges at the trailing edge

**What happens.** In 5 files the spline makes the surfaces cross at the trailing edge although the file points do not: `vr8` (−1.0e-3), `strand` (−1.7e-4), `e341` (−9e-5), `n63210` (−1.5e-5) and `fx66182` (−1.1e-5). The "File points or spline?" figures under case M show this for all of them. In `vr8`, the lower surface has points at x = 0.945, 0.96 and 0.965, then jumps to 1.0. The spline bulges on that long last segment and rises above the upper surface.

Case M removes the crossing when the Kulfan dataset is built, by opening the surfaces symmetrically. The bulge itself stays, now just below the upper surface (see the `vr8` figures under case M). The `BsplineAirfoil` of these files still crosses.

**Affected files**: 5 files: `vr8`, `strand`, `e341`, `n63210`, `fx66182`.

**Detection.** Sample both surfaces of the final spline and look for upper − lower < 0. Case M lists all 14 files that cross; in 6 of them the file points do not. These 5 are the ones at the trailing edge; in the sixth, `goe451`, the spline dips around a typo (R2).

**Suggested fix.** Even out the spacing at the trailing edge before the spline is built: insert a pchip point into a last segment that is much longer than the one before it. This is step 3's idea with a relative threshold. It changes the spline of these files.

### Other known limitations

- **Case G** keeps a closed trailing edge that case F would open (1 file: `dbln526`).
- **`ua79sfm_BAD`** is incomplete and gets an invented 0.18-chord trailing-edge segment. It loads with a warning; consider excluding it.
- **Step 2 judges "near the chord" by |y| of the raw data**, which assumes the raw chord lies roughly along y=0. This holds for UIUC files.
- **The stored leading edge can be off (0, 0)** after step 7's trailing-edge adjustments, by up to 3e-4 for `ua79sff`.
