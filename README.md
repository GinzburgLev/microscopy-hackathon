# TEM thickness from trusted annotated centerlines

The sole estimator is now **joint boundary tracking**. The independent FWHM
and paired-edge functions, dispatch options, and their tests have been removed.
Existing result files are retained as historical comparisons: in particular,
`*_thickness_edges.csv` is **not** an output of the current tracker.

## Run

```bash
pip install -e .
python -m bmseg.masked_image_analysis
```

All run settings are in [`src/bmseg/masked_image_analysis.json`](./src/bmseg/masked_image_analysis.json).
No command-line parameters are required. The former CLI switches and duplicated
numeric defaults have been removed. Edit the JSON to select the dataset,
output directory, display behavior and tuning values. Every image with a mask
from the selected annotation source is processed automatically, in image-ID order.
The obsolete single-image `image_id` setting has been removed.

The supplied configuration uses raw NeXus Event1 images and the 46 U-Net final
prediction masks under `results/predictions/unet/final/`, saving the reports to
`results/thickness/unet/final/` without overwriting manual-annotation reports.
The current tracking settings are independent (`any`) polarity, contrast 0.0025,
normal smoothing 8 nm and width penalty 0.25. Images and masks are paired by ID.
The analysis module is [`src/bmseg/masked_image_analysis.py`](./src/bmseg/masked_image_analysis.py)
and polarity tests are in [`tests/test_thickness_polarity.py`](./tests/test_thickness_polarity.py).
The config's `../../data/…` and `../../results/…` paths keep data and results at
repository level after moving the config into the package.
Paths are resolved relative to the **configuration file**, not the terminal's
working directory. Image IDs match filenames, not list indices: image 5 means
`Os80_IIb_05`. The loader pairs Event1 source images with Event2 masks by ID.

Configuration groups:

- Top level: `data_dir`, optional `prediction_dir`, `output_dir`, `show`. Set `show` to `true` to display
  the per-image and comparison figures interactively after the batch finishes.
- `annotation_continuity.connection_distance_nm`: endpoint-to-centerline gap
  threshold in **nm**, currently 100. This controls fragment grouping, not the
  unrelated width-tracking smoothness parameter `tracking.continuity_nm`.
- `sampling`: profile spacing, tangent fitting, profile extent and tangent-ribbon
  averaging (`average_nm`). A separate minimum path-length setting is unnecessary:
  paths shorter than the tangent endpoint margins naturally have no samples.
- `tracking`: normal/along smoothing, width bounds, continuity, centering,
  polarity, evidence thresholds and the width penalty.
- `centerline_preprocessing`: conservative graph cleanup and physical-coordinate
  smoothing shared by thickness and continuity (details below).

These are trusted configuration values: there is no custom numeric/range
validation. Image-shape, finite-intensity, calibration, registration and
usable-contrast checks remain because they concern the input data.
Algorithmic constants (e.g. gradient normalization and grid construction) and
plot styling remain in code; they are not experiment-specific tuning settings.
The single batch summary JSON includes the full configuration snapshot for reproducibility.

For programmatic use, `load_config()` reads the default file. Construct
`SamplingParameters(**config['sampling'])` and
`TrackingParameters(**config['tracking'])` and pass those objects to
`measure_thickness`. An alternate config can be loaded by calling
`masked_image_analysis(path_to_config)` from Python; no additional CLI is maintained.

## Predicted masks versus manual annotations

### Center-line preprocessing

[`src/bmseg/centerlines.py`](./src/bmseg/centerlines.py) builds a shared skeleton
graph without redundant diagonal shortcuts. Each edge belongs to one ordered
branch or closed loop; true branches are not reduced to a single longest path.
The JSON's `centerline_preprocessing` settings are:

- `terminal_spur_max_length_nm` (100): remove endpoint-to-junction branches no
  longer than this physical arc length. This is one conservative pass, not
  repeated endpoint erosion. Disconnected short fragments and loops remain.
  Endpoints within `annotation_continuity.connection_distance_nm` of the frame
  are protected; the final arm of a junction is never deleted.
- `centerline_smoothing_scale_nm` (60): Gaussian smoothing standard deviation
  along uniformly arc-resampled branches. Open endpoints and shared junctions
  stay fixed. Closed loops use periodic smoothing with a scale capped by their
  circumference to avoid collapsing small loops.
- `centerline_max_displacement_nm` (40): maximum center-line movement from the
  retained skeleton. Larger required corrections scale down the branch's entire
  smoothing displacement. These values are starting points, not fitted optima.

Set the spur length to zero to disable pruning; set the smoothing scale or
displacement limit to zero to disable smoothing. Omit the group entirely for
no pruning/smoothing (the corrected graph connectivity is still used).
Programmatic callers can pass the result of `prepare_centerlines(...)` as
`centerlines=` to `measure_thickness` or `measure_annotation_fragments`.

Thickness profiles use processed positions/tangents but unchanged raw source
intensities. Continuity lengths use the same processed graph geometry, while
gap joining and frame distances use retained **unsmoothed** skeleton coordinates:
smoothing alone cannot merge fragments or change boundary censoring. No mask
opening/closing, automatic gap bridging or probability threshold changes occur.

Report panel (a) shows only the raw image and cyan annotation outline; skeletons,
removed spurs and processed paths are not overlaid. Continuity figures/statistics
still use processed center lines. Preprocessing diagnostics and original-skeleton
comparisons are not included in the compact JSON report.

### Input reader

The new [`src/bmseg/io/predictions.py`](./src/bmseg/io/predictions.py) reader exposes
`images` and `annotations` dictionaries, matching the original dataset interface.
`PredictionImageDataset` loads only the **raw Event1 images** from the NeXus files;
it does not read or require the manually annotated Event2 files.

With `prediction_dir` set in the JSON (relative to that JSON file), the analysis
uses every `*_mask.npy` in that directory. For example,
`Os80_IIb_05_mask.npy` pairs with raw `Os80_IIb_05.nxs`, not a list position.
Probability arrays (`*_prob.npy`), PNG masks and overlays are ignored.

A `.npy` mask has no physical metadata, so its axes and nm/pixel calibration are
copied from its paired raw image. It must already be a binary, registered 2D mask
on the **same grid and orientation** as the raw image. Shape mismatches and
nonbinary probability arrays are rejected; there is no resizing, transpose or
probability thresholding. Boolean masks and binary 0/1 or 0/255 arrays are
supported. Boolean masks use writable copy-on-write memory mapping for
skeletonization; saved prediction arrays are never modified.

Remove `prediction_dir` or set it to `null` to return to the original NeXus
annotations (currently IDs 05, 11, 17, 26, 28, 38, 39, 44 and 46). Select a different
`output_dir` when changing input modes to keep results separate. The combined
summary records the actual raw `.nxs` and mask `.npy` paths and configuration.

## Independent neighboring-region intensities

`tracking.polarity` supports three modes:

| Value | Boundary expectations |
| --- | --- |
| `bright` | Feature brighter than both neighbors: rising intensity on entry, falling on exit. |
| `dark` | Feature darker than both neighbors: falling on entry, rising on exit. |
| `any` | Either direction independently at each boundary, including a feature between a darker and a brighter neighbor. |

The supplied config uses `any`. This scores **gradient magnitude** at both
boundaries, without requiring the center to be a local brightness maximum or
minimum. It does not choose a single polarity for the whole image or path:
directions may change along the feature. Both boundaries must still bracket the
trusted centerline, and continuity, centering and width priors are unchanged.

For acceptance, the local inside/outside contrast across each selected boundary
must agree with that boundary's gradient direction and exceed `min_contrast`.
Both gradient magnitudes must exceed `min_gradient`. A missing transition on
one side remains unsupported even if continuity supplies a plausible candidate.
Smoothing along the feature can weaken evidence where a transition reverses sign.

Allowing either sign also permits more competing tissue edges; inspect the
overlays rather than interpreting a larger accepted count as proof of accuracy.
The existing bright/dark modes remain available and retain their original costs
and contrast checks.

## Why a broader pair can win

The previous tracking cost rewarded strong, correctly signed gradients, smooth
boundary paths, and an edge-pair midpoint near the trusted centerline. It did
**not** prefer a narrow pair over an equally centered, equally continuous broad
pair. Consequently, stronger outer transitions could win.

The new nonnegative `tracking.width_penalty` adds a soft cost proportional to
**total width**, independent of mask width. At each centerline position the
image/prior cost is:

```text
-asinh(left_edge_response / scale)
-asinh(right_edge_response / scale)
+ (pair_midpoint_nm / track_center_tolerance_nm)^2
+ track_width_penalty * total_width_nm / 100
```

A quadratic boundary-motion cost couples successive positions. Dynamic
programming solves the discrete paired-boundary problem over the whole path.
Edge responses are absolute gradients in `any` mode and polarity-signed gradients
in the constrained `bright`/`dark` modes.
`scale` is the larger of `min_gradient` and a robust gradient scale computed
from the smoothed strip. The width penalty is dimensionless cost per 100 nm;
its numerical value is not a physical thickness or a confidence probability.

Penalty **0** preserves the prior tracking objective; the supplied JSON uses **0.25**. Positive values
express your preference for nearer competing boundaries. This is a soft
preference, not a hard width cap or a rule that always picks the narrowest peak.
Excessive penalties can choose weak/non-edge states near the minimum width:
those are flagged when support is insufficient or a search bound is reached.

## Parameters to tune, in order

| JSON key | Supplied value | Effect and suggested comparison |
| --- | --- | --- |
| `tracking.width_penalty` | 0.25 | Main new control for competing inner/outer pairs. Compare 0, 0.05, 0.1, 0.15, 0.25 before trying larger values. |
| `tracking.smooth_nm` | 8 | Gaussian sigma **across** the feature. Compare 8 and 15 nm; lower values can preserve close transitions but also reveal texture/noise. |
| `tracking.along_nm` | 200 | Gaussian sigma **along** the straightened feature. Compare 100, 200, 300 nm for noise versus lost local variation. |
| `tracking.continuity_nm` | 15 | Boundary-motion scale per reference 80 nm arc step. Smaller = stronger continuity. Compare 10, 15, 25 nm. Stronger continuity can also lock onto a wrong smooth outer pair. |
| `tracking.center_tolerance_nm` | 50 | Soft allowance for pair-midpoint offset. Compare 15 and 25 nm when centering is trusted. Cannot distinguish two pairs with the same midpoint. |
| `tracking.max_width_nm` | 1000 | Hard total-width bound; each side is searched out to half this value. Reduce only with a defensible physical upper bound; otherwise legitimate wide regions are censored. |
| `tracking.min_width_nm` | 30 | Lower total-width bound, also setting each side's minimum distance to half this value. Do not lower it just to obtain tiny apparent widths below image resolution. |
| `sampling.average_nm` | 60 | Median-ribbon half-length along the local tangent. Compare 30 and 60 nm near curvature or texture; 0 disables it. |

**Support flags, not a substitute for edge selection:** `tracking.min_contrast` (currently
0.0025, in units of the source 1st–99th percentile intensity range) is applied
*after* tracking. Lowering it does not select different boundaries; it only
changes which candidate widths enter the histogram. `tracking.min_gradient` (default
0.0005 normalized intensity/nm) checks gradient support and also sets the floor
for image-cost scaling, so it can affect the balance with the priors.

Geometry parameters: `sampling.spacing_nm 40` controls sampling, `sampling.tangent_radius_nm
200` controls orientation fitting, and `sampling.half_length_nm 500` controls normal
profile extent. Keep these fixed while comparing scoring parameters. Sampling
changes the discretization as well as which positions are measured. A poor
normal on a bend can inflate widths; that is an orientation issue, not a reason
to increase the width penalty.

## Sensitivity check on image 05

The new requested neighborhood was inspected over x=1100–1400, y=270–410 px;
the annotated band in that window lies mostly near y=360–380 px. These are
**pixel coordinates**, not nm; source calibration is approximately 15.61 nm/px.
The following uses sigma 15 nm with the other settings held fixed:

These historical sensitivity runs used `bright` polarity, not the current `any`
mode; the figures and counts below are not an evaluation of independent polarity.

| Width penalty | Median candidate width in new ROI | Supported / sampled, new ROI | Supported / sampled, previous ROI |
| --- | --- | --- | --- |
| 0 | 512 nm | 25 / 60 | 29 / 80 |
| 0.05 | 512 nm | 25 / 60 | 29 / 80 |
| 0.1 | 246 nm | 19 / 60 | 29 / 80 |
| 0.15 | 242 nm | 19 / 60 | 22 / 80 |
| 0.25 | 242 nm | 19 / 60 | 9 / 80 |
| 0.5 | 231 nm | 19 / 60 | 8 / 80 |
| 1 | 46 nm | 7 / 60 | 5 / 80 |
| 2 | 31 nm | 0 / 60 | 0 / 80 |

The previous ROI is x=900–1050, y=1250–1650 px. Its median candidate width stays
about 254 nm for penalties 0, 0.05, and 0.1. Thus **0.1 is a useful starting
comparison**, not a proven global optimum. Larger penalties damage that ROI and
can push candidates to the lower search bound. Do not optimize the smallest
median or the largest acceptance count: inspect boundaries against source data
in multiple representative regions, preferably with manually identified pairs.

Saved comparisons in [`results/thickness/tuning/`](./results/thickness/tuning/):

- [`two_roi_comparison.png`](./results/thickness/tuning/two_roi_comparison.png):
  controlled comparison of penalties 0, 0.1, 0.25, 0.5 in both regions.
- [`boundary_sensitivity.png`](./results/thickness/tuning/boundary_sensitivity.png):
  wider penalty/smoothing sweep, including the over-regularized cases.
- [`summary.csv`](./results/thickness/tuning/summary.csv) and
  [`summary.json`](./results/thickness/tuning/summary.json): candidate and
  supported medians/counts. Median *candidate* widths include uncertain states.
- Per-setting full-image measurement CSV and JSON parameter records.

## Batch outputs and statistics

Each successfully analyzed TEM image produces **two files** in `output_dir`:

- `Os80_IIb_NN_thickness_tracked.csv`: every attempted profile, including position,
  physical-space normal, path ID, arc distance, candidate boundary offsets/width,
  contrast and status. Rejected candidates and profiles without widths are retained.
- `Os80_IIb_NN_thickness_tracked.png`: one four-panel report:
  - **(a)** Raw source image with the annotation outline in cyan.
  - **(b)** Raw source with accepted edge-to-edge segments colored by width;
    orange dotted segments show rejected candidates.
  - **(c)** Raw straightened profiles from **all sampled paths**, with accepted
    boundaries in cyan and candidate boundaries in orange. Paths are concatenated
    by `feature_id`, separated by blank rows/dashed lines, and never connected
    across path breaks. The vertical axis is profile index, not physical arc
    length; the CSV retains arc length within each individual path.
  - **(d)** Stacked histogram with accepted profiles at the bottom (teal) and
    detected-but-not-accepted candidates on top (orange), using identical bins.
    The title gives accepted / all attempted profiles and the percentage.
    Profiles without a measurable width cannot be histogrammed and are counted
    separately in the title.

Two additional files summarize the entire run:

- [`thickness_summary.json`](./results/thickness/unet/final/thickness_summary.json):
  three top-level groups: `input`, `config`, and `images` (keyed by image ID).
  `input` includes the directory, annotated IDs, and analyzed/failed image counts.
  Each completed image records source and
  annotation paths, dimensions/dtype, calibration, annotated-pixel count, exact
  status `counts`, profile totals/accepted fraction, output filenames and accepted
  width count, mean, median and population sigma. Annotation continuity is
  summarized at image level, without per-feature arrays or coordinates.
  Missing source partners and per-image data/registration errors are reported
  with explicit statuses so other images can still be processed.
- [`thickness_comparison.png`](./results/thickness/unet/final/thickness_comparison.png):
  accepted fraction; median and mean ± sigma;
  annotation fragment counts before/after endpoint-distance joining; and
  per-image observed fragment lengths with boundary-censoring flags and
  the observed median explicitly labeled as a lower bound.
  Panels (c) and (d) span the full width; figure width scales with image count.
  Repetitive per-image count labels are omitted. Fragment groups have alternating
  background bands and bounded horizontal jitter; legends sit outside the plots.

Definitions:

- **Detected:** a finite positive candidate width, including `low_support` and
  `search_limit` candidates. These are tracker estimates, not validated detections.
- **Accepted:** detected width with status `ok`.
- **Acceptance fraction:** accepted / **all attempted profiles**, including
  `image_edge` profiles without a width.
- **Sigma:** population standard deviation (`ddof=0`) of the raw width samples in
  nm. It is not a Gaussian fit, histogram-bin-height dispersion, standard error,
  or confidence interval. The cross-image location/dispersion plots use
  **accepted profiles only**; rejected candidates appear separately in histograms
  and count comparisons.
- If no accepted widths exist, distribution statistics are `null`; if no profiles
  were attempted, the acceptance fraction is `null` (shown as a gray cross).

No new per-image JSON, separate continuity PNG, or ROI PNG is written. Existing
historical outputs are not deleted. Use a separate output directory to keep
experiments apart.

The mask determines only centerline position/orientation. After skeletonization,
the shared graph is pruned and smoothed; thickness samples omit tangent-fitting
margins at branch endpoints/junctions. Source/mask axes must match
and be regularly sampled. Sampling handles anisotropic pixels, aligns normal
signs, and median-averages a short tangent ribbon before along/across smoothing.
Tracking does not couple disconnected paths, cross out-of-image runs, or impose
a periodic closed-loop seam. The boundary grid is approximately half-pixel
spaced, coarsened to at most about 128 distances per side for small-pixel images.
Normal search extent must include the maximum half-width plus contrast margins.

`low_support` and `search_limit` retain finite candidate widths for inspection
and appear in the orange rejected portion of the histogram, but **do not enter
accepted-only statistics**. A continuous candidate through a weak gap
is not independent evidence that the gap has been measured. Widths are apparent
image boundary separations, not PSF-corrected physical thicknesses. The new
narrowness prior can introduce downward bias. Neighboring profiles are correlated;
histograms approximately weight features by sampled length, and rejection biases
the represented population. Summary statistics are descriptive.

## Annotation fragment continuity

Annotation continuity is measured on the **whole processed center-line graph**, not
on the subset used for thickness profiles. Endpoint margins, junction exclusion,
width rejection thresholds and tracking parameters therefore do not change the
fragment analysis; preprocessing settings do.

1. Identify 8-connected skeleton components. A connected branched network or a
   closed loop counts as one component, not one component per branch.
2. An endpoint has graph degree 1 (an isolated pixel, degree 0, is also treated
   as an endpoint). Diagonal shortcuts beside an existing orthogonal connection
   are omitted so little pixel triangles do not introduce false branches or
   inflate lengths.
3. Join two disconnected components if an endpoint of **either** lies within
   `annotation_continuity.connection_distance_nm` of **any point** of the other,
   including an interior point. Distance uses both calibrated pixel dimensions.
   The comparison is inclusive: distance equal to the threshold joins.
4. Joining is transitive: A near B and B near C form one fragment even if A is
   far from C. Close interiors alone do not trigger a join when all endpoints
   remain farther away. A closed loop cannot initiate a join because it has no
   endpoints, but an endpoint from another component may join it. Threshold 0
   disables virtual gap joining and leaves the connected skeleton components.

The primary **fragment length** sums the physical lengths of unique graph edges
in its member components, counting each branch once and retaining loops. For a
pixel step `(dy, dx)`, length is `hypot(dy * pixel_height_nm, dx * pixel_width_nm)`.
With preprocessing enabled, lengths instead sum the smoothed physical graph
edges. Isolated pixels have zero length and are retained. The unprocessed digital
skeleton statistics are also saved for comparison.

**Missing annotation gaps are not included in the plotted length distribution.**
The internal fragment calculation retains virtual bridge details for grouping,
but the compact JSON does not export individual bridges or gap-inclusive lengths.

`thickness_summary.json` now contains `annotation_continuity` for each annotation:

- threshold, `connected_component_count`,
  and threshold-joined `fragment_count`;
- `observed_length_statistics` (count, mean, median, observed sigma and range,
  all lengths in nm);
- boundary-censored/interior counts and censoring fraction, and mean/median/total
  `full_length_lower_bounds`.

Individual fragment lengths, endpoints, bridge coordinates, original-skeleton
statistics and pooled duplicate summaries are omitted. Fragment metrics depend
only on the annotation and its calibration, not width acceptance. The detailed
per-profile thickness CSV remains unchanged.

In the general comparison figure:

- **(c)** Gray bars show original skeleton components; purple bars show fragment
  counts after joining with the configured threshold.
- **(d)** Purple circles highlight fragments with **no endpoint within the
  threshold distance of the frame**. Orange upward triangles indicate
  boundary-censored fragments: the shown length is only a lower bound.
  The black horizontal marker is the **observed median (lower bound)** over
  both groups. Near-edge/total fragment counts remain in JSON, not over the dots.
  No combined boxplot or full-length population mean/sigma estimate is shown.

### Image-edge censoring

The edge margin reuses `annotation_continuity.connection_distance_nm`; there is
no new parameter. An endpoint whose distance is **less than or equal to** this
margin flags its entire joined fragment. Distances are physical nm to the frame
at the outermost pixel-center lines (rows 0 and H−1, columns 0 and W−1), accounting
for unequal x/y pixel sizes. All original component endpoints are checked;
virtual joins do not erase a near-edge warning. This is intentionally conservative.
Closed loops have no endpoints and are not flagged by this endpoint-only rule.
A non-flagged fragment is not proof of complete biological annotation.

For each sampled fragment, observed length is no greater than its full length.
Consequently, the **mean, median and total observed lengths are lower bounds on
those statistics for these same sampled fragments**, without assuming independent
censoring. They are not estimates of the distribution of all biological fragments.
The observed standard deviation is descriptive only: unlike the mean or median,
it is **not** a lower bound on full-length standard deviation. Interior-only
statistics also describe a selected subset, not an unbiased full population.

Per-image JSON uses `observed_length_statistics` instead of the ambiguous
`length_statistics`, along with censoring counts/fractions and
`full_length_lower_bounds`. Empty distributions have null statistics.
This changes only annotation-length reporting, not thickness measurements or
fragment connectivity.

The initial 100 nm threshold is a tunable starting value, not a calibrated optimum.

## Tests

```bash
python -m pytest -q tests
```

Polarity tests cover all four neighboring-intensity combinations, reversing the
profile direction, legacy bright/dark results, missing boundaries, and a neighbor
changing from darker to brighter along one continuous feature.

Batch tests additionally cover shared-bin histogram stacking, acceptance
fractions and sigma, all-path continuity, missing partners, per-image error
reporting, and the per-image/aggregate output-file contract.

Fragment tests additionally cover inclusive gap thresholds, endpoint-to-interior
joins, transitive grouping, close interiors without nearby endpoints, branched
networks, loops, anisotropic lengths/distances, isolated pixels and empty masks.

Prediction-reader tests verify stem/ID pairing, raw Event1-only loading,
calibration and boolean conversion, ignored probability/PNG files, shape/data
errors, missing raw partners, and the complete prediction-to-report workflow.
