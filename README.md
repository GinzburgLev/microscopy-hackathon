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
output directory, display behavior and tuning values. Every annotated image is
processed automatically, in image-ID order; unannotated source images are skipped.
The obsolete single-image `image_id` setting has been removed.

The supplied configuration uses independent (`any`) polarity, contrast 0.005,
normal smoothing 10 nm and width penalty 0.15, saving to `results/thickness/`.
The current dataset contains nine annotated images: 05, 11, 17, 26, 28, 38, 39,
44 and 46. Source images and annotations are paired by their dictionary IDs.
The analysis module is [`src/bmseg/masked_image_analysis.py`](./src/bmseg/masked_image_analysis.py)
and polarity tests are in [`tests/test_thickness_polarity.py`](./tests/test_thickness_polarity.py).
The config's `../../data/…` and `../../results/…` paths keep data and results at
repository level after moving the config into the package.
Paths are resolved relative to the **configuration file**, not the terminal's
working directory. Image IDs match filenames, not list indices: image 5 means
`Os80_IIb_05`. The loader pairs Event1 source images with Event2 masks by ID.

Configuration groups:

- Top level: `data_dir`, `output_dir`, `show`. Set `show` to `true` to display
  the per-image and comparison figures interactively after the batch finishes.
- `sampling`: profile spacing, tangent fitting, profile extent and tangent-ribbon
  averaging (`average_nm`). A separate minimum path-length setting is unnecessary:
  paths shorter than the tangent endpoint margins naturally have no samples.
- `tracking`: normal/along smoothing, width bounds, continuity, centering,
  polarity, evidence thresholds and the width penalty.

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
`main(path_to_config)` from Python; no additional CLI is maintained.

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

Penalty **0** preserves the prior tracking objective; the supplied JSON uses **0.15**. Positive values
express your preference for nearer competing boundaries. This is a soft
preference, not a hard width cap or a rule that always picks the narrowest peak.
Excessive penalties can choose weak/non-edge states near the minimum width:
those are flagged when support is insufficient or a search bound is reached.

## Parameters to tune, in order

| JSON key | Supplied value | Effect and suggested comparison |
| --- | --- | --- |
| `tracking.width_penalty` | 0.15 | Main new control for competing inner/outer pairs. Compare 0, 0.05, 0.1, 0.15, 0.25 before trying larger values. |
| `tracking.smooth_nm` | 10 | Gaussian sigma **across** the feature. Compare 8 and 15 nm; lower values can preserve close transitions but also reveal texture/noise. |
| `tracking.along_nm` | 200 | Gaussian sigma **along** the straightened feature. Compare 100, 200, 300 nm for noise versus lost local variation. |
| `tracking.continuity_nm` | 15 | Boundary-motion scale per reference 80 nm arc step. Smaller = stronger continuity. Compare 10, 15, 25 nm. Stronger continuity can also lock onto a wrong smooth outer pair. |
| `tracking.center_tolerance_nm` | 50 | Soft allowance for pair-midpoint offset. Compare 15 and 25 nm when centering is trusted. Cannot distinguish two pairs with the same midpoint. |
| `tracking.max_width_nm` | 1000 | Hard total-width bound; each side is searched out to half this value. Reduce only with a defensible physical upper bound; otherwise legitimate wide regions are censored. |
| `tracking.min_width_nm` | 30 | Lower total-width bound, also setting each side's minimum distance to half this value. Do not lower it just to obtain tiny apparent widths below image resolution. |
| `sampling.average_nm` | 60 | Median-ribbon half-length along the local tangent. Compare 30 and 60 nm near curvature or texture; 0 disables it. |

**Support flags, not a substitute for edge selection:** `tracking.min_contrast` (currently
0.005, in units of the source 1st–99th percentile intensity range) is applied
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

- [`thickness_summary.json`](./results/thickness/thickness_summary.json): input
  directory, annotated IDs, config snapshot, aggregate status counts, and an
  `images` dictionary keyed by image ID. Each completed image records source and
  annotation paths, dimensions/dtype, calibration, annotated-pixel count, exact
  status `counts`, profile totals/fractions, output filenames and width statistics.
  Statistics are provided separately for accepted widths, rejected detected
  widths, and all detected widths: count, mean, median, sigma, quartiles and range.
  Missing source partners and per-image data/registration errors are reported
  with explicit statuses so other images can still be processed.
- [`thickness_comparison.png`](./results/thickness/thickness_comparison.png):
  accepted fraction with accepted/attempted counts; median and mean ± sigma;
  sigma and interquartile range; and stacked profile counts per image.

Definitions:

- **Detected:** a finite positive candidate width, including `low_support` and
  `search_limit` candidates. These are tracker estimates, not validated detections.
- **Accepted:** detected width with status `ok`.
- **Acceptance fraction:** accepted / **all attempted profiles**, including
  `image_edge` profiles without a width. The JSON also includes accepted / detected.
- **Sigma:** population standard deviation (`ddof=0`) of the raw width samples in
  nm. It is not a Gaussian fit, histogram-bin-height dispersion, standard error,
  or confidence interval. The cross-image location/dispersion plots use
  **accepted profiles only**; rejected candidates appear separately in histograms
  and count comparisons.
- If no accepted widths exist, distribution statistics are `null`; if no profiles
  were attempted, the acceptance fraction is `null` (displayed as N/A).

No new per-image JSON, separate continuity PNG, or ROI PNG is written. Existing
historical outputs are not deleted. Use a separate output directory to keep
experiments apart.

The mask determines only centerline position/orientation. After skeletonization,
short paths and junction neighborhoods are omitted; source/mask axes must match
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
