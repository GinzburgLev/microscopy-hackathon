"""Measure source-image thickness perpendicular to annotated TEM centerlines.

Run ``python -m bmseg.masked_image_analysis``; edit masked_image_analysis.json to configure.
Widths are apparent image widths, not corrected for the microscope PSF.
"""

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.measure import label
from skimage.morphology import skeletonize

from bmseg.io.nexus import NexusImageDataset

CONFIG_PATH = Path(__file__).with_suffix(".json")


@dataclass(frozen=True)
class SamplingParameters:
    spacing_nm: float
    tangent_radius_nm: float
    half_length_nm: float
    average_nm: float


@dataclass(frozen=True)
class TrackingParameters:
    smooth_nm: float
    along_nm: float
    min_width_nm: float
    max_width_nm: float
    continuity_nm: float
    center_tolerance_nm: float
    min_gradient: float
    min_contrast: float
    polarity: str
    width_penalty: float


def load_config(path=CONFIG_PATH):
    """Load the trusted analysis settings; relative paths belong to this file."""
    return json.loads(Path(path).read_text())


@dataclass
class Measurement:
    feature_id: int
    row_px: float
    col_px: float
    normal_y: float
    normal_x: float
    width_nm: float = float("nan")
    left_nm: float = float("nan")
    right_nm: float = float("nan")
    contrast: float = float("nan")
    status: str = "unmeasured"
    arc_nm: float = float("nan")


def track_boundaries(offsets, profiles, tracking: TrackingParameters, *, spacing_nm):
    """Joint MAP boundary paths in a straightened centerline strip.

    States are pairs of signed boundary offsets bracketing the trusted zero
    centerline. Minimize robust signed-gradient costs plus soft centering and
    quadratic boundary-motion penalties using exact dynamic programming on the
    discrete grid. No mask width or post-hoc width smoothing is used.

    along_nm is Gaussian sigma along arc length. continuity_nm is the allowed
    motion scale per reference 80 nm arc step; smaller means stronger smoothing.
    Low-evidence estimates remain flagged (and excluded from the histogram),
    even though the optimizer provides a continuous candidate through them.
    width_penalty adds this much cost per 100 nm of total width: 0 preserves
    the previous objective, positive values prefer nearer competing boundaries.
    polarity='any' independently permits either gradient direction at each
    boundary, including a feature between a darker and a brighter region.
    """
    offsets = np.asarray(offsets, float)
    profiles = np.asarray(profiles, float)
    if (
        offsets.ndim != 1
        or len(offsets) < 7
        or profiles.ndim != 2
        or profiles.shape[1] != len(offsets)
        or not len(profiles)
        or not np.isfinite(profiles).all()
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Require finite, nonempty profiles with matching offsets.")
    step = offsets[1] - offsets[0]
    window = max(2 * tracking.smooth_nm, 2 * step)
    smooth = profiles.copy()
    if tracking.along_nm:
        smooth = ndimage.gaussian_filter1d(
            smooth, tracking.along_nm / spacing_nm, axis=0, mode="nearest"
        )
    if tracking.smooth_nm:
        smooth = ndimage.gaussian_filter1d(
            smooth, tracking.smooth_nm / step, axis=1, mode="nearest"
        )
    gradient = np.gradient(smooth, step, axis=1)
    # Equal-sized half-width grids make the two transition minimizations separable.
    grid_step = max(step, (tracking.max_width_nm - tracking.min_width_nm) / 254)
    distances = np.arange(
        max(step, tracking.min_width_nm / 2),
        tracking.max_width_nm / 2 + grid_step / 2,
        grid_step,
    )
    left_indices = np.array([np.argmin(abs(offsets + d)) for d in distances])
    right_indices = np.array([np.argmin(abs(offsets - d)) for d in distances])
    left_positions, right_positions = offsets[left_indices], offsets[right_indices]
    widths = right_positions[None, :] - left_positions[:, None]
    valid = (widths >= tracking.min_width_nm) & (widths <= tracking.max_width_nm)
    sign = 1 if tracking.polarity == "dark" else -1
    independent_polarity = tracking.polarity == "any"
    # Robust global scale, not a per-profile normalization: flat profiles must
    # not amplify their noise into apparently strong edges.
    scale = max(tracking.min_gradient, float(np.median(abs(gradient))) * 1.4826)
    # Log-like compression limits distractors without flattening strong peaks
    # into plateaus (which would bias the selected boundary locations).
    if independent_polarity:
        left_gradient = np.abs(gradient[:, left_indices])
        right_gradient = np.abs(gradient[:, right_indices])
    else:
        left_gradient = -sign * gradient[:, left_indices]
        right_gradient = sign * gradient[:, right_indices]
    left_score = np.arcsinh(left_gradient / scale)
    right_score = np.arcsinh(right_gradient / scale)
    centering = (
        (left_positions[:, None] + right_positions[None, :])
        / (2 * tracking.center_tolerance_nm)
    ) ** 2
    data = (
        -left_score[:, :, None]
        - right_score[:, None, :]
        + centering
        + tracking.width_penalty * widths / 100.0
    )
    data[:, ~valid] = np.inf
    transition = (
        (distances[:, None] - distances[None, :]) / tracking.continuity_nm
    ) ** 2 * (80 / spacing_nm)
    size = len(distances)
    back = np.empty((len(profiles), size, size), dtype=np.int32)
    cost = data[0].copy()
    for i in range(1, len(profiles)):
        # First minimize over the previous left edge, then the previous right.
        temp = cost[:, None, :] + transition[:, :, None]
        old_left = temp.argmin(axis=0)
        left_cost = temp.min(axis=0)
        temp = left_cost[:, :, None] + transition[None, :, :]
        old_right = temp.argmin(axis=1)
        new_left = old_left[np.arange(size)[:, None], old_right]
        back[i] = new_left * size + old_right
        cost = data[i] + temp.min(axis=1)
        cost -= np.min(cost)
    state = int(cost.argmin())
    path = []
    for i in range(len(profiles) - 1, -1, -1):
        left, right = divmod(state, size)
        path.append((left, right))
        state = int(back[i, left, right]) if i else 0
    results = []
    for i, (l, r) in enumerate(reversed(path)):
        lo, hi = left_positions[l], right_positions[r]
        contrasts = []
        for side, pos, index in ((-1, lo, left_indices[l]), (1, hi, right_indices[r])):
            outward = side * (offsets - pos)
            inside = smooth[i, (outward >= -window) & (outward <= -0.5 * window)]
            outside = smooth[i, (outward >= 0.5 * window) & (outward <= window)]
            # In free-polarity mode the local contrast must agree with the
            # selected edge's direction, not merely have a large magnitude.
            outward_sign = (
                np.sign(side * gradient[i, index]) if independent_polarity else sign
            )
            contrasts.append(outward_sign * (np.median(outside) - np.median(inside)))
        edge_strength = min(left_gradient[i, l], right_gradient[i, r])
        contrast = float(min(contrasts))
        status = (
            "ok"
            if edge_strength >= tracking.min_gradient
            and contrast >= tracking.min_contrast
            else "low_support"
        )
        if l in (0, size - 1) or r in (0, size - 1):
            status = "search_limit"
        detail = {"offsets": offsets, "smooth": smooth[i]}
        results.append((status, float(lo), float(hi), contrast, detail))
    return results


def measure_thickness(
    image,
    mask,
    *,
    pixel_width_nm,
    pixel_height_nm,
    sampling: SamplingParameters,
    tracking: TrackingParameters,
):
    """Skeletonize, sample source profiles, and jointly track both boundaries.

    Geometry uses physical coordinates, including anisotropic pixels. The mask
    defines only position/orientation, never the width search or width prior.
    Disconnected paths and out-of-image runs are optimized separately.
    """
    image = np.asarray(image, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 2 or mask.shape != image.shape:
        raise ValueError("Image and mask must be matching 2D arrays.")
    if not np.isfinite(image).all():
        raise ValueError("Image intensities must be finite.")
    if any(
        size is None or not np.isfinite(size) or size <= 0
        for size in (pixel_width_nm, pixel_height_nm)
    ):
        raise ValueError("Image metadata must provide positive, finite pixel sizes.")
    low, high = np.percentile(image, [1, 99])
    if high <= low:
        raise ValueError("Image has no usable intensity contrast.")
    normalized = (image - low) / (high - low)
    skeleton = skeletonize(mask)
    neighbors = ndimage.convolve(skeleton.astype(int), np.ones((3, 3), int)) - skeleton
    junctions = skeleton & (neighbors > 2)
    if junctions.any():
        distance = np.asarray(
            ndimage.distance_transform_edt(
                ~junctions, sampling=(pixel_height_nm, pixel_width_nm)
            )
        )
        paths_mask = skeleton & (distance > sampling.tangent_radius_nm)
    else:
        paths_mask = skeleton.copy()
    labels = np.asarray(label(paths_mask, connectivity=2))
    count = int(labels.max())
    step_nm = min(pixel_width_nm, pixel_height_nm) / 2
    offsets = np.linspace(
        -sampling.half_length_nm,
        sampling.half_length_nm,
        2 * int(np.ceil(sampling.half_length_nm / step_nm)) + 1,
    )
    shifts = np.linspace(
        -sampling.average_nm,
        sampling.average_nm,
        2 * int(np.ceil(sampling.average_nm / min(pixel_width_nm, pixel_height_nm)))
        + 1,
    )
    pixel_sizes = np.array([pixel_height_nm, pixel_width_nm])
    measurements, examples = [], []
    for feature_id in range(1, count + 1):
        points = set(map(tuple, np.argwhere(labels == feature_id)))
        if len(points) < 3:
            continue

        def adjacent(p, points=points):
            return [
                (p[0] + dy, p[1] + dx)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dy or dx) and (p[0] + dy, p[1] + dx) in points
            ]

        ends = sorted(p for p in points if len(adjacent(p)) == 1)
        start = ends[0] if ends else min(points)
        ordered, visited = [], set()
        current = start
        while current is not None:
            ordered.append(current)
            visited.add(current)
            remaining = [p for p in adjacent(current) if p not in visited]
            current = min(remaining) if remaining else None
        physical = np.array(ordered, dtype=float) * pixel_sizes
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(physical, axis=0), axis=1))]
        pending = []
        previous_normal = None
        for s in np.arange(
            sampling.tangent_radius_nm,
            arc[-1] - sampling.tangent_radius_nm,
            sampling.spacing_nm,
        ):
            center = np.array([np.interp(s, arc, physical[:, j]) for j in (0, 1)])
            local = physical[np.abs(arc - s) <= sampling.tangent_radius_nm]
            if len(local) < 3:
                continue
            _, vectors = np.linalg.eigh(np.cov(local.T))
            tangent = vectors[:, -1]
            normal = np.array([-tangent[1], tangent[0]])
            if previous_normal is not None and np.dot(normal, previous_normal) < 0:
                normal = -normal
            previous_normal = normal
            row, col = center / pixel_sizes
            m = Measurement(feature_id, row, col, *normal, arc_nm=float(s))
            measurements.append(m)
            sample_coords = (center[:, None] + normal[:, None] * offsets) / pixel_sizes[
                :, None
            ]
            if (sample_coords.min(axis=1) < 0).any() or (
                sample_coords.max(axis=1) > np.array(image.shape) - 1
            ).any():
                m.status = "image_edge"
                pending.append((m, None))
                continue
            ribbon = []
            for shift in shifts:
                coords_px = sample_coords + (tangent * shift / pixel_sizes)[:, None]
                if (coords_px.min(axis=1) >= 0).all() and (
                    coords_px.max(axis=1) <= np.array(image.shape) - 1
                ).all():
                    ribbon.append(
                        ndimage.map_coordinates(normalized, coords_px, order=1)
                    )
            pending.append((m, np.median(ribbon, axis=0)))
        for valid_run, group in groupby(pending, key=lambda item: item[1] is not None):
            if not valid_run:
                continue
            run = list(group)
            results = track_boundaries(
                offsets,
                np.stack([p for _, p in run]),
                tracking,
                spacing_nm=sampling.spacing_nm,
            )
            for (m, _), result in zip(run, results, strict=True):
                m.status, m.left_nm, m.right_nm, m.contrast, detail = result
                m.width_nm = m.right_nm - m.left_nm
                if len(examples) < 6 and m.status == "ok":
                    examples.append((m, detail))
    return skeleton, measurements, examples


def plot_results(
    image, mask, skeleton, measurements, examples, pixel_width_nm, pixel_height_nm
):
    """Overview, accepted width segments, histogram and method-specific profiles."""
    import matplotlib.pyplot as plt

    width_label = "Edge-to-edge width"
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    ax = axes[0, 0]
    ax.imshow(image, cmap="gray")
    ax.contour(mask, levels=[0.5], colors=["cyan"], linewidths=0.4)
    y, x = np.where(skeleton)
    ax.scatter(x, y, s=0.3, c="orange")
    ax.set(
        title="Annotation (cyan) and skeleton (orange)",
        xlabel="x (px)",
        ylabel="y (px)",
    )
    ax = axes[0, 1]
    ax.imshow(image, cmap="gray")
    from matplotlib.collections import LineCollection

    weak = [m for m in measurements if m.status in ("low_support", "search_limit")]
    segments = [
        [
            [
                m.col_px + t * m.normal_x / pixel_width_nm,
                m.row_px + t * m.normal_y / pixel_height_nm,
            ]
            for t in (m.left_nm, m.right_nm)
        ]
        for m in weak
    ]
    ax.add_collection(
        LineCollection(
            segments, colors="orange", linewidths=0.6, alpha=0.5, linestyles="dotted"
        )
    )
    good = [m for m in measurements if m.status == "ok"]
    if good:
        segments = [
            [
                [
                    m.col_px + t * m.normal_x / pixel_width_nm,
                    m.row_px + t * m.normal_y / pixel_height_nm,
                ]
                for t in (m.left_nm, m.right_nm)
            ]
            for m in good
        ]
        lc = LineCollection(segments, cmap="viridis", linewidths=1.2)
        lc.set_array(np.array([m.width_nm for m in good]))
        ax.add_collection(lc)
        fig.colorbar(lc, ax=ax, label=f"{width_label} (nm)")
    ax.set(
        title=f"Source-image {width_label.lower()}\nOrange dotted: uncertain",
        xlabel="x (px)",
        ylabel="y (px)",
    )
    ax = axes[1, 0]
    widths = np.array([m.width_nm for m in good])
    if len(widths):
        ax.hist(widths, bins="fd", color="steelblue", edgecolor="white")
        ax.axvline(
            np.median(widths),
            color="darkred",
            label=f"Median {np.median(widths):.1f} nm",
        )
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No accepted measurements; inspect parameters.",
            ha="center",
            transform=ax.transAxes,
        )
    ax.set(
        title=f"Thickness: {len(good)} / {len(measurements)} profiles accepted",
        xlabel=f"Apparent {width_label} (nm)",
        ylabel="Count of profiles",
    )
    ax = axes[1, 1]
    for i, (m, detail) in enumerate(examples):
        signal = detail["smooth"]
        signal = (signal - signal.min()) / max(np.ptp(signal), 1e-12)
        (line,) = ax.plot(
            detail["offsets"], signal + i * 1.5, lw=1, label=f"{m.width_nm:.0f} nm"
        )
        ax.vlines(
            [m.left_nm, m.right_nm],
            i * 1.5,
            i * 1.5 + 1,
            colors=line.get_color(),
            linestyles="--",
        )
    if examples:
        ax.legend(title=f"Example {width_label}", fontsize="small")
    ax.set(
        title="Smoothed source profiles; dashed detected boundaries",
        xlabel="Distance from skeleton (nm)",
        ylabel="Scaled intensity + offset",
    )
    return fig


def plot_track_diagnostics(
    image, measurements, pixel_width_nm, pixel_height_nm, *, feature_id=None
):
    """Show width continuity and low-support gaps for the longest sampled path."""
    import matplotlib.pyplot as plt

    counts = Counter(m.feature_id for m in measurements)
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), constrained_layout=True)
    if not counts:
        return fig
    if feature_id is None:
        feature_id = counts.most_common(1)[0][0]
    path = sorted(
        (m for m in measurements if m.feature_id == feature_id), key=lambda m: m.arc_nm
    )
    radius = (
        max(
            (
                max(abs(m.left_nm), abs(m.right_nm))
                for m in path
                if np.isfinite(m.left_nm)
            ),
            default=300.0,
        )
        + 100
    )
    offsets = np.linspace(-radius, radius, 201)
    profiles = [
        ndimage.map_coordinates(
            np.asarray(image, float),
            np.array([m.row_px, m.col_px])[:, None]
            + np.array([m.normal_y / pixel_height_nm, m.normal_x / pixel_width_nm])[
                :, None
            ]
            * offsets,
            order=1,
            mode="constant",
            cval=np.nan,
        )
        for m in path
    ]
    arc = np.array([m.arc_nm for m in path]) / 1000
    axes[0].imshow(
        profiles,
        cmap="gray",
        aspect="auto",
        extent=(offsets[0], offsets[-1], arc[-1], arc[0]),
    )
    supported = np.array([m.status == "ok" for m in path])
    for field in ("left_nm", "right_nm"):
        values = np.array([getattr(m, field) for m in path])
        axes[0].plot(values, arc, color="orange", lw=0.8)
        axes[0].scatter(values[supported], arc[supported], c="cyan", s=3)
    width = np.array([m.width_nm for m in path])
    axes[1].plot(width, arc, color="orange", lw=1, label="Tracked candidate")
    axes[1].scatter(
        width[supported], arc[supported], s=6, c="teal", label="Supported by image"
    )
    axes[1].set_ylim(arc[-1], arc[0])
    axes[1].legend()
    axes[0].set(
        title=f"Path {feature_id}: raw straightened source + boundaries",
        xlabel="Normal distance from centerline (nm)",
        ylabel="Arc length (µm)",
    )
    axes[1].set(
        title="Width continuity; orange-only sections are uncertain",
        xlabel="Width (nm)",
        ylabel="Arc length (µm)",
    )
    return fig


def main(config_path=CONFIG_PATH):
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    sampling = SamplingParameters(**config["sampling"])
    tracking = TrackingParameters(**config["tracking"])
    data_dir = (config_path.parent / config["data_dir"]).resolve()
    output_dir = (config_path.parent / config["output_dir"]).resolve()
    roi = config.get("roi_px", None)
    show = config["show"]

    dataset = NexusImageDataset(data_dir)
    image_id = config["image_id"]
    source, annotation = dataset.images[image_id], dataset.annotations[image_id]
    if not (
        np.allclose(source.x_nm, annotation.x_nm)
        and np.allclose(source.y_nm, annotation.y_nm)
    ):
        raise ValueError("Source and annotation axes differ; registration is required.")
    for axis in (source.x_nm, source.y_nm):
        if len(axis) < 2 or not np.allclose(np.diff(axis), np.diff(axis)[0], rtol=1e-4):
            raise ValueError("Regularly sampled spatial axes are required.")
    skeleton, measurements, examples = measure_thickness(
        source.image,
        annotation.image,
        pixel_width_nm=source.pixel_width_nm,
        pixel_height_nm=source.pixel_height_nm,
        sampling=sampling,
        tracking=tracking,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"{source.path.stem}_thickness_tracked"
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(Measurement.__dataclass_fields__)
        )
        writer.writeheader()
        writer.writerows(asdict(m) for m in measurements)
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plot_results(
        source.image,
        annotation.image,
        skeleton,
        measurements,
        examples,
        source.pixel_width_nm,
        source.pixel_height_nm,
    )
    fig.suptitle(f"{source.path.name} — tracked")
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    roi_measurements = []
    if roi:
        xmin, xmax, ymin, ymax = roi
        roi_measurements = [
            m
            for m in measurements
            if xmin <= m.col_px <= xmax and ymin <= m.row_px <= ymax
        ]
        zoom = plot_results(
            source.image,
            annotation.image,
            skeleton,
            measurements,
            examples,
            source.pixel_width_nm,
            source.pixel_height_nm,
        )
        zoom.set_size_inches(10, 12)
        for ax in zoom.axes[:2]:
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymax, ymin)
        zoom.suptitle(
            f"{source.path.name} — tracked: ROI\nHistogram and example profiles remain whole-image"
        )
        zoom.savefig(stem.with_name(f"{stem.name}_roi").with_suffix(".png"), dpi=180)
        if not show:
            plt.close(zoom)
    feature_id = (
        Counter(m.feature_id for m in roi_measurements).most_common(1)[0][0]
        if roi_measurements
        else None
    )
    diagnostic = plot_track_diagnostics(
        source.image,
        measurements,
        source.pixel_width_nm,
        source.pixel_height_nm,
        feature_id=feature_id,
    )
    diagnostic.savefig(
        stem.with_name(f"{stem.name}_continuity").with_suffix(".png"), dpi=160
    )
    if not show:
        plt.close(diagnostic)
    widths = [m.width_nm for m in measurements if m.status == "ok"]
    summary = {
        "source": str(source.path),
        "annotation": str(annotation.path),
        "pixel_width_nm": source.pixel_width_nm,
        "pixel_height_nm": source.pixel_height_nm,
        "method": "tracked",
        "config": config,
        "counts": dict(Counter(m.status for m in measurements)),
        "median_nm": float(np.median(widths)) if widths else None,
        "mean_nm": float(np.mean(widths)) if widths else None,
    }
    if roi:
        summary["roi"] = {
            "bounds_px": roi,
            "counts": dict(Counter(m.status for m in roi_measurements)),
        }
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved plots, measurements and configuration snapshot to {output_dir}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
