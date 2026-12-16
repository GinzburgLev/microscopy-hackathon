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


def width_groups(measurements):
    """Split finite positive candidate widths into accepted and rejected groups."""
    detected = [m for m in measurements if np.isfinite(m.width_nm) and m.width_nm > 0]
    accepted = np.array([m.width_nm for m in detected if m.status == "ok"], dtype=float)
    rejected = np.array([m.width_nm for m in detected if m.status != "ok"], dtype=float)
    return accepted, rejected


def width_statistics(widths):
    """Descriptive statistics of raw width samples, not histogram-bin heights."""
    if not len(widths):
        return {
            key: None
            for key in (
                "mean_nm",
                "median_nm",
                "sigma_nm",
                "q25_nm",
                "q75_nm",
                "min_nm",
                "max_nm",
            )
        } | {"count": 0}
    q25, q75 = np.percentile(widths, [25, 75])
    return {
        "count": len(widths),
        "mean_nm": float(np.mean(widths)),
        "median_nm": float(np.median(widths)),
        "sigma_nm": float(np.std(widths, ddof=0)),
        "q25_nm": float(q25),
        "q75_nm": float(q75),
        "min_nm": float(np.min(widths)),
        "max_nm": float(np.max(widths)),
    }


def summarize_measurements(measurements):
    accepted, rejected = width_groups(measurements)
    detected = np.concatenate((accepted, rejected))
    total = len(measurements)
    return {
        "counts": dict(Counter(m.status for m in measurements)),
        "profiles": {
            "total": total,
            "detected": len(detected),
            "accepted": len(accepted),
            "rejected_detected": len(rejected),
            "without_width": total - len(detected),
            "accepted_fraction": len(accepted) / total if total else None,
            "accepted_fraction_of_detected": len(accepted) / len(detected)
            if len(detected)
            else None,
        },
        "statistics": {
            "accepted": width_statistics(accepted),
            "rejected_detected": width_statistics(rejected),
            "all_detected": width_statistics(detected),
        },
    }


def plot_continuity(
    ax, image, measurements, pixel_width_nm, pixel_height_nm, half_length_nm
):
    """Straighten every sampled path; never connect boundaries across path breaks."""
    from matplotlib import colormaps

    if not measurements:
        ax.text(0.5, 0.5, "No sampled paths", ha="center", transform=ax.transAxes)
        ax.set_title("(c) Continuity tracking")
        return
    offsets = np.linspace(-half_length_nm, half_length_nm, 201)
    image = np.asarray(image, float)
    blocks, paths, start = [], [], 0
    for feature_id in sorted({m.feature_id for m in measurements}):
        path = sorted(
            (m for m in measurements if m.feature_id == feature_id),
            key=lambda m: m.arc_nm,
        )
        profiles = [
            ndimage.map_coordinates(
                image,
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
        blocks.extend(profiles)
        paths.append((feature_id, path, start))
        blocks.append(np.full(len(offsets), np.nan))
        start += len(path) + 1
    cmap = colormaps["gray"].with_extremes(bad="white")
    ax.imshow(
        np.asarray(blocks),
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
        extent=(-half_length_nm, half_length_nm, len(blocks) - 0.5, -0.5),
    )
    for feature_id, path, start in paths:
        rows = np.arange(start, start + len(path))
        accepted = np.array([m.status == "ok" for m in path])
        for field in ("left_nm", "right_nm"):
            boundaries = np.array([getattr(m, field) for m in path])
            ax.plot(boundaries, rows, color="orange", lw=0.8)
            ax.scatter(boundaries[accepted], rows[accepted], c="cyan", s=2)
        ax.axhline(start + len(path) - 0.5, color="steelblue", lw=0.4, ls="--")
        if len(path) >= max(3, len(measurements) / 60):
            ax.text(
                0.99,
                1 - (start + len(path) / 2 + 0.5) / len(blocks),
                str(feature_id),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6,
                color="steelblue",
                bbox={"facecolor": "white", "alpha": 0.6, "pad": 0},
            )
    ax.set(
        title="(c) All sampled paths: raw strip + boundaries\nCyan: accepted; orange: candidate; dashed: path breaks",
        xlabel="Normal distance from centerline (nm)",
        ylabel="Profile index (paths concatenated)",
    )


def plot_image_report(source, annotation, measurements, sampling):
    """One four-panel report with a common-bin stacked candidate histogram."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, axes = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    ax = axes[0, 0]
    ax.imshow(source.image, cmap="gray")
    if annotation.image.any():
        ax.contour(annotation.image, levels=[0.5], colors=["cyan"], linewidths=0.5)
    ax.set(title="(a) Raw source + annotation (cyan)", xlabel="x (px)", ylabel="y (px)")

    ax = axes[0, 1]
    ax.imshow(source.image, cmap="gray")
    for accepted in (False, True):
        selected = [
            m
            for m in measurements
            if np.isfinite(m.width_nm)
            and m.width_nm > 0
            and (m.status == "ok") == accepted
        ]
        segments = [
            [
                [
                    m.col_px + t * m.normal_x / source.pixel_width_nm,
                    m.row_px + t * m.normal_y / source.pixel_height_nm,
                ]
                for t in (m.left_nm, m.right_nm)
            ]
            for m in selected
        ]
        if not selected:
            continue
        if accepted:
            collection = LineCollection(segments, cmap="viridis", linewidths=1.0)
            collection.set_array(np.array([m.width_nm for m in selected]))
            fig.colorbar(collection, ax=ax, label="Accepted edge-to-edge width (nm)")
        else:
            collection = LineCollection(
                segments,
                colors="orange",
                linewidths=0.6,
                linestyles="dotted",
                alpha=0.6,
            )
        ax.add_collection(collection)
    ax.set(
        title="(b) Edge-to-edge widths\nColored: accepted; orange dotted: rejected candidates",
        xlabel="x (px)",
        ylabel="y (px)",
    )

    plot_continuity(
        axes[1, 0],
        source.image,
        measurements,
        source.pixel_width_nm,
        source.pixel_height_nm,
        sampling.half_length_nm,
    )
    ax = axes[1, 1]
    accepted, rejected = width_groups(measurements)
    detected = np.concatenate((accepted, rejected))
    if len(detected):
        bins = np.histogram_bin_edges(detected, bins="fd")
        ax.hist(
            [accepted, rejected],
            bins=bins,
            stacked=True,
            color=["teal", "orange"],
            edgecolor="white",
            label=[
                f"Accepted ({len(accepted)})",
                f"Detected, not accepted ({len(rejected)})",
            ],
        )
        if len(accepted):
            ax.axvline(
                np.median(accepted),
                color="darkred",
                ls="--",
                label=f"Accepted median: {np.median(accepted):.1f} nm",
            )
        ax.legend(fontsize="small")
    else:
        ax.text(0.5, 0.5, "No detected widths", ha="center", transform=ax.transAxes)
    total = len(measurements)
    fraction = f"{len(accepted) / total:.1%}" if total else "N/A"
    ax.set(
        title=f"(d) Accepted: {len(accepted)}/{total} attempted ({fraction})\n{total - len(detected)} profiles without a measurable width",
        xlabel="Apparent edge-to-edge width (nm)",
        ylabel="Number of profiles",
    )
    fig.suptitle(source.path.name)
    return fig


def plot_batch_comparison(images):
    """Compare image-level acceptance and accepted-only width statistics."""
    import matplotlib.pyplot as plt

    records = [record for record in images.values() if record["status"] == "complete"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    if not records:
        for ax in axes.flat:
            ax.text(
                0.5,
                0.5,
                "No successfully analyzed images",
                ha="center",
                transform=ax.transAxes,
            )
        return fig
    x = np.arange(len(records))
    labels = [f"{record['image_id']:02d}" for record in records]
    stats = [record["statistics"]["accepted"] for record in records]

    def values(key):
        return np.array([s[key] if s[key] is not None else np.nan for s in stats])

    ax = axes[0, 0]
    fractions = [r["profiles"]["accepted_fraction"] for r in records]
    heights = [100 * f if f is not None else 0 for f in fractions]
    ax.bar(x, heights, color="teal")
    for i, record in enumerate(records):
        p = record["profiles"]
        label = f"{p['accepted']}/{p['total']}" if p["total"] else "N/A (no profiles)"
        ax.text(i, heights[i] + 1, label, ha="center", fontsize=8)
    ax.set(
        title="(a) Accepted / all attempted profiles",
        ylabel="Accepted (%)",
        ylim=(0, 112),
    )

    ax = axes[0, 1]
    ax.plot(x, values("median_nm"), "o-", label="Median")
    ax.errorbar(
        x,
        values("mean_nm"),
        yerr=values("sigma_nm"),
        fmt="s--",
        capsize=3,
        label="Mean ± population σ",
    )
    ax.set(title="(b) Accepted width location and spread", ylabel="Width (nm)")
    ax.legend()

    ax = axes[1, 0]
    ax.bar(x - 0.18, values("sigma_nm"), width=0.36, label="Population σ")
    ax.bar(
        x + 0.18,
        values("q75_nm") - values("q25_nm"),
        width=0.36,
        label="IQR (75th−25th percentile)",
    )
    ax.set(title="(c) Accepted width dispersion", ylabel="Spread (nm)")
    ax.legend()

    ax = axes[1, 1]
    bottom = np.zeros(len(records))
    for key, label, color in (
        ("accepted", "Accepted", "teal"),
        ("rejected_detected", "Detected, not accepted", "orange"),
        ("without_width", "Without width", "lightgray"),
    ):
        counts = np.array([record["profiles"][key] for record in records])
        ax.bar(x, counts, bottom=bottom, label=label, color=color)
        bottom += counts
    ax.set(title="(d) Profile counts", ylabel="Number of profiles")
    ax.legend()
    for ax in axes.flat:
        ax.set_xticks(x, labels)
        ax.set_xlabel("TEM image ID")
    fig.suptitle("Annotated TEM images — width statistics use accepted profiles only")
    return fig


def analyze_image(source, annotation, sampling, tracking):
    """Check registration and run the unchanged boundary tracker."""
    for original, annotated in (
        (source.x_nm, annotation.x_nm),
        (source.y_nm, annotation.y_nm),
    ):
        if original.shape != annotated.shape or not np.allclose(original, annotated):
            raise ValueError(
                "Source and annotation axes differ; registration is required."
            )
        if len(original) < 2 or not np.allclose(
            np.diff(original), np.diff(original)[0], rtol=1e-4
        ):
            raise ValueError("Regularly sampled spatial axes are required.")
    _, measurements, _ = measure_thickness(
        source.image,
        annotation.image,
        pixel_width_nm=source.pixel_width_nm,
        pixel_height_nm=source.pixel_height_nm,
        sampling=sampling,
        tracking=tracking,
    )
    return measurements


def main(config_path=CONFIG_PATH):
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    sampling = SamplingParameters(**config["sampling"])
    tracking = TrackingParameters(**config["tracking"])
    data_dir = (config_path.parent / config["data_dir"]).resolve()
    output_dir = (config_path.parent / config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = NexusImageDataset(data_dir)

    import matplotlib

    if not config["show"]:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images = {}
    counts = Counter()
    for index, image_id in enumerate(sorted(dataset.annotations), start=1):
        annotation = dataset.annotations[image_id]
        print(
            f"[{index}/{len(dataset.annotations)}] TEM image {image_id:02d}", flush=True
        )
        record = {
            "image_id": image_id,
            "annotation": str(annotation.path),
            "counts": {},
        }
        images[str(image_id)] = record
        if image_id not in dataset.images:
            record.update(
                status="missing_source",
                error="Annotation has no corresponding source image.",
            )
            continue
        source = dataset.images[image_id]
        source_image = np.asarray(source.image)
        record["input"] = {
            "source": str(source.path),
            "annotation": str(annotation.path),
            "shape_px": list(source_image.shape),
            "dtype": str(source_image.dtype),
            "pixel_width_nm": source.pixel_width_nm,
            "pixel_height_nm": source.pixel_height_nm,
            "annotation_pixels": int(np.count_nonzero(np.asarray(annotation.image))),
        }
        try:
            measurements = analyze_image(source, annotation, sampling, tracking)
        except (ValueError, OSError) as exc:
            record.update(status="error", error=str(exc))
            print(f"  Failed: {exc}", flush=True)
            continue
        stem = output_dir / f"{source.path.stem}_thickness_tracked"
        with stem.with_suffix(".csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(Measurement.__dataclass_fields__)
            )
            writer.writeheader()
            writer.writerows(asdict(m) for m in measurements)
        fig = plot_image_report(source, annotation, measurements, sampling)
        fig.savefig(stem.with_suffix(".png"), dpi=180)
        if not config["show"]:
            plt.close(fig)
        record.update(status="complete", **summarize_measurements(measurements))
        record["output"] = {
            "csv": stem.with_suffix(".csv").name,
            "png": stem.with_suffix(".png").name,
        }
        counts.update(record["counts"])
        p = record["profiles"]
        print(
            f"  Accepted {p['accepted']}/{p['total']}; detected {p['detected']}",
            flush=True,
        )

    summary = {
        "input": {
            "data_dir": str(data_dir),
            "source_image_count": len(dataset.images),
            "annotated_image_ids": sorted(dataset.annotations),
        },
        "config": config,
        "method": "tracked",
        "counts": dict(counts),
        "analyzed_image_count": sum(r["status"] == "complete" for r in images.values()),
        "failed_or_missing_image_count": sum(
            r["status"] != "complete" for r in images.values()
        ),
        "definitions": {
            "detected": "Finite positive candidate width, including low_support and search_limit.",
            "accepted": "Detected width with status ok.",
            "accepted_fraction": "Accepted / all attempted profiles, including profiles without a width.",
            "statistics": "Raw width samples in nm, not histogram-bin heights. Accepted-only unless labeled otherwise.",
            "sigma_nm": "Population standard deviation (ddof=0); not a Gaussian fit or standard error.",
            "continuity_panel": "All sampled paths concatenated by feature_id; no connections across path breaks.",
        },
        "images": images,
    }
    summary_path = output_dir / "thickness_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    comparison = plot_batch_comparison(images)
    comparison.savefig(output_dir / "thickness_comparison.png", dpi=180)
    if config["show"]:
        plt.show()
    plt.close(comparison)
    print(
        f"Saved {summary['analyzed_image_count']} image reports, {summary_path.name} and thickness_comparison.png to {output_dir}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
