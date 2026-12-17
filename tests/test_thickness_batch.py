"""Batch selection, accepted/rejected statistics and stacked report semantics."""

import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from bmseg import masked_image_analysis as analysis


def measurement(width, status="ok", feature_id=1, arc_nm=0.0):
    return analysis.Measurement(
        feature_id,
        8,
        8,
        0,
        1,
        width_nm=width,
        left_nm=-width / 2,
        right_nm=width / 2,
        status=status,
        arc_nm=arc_nm,
    )


def image(image_id, annotation=False):
    data = np.arange(256, dtype=np.uint8).reshape(16, 16)
    if annotation:
        data = np.zeros((16, 16), bool)
        data[8, 2:14] = True
    return SimpleNamespace(
        path=Path(f"Os80_IIb_{image_id:02d}{'_Basallamina' if annotation else ''}.nxs"),
        image=data,
        pixel_width_nm=1.0,
        pixel_height_nm=1.0,
        x_nm=np.arange(16),
        y_nm=np.arange(16),
    )


def test_statistics_keep_rejected_widths_out_of_accepted_distribution():
    samples = [
        measurement(10),
        measurement(20),
        measurement(1000, "low_support"),
        measurement(50, "search_limit"),
        measurement(np.nan, "image_edge"),
    ]
    summary = analysis.summarize_measurements(samples)
    assert summary["profiles"] == {
        "total": 5,
        "detected": 4,
        "accepted": 2,
        "rejected_detected": 2,
        "without_width": 1,
        "accepted_fraction": 0.4,
        "accepted_fraction_of_detected": 0.5,
    }
    stats = summary["statistics"]["accepted"]
    assert stats["mean_nm"] == stats["median_nm"] == 15
    assert stats["sigma_nm"] == 5
    assert summary["statistics"]["rejected_detected"]["count"] == 2
    # Strict JSON serialization: absent distributions are null, never NaN.
    empty = analysis.summarize_measurements([])
    assert empty["profiles"]["accepted_fraction"] is None
    assert empty["statistics"]["accepted"]["sigma_nm"] is None
    json.dumps(empty, allow_nan=False)


def test_report_stacks_rejected_on_accepted_in_the_same_bins():
    samples = [
        measurement(4),
        measurement(6),
        measurement(4, "low_support"),
        measurement(6, "search_limit"),
        measurement(np.nan, "image_edge"),
    ]
    sampling = analysis.SamplingParameters(**analysis.load_config()["sampling"])
    fig = analysis.plot_image_report(
        image(5), image(5, True), samples, replace(sampling, half_length_nm=10)
    )
    try:
        histogram = fig.axes[3]
        accepted, rejected = histogram.containers
        assert sum(bar.get_height() for bar in accepted) == 2
        assert sum(bar.get_height() for bar in rejected) == 2
        for bottom, top in zip(accepted, rejected, strict=True):
            assert top.get_x() == bottom.get_x()
            assert top.get_y() == bottom.get_height()
        assert "2/5" in histogram.get_title()
        assert "40.0%" in histogram.get_title()
        assert "without a measurable width" in histogram.get_title()
        annotation_panel = fig.axes[0]
        assert not annotation_panel.lines
        assert annotation_panel.get_legend() is None
        assert len(annotation_panel.images) == 1
        assert len(annotation_panel.collections) == 1  # annotation contour only
    finally:
        plt.close(fig)


def test_continuity_shows_all_paths_without_joining_disconnected_features():
    samples = [
        measurement(4, feature_id=1),
        measurement(6, feature_id=1, arc_nm=40),
        measurement(8, feature_id=9),
    ]
    fig, ax = plt.subplots()
    try:
        analysis.plot_continuity(ax, image(5).image, samples, 1, 1, 10)
        strip = np.asarray(ax.images[0].get_array())
        assert strip.shape[0] == 5  # three profiles plus a gap after each path
        assert np.isnan(strip[2]).all()
        boundary_lines = [line for line in ax.lines if line.get_color() == "orange"]
        assert len(boundary_lines) == 4  # two distinct boundary curves per path
    finally:
        plt.close(fig)


def test_fragment_plot_separates_censored_points_and_labels_the_median_as_a_bound():
    fig, ax = plt.subplots()
    try:
        analysis.plot_fragment_lengths(
            ax,
            [
                {
                    "fragments": [
                        {"length_nm": 1000.0, "boundary_censored": False},
                        {"length_nm": 3000.0, "boundary_censored": True},
                    ]
                }
            ],
        )
        assert ax.collections[0].get_offsets()[0, 1] == 1
        assert ax.collections[1].get_offsets()[0, 1] == 3
        assert ax.lines[0].get_ydata()[0] == 2  # observed median, not a KM estimate
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert "Observed median (lower bound)" in labels
        assert any("No near-edge endpoints" in label for label in labels)
        assert not ax.texts  # counts remain in JSON, not overlapping the data
    finally:
        plt.close(fig)


@pytest.mark.parametrize("image_count", [9, 46])
def test_large_comparison_separates_image_groups_and_keeps_labels_readable(image_count):
    images = {
        str(i): {
            "image_id": i,
            "profiles": {"accepted_fraction": 0.8},
            "statistics": {"accepted": analysis.width_statistics([100, 120])},
            "annotation_continuity": {
                "connection_distance_nm": 100,
                "connected_component_count": 2,
                "fragment_count": 2,
                "fragments": [
                    {"length_nm": 1000, "boundary_censored": False},
                    {"length_nm": 3000, "boundary_censored": True},
                ],
            },
        }
        for i in range(1, image_count + 1)
    }
    fig = analysis.plot_batch_comparison(images)
    widths = analysis.plot_width_comparison(images)
    try:
        fig.canvas.draw()
        fig.canvas.draw()  # constrained layout also runs again when saving
        renderer = fig.canvas.get_renderer()
        a, _b, c, d = fig.axes
        np.testing.assert_array_equal(
            _b.lines[0].get_ydata(), widths.axes[0].lines[0].get_ydata()
        )
        np.testing.assert_array_equal(
            _b.lines[1].get_ydata(), widths.axes[0].lines[1].get_ydata()
        )
        assert [t.get_text() for t in _b.get_xticklabels()] == [
            t.get_text() for t in widths.axes[0].get_xticklabels()
        ]
        assert d.get_position().width > 1.8 * a.get_position().width
        assert c.get_position().width == d.get_position().width
        assert not a.texts and not c.texts and not d.texts
        assert len(d.patches) == (image_count + 1) // 2  # alternating image bands
        assert (
            len(d.collections) == 2 * image_count
        )  # both censoring groups for every image
        for ax in fig.axes:
            ticks = [
                label.get_window_extent(renderer) for label in ax.get_xticklabels()
            ]
            assert all(not left.overlaps(right) for left, right in pairwise(ticks))
            legend = ax.get_legend()
            if legend:
                assert not ax.title.get_window_extent(renderer).overlaps(
                    legend.get_window_extent(renderer)
                )
    finally:
        plt.close(fig)
        plt.close(widths)


def test_batch_processes_all_annotated_ids_and_writes_one_summary(
    tmp_path, monkeypatch
):
    config = analysis.load_config()
    config["data_dir"] = "inputs"
    config["excluded_image_ids"] = []
    config["prediction_dir"] = None
    config["output_dir"] = "outputs"
    config["sampling"]["half_length_nm"] = 10
    config["show"] = False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    dataset = SimpleNamespace(
        images={5: image(5), 11: image(11), 99: image(99)},
        annotations={11: image(11, True), 17: image(17, True), 5: image(5, True)},
    )
    monkeypatch.setattr(analysis, "NexusImageDataset", lambda folder: dataset)
    calls = []

    def analyze(source, annotation, sampling, tracking, centerlines=None):
        calls.append(source.path.stem)
        if source.path.stem.endswith("05"):
            return [
                measurement(4),
                measurement(6, "low_support"),
                measurement(np.nan, "image_edge"),
            ]
        return [measurement(6, "low_support")]

    monkeypatch.setattr(analysis, "analyze_image", analyze)
    summary = analysis.masked_image_analysis(path)
    assert calls == ["Os80_IIb_05", "Os80_IIb_11"]
    assert summary["input"]["analyzed_image_count"] == 2
    assert summary["images"]["17"]["status"] == "missing_source"
    for record in summary["images"].values():
        assert record["annotation_continuity"]["fragment_count"] == 1
        assert (
            record["annotation_continuity"]["observed_length_statistics"]["median_nm"]
            == 11.0
        )
    assert set(summary) == {"input", "config", "images"}
    for record in summary["images"].values():
        continuity = record["annotation_continuity"]
        assert "fragments" not in continuity
        assert "bridges" not in continuity
        assert "fragment_lengths_nm" not in continuity
        assert "original_annotation_continuity" not in record
        assert "centerline_preprocessing" not in record
    assert summary["images"]["11"]["statistics"]["accepted"]["mean_nm"] is None
    output = tmp_path / "outputs"
    assert len(list(output.glob("*.csv"))) == 2
    assert len(list(output.glob("*.png"))) == 4  # two reports + both comparisons
    assert (output / "thickness_width_comparison.png").is_file()
    assert [p.name for p in output.glob("*.json")] == ["thickness_summary.json"]
    assert json.loads((output / "thickness_summary.json").read_text()) == summary
    assert not list(output.glob("*99*"))


def test_registration_failure_is_reported_without_stopping_other_images(
    tmp_path, monkeypatch
):
    config = analysis.load_config() | {
        "data_dir": "inputs",
        "excluded_image_ids": [],
        "prediction_dir": None,
        "output_dir": "outputs",
        "show": False,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    bad = image(5, True)
    bad.x_nm = np.arange(16) * 2
    dataset = SimpleNamespace(
        images={5: image(5), 11: image(11)}, annotations={5: bad, 11: image(11, True)}
    )
    monkeypatch.setattr(analysis, "NexusImageDataset", lambda folder: dataset)
    monkeypatch.setattr(analysis, "measure_thickness", lambda *a, **k: (None, [], []))
    summary = analysis.masked_image_analysis(path)
    assert summary["images"]["5"]["status"] == "error"
    assert "registration" in summary["images"]["5"]["error"]
    assert summary["images"]["11"]["status"] == "complete"
    assert summary["images"]["11"]["profiles"]["total"] == 0


@pytest.mark.parametrize("excluded, selected", [([5, 999], [11]), ([5, 11], [])])
def test_exclusions_skip_processing_and_reports_but_not_input_inventory(
    tmp_path,
    monkeypatch,
    excluded,
    selected,
):
    config = analysis.load_config() | {
        "data_dir": "inputs",
        "prediction_dir": None,
        "output_dir": "outputs",
        "show": False,
        "excluded_image_ids": excluded,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    dataset = SimpleNamespace(
        images={5: image(5), 11: image(11)},
        annotations={5: object(), 11: image(11, True)},
    )
    monkeypatch.setattr(analysis, "NexusImageDataset", lambda folder: dataset)
    calls = []

    def analyze(source, *args, **kwargs):
        calls.append(int(source.path.stem.split("_")[-1]))
        return []

    monkeypatch.setattr(analysis, "analyze_image", analyze)
    summary = analysis.masked_image_analysis(path)
    assert calls == selected
    assert summary["input"]["annotated_image_ids"] == [5, 11]
    assert summary["input"]["selected_image_ids"] == selected
    assert summary["input"]["excluded_image_ids"] == sorted(set(excluded) & {5, 11})
    assert summary["input"]["analyzed_image_count"] == len(selected)
    assert summary["input"]["failed_or_missing_image_count"] == 0
    assert list(summary["images"]) == [str(i) for i in selected]
    assert not list((tmp_path / "outputs").glob("*05*"))
    assert (tmp_path / "outputs/thickness_width_comparison.png").is_file()
