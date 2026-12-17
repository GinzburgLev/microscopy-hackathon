"""Topology preservation, physical pruning and bounded center-line geometry."""

import numpy as np
import pytest

from bmseg.centerlines import (
    CenterlineParameters,
    graph_paths,
    prepare_centerlines,
    skeleton_graph,
    smooth_path,
)
from bmseg.masked_image_analysis import measure_annotation_fragments


def prepare(mask, spur=0, smooth=0, displacement=0, margin=0, width=1, height=1):
    return prepare_centerlines(
        mask,
        pixel_width_nm=width,
        pixel_height_nm=height,
        parameters=CenterlineParameters(spur, smooth, displacement),
        boundary_margin_nm=margin,
    )


def test_staircase_is_a_path_not_false_junctions():
    mask = np.zeros((12, 12), bool)
    for y, x in [(3, 3), (3, 4), (4, 4), (4, 5), (5, 5), (5, 6)]:
        mask[y, x] = True
    graph = skeleton_graph(mask)
    assert sorted(map(len, graph.values())) == [1, 1, 2, 2, 2, 2]
    assert len(graph_paths(graph)) == 1


def test_pruning_removes_only_short_terminal_spur_not_small_fragment():
    mask = np.zeros((40, 40), bool)
    mask[20, 5:35] = True
    mask[16:21, 20] = True
    mask[30, 10:13] = True
    result = prepare(mask, spur=4)
    assert result.original.sum() - result.skeleton.sum() == 4
    assert result.skeleton[20, 5:35].all()
    assert result.skeleton[30, 10:13].all()
    assert len(result.paths) == 2
    assert not result.skeleton[16:20, 20].any()


def test_spur_length_is_physical_and_boundary_endpoints_are_protected():
    mask = np.zeros((40, 40), bool)
    mask[20, 5:35] = True
    mask[16:21, 20] = True
    assert prepare(mask, spur=7.9, height=2).skeleton[16, 20]
    assert not prepare(mask, spur=8, height=2).skeleton[16, 20]
    assert prepare(mask, spur=8, height=2, margin=32).skeleton[16, 20]


def test_pruning_does_not_erase_all_arms_of_a_small_component():
    mask = np.zeros((25, 25), bool)
    mask[12, 9:16] = True
    mask[9:16, 12] = True
    result = prepare(mask, spur=10)
    assert result.skeleton.sum() >= 4
    assert result.skeleton[12, 12]


def test_smoothing_reduces_zigzag_without_moving_endpoints_or_exceeding_bound():
    physical = np.column_stack([np.tile([0, 2], 20), np.arange(40)]) * [3, 2]
    smoothed = smooth_path(physical, scale_nm=6, max_displacement_nm=1.5, step_nm=2)
    assert np.array_equal(smoothed[[0, -1]], physical[[0, -1]])
    assert np.linalg.norm(smoothed - physical, axis=1).max() <= 1.5 + 1e-12
    assert (
        np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum()
        < np.linalg.norm(np.diff(physical, axis=0), axis=1).sum()
    )


def test_loops_and_shared_junctions_are_preserved():
    mask = np.zeros((35, 35), bool)
    mask[15, 5:26] = True
    mask[5:26, 15] = True
    result = prepare(mask, smooth=3, displacement=2)
    junction = (15, 15)
    assert len(result.paths) == 4
    assert np.array_equal(result.coordinates[junction], junction)
    for path, physical in zip(result.paths, result.physical_paths, strict=True):
        assert np.array_equal(physical[[0, -1]], path[[0, -1]])
    mask[:] = False
    for p in [(10, 5), (9, 6), (8, 7), (9, 8), (10, 9), (11, 8), (12, 7), (11, 6)]:
        mask[p] = True
    result = prepare(mask, spur=100, smooth=1, displacement=0.25)
    assert len(result.paths) == 1
    assert np.array_equal(result.physical_paths[0][0], result.physical_paths[0][-1])
    assert all(len(n) == 2 for n in result.graph.values())
    assert result.skeleton.sum() == result.original.sum()


def test_continuity_uses_processed_lengths_but_preserves_gaps_and_censoring():
    mask = np.zeros((40, 40), bool)
    mask[20, :15] = True
    mask[20, 17:35] = True
    mask[16:21, 25] = True
    result = prepare(mask, spur=4, smooth=2, displacement=1, margin=3)
    stats = measure_annotation_fragments(
        mask,
        pixel_width_nm=1,
        pixel_height_nm=1,
        connection_distance_nm=3,
        centerlines=result,
    )
    assert stats["connected_component_count"] == 2
    assert stats["fragment_count"] == stats["boundary_censored_count"] == 1
    assert stats["total_length_nm"] == pytest.approx(31)
    assert stats["fragments"][0]["bridge_length_nm"] == 3
    assert stats["fragments"][0]["minimum_endpoint_edge_distance_nm"] == 0


def test_empty_and_isolated_masks_remain_supported():
    mask = np.zeros((8, 8), bool)
    for isolated in (False, True):
        mask[4, 4] = isolated
        result = prepare(mask, spur=100, smooth=10, displacement=5)
        assert result.skeleton.sum() == int(isolated)
        assert result.paths == []


def test_pruned_spur_restores_thickness_coverage_using_raw_not_mask_width():
    from dataclasses import replace

    from scipy.special import ndtr

    from bmseg.masked_image_analysis import (
        SamplingParameters,
        TrackingParameters,
        load_config,
        measure_thickness,
    )

    mask = np.zeros((120, 180), bool)
    mask[60, 10:170] = True
    mask[56:61, 80] = True
    y = (np.arange(120) - 60) * 2
    profile = ndtr((y + 10) / 1) - ndtr((y - 10) / 1)
    image = np.tile(profile[:, None], (1, 180))
    sampling = SamplingParameters(4, 10, 30, 0)
    tracking = replace(
        TrackingParameters(**load_config()["tracking"]),
        smooth_nm=1,
        along_nm=0,
        min_width_nm=4,
        max_width_nm=40,
        center_tolerance_nm=5,
        width_penalty=0,
    )
    original = prepare(mask, width=2, height=2)
    cleaned = prepare(mask, spur=8, smooth=4, displacement=2, width=2, height=2)
    results = []
    for centerlines in (original, cleaned):
        _, measurements, _ = measure_thickness(
            image,
            mask,
            pixel_width_nm=2,
            pixel_height_nm=2,
            sampling=sampling,
            tracking=tracking,
            centerlines=centerlines,
        )
        results.append(measurements)
    assert len(results[1]) > len(results[0])
    assert all(m.status == "ok" for m in results[1])
    assert [m.width_nm for m in results[1]] == pytest.approx(
        [20] * len(results[1]), abs=1
    )
