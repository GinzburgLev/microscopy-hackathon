"""Physical skeleton lengths and endpoint-to-any-point fragment grouping."""

import json

import numpy as np
import pytest

from bmseg.masked_image_analysis import (
    measure_annotation_fragments,
    summarize_fragment_lengths,
)


def fragments(mask, threshold=0, width=1.0, height=1.0):
    return measure_annotation_fragments(
        mask,
        pixel_width_nm=width,
        pixel_height_nm=height,
        connection_distance_nm=threshold,
    )


def test_joining_is_inclusive_and_keeps_gap_lengths_separate():
    mask = np.zeros((12, 15), bool)
    mask[5, 1:6] = True
    mask[5, 7:12] = True
    assert fragments(mask, threshold=19.9, width=10)["fragment_count"] == 2
    result = fragments(mask, threshold=20, width=10)
    assert result["connected_component_count"] == 2
    assert result["fragment_count"] == 1
    assert result["fragment_lengths_nm"] == [80.0]
    assert result["fragments"][0]["bridge_length_nm"] == 20
    assert result["fragments"][0]["length_with_bridges_nm"] == 100


def test_endpoint_can_join_another_lines_interior():
    mask = np.zeros((20, 25), bool)
    mask[3:9, 12] = True
    mask[11, 3:22] = True
    result = fragments(mask, threshold=3)
    assert result["fragment_count"] == 1
    assert result["fragment_lengths_nm"] == [23.0]
    bridge = result["bridges"][0]
    assert bridge["endpoint_row_col_px"] == [8, 12]
    assert bridge["target_row_col_px"] == [11, 12]


def test_close_interiors_do_not_merge_when_all_endpoints_are_far():
    mask = np.zeros((30, 35), bool)
    mask[10, 2:29] = True
    # A U-shaped line lies near the first line only in its interior.
    mask[12, 5:26] = True
    mask[12:26, 5] = True
    mask[12:26, 25] = True
    result = fragments(mask, threshold=2.1)
    assert result["connected_component_count"] == result["fragment_count"] == 2
    assert not result["bridges"]


def test_joining_is_transitive_without_double_counting_bridges():
    mask = np.zeros((10, 16), bool)
    for start in (1, 5, 9):
        mask[5, start : start + 3] = True
    result = fragments(mask, threshold=2)
    assert result["connected_component_count"] == 3
    assert result["fragment_count"] == 1
    assert result["fragment_lengths_nm"] == [6.0]
    assert len(result["bridges"]) == 2
    assert result["fragments"][0]["length_with_bridges_nm"] == 10
    # Even if every pair is eligible, only a spanning set contributes gap length.
    wide = fragments(mask, threshold=20)
    assert len(wide["bridges"]) == 2
    assert wide["total_length_nm"] == result["total_length_nm"]


def test_diagonal_length_uses_anisotropic_calibration():
    mask = np.zeros((10, 10), bool)
    mask[np.arange(2, 6), np.arange(2, 6)] = True
    result = fragments(mask, width=2, height=3)
    assert result["fragment_lengths_nm"] == pytest.approx([3 * np.hypot(2, 3)])
    # In-plane distance also uses both physical pixel dimensions.
    mask = np.zeros((12, 12), bool)
    mask[2:5, 3] = True
    mask[6:9, 3] = True
    assert fragments(mask, threshold=5.9, height=3)["fragment_count"] == 2
    assert fragments(mask, threshold=6, height=3)["fragment_count"] == 1


def test_connected_branch_is_one_fragment_with_each_branch_counted_once():
    mask = np.zeros((12, 12), bool)
    mask[5, 2:9] = True
    mask[2:9, 5] = True
    result = fragments(mask)
    assert result["fragment_count"] == 1
    assert result["endpoint_count"] == 4
    assert result["fragment_lengths_nm"] == [12.0]


def test_loop_is_retained_and_can_only_join_via_another_components_endpoint():
    mask = np.zeros((20, 35), bool)
    for x in (3, 21):
        # A digital diamond has only diagonal edges and no endpoints.
        points = [
            (5, x),
            (4, x + 1),
            (3, x + 2),
            (4, x + 3),
            (5, x + 4),
            (6, x + 3),
            (7, x + 2),
            (6, x + 1),
        ]
        for y, col in points:
            mask[y, col] = True
    result = fragments(mask, threshold=100)
    assert result["endpoint_count"] == 0
    assert result["fragment_count"] == 2
    assert result["fragment_lengths_nm"] == pytest.approx([8 * np.sqrt(2)] * 2)
    # A separate line endpoint can join the interior of a closed loop.
    mask[5, 10:13] = True
    joined = fragments(mask, threshold=3)
    assert joined["fragment_count"] == 2
    assert len(joined["bridges"]) == 1


def test_empty_and_isolated_annotations_are_not_silently_removed():
    mask = np.zeros((10, 10), bool)
    result = fragments(mask, threshold=100)
    assert result["fragment_count"] == result["total_length_nm"] == 0
    assert result["observed_length_statistics"]["median_nm"] is None
    mask[5, 5] = True
    result = fragments(mask)
    assert result["fragment_count"] == 1
    assert result["fragment_lengths_nm"] == [0.0]
    json.dumps(result, allow_nan=False)


def test_edge_distance_uses_physical_units_and_inclusive_threshold():
    mask = np.zeros((20, 30), bool)
    mask[5, 2:9] = True
    result = fragments(mask, threshold=4, width=2, height=3)
    fragment = result["fragments"][0]
    assert fragment["boundary_censored"]
    assert fragment["minimum_endpoint_edge_distance_nm"] == 4
    assert fragment["boundary_endpoint_count"] == 1
    assert fragment["endpoints"][0]["near_image_edge"]
    assert not fragments(mask, threshold=3.9, width=2, height=3)["fragments"][0][
        "boundary_censored"
    ]


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_endpoints_on_each_frame_edge_are_censored_even_at_zero_threshold(side):
    mask = np.zeros((20, 20), bool)
    if side == "left":
        mask[10, :5] = True
    elif side == "right":
        mask[10, 15:] = True
    elif side == "top":
        mask[:5, 10] = True
    else:
        mask[15:, 10] = True
    fragment = fragments(mask)["fragments"][0]
    assert fragment["boundary_censored"]
    assert fragment["minimum_endpoint_edge_distance_nm"] == 0


def test_joined_fragment_inherits_any_member_near_edge_endpoint():
    mask = np.zeros((20, 20), bool)
    mask[10, :4] = True
    mask[10, 5:9] = True
    result = fragments(mask, threshold=2)
    assert result["fragment_count"] == result["boundary_censored_count"] == 1
    assert result["interior_fragment_count"] == 0
    assert len(result["fragments"][0]["component_ids"]) == 2
    assert result["fragments"][0]["length_nm"] == 6


def test_interior_and_endpoint_free_fragments_are_not_flagged_by_endpoint_rule():
    mask = np.zeros((20, 20), bool)
    mask[10, 6:14] = True
    result = fragments(mask, threshold=2)
    assert result["interior_fragment_count"] == 1
    assert not result["fragments"][0]["boundary_censored"]
    # A loop has no endpoints; this criterion does not flag it even at the edge.
    mask[:] = False
    for row, col in ((5, 0), (4, 1), (3, 2), (4, 3), (5, 4), (6, 3), (7, 2), (6, 1)):
        mask[row, col] = True
    result = fragments(mask, threshold=2)
    assert result["fragments"][0]["endpoint_count"] == 0
    assert result["fragments"][0]["minimum_endpoint_edge_distance_nm"] is None
    assert not result["fragments"][0]["boundary_censored"]


def test_statistics_distinguish_lower_bounds_from_complete_distribution_estimates():
    result = summarize_fragment_lengths(
        [
            {"length_nm": 10.0, "boundary_censored": False},
            {"length_nm": 30.0, "boundary_censored": True},
        ]
    )
    assert result["boundary_censored_fraction"] == 0.5
    assert result["observed_length_statistics"]["sigma_nm"] == 10
    assert result["full_length_lower_bounds"] == {
        "mean_nm": 20.0,
        "median_nm": 20.0,
        "total_nm": 40.0,
    }
    assert result["interior_observed_length_statistics"]["count"] == 1
    assert result["boundary_censored_observed_length_statistics"]["median_nm"] == 30
    empty = summarize_fragment_lengths([])
    assert empty["boundary_censored_fraction"] is None
    assert empty["full_length_lower_bounds"]["median_nm"] is None
    json.dumps(empty, allow_nan=False)
