"""Boundary tracking with independent neighboring-region intensities."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from bmseg.masked_image_analysis import (
    TrackingParameters,
    load_config,
    track_boundaries,
)


def parameters(**overrides):
    return replace(
        TrackingParameters(**load_config()["tracking"]),
        **(
            {
                "smooth_nm": 5,
                "along_nm": 0,
                "max_width_nm": 300,
                "center_tolerance_nm": 25,
                "width_penalty": 0,
            }
            | overrides
        ),
    )


def strip_profile(offsets, left, feature, right):
    return (
        left
        + (feature - left) * ndtr((offsets + 60) / 5)
        + (right - feature) * ndtr((offsets - 60) / 5)
    )


@pytest.mark.parametrize(
    "levels", [(0.2, 0.6, 0.2), (0.8, 0.4, 0.8), (0.2, 0.5, 0.8), (0.8, 0.5, 0.2)]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_any_polarity_recovers_each_neighbor_combination(levels, reverse):
    offsets = np.arange(-250.0, 251.0)
    profile = strip_profile(offsets, *levels)
    if reverse:
        profile = profile[::-1]
    results = track_boundaries(
        offsets,
        np.tile(profile, (20, 1)),
        parameters(polarity="any"),
        spacing_nm=40,
    )
    for status, left, right, contrast, _ in results:
        assert status == "ok"
        assert left == pytest.approx(-60, abs=1)
        assert right == pytest.approx(60, abs=1)
        assert contrast > 0.02


@pytest.mark.parametrize(
    "polarity, levels",
    [
        ("bright", (0.2, 0.6, 0.2)),
        ("dark", (0.8, 0.4, 0.8)),
    ],
)
def test_legacy_modes_still_recover_the_expected_strip(polarity, levels):
    offsets = np.arange(-250.0, 251.0)
    profiles = np.tile(strip_profile(offsets, *levels), (10, 1))
    fixed = track_boundaries(
        offsets, profiles, parameters(polarity=polarity), spacing_nm=40
    )
    free = track_boundaries(
        offsets, profiles, parameters(polarity="any"), spacing_nm=40
    )
    for a, b in zip(fixed, free, strict=True):
        assert a[:4] == b[:4]


@pytest.mark.parametrize("levels", [(0.5, 0.5, 0.5), (0.2, 0.5, 0.5), (0.5, 0.5, 0.8)])
def test_any_polarity_requires_two_supported_edges(levels):
    offsets = np.arange(-250.0, 251.0)
    results = track_boundaries(
        offsets,
        np.tile(strip_profile(offsets, *levels), (10, 1)),
        parameters(polarity="any"),
        spacing_nm=40,
    )
    assert all(result[0] != "ok" for result in results)


def test_neighbor_combination_can_change_along_one_feature():
    offsets = np.arange(-250.0, 251.0)
    # Right exterior changes from darker to brighter than the feature.
    right_levels = np.linspace(0.2, 0.8, 41)
    profiles = np.array(
        [strip_profile(offsets, 0.2, 0.5, right) for right in right_levels]
    )
    results = track_boundaries(
        offsets, profiles, parameters(polarity="any"), spacing_nm=40
    )
    assert results[0][0] == results[-1][0] == "ok"
    # With no right-hand contrast, continuity may infer a candidate, but it
    # must not turn it into an accepted thickness measurement.
    assert results[len(results) // 2][0] != "ok"
    widths = np.array([result[2] - result[1] for result in results])
    np.testing.assert_allclose(widths, 120, atol=2)
