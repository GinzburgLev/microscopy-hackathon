"""Numerical validation of centerline-constrained boundary tracking."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import ndtr

from masked_image_analysis import (
    SamplingParameters,
    TrackingParameters,
    load_config,
    measure_thickness,
    track_boundaries,
)

CONFIG = load_config()
SAMPLING = SamplingParameters(**CONFIG["sampling"])
# Numerical baseline tests isolate the original (zero-prior) tracking objective.
TRACKING = replace(TrackingParameters(**CONFIG["tracking"]), width_penalty=0.0)


class ThicknessTests(unittest.TestCase):
    def test_width_prior_selects_inner_pair_over_stronger_persistent_outer_pair(self):
        x = np.arange(-400.0, 401.0, 2.0)
        profile = (
            0.5
            + 0.1 * (ndtr((x + 50) / 5) - ndtr((x - 50) / 5))
            + 0.3 * (ndtr((x + 180) / 5) - ndtr((x - 180) / 5))
        )
        profiles = np.tile(profile, (30, 1))
        options = {"smooth_nm": 5, "max_width_nm": 500}
        broad = track_boundaries(
            x, profiles, replace(TRACKING, width_penalty=0, **options), spacing_nm=40
        )
        narrow = track_boundaries(
            x, profiles, replace(TRACKING, width_penalty=1.5, **options), spacing_nm=40
        )
        self.assertAlmostEqual(broad[15][2] - broad[15][1], 360, delta=4.0)
        self.assertAlmostEqual(narrow[15][2] - narrow[15][1], 100, delta=4.0)
        self.assertEqual(narrow[15][0], "ok")

    def test_width_prior_does_not_force_a_resolved_wide_strip_to_minimum(self):
        x = np.arange(-400.0, 401.0, 2.0)
        profile = 0.5 + 0.3 * (ndtr((x + 130) / 5) - ndtr((x - 130) / 5))
        results = track_boundaries(
            x,
            np.tile(profile, (20, 1)),
            replace(TRACKING, smooth_nm=5, max_width_nm=500, width_penalty=1.5),
            spacing_nm=40,
        )
        self.assertAlmostEqual(results[10][2] - results[10][1], 260, delta=4.0)
        self.assertEqual(results[10][0], "ok")

    def test_contrast_threshold_flags_but_does_not_choose_boundaries(self):
        x = np.arange(-300.0, 301.0, 2.0)
        profiles = np.tile(
            0.5 + 0.1 * (ndtr((x + 50) / 5) - ndtr((x - 50) / 5)), (10, 1)
        )
        low = track_boundaries(
            x,
            profiles,
            replace(TRACKING, smooth_nm=5, max_width_nm=300, min_contrast=0.02),
            spacing_nm=40,
        )
        high = track_boundaries(
            x,
            profiles,
            replace(TRACKING, smooth_nm=5, max_width_nm=300, min_contrast=0.5),
            spacing_nm=40,
        )
        self.assertEqual(low[5][1:3], high[5][1:3])
        self.assertEqual(low[5][0], "ok")
        self.assertEqual(high[5][0], "low_support")

    def test_tracking_follows_varying_width_despite_transient_distractor(self):
        rng = np.random.default_rng(42)
        x = np.arange(-350.0, 351.0, 2.0)
        arc = np.arange(100) * 40.0
        truth = 100 + 20 * np.sin(arc / 500)
        profiles = 0.5 + 0.2 * (
            ndtr((x[None, :] + truth[:, None] / 2) / 6)
            - ndtr((x[None, :] - truth[:, None] / 2) / 6)
        )
        profiles += rng.normal(0, 0.01, profiles.shape)
        profiles[45:48] += 0.4 * (ndtr((x + 180) / 6) - ndtr((x - 180) / 6))
        results = track_boundaries(
            x,
            profiles,
            replace(
                TRACKING,
                smooth_nm=5,
                along_nm=40,
                min_width_nm=30,
                max_width_nm=420,
                min_contrast=0.02,
                polarity="bright",
            ),
            spacing_nm=40,
        )
        widths = np.array([r[2] - r[1] for r in results])
        self.assertLess(np.median(abs(widths - truth)), 5.0)
        self.assertLess(np.max(abs(widths[40:55] - truth[40:55])), 12.0)
        self.assertLess(np.max(abs(np.diff(widths))), 10.0)

    def test_tracking_flags_missing_evidence_instead_of_accepting_smooth_guess(self):
        x = np.arange(-300.0, 301.0, 2.0)
        profile = 0.5 + 0.3 * (ndtr((x + 50) / 6) - ndtr((x - 50) / 6))
        profiles = np.tile(profile, (80, 1))
        profiles[25:55] = 0.5
        results = track_boundaries(
            x,
            profiles,
            replace(
                TRACKING,
                smooth_nm=5,
                along_nm=40,
                min_width_nm=30,
                max_width_nm=350,
                min_contrast=0.02,
            ),
            spacing_nm=40,
        )
        self.assertEqual(results[10][0], "ok")
        self.assertEqual(results[40][0], "low_support")
        self.assertAlmostEqual(results[40][2] - results[40][1], 100, delta=6.0)

    def test_tracking_polarity_and_width_bounds(self):
        x = np.arange(-300.0, 301.0, 2.0)
        for polarity, sign in [("dark", -1), ("bright", 1)]:
            profile = 0.5 + sign * 0.3 * (ndtr((x + 60) / 5) - ndtr((x - 60) / 5))
            results = track_boundaries(
                x,
                np.tile(profile, (12, 1)),
                replace(
                    TRACKING,
                    smooth_nm=5,
                    min_width_nm=40,
                    max_width_nm=300,
                    polarity=polarity,
                ),
                spacing_nm=40,
            )
            self.assertTrue(all(r[0] == "ok" for r in results))
            self.assertAlmostEqual(results[0][2] - results[0][1], 120, delta=4.0)

    def test_tracking_image_pipeline_and_normal_orientation(self):
        _, x = np.mgrid[:250, :250]
        distance = (x - 125) * 2
        image = 100 + 80 * (ndtr((distance + 40) / 4) - ndtr((distance - 40) / 4))
        _, measurements, _ = measure_thickness(
            image,
            np.abs(distance) < 8,
            pixel_width_nm=2,
            pixel_height_nm=3,
            sampling=replace(
                SAMPLING,
                spacing_nm=30,
                tangent_radius_nm=60,
                half_length_nm=200,
                average_nm=10,
            ),
            tracking=replace(
                TRACKING,
                polarity="bright",
                smooth_nm=5,
                along_nm=40,
                min_width_nm=30,
                max_width_nm=250,
            ),
        )
        good = [m for m in measurements if m.status == "ok"]
        self.assertGreater(len(good), 10)
        self.assertTrue(all(abs(m.width_nm - 80) <= 4 for m in good))
        normals = np.array([[m.normal_y, m.normal_x] for m in measurements])
        self.assertTrue((np.sum(normals[:-1] * normals[1:], axis=1) > 0).all())

    def test_invalid_calibration_and_empty_mask(self):
        image = np.arange(10000).reshape(100, 100)
        mask = np.zeros_like(image, dtype=bool)
        with self.assertRaises(ValueError):
            measure_thickness(
                image,
                mask,
                pixel_width_nm=0,
                pixel_height_nm=2,
                sampling=replace(SAMPLING),
                tracking=replace(TRACKING),
            )
        _, measurements, _ = measure_thickness(
            image,
            mask,
            pixel_width_nm=2,
            pixel_height_nm=2,
            sampling=replace(SAMPLING),
            tracking=replace(TRACKING),
        )
        self.assertEqual(measurements, [])


if __name__ == "__main__":
    unittest.main()
