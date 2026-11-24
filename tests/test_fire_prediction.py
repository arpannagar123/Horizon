import unittest
from datetime import date

import numpy as np

from src.api.fire_prediction import (
    _bbox_cells,
    _cell_bounds,
    _sample_day,
    _weather_features,
    predict_fire_probability_grid,
)


class FixedProbabilityModel:
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return np.tile(np.array([[0.75, 0.25]]), (features.shape[0], 1))


class FirePredictionTests(unittest.TestCase):
    def test_weather_features_include_environment_and_previous_day_fire(self) -> None:
        weather = {
            "2t": np.full((721, 1440), 300, dtype=np.float32),
            "2d": np.full((721, 1440), 290, dtype=np.float32),
            "10u": np.full((721, 1440), 2, dtype=np.float32),
            "tp": np.zeros((721, 1440), dtype=np.float32),
        }

        features = _weather_features(
            weather,
            date(2026, 1, 1),
            np.array([4], dtype=np.int32),
        )

        self.assertEqual(features.shape, (721 * 1440, 10))
        self.assertEqual(features[4, 9], 1)
        self.assertEqual(features[5, 9], 0)
        self.assertAlmostEqual(features[0, 0], 300 - 273.15, places=4)
        self.assertGreater(features[0, 1], 0)
        self.assertLess(features[0, 1], 100)

    def test_sample_weights_restore_daily_grid_class_counts(self) -> None:
        features = np.zeros((20_000, 10), dtype=np.float32)
        positive_ids = np.array([3, 5, 8], dtype=np.int32)

        _, labels, weights, counts = _sample_day(
            features,
            positive_ids,
            np.random.default_rng(42),
        )

        self.assertEqual(labels.sum(), len(positive_ids))
        self.assertAlmostEqual(
            weights[labels == 1].sum(), counts["positive_cells"], delta=0.01
        )
        self.assertAlmostEqual(
            weights[labels == 0].sum(), counts["negative_cells"], delta=0.01
        )

    def test_inference_returns_a_probability_for_each_valid_grid_cell(self) -> None:
        weather = {
            "2t": np.full((721, 1440), 300, dtype=np.float32),
            "2d": np.full((721, 1440), 290, dtype=np.float32),
            "10u": np.full((721, 1440), 2, dtype=np.float32),
            "tp": np.zeros((721, 1440), dtype=np.float32),
        }

        probabilities = predict_fire_probability_grid(
            FixedProbabilityModel(),
            weather,
            date(2026, 1, 1),
            np.array([4], dtype=np.int32),
        )

        self.assertEqual(probabilities.shape, (721, 1440))
        self.assertTrue(np.all(probabilities == 0.25))

    def test_india_bbox_cells_cover_a_quarter_degree_window(self) -> None:
        west, south, east, north = _cell_bounds(210, 272)
        self.assertAlmostEqual(north, 37.5, places=4)
        self.assertAlmostEqual(west, 68.0, places=4)
        ids, rows, cols = _bbox_cells(68.0, 37.25, 68.25, 37.5)
        self.assertGreaterEqual(ids.size, 1)
        self.assertEqual(int(rows[0]), 210)
        self.assertEqual(int(cols[0]), 272)
