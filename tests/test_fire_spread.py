import unittest
import numpy as np
import pandas as pd

from src.api.fire_spread import (
    _calculate_fire_spread_ellipse,
    predict_fire_spread,
)
from src.api.firms_client import (
    get_configured_map_key,
    set_configured_map_key,
)


class FireSpreadTests(unittest.TestCase):
    def test_calculate_fire_spread_ellipse_geometry(self) -> None:
        poly, props = _calculate_fire_spread_ellipse(
            lat=34.0,
            lon=-118.0,
            hours=24.0,
            wind_speed_ms=5.0,
            wind_direction_deg=270.0,
            frp_mw=30.0,
            brightness_k=340.0,
        )

        self.assertTrue(poly.is_valid)
        self.assertFalse(poly.is_empty)
        self.assertGreater(props["spread_area_km2"], 0)
        self.assertGreater(props["max_forward_km"], 0)
        self.assertIn(props["risk_level"], ("moderate", "high", "extreme"))
        # Check polygon coordinates format (lon, lat)
        exterior = list(poly.exterior.coords)
        self.assertGreaterEqual(len(exterior), 30)

    def test_predict_fire_spread_empty_dataframe(self) -> None:
        empty_df = pd.DataFrame()
        result = predict_fire_spread(empty_df, hours=12)
        self.assertEqual(result["type"], "FeatureCollection")
        self.assertEqual(len(result["features"]), 0)
        self.assertEqual(result["properties"]["total_hotspots"], 0)

    def test_predict_fire_spread_with_hotspots(self) -> None:
        df = pd.DataFrame([
            {
                "latitude": 37.77,
                "longitude": -122.41,
                "brightness": 345.0,
                "frp": 50.0,
                "confidence": "high",
                "acq_date": "2026-11-17",
            },
            {
                "latitude": 37.78,
                "longitude": -122.40,
                "brightness": 335.0,
                "frp": 25.0,
                "confidence": "nominal",
                "acq_date": "2026-11-17",
            },
        ])

        result = predict_fire_spread(df, hours=24)
        self.assertEqual(result["type"], "FeatureCollection")
        self.assertGreater(len(result["features"]), 2)
        self.assertEqual(result["properties"]["total_hotspots"], 2)
        self.assertGreater(result["properties"]["projected_spread_area_km2"], 0)

        # Check that hotspot points and spread perimeter polygons exist
        feature_types = {f["properties"]["feature_type"] for f in result["features"]}
        self.assertTrue("active_forest_hotspot" in feature_types or "active_hotspot" in feature_types)
        self.assertIn("spread_perimeter", feature_types)

    def test_filter_forest_fires(self) -> None:
        from src.api.fire_spread import filter_strict_forest_fires
        df = pd.DataFrame([
            {"latitude": 10.0, "longitude": 20.0, "brightness": 340.0, "frp": 25.0, "confidence": "h", "type": 0},
            {"latitude": 10.01, "longitude": 20.01, "brightness": 335.0, "frp": 20.0, "confidence": "h", "type": 0},
            {"latitude": 15.1, "longitude": 25.1, "brightness": 310.0, "frp": 2.0, "confidence": "l", "type": 0},   # low FRP, low conf
            {"latitude": 20.2, "longitude": 30.2, "brightness": 350.0, "frp": 30.0, "confidence": "h", "type": 2},   # industrial gas flare
        ])

        filtered, incidents = filter_strict_forest_fires(df)
        self.assertEqual(len(filtered), 2)
        self.assertEqual(len(incidents), 1)

    def test_map_key_retrieval(self) -> None:
        key = get_configured_map_key()
        self.assertIsNotNone(key)
        self.assertGreater(len(key), 8)


if __name__ == "__main__":
    unittest.main()
