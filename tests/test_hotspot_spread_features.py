import unittest

import pandas as pd
from unittest.mock import patch

from src.api.firms_client import _parse_firms_csv
from src.api.fire_spread import _calculate_fire_spread_ellipse, _observed_hotspot_growth, predict_fire_spread


class HotspotFeatureTests(unittest.TestCase):
    def test_modis_csv_parses_optional_fields(self):
        result = _parse_firms_csv(
            "latitude,longitude,bright_t31,acq_date,acq_time,confidence,frp\n"
            "-18.9,47.5,335.2,2026-11-24,0830,75,18.4\n"
        )
        row = result.iloc[0]
        self.assertEqual(row["latitude"], -18.9)
        self.assertEqual(row["brightness"], 335.2)
        self.assertEqual(row["acq_time"], 830)
        self.assertEqual(row["confidence"], 75)
        self.assertEqual(row["frp"], 18.4)

    def test_empty_firms_csv_is_empty_and_valid(self):
        result = _parse_firms_csv("latitude,longitude,bright_t31,acq_date,acq_time,confidence,frp\n")
        self.assertTrue(result.empty)
        prediction = predict_fire_spread(result)
        self.assertEqual(prediction["properties"]["raw_detections"], 0)

    def test_firms_schema_requires_coordinates(self):
        with self.assertRaisesRegex(ValueError, "latitude/longitude"):
            _parse_firms_csv("acq_date,frp\n2026-11-24,5\n")

    def test_spread_geometry_uses_horizon_and_has_explanation_fields(self):
        polygon, props = _calculate_fire_spread_ellipse(
            lat=-18.9, lon=47.5, hours=24, wind_speed_ms=3.0,
            wind_direction_deg=90, temperature_c=29, relative_humidity=40,
        )
        self.assertTrue(polygon.is_valid)
        self.assertGreater(props["spread_area_km2"], 0)
        self.assertEqual(props["hours"], 24)

    def test_intensity_changes_distance_under_same_weather(self):
        _, low = _calculate_fire_spread_ellipse(
            lat=34, lon=-118, hours=24, wind_speed_ms=4, wind_direction_deg=270,
            frp_mw=10, brightness_k=315, temperature_c=30, relative_humidity=35,
        )
        _, high = _calculate_fire_spread_ellipse(
            lat=34, lon=-118, hours=24, wind_speed_ms=4, wind_direction_deg=270,
            frp_mw=80, brightness_k=360, temperature_c=30, relative_humidity=35,
        )
        self.assertGreater(high["max_forward_km"], low["max_forward_km"])

    def test_intensity_changes_distance_with_neutral_weather(self):
        _, low = _calculate_fire_spread_ellipse(
            lat=34, lon=-118, hours=24, wind_speed_ms=0, wind_direction_deg=0,
            frp_mw=8, brightness_k=310, temperature_c=20, relative_humidity=60,
        )
        _, high = _calculate_fire_spread_ellipse(
            lat=34, lon=-118, hours=24, wind_speed_ms=0, wind_direction_deg=0,
            frp_mw=70, brightness_k=355, temperature_c=20, relative_humidity=60,
        )
        self.assertGreater(high["max_forward_km"], low["max_forward_km"])

    def test_recent_firms_history_estimates_outward_growth(self):
        history = pd.DataFrame([
            {"latitude": 0.0, "longitude": 0.009, "acq_date": "2026-06-03", "acq_time": 1200},
            {"latitude": 0.0, "longitude": 0.013, "acq_date": "2026-06-04", "acq_time": 1200},
            {"latitude": 0.0, "longitude": 0.027, "acq_date": "2026-06-05", "acq_time": 600},
        ])
        trend = _observed_hotspot_growth(0.0, 0.0, "2026-06-05", 1200, history)
        self.assertIsNotNone(trend)
        self.assertGreater(trend["observed_growth_kmh"], 0)
        self.assertGreaterEqual(trend["history_windows"], 2)

    def test_prediction_uses_historical_firms_trend_when_available(self):
        hotspot = pd.DataFrame([{
            "latitude": 0.0, "longitude": 0.0, "brightness": 350,
            "frp": 45, "acq_date": "2026-06-05", "acq_time": 1200,
        }])
        history = pd.DataFrame([
            {"latitude": 0.0, "longitude": 0.009, "acq_date": "2026-06-03", "acq_time": 1200},
            {"latitude": 0.0, "longitude": 0.013, "acq_date": "2026-06-04", "acq_time": 1200},
            {"latitude": 0.0, "longitude": 0.027, "acq_date": "2026-06-05", "acq_time": 600},
        ])
        with patch("src.api.fire_spread.get_configured_weather_api_key", return_value=None):
            result = predict_fire_spread(hotspot, historical_hotspots=history)
        spread = next(f for f in result["features"] if f["properties"]["feature_type"] == "spread_perimeter")
        self.assertEqual(spread["properties"]["prediction_model"], "nasa_firms_hotspot_trend_extrapolation")
        self.assertGreater(spread["properties"]["observed_growth_kmh"], 0)

    def test_hotspot_distance_does_not_depend_on_visible_neighbors(self):
        target = {"latitude": 34.0, "longitude": -118.0, "brightness": 345, "frp": 50}
        nearby = {"latitude": 34.01, "longitude": -118.01, "brightness": 340, "frp": 45}
        forecast = {
            "temperature_c": 28, "relative_humidity": 35, "wind_speed_ms": 4,
            "wind_direction_deg": 270, "source": "WeatherAPI test", "location_name": "fixed",
        }
        with patch("src.api.fire_spread.get_configured_weather_api_key", return_value="test"), \
             patch("src.api.fire_spread.fetch_fire_forecast_weather", return_value=forecast):
            alone = predict_fire_spread(pd.DataFrame([target]), hours=24, forest_only=False, weather_lat=34, weather_lon=-118)
            with_neighbor = predict_fire_spread(pd.DataFrame([target, nearby]), hours=24, forest_only=False, weather_lat=34, weather_lon=-118)

        def target_perimeter(result):
            return next(feature for feature in result["features"]
                        if feature["properties"].get("origin_latitude") == 34.0)

        first = target_perimeter(alone)
        second = target_perimeter(with_neighbor)
        self.assertEqual(first["properties"]["max_forward_km"], second["properties"]["max_forward_km"])
        self.assertEqual(first["geometry"], second["geometry"])


if __name__ == "__main__":
    unittest.main()
