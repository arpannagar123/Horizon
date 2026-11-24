import unittest
from src.api.weather_client import (
    _fallback_weather,
    get_configured_weather_api_key,
    fetch_live_weather,
)


class WeatherClientTests(unittest.TestCase):
    def test_fallback_weather_structure(self) -> None:
        wx = _fallback_weather()
        self.assertIn("temperature_c", wx)
        self.assertIn("relative_humidity", wx)
        self.assertIn("wind_speed_ms", wx)
        self.assertIn("wind_direction_deg", wx)
        self.assertGreater(wx["temperature_c"], 0)
        self.assertGreater(wx["wind_speed_ms"], 0)

    def test_fetch_live_weather_without_key_returns_fallback(self) -> None:
        wx = fetch_live_weather(28.61, 77.20, api_key=None)
        self.assertIsInstance(wx, dict)
        self.assertIn("wind_speed_ms", wx)
        self.assertIn("wind_direction_deg", wx)


if __name__ == "__main__":
    unittest.main()
