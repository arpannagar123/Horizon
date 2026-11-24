"""Download global ERA5 daily rainfall/weather samples for model training.

The archive is public and does not require an API key. The output cache is
generated data and should not be committed to source control.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "global_era5_rainfall_cache.csv.gz"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2024-01-01"
BATCH_SIZE = 10
DAILY_FIELDS = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "rain_sum",
)

# Geographically broad weather points, including the project's India focus.
GLOBAL_LOCATIONS = [
    ("Dehradun", 30.3165, 78.0322), ("Shimla", 31.1048, 77.1734),
    ("Jaipur", 26.9124, 75.7873), ("Mumbai", 19.0760, 72.8777),
    ("Chennai", 13.0827, 80.2707), ("Kolkata", 22.5726, 88.3639),
    ("Guwahati", 26.1445, 91.7362), ("Kathmandu", 27.7172, 85.3240),
    ("Dhaka", 23.8103, 90.4125), ("Karachi", 24.8607, 67.0011),
    ("Bangkok", 13.7563, 100.5018), ("Hanoi", 21.0278, 105.8342),
    ("Singapore", 1.3521, 103.8198), ("Jakarta", -6.2088, 106.8456),
    ("Manila", 14.5995, 120.9842), ("Tokyo", 35.6762, 139.6503),
    ("Beijing", 39.9042, 116.4074), ("Seoul", 37.5665, 126.9780),
    ("Riyadh", 24.7136, 46.6753), ("Dubai", 25.2048, 55.2708),
    ("Ulaanbaatar", 47.8864, 106.9057),
    ("London", 51.5072, -0.1276), ("Lisbon", 38.7223, -9.1393),
    ("Madrid", 40.4168, -3.7038), ("Athens", 37.9838, 23.7275),
    ("Berlin", 52.5200, 13.4050), ("Stockholm", 59.3293, 18.0686),
    ("Moscow", 55.7558, 37.6173),
    ("Casablanca", 33.5731, -7.5898), ("Dakar", 14.7167, -17.4677),
    ("Accra", 5.6037, -0.1870), ("Lagos", 6.5244, 3.3792),
    ("Addis Ababa", 8.9806, 38.7578), ("Nairobi", -1.2921, 36.8219),
    ("Kinshasa", -4.4419, 15.2663), ("Johannesburg", -26.2041, 28.0473),
    ("Cape Town", -33.9249, 18.4241), ("Cairo", 30.0444, 31.2357),
    ("Vancouver", 49.2827, -123.1207), ("San Francisco", 37.7749, -122.4194),
    ("Phoenix", 33.4484, -112.0740), ("Denver", 39.7392, -104.9903),
    ("Dallas", 32.7767, -96.7970), ("Miami", 25.7617, -80.1918),
    ("New York", 40.7128, -74.0060), ("Mexico City", 19.4326, -99.1332),
    ("Bogota", 4.7110, -74.0721), ("Manaus", -3.1190, -60.0217),
    ("Brasilia", -15.7939, -47.8828), ("Lima", -12.0464, -77.0428),
    ("Santiago", -33.4489, -70.6693), ("Buenos Aires", -34.6037, -58.3816),
    ("Sydney", -33.8688, 151.2093), ("Darwin", -12.4634, 130.8456),
    ("Perth", -31.9505, 115.8605), ("Auckland", -36.8509, 174.7645),
]


def _request_batch(locations: list[tuple[str, float, float]], start: str, end: str) -> list[dict]:
    params = {
        "latitude": ",".join(f"{lat:.4f}" for _, lat, _ in locations),
        "longitude": ",".join(f"{lon:.4f}" for _, _, lon in locations),
        "start_date": start,
        "end_date": end,
        "models": "era5",
        "daily": ",".join(DAILY_FIELDS),
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }
    url = f"{ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": "RainfallModelTraining/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.loads(response.read().decode("utf-8"))
            results = payload if isinstance(payload, list) else [payload]
            if len(results) != len(locations):
                raise ValueError(f"Archive returned {len(results)} locations for {len(locations)} requested.")
            return results
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or 500 <= exc.code < 600:
                retry_after = int(exc.headers.get("Retry-After", "0") or 0)
                if exc.code == 429 and retry_after > 120:
                    raise RuntimeError(
                        f"Global weather archive rate limit resets in about {retry_after // 60} minutes; retry later."
                    ) from exc
                if attempt < 4:
                    time.sleep(max(retry_after, min(60, 3 * 2**attempt)))
                    continue
            raise RuntimeError(f"Global weather archive returned HTTP {exc.code}.") from exc
        except (TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
            if attempt == 4:
                raise RuntimeError(f"Global weather archive request failed: {exc}") from exc
            time.sleep(min(60, 3 * 2**attempt))
    raise RuntimeError("Global weather archive request failed after retries.")


def fetch_global_history(start: str = START_DATE, end: str | None = None) -> pd.DataFrame:
    end = end or (datetime.now(timezone.utc).date() - timedelta(days=7)).isoformat()
    rows: list[dict] = []
    for offset in range(0, len(GLOBAL_LOCATIONS), BATCH_SIZE):
        batch = GLOBAL_LOCATIONS[offset:offset + BATCH_SIZE]
        print(f"Fetching global ERA5 sites {offset + 1}-{offset + len(batch)} of {len(GLOBAL_LOCATIONS)}...", flush=True)
        responses = _request_batch(batch, start, end)
        for (name, _, _), response in zip(batch, responses):
            daily = response.get("daily") or {}
            missing = set(("time", *DAILY_FIELDS)).difference(daily)
            if missing:
                raise ValueError(f"ERA5 response for {name} is missing fields: {sorted(missing)}")
            length = len(daily["time"])
            if any(len(daily[field]) != length for field in DAILY_FIELDS):
                raise ValueError(f"ERA5 response arrays have inconsistent lengths for {name}.")
            for index, timestamp in enumerate(daily["time"]):
                row = {
                    "date": timestamp,
                    "location": name,
                    "latitude": float(response["latitude"]),
                    "longitude": float(response["longitude"]),
                    "avg_temp_c": daily["temperature_2m_mean"][index],
                    "max_temp_c": daily["temperature_2m_max"][index],
                    "min_temp_c": daily["temperature_2m_min"][index],
                    "humidity": daily["relative_humidity_2m_mean"][index],
                    "max_wind_kph": daily["wind_speed_10m_max"][index],
                    "precip_mm": daily["rain_sum"][index],
                }
                if row["precip_mm"] is not None and row["avg_temp_c"] is not None:
                    rows.append(row)
        time.sleep(0.5)
    frame = pd.DataFrame(rows)
    if frame.empty or frame["location"].nunique() < 40:
        raise RuntimeError("Global weather archive returned too few valid locations.")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ("avg_temp_c", "max_temp_c", "min_temp_c", "humidity", "max_wind_kph", "precip_mm"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["date", "avg_temp_c", "humidity", "max_wind_kph", "precip_mm"])
    frame["precip_mm"] = frame["precip_mm"].clip(lower=0)
    return frame.sort_values(["date", "location"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=START_DATE, help="ERA5 start date (YYYY-MM-DD).")
    parser.add_argument("--end", help="ERA5 end date (YYYY-MM-DD); defaults to UTC today minus 7 days.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    frame = fetch_global_history(args.start, args.end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, compression="gzip")
    print(f"Saved {len(frame):,} global daily samples from {frame.location.nunique()} locations to {args.output}")
    print(f"Date coverage: {frame.date.min().date()} through {frame.date.max().date()}")
    print(f"Rain days (>=0.1 mm): {(frame.precip_mm >= 0.1).mean():.1%}")


if __name__ == "__main__":
    main()
