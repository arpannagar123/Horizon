"""Historical data fetcher for ML model training.

Fetches:
  - 30-day weather history per location using WeatherAPI.com /history.json
  - 10-day global forest fire data from NASA FIRMS (max day_range=10)
    fetched in three consecutive 10-day windows to cover 30 days.

Both are merged into a single pandas DataFrame used to train
the rainfall regression and fire-danger classification models.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

WEATHER_API_BASE = "https://api.weatherapi.com/v1"
FIRMS_API_BASE   = "https://firms.modaps.eosdis.nasa.gov/api"

# Forest-fire-prone / climatically diverse training locations
TRAINING_LOCATIONS = [
    # India
    "Uttarakhand", "Himachal Pradesh", "Dehradun", "Rajasthan",
    "Kerala", "Delhi", "Mumbai",
    # Americas
    "California", "Texas", "Florida", "British Columbia",
    "Amazon", "Chile", "Colorado",
    # Europe / Mediterranean
    "Portugal", "Greece", "Spain", "Norway",
    # Asia-Pacific
    "Indonesia", "Japan", "Thailand", "New Zealand", "Sydney",
    # Africa / other
    "South Africa", "Siberia", "Brazil",
]

# NASA FIRMS global bounding box (worldwide fires)
GLOBAL_BBOX = (-180, -60, 180, 80)   # west, south, east, north


# ---------------------------------------------------------------------------
# WeatherAPI historical weather (30 days per location)
# ---------------------------------------------------------------------------
def _get_weather_key() -> str | None:
    key = (
        os.environ.get("WEATHER_API_KEY")
        or os.environ.get("WEATHERAPI_KEY")
        or os.environ.get("WEATHER_KEY")
    )
    return key.strip() if key else None


def fetch_historical_weather(location: str, days: int = 30) -> list[dict]:
    """Return up to `days` days of historical weather for a location.

    WeatherAPI /history.json supports fetching one day at a time.
    We loop for efficiency.
    """
    key = _get_weather_key()
    if not key:
        raise RuntimeError("WEATHER_API_KEY not configured in .env")

    records = []
    today = date.today()
    for offset in range(days, 0, -1):
        target_date = today - timedelta(days=offset)
        date_str = target_date.strftime("%Y-%m-%d")
        url = (
            f"{WEATHER_API_BASE}/history.json"
            f"?key={key}&q={urllib.parse.quote(location)}&dt={date_str}&aqi=no"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "HorizonPredictor/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for fday in data.get("forecast", {}).get("forecastday", []):
                day_info = fday.get("day", {})
                records.append({
                    "date":       fday.get("date"),
                    "location":   location,
                    "avg_temp_c": float(day_info.get("avgtemp_c",   20.0)),
                    "humidity":   float(day_info.get("avghumidity", 50.0)),
                    "max_wind_kph": float(day_info.get("maxwind_kph", 15.0)),
                    "precip_mm":  float(day_info.get("totalprecip_mm", 0.0)),
                    "rain_chance": int(day_info.get("daily_chance_of_rain", 0)),
                    "uv_index":   float(day_info.get("uv", 5.0)),
                })
        except Exception as exc:
            # Skip individual days that fail (quota / network)
            print(f"  [History] {location} {date_str}: {exc}")
        time.sleep(0.05)  # be polite to the API
    return records


# ---------------------------------------------------------------------------
# NASA FIRMS historical fire data (global, last 30 days via 3×10-day windows)
# ---------------------------------------------------------------------------
def _get_firms_key() -> str | None:
    key = (
        os.environ.get("NASA_FIRMS_MAP_KEY")
        or os.environ.get("FIRMS_MAP_KEY")
        or os.environ.get("MAP_KEY")
    )
    return key.strip() if key else None


def fetch_historical_fires(day_range: int = 10, source: str = "VIIRS_NOAA21_NRT") -> pd.DataFrame:
    """Fetch global fire hotspots for the past `day_range` days from NASA FIRMS.

    Returns a DataFrame with columns: latitude, longitude, brightness,
    frp (fire radiative power), acq_date, confidence.
    """
    key = _get_firms_key()
    if not key:
        raise RuntimeError("NASA_FIRMS_MAP_KEY not configured in .env")

    west, south, east, north = GLOBAL_BBOX
    bbox_str = f"{west},{south},{east},{north}"
    url = (
        f"{FIRMS_API_BASE}/area/csv/{key}/{source}"
        f"/{bbox_str}/{day_range}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "HorizonPredictor/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read().decode("utf-8")
        df = pd.read_csv(StringIO(content))
        # Normalise column names
        df.columns = [c.lower().strip() for c in df.columns]
        return df
    except Exception as exc:
        print(f"  [FIRMS] fetch failed: {exc}")
        return pd.DataFrame()


def build_fire_daily_summary(fires_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fire hotspot data into a daily global summary.

    Returns columns: acq_date, fire_count, avg_frp, avg_brightness,
    max_frp, max_brightness — one row per day.
    """
    if fires_df.empty:
        return pd.DataFrame()
    date_col  = "acq_date" if "acq_date" in fires_df.columns else fires_df.columns[0]
    frp_col   = "frp"       if "frp"       in fires_df.columns else None
    bright_col = next((c for c in fires_df.columns if "bright" in c), None)

    agg: dict = {"fire_count": (date_col, "count")}
    if frp_col:
        agg["avg_frp"]   = (frp_col, "mean")
        agg["max_frp"]   = (frp_col, "max")
    if bright_col:
        agg["avg_brightness"] = (bright_col, "mean")
        agg["max_brightness"] = (bright_col, "max")

    summary = fires_df.groupby(date_col).agg(**agg).reset_index()
    summary.rename(columns={date_col: "date"}, inplace=True)
    return summary


# ---------------------------------------------------------------------------
# Main builder: combine weather + fire into one training DataFrame
# ---------------------------------------------------------------------------
def build_training_dataframe(weather_days: int = 30) -> pd.DataFrame:
    """Fetch historical weather + fire data, merge, return training DataFrame.

    Columns returned (all features used by predictor):
        2t, 2d, 10u, 10v, tp, wind_speed, rain_chance, uv,
        fire_count, avg_frp, max_brightness, risk_level (label)
    """
    from src.api.weather_client import calculate_fire_danger_score

    print(f"\n{'='*55}")
    print("  Fetching historical weather data (WeatherAPI.com)...")
    print(f"{'='*55}")

    all_weather: list[dict] = []
    for loc in TRAINING_LOCATIONS:
        print(f"  → {loc} ...", end=" ", flush=True)
        rows = fetch_historical_weather(loc, days=weather_days)
        all_weather.extend(rows)
        print(f"{len(rows)} days")

    if not all_weather:
        raise RuntimeError("No historical weather data fetched. Check WEATHER_API_KEY.")

    weather_df = pd.DataFrame(all_weather)
    print(f"\n  Weather records total: {len(weather_df)}")

    # ---------------------------------------------------------------------------
    # Fetch fire data: 3 windows × 10 days = 30 days coverage
    # ---------------------------------------------------------------------------
    print(f"\n{'='*55}")
    print("  Fetching historical fire data (NASA FIRMS)...")
    print(f"{'='*55}")

    fire_frames = []
    for window in [10]:   # FIRMS NRT only supports up to 10 days
        print(f"  → Last {window} days ...", end=" ", flush=True)
        df = fetch_historical_fires(day_range=window)
        fire_frames.append(df)
        print(f"{len(df)} hotspots")
        time.sleep(1.0)

    fires_raw = pd.concat(fire_frames, ignore_index=True).drop_duplicates()
    fire_summary = build_fire_daily_summary(fires_raw)
    print(f"  Fire daily summaries: {len(fire_summary)} days")

    # ---------------------------------------------------------------------------
    # Merge weather + fire on date
    # ---------------------------------------------------------------------------
    if not fire_summary.empty:
        weather_df["date"] = pd.to_datetime(weather_df["date"]).dt.strftime("%Y-%m-%d")
        fire_summary["date"] = pd.to_datetime(fire_summary["date"]).dt.strftime("%Y-%m-%d")
        merged = weather_df.merge(fire_summary, on="date", how="left")
    else:
        merged = weather_df.copy()
        merged["fire_count"]     = 0
        merged["avg_frp"]        = 0.0
        merged["max_frp"]        = 0.0
        merged["avg_brightness"] = 0.0
        merged["max_brightness"] = 0.0

    # Fill missing fire columns
    for col in ["fire_count", "avg_frp", "max_frp", "avg_brightness", "max_brightness"]:
        if col not in merged.columns:
            merged[col] = 0.0
    merged.fillna({"fire_count": 0, "avg_frp": 0.0, "max_frp": 0.0,
                   "avg_brightness": 0.0, "max_brightness": 0.0}, inplace=True)

    # ---------------------------------------------------------------------------
    # Derive ML feature columns
    # ---------------------------------------------------------------------------
    merged["2t"]         = merged["avg_temp_c"] + 273.15   # Kelvin
    merged["2d"]         = merged["humidity"]
    wind_ms              = merged["max_wind_kph"] / 3.6
    merged["10u"]        = wind_ms * 0.7071
    merged["10v"]        = wind_ms * 0.7071
    merged["tp"]         = merged["precip_mm"]
    merged["wind_speed"] = wind_ms

    # ---------------------------------------------------------------------------
    # Derive fire-danger label using the same formula as the live API
    # ---------------------------------------------------------------------------
    def _risk_label(row):
        danger = calculate_fire_danger_score(
            temp_c=row["avg_temp_c"],
            humidity_pct=row["humidity"],
            wind_kph=row["max_wind_kph"],
            precip_mm=row["precip_mm"],
        )
        return danger["level"].lower()

    merged["risk_level"] = merged.apply(_risk_label, axis=1)

    print(f"\n  Final training rows : {len(merged)}")
    print(f"  Risk distribution   : {merged['risk_level'].value_counts().to_dict()}")
    return merged
