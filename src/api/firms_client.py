"""NASA FIRMS (Fire Information for Resource Management System) API Client.

Documentation: https://firms.modaps.eosdis.nasa.gov/api/
"""

from __future__ import annotations

import io
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import urllib.parse
import urllib.request
import urllib.error

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Load .env if present
load_dotenv(PROJECT_ROOT / ".env")

FIRMS_API_BASE = "https://firms.modaps.eosdis.nasa.gov/api"
DEFAULT_SOURCE = "MODIS_NRT"
SUPPORTED_SOURCES = (
    "VIIRS_NOAA21_NRT",
    "VIIRS_NOAA20_NRT",
    "VIIRS_SNPP_NRT",
    "MODIS_NRT",
    "LANDSAT_NRT",
)

# In-memory cache for recent API calls to prevent exceeding FIRMS rate limits
_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
CACHE_TTL_SECONDS = 300  # 5 minutes


def get_configured_map_key() -> str | None:
    """Retrieve NASA FIRMS MAP_KEY from environment variables or .env file."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=True)
    key = os.environ.get("NASA_FIRMS_MAP_KEY") or os.environ.get("FIRMS_MAP_KEY") or os.environ.get("MAP_KEY")
    if key:
        key = key.strip()
        if key == "your_nasa_firms_map_key_here":
            return None
    return key if key else None


def set_configured_map_key(map_key: str, persist_to_env_file: bool = True) -> None:
    """Set the NASA FIRMS MAP_KEY in memory and optionally persist to .env."""
    clean_key = map_key.strip()
    os.environ["NASA_FIRMS_MAP_KEY"] = clean_key
    os.environ["FIRMS_MAP_KEY"] = clean_key

    if persist_to_env_file:
        env_path = PROJECT_ROOT / ".env"
        lines: list[str] = []
        key_written = False
        if env_path.is_file():
            with env_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("NASA_FIRMS_MAP_KEY=") or line.startswith("FIRMS_MAP_KEY="):
                        lines.append(f"NASA_FIRMS_MAP_KEY={clean_key}\n")
                        key_written = True
                    else:
                        lines.append(line)
        if not key_written:
            lines.append(f"\nNASA_FIRMS_MAP_KEY={clean_key}\n")

        with env_path.open("w", encoding="utf-8") as f:
            f.writelines(lines)


def validate_firms_map_key(map_key: str | None = None) -> dict[str, Any]:
    """Test validity of the NASA FIRMS map key against the FIRMS availability endpoint."""
    key = map_key or get_configured_map_key()
    if not key:
        return {
            "valid": False,
            "configured": False,
            "message": "No NASA FIRMS MAP_KEY provided or configured.",
        }

    url = f"{FIRMS_API_BASE}/data_availability/csv/{key}/VIIRS_NOAA21_NRT"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HorizonFireSpreadPrediction/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status = resp.status
            content = resp.read().decode("utf-8", errors="replace")
            # If the key is invalid, FIRMS returns 200 with an error text or 400/403
            if "invalid map_key" in content.lower() or "not authorized" in content.lower() or "error" in content.lower():
                return {
                    "valid": False,
                    "configured": True,
                    "message": f"NASA FIRMS rejected MAP_KEY: {content.strip()}",
                }
            return {
                "valid": True,
                "configured": True,
                "message": "NASA FIRMS MAP_KEY verified successfully.",
                "sample_info": content.splitlines()[:3],
            }
    except urllib.error.HTTPError as exc:
        return {
            "valid": False,
            "configured": True,
            "message": f"HTTP Error {exc.code} verifying key: {exc.reason}",
        }
    except Exception as exc:
        return {
            "valid": False,
            "configured": True,
            "message": f"Network error contacting NASA FIRMS: {exc}",
        }


def fetch_firms_area_hotspots(
    west: float,
    south: float,
    east: float,
    north: float,
    day_range: int = 1,
    source: str = DEFAULT_SOURCE,
    map_key: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch active fire hotspots from NASA FIRMS API for a bounding box.

    Parameters
    ----------
    west, south, east, north : float
        Coordinates in degrees (-180 to 180, -90 to 90).
    day_range : int
        Number of days to retrieve (1 to 5).
    source : str
        Satellite instrument source (e.g. VIIRS_NOAA21_NRT).
    map_key : str | None
        FIRMS MAP_KEY. If None, reads from environment.
    use_cache : bool
        Whether to cache responses in memory for CACHE_TTL_SECONDS.
    """
    key = map_key or get_configured_map_key()
    if not key:
        raise ValueError(
            "NASA FIRMS MAP_KEY is required. Configure NASA_FIRMS_MAP_KEY in .env "
            "or provide it in the request."
        )

    # Validate coordinate bounds
    west = max(-180.0, min(180.0, float(west)))
    east = max(-180.0, min(180.0, float(east)))
    south = max(-90.0, min(90.0, float(south)))
    north = max(-90.0, min(90.0, float(north)))
    # The live map requests a rolling 24-hour window. FIRMS' day_range is a
    # UTC calendar-day count (not a rolling duration), so fetch today and the
    # previous day, then filter the actual acquisition timestamps below.
    day_range = max(1, min(5, int(day_range)))
    rolling_24h = day_range == 1
    api_day_range = 2 if rolling_24h else day_range

    if source not in SUPPORTED_SOURCES:
        source = DEFAULT_SOURCE

    # NASA recommends the named world area for near-global requests. Sending
    # a nearly 360-degree bbox can be treated as an invalid/empty area by the
    # Area API, even though the map is displaying the whole world.
    lon_span = east - west if east >= west else (180.0 - west) + (east + 180.0)
    viewport_fraction = (lon_span / 360.0) * ((north - south) / 170.0)
    use_world_area = viewport_fraction >= 0.65

    if use_world_area:
        area = "world"
    else:
        area = f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}"
    cache_window = "rolling24h" if rolling_24h else f"days{day_range}"
    cache_key = f"{source}:{area}:{west:.3f},{south:.3f},{east:.3f},{north:.3f}:{cache_window}"
    now = time.time()
    if use_cache and cache_key in _CACHE:
        cached_time, cached_df = _CACHE[cache_key]
        if now - cached_time < CACHE_TTL_SECONDS:
            return cached_df.copy()

    url = f"{FIRMS_API_BASE}/area/csv/{key}/{source}/{area}/{api_day_range}"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HorizonFireSpreadPrediction/1.0"},
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            message = "NASA FIRMS rate limit reached; retry after a short wait."
        else:
            message = f"NASA FIRMS API request failed with HTTP {exc.code}: {exc.reason}"
        raise RuntimeError(message) from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to NASA FIRMS API: {exc}") from exc

    if not text.strip():
        empty_df = pd.DataFrame(columns=["latitude", "longitude", "brightness", "confidence", "acq_date"])
        if use_cache:
            _CACHE[cache_key] = (now, empty_df)
        return empty_df

    # Check if error returned as text
    if "invalid map_key" in text.lower() or "not authorized" in text.lower():
        raise ValueError(f"NASA FIRMS rejected your MAP_KEY: {text.strip()}")

    df = _parse_firms_csv(text)

    # The named world response is global; preserve viewport semantics by
    # clipping its rows to the requested map extent before caching/returning.
    if use_world_area and not df.empty:
        in_latitude = df["latitude"].between(south, north)
        if west <= east:
            in_longitude = df["longitude"].between(west, east)
        else:
            in_longitude = (df["longitude"] >= west) | (df["longitude"] <= east)
        df = df.loc[in_latitude & in_longitude].copy()

    if rolling_24h and not df.empty:
        df = _filter_last_24_hours(df)

    if use_cache:
        _CACHE[cache_key] = (now, df)
    return df


def _filter_last_24_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only FIRMS detections acquired in the trailing 24 hours (UTC)."""
    if "acq_date" not in df.columns or "acq_time" not in df.columns:
        raise ValueError("NASA FIRMS response is missing acquisition date/time fields required for a rolling 24-hour filter.")

    dates = df["acq_date"].astype(str).str.strip()
    times = pd.to_numeric(df["acq_time"], errors="coerce")
    time_strings = times.map(lambda value: str(int(value)).zfill(4) if pd.notna(value) else "")
    acquired_at = pd.to_datetime(
        dates + " " + time_strings,
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )
    now = pd.Timestamp.now(tz="UTC")
    recent = acquired_at.between(now - pd.Timedelta(hours=24), now)
    return df.loc[recent].copy()


def _parse_firms_csv(text: str) -> pd.DataFrame:
    """Parse and validate a FIRMS CSV while retaining optional source fields."""
    if not text.strip():
        return pd.DataFrame(columns=["latitude", "longitude"])
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"Could not parse NASA FIRMS response CSV: {exc}") from exc

    # Normalize column names to standard fields
    col_map: dict[str, str] = {}
    for col in df.columns:
        c_clean = str(col).strip().lower()
        if c_clean in ("latitude", "lat"):
            col_map[col] = "latitude"
        elif c_clean in ("longitude", "lon", "long"):
            col_map[col] = "longitude"
        elif c_clean in ("bright_ti4", "brightness", "bright_t31"):
            if "brightness" not in col_map.values():
                col_map[col] = "brightness"
        elif c_clean == "frp":
            col_map[col] = "frp"
        elif c_clean == "confidence":
            col_map[col] = "confidence"
        elif c_clean in ("acq_date", "acquisition_date"):
            col_map[col] = "acq_date"
        elif c_clean in ("acq_time", "acquisition_time"):
            col_map[col] = "acq_time"
        elif c_clean == "daynight":
            col_map[col] = "daynight"
        elif c_clean in ("satellite", "instrument", "type"):
            col_map[col] = c_clean

    df = df.rename(columns=col_map)

    # Ensure required columns exist
    if "latitude" not in df.columns or "longitude" not in df.columns:
        # Might be empty response with just header or no hotspots in region
        raise ValueError("NASA FIRMS response is missing required latitude/longitude columns.")

    # Clean numeric fields
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    if "brightness" in df.columns:
        df["brightness"] = pd.to_numeric(df["brightness"], errors="coerce")

    for optional_numeric in ("frp", "confidence"):
        if optional_numeric in df.columns:
            df[optional_numeric] = pd.to_numeric(df[optional_numeric], errors="coerce")

    df = df.dropna(subset=["latitude", "longitude"]).copy()

    return df
