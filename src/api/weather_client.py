"""WeatherAPI.com Client for Real-Time Wildfire Meteorological Conditions.

Documentation: https://www.weatherapi.com/docs/
Fetches live wind speed, wind direction, temperature, relative humidity,
and precipitation to power accurate, localized fire spread modeling.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEATHER_API_BASE = "https://api.weatherapi.com/v1"

# In-memory cache for weather lookups (keyed by rounded lat/lon grid box)
_WEATHER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
CACHE_TTL_SECONDS = 1800  # 30 minutes
_FIRE_FORECAST_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
FIRE_FORECAST_CACHE_TTL_SECONDS = 900


def get_configured_weather_api_key() -> str | None:
    """Retrieve WeatherAPI.com key from environment or .env file."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=True)
    key = (
        os.environ.get("WEATHER_API_KEY")
        or os.environ.get("WEATHERAPI_KEY")
        or os.environ.get("WEATHER_KEY")
    )
    if key:
        key = key.strip()
        # If user pasted a sample URL like https://api.weatherapi.com/v1/forecast.json?key=...
        if "key=" in key:
            parsed = urllib.parse.urlparse(key)
            params = urllib.parse.parse_qs(parsed.query)
            if "key" in params and params["key"]:
                key = params["key"][0].strip()
        if key == "your_weatherapi_key_here":
            return None
    return key if key else None


def fetch_live_weather(
    lat: float,
    lon: float,
    api_key: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch real-time weather from WeatherAPI.com for a given location.

    Parameters
    ----------
    lat, lon : float
        Coordinates in degrees.
    api_key : str | None
        WeatherAPI.com key. If None, reads from environment.
    use_cache : bool
        Whether to cache responses in memory.

    Returns
    -------
    dict with temperature_c, relative_humidity, wind_speed_ms, wind_direction_deg,
    wind_gust_ms, precipitation_mm, condition_text, location_name.
    """
    key = api_key or get_configured_weather_api_key()
    if not key:
        return _fallback_weather()

    # Round to 0.25 degree grid for spatial caching (prevents burning API quota on close points)
    cache_key = f"{round(lat * 4) / 4:.2f},{round(lon * 4) / 4:.2f}"
    now = time.time()
    if use_cache and cache_key in _WEATHER_CACHE:
        cached_time, cached_data = _WEATHER_CACHE[cache_key]
        if now - cached_time < CACHE_TTL_SECONDS:
            return cached_data.copy()

    query_str = f"{lat:.4f},{lon:.4f}"
    url = f"{WEATHER_API_BASE}/current.json?key={key}&q={urllib.parse.quote(query_str)}&aqi=no"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HorizonFireSpreadPrediction/1.0"},
    )

    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        # Fall back gracefully if network fails or quota exceeded
        return _fallback_weather()

    current = data.get("current", {})
    location = data.get("location", {})

    temp_c = float(current.get("temp_c", 28.0))
    humidity = float(current.get("humidity", 30.0))
    wind_kph = float(current.get("wind_kph", 16.0))
    wind_speed_ms = round(wind_kph / 3.6, 2)
    wind_degree = float(current.get("wind_degree", 240.0))
    gust_kph = float(current.get("gust_kph", wind_kph * 1.3))
    wind_gust_ms = round(gust_kph / 3.6, 2)
    precip_mm = float(current.get("precip_mm", 0.0))
    condition_text = current.get("condition", {}).get("text", "Clear")
    loc_name = f"{location.get('name', '')}, {location.get('region', '')} {location.get('country', '')}".strip(" ,")

    result = {
        "temperature_c": temp_c,
        "relative_humidity": humidity,
        "wind_speed_ms": wind_speed_ms,
        "wind_direction_deg": wind_degree,
        "wind_gust_ms": wind_gust_ms,
        "precipitation_mm": precip_mm,
        "condition": condition_text,
        "location_name": loc_name or f"{lat:.2f}, {lon:.2f}",
        "source": "WeatherAPI.com (Live)",
    }

    if use_cache:
        _WEATHER_CACHE[cache_key] = (now, result)

    return result


def _fallback_weather() -> dict[str, Any]:
    """Default baseline meteorological conditions if no API key is provided."""
    return {
        "temperature_c": 28.0,
        "relative_humidity": 30.0,
        "wind_speed_ms": 4.5,
        "wind_direction_deg": 240.0,
        "wind_gust_ms": 6.5,
        "precipitation_mm": 0.0,
        "condition": "Default seasonal baseline",
        "location_name": "Standard Regional Atmosphere",
        "source": "Default baseline",
    }


def fetch_fire_forecast_weather(
    lat: float,
    lon: float,
    hours_ahead: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Return the WeatherAPI hourly forecast nearest the requested spread time."""
    key = api_key or get_configured_weather_api_key()
    if not key:
        raise RuntimeError("WeatherAPI key is not configured")

    grid_key = f"{round(lat * 4) / 4:.2f},{round(lon * 4) / 4:.2f}"
    now = time.time()
    cached = _FIRE_FORECAST_CACHE.get(grid_key)
    if cached and now - cached[0] < FIRE_FORECAST_CACHE_TTL_SECONDS:
        hourly_rows = cached[1]
    else:
        query = f"{lat:.4f},{lon:.4f}"
        url = (
            f"{WEATHER_API_BASE}/forecast.json?key={key}"
            f"&q={urllib.parse.quote(query)}&days=3&aqi=no&alerts=no"
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "HorizonFireSpreadPrediction/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hourly_rows = [
            hour
            for day in data.get("forecast", {}).get("forecastday", [])
            for hour in day.get("hour", [])
            if "time_epoch" in hour
        ]
        if not hourly_rows:
            raise RuntimeError("WeatherAPI returned no hourly forecast data")
        _FIRE_FORECAST_CACHE[grid_key] = (now, hourly_rows)

    target_epoch = now + max(1.0, float(hours_ahead)) * 3600.0
    nearest = min(hourly_rows, key=lambda hour: abs(float(hour["time_epoch"]) - target_epoch))
    wind_kph = float(nearest.get("wind_kph", 0.0))
    gust_kph = float(nearest.get("gust_kph", wind_kph))
    time_text = str(nearest.get("time", ""))
    return {
        "temperature_c": float(nearest.get("temp_c", 28.0)),
        "relative_humidity": float(nearest.get("humidity", 50.0)),
        "wind_speed_ms": wind_kph / 3.6,
        "wind_direction_deg": float(nearest.get("wind_degree", 0.0)),
        "wind_gust_ms": gust_kph / 3.6,
        "precipitation_mm": float(nearest.get("precip_mm", 0.0)),
        "condition": nearest.get("condition", {}).get("text", "Forecast"),
        "location_name": grid_key,
        "source": "WeatherAPI.com hourly forecast",
        "forecast_time": time_text,
        "forecast_epoch": int(nearest["time_epoch"]),
        "forecast_hours_ahead": round((float(nearest["time_epoch"]) - now) / 3600.0, 1),
    }


def calculate_fire_danger_score(
    temp_c: float,
    humidity_pct: float,
    wind_kph: float,
    precip_mm: float,
) -> dict[str, Any]:
    """Calculate Forest Fire Danger Index (FFDI) score and category from weather elements.

    Based on the McArthur Forest Fire Danger & Canadian Fire Weather Index:
    - High temperatures and low humidity accelerate fine fuel drying.
    - High sustained wind speeds and gusts drive oxygen and rapid spread.
    - Precipitation suppresses fire ignition and flame propagation.
    """
    drying = max(0.05, (100.0 - humidity_pct) / 75.0) * max(0.1, (temp_c - 5.0) / 32.0)
    wind_factor = 1.0 + 0.045 * wind_kph
    rain_suppression = max(0.05, 1.0 - (precip_mm / 8.0)) if precip_mm > 0 else 1.0

    raw_score = 30.0 * drying * wind_factor * rain_suppression
    score = round(max(5.0, min(100.0, raw_score)), 1)

    if score < 25.0:
        level = "Low"
        badge_color = "#22c55e"
        advisory = "Minimal fire behavior; fuels retain moisture."
    elif score < 50.0:
        level = "Moderate"
        badge_color = "#eab308"
        advisory = "Controlled surface fires possible; caution in dry brush."
    elif score < 75.0:
        level = "High"
        badge_color = "#f97316"
        advisory = "Rapid spread likely in forests; gusty winds and dry canopy."
    else:
        level = "Extreme"
        badge_color = "#ef4444"
        advisory = "Dangerous crown fire potential; explosive spread warning."

    return {
        "score": score,
        "level": level,
        "color": badge_color,
        "advisory": advisory,
    }


def normalize_coordinates(lat: float, lon: float) -> tuple[float, float]:
    """Clamp latitude to [-90, 90] and wrap longitude to [-180, 180]."""
    clamped_lat = max(-90.0, min(90.0, float(lat)))
    # Wrap longitude into (-180, 180]
    wrapped_lon = ((float(lon) + 180.0) % 360.0) - 180.0
    return clamped_lat, wrapped_lon


def clean_location_title(
    locality: str,
    city_or_district: str = "",
    state: str = "",
    country: str = "",
) -> str:
    """Format a clean, readable location title without duplicate place names.

    E.g.:
    - locality='Patna', city_or_district='Patna', state='Bihar', country='India'
      -> 'Patna, Bihar (India)'
    - locality='Shalimar Bagh', city_or_district='North West Delhi', state='Delhi', country='India'
      -> 'Shalimar Bagh, Delhi (India)'
    - locality='New Delhi', city_or_district='Delhi', state='Delhi', country='India'
      -> 'New Delhi (India)'
    """
    seen: set[str] = set()
    tokens: list[str] = []

    def _normalize(val: str) -> str:
        return re.sub(r"[^\w\s]", "", val.strip().lower())

    for item in (locality, city_or_district, state):
        cleaned = (item or "").strip()
        if not cleaned:
            continue
        norm = _normalize(cleaned)
        # Avoid exact duplicate or redundant substring if one fully contains the other
        if norm and not any(norm == s or (len(norm) > 3 and norm in s) for s in seen):
            seen.add(norm)
            tokens.append(cleaned)

    main_text = ", ".join(tokens)
    if country:
        return f"{main_text} ({country})" if main_text else country
    return main_text


def resolve_location_coordinates(query: str) -> tuple[float, float, str, list[dict[str, Any]]] | None:
    """Resolve location text using OpenStreetMap Nominatim to accurate coordinates.

    Prevents WeatherAPI from misidentifying local neighborhoods (e.g., Shalimar Bagh in Delhi
    being confused with a remote village in Iran).
    """
    clean = query.strip()
    if not clean:
        return None

    # Check if input is already "latitude,longitude"
    if "," in clean:
        parts = clean.split(",")
        if len(parts) == 2:
            try:
                lat = float(parts[0].strip())
                lon = float(parts[1].strip())
                lat, lon = normalize_coordinates(lat, lon)
                return lat, lon, f"{lat:.3f}, {lon:.3f}", []
            except ValueError:
                pass

    url = (
        f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(clean)}"
        f"&format=json&addressdetails=1&limit=6"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HorizonFireSpreadPrediction/1.0 (contact: info@horizonfire.org)"},
    )

    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            items = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    if not items:
        return None

    raw_candidates: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for it in items:
        addr = it.get("address", {})
        suburb = (
            addr.get("suburb")
            or addr.get("neighbourhood")
            or addr.get("residential")
            or it.get("name", "")
        )
        city = (
            addr.get("city")
            or addr.get("town")
            or addr.get("county")
            or addr.get("state_district")
            or ""
        )
        state = addr.get("state", "")
        country = addr.get("country", "")
        country_code = addr.get("country_code", "").lower()

        # A country-only query should resolve to the country's own geocoder
        # result, rather than being rejected because its name is absent from
        # the returned locality fields.
        if country and re.sub(r"[^a-z0-9]+", " ", clean.lower()).strip() == re.sub(r"[^a-z0-9]+", " ", country.lower()).strip():
            display_title = country
        else:
            display_title = clean_location_title(
                locality=suburb or clean.title(),
                city_or_district=city,
                state=state,
                country=country,
            )

        title_key = display_title.lower()
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        raw_candidates.append({
            "title": display_title,
            "full_name": it.get("display_name", ""),
            "place_name": it.get("name", ""),
            "locality": suburb or it.get("name", ""),
            "lat": float(it["lat"]),
            "lon": float(it["lon"]),
            "country_code": country_code,
            "country": country,
            "state": state,
        })

    if not raw_candidates:
        return None

    # Rank by the most specific part the user typed (before a comma), then
    # use Nominatim's relevance order to break ties. This prevents generic
    # matches such as another locality ending in "Bagh" from winning.
    def normalize_place(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

    requested_place = normalize_place(clean.split(",", 1)[0])
    requested_tokens = set(requested_place.split())
    context_tokens = set(normalize_place(clean).split())

    def candidate_score(candidate: dict[str, Any]) -> tuple[int, float, int]:
        place_name = normalize_place(candidate.get("place_name", ""))
        locality = normalize_place(candidate.get("locality", ""))
        full_name = normalize_place(candidate.get("full_name", ""))
        best_name = max((place_name, locality), key=lambda name: len(requested_tokens & set(name.split())))
        name_tokens = set(best_name.split())
        overlap = len(requested_tokens & name_tokens) / max(1, len(requested_tokens))
        context_overlap = len(context_tokens & set(full_name.split())) / max(1, len(context_tokens))
        exact = int(bool(requested_place) and requested_place in (place_name, locality))
        country_exact = int(bool(requested_place) and requested_place == normalize_place(candidate.get("country", "")))
        contains = int(bool(requested_place) and requested_place in full_name)
        return max(exact, country_exact), overlap + context_overlap * 0.5 + contains * 0.25 + country_exact, int(candidate["country_code"] == "in")

    best = max(raw_candidates, key=candidate_score)
    # Do not silently substitute an unrelated place when geocoding returned
    # only weak matches. The caller can retry with a city/state or coordinates.
    if candidate_score(best)[1] < 0.5 and candidate_score(best)[0] == 0:
        return None

    chosen_title = best["title"]
    if ("delhi" in best["state"].lower() or "delhi" in best["title"].lower()) and "delhi" not in clean.lower():
        chosen_title = f"{clean.title()}, Delhi (India)"

    return best["lat"], best["lon"], chosen_title, raw_candidates


def fetch_7day_weather_forecast(
    query: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Fetch 7-day comprehensive weather and wildfire danger forecast for any area.

    Parameters
    ----------
    query : str
        City name, region, country, or "latitude,longitude".
    api_key : str | None
        WeatherAPI.com key. If None, retrieves from .env.
    """
    key = api_key or get_configured_weather_api_key()
    if not key:
        raise ValueError("WeatherAPI key is required. Ensure WEATHER_API_KEY is configured in .env.")

    clean_query = str(query).strip()
    if not clean_query:
        clean_query = "New Delhi"

    # Resolve typed place names before requesting weather. Query WeatherAPI
    # by the resolved coordinates so its fuzzy place-name lookup cannot swap
    # one neighborhood for another with a similar name.
    resolved = resolve_location_coordinates(clean_query)
    if resolved is None:
        raise ValueError(
            f"Could not confirm the location '{clean_query}'. Try adding its city/state or enter latitude,longitude."
        )
    resolved_lat, resolved_lon, resolved_title, alternate_locations = resolved
    weather_query = f"{resolved_lat:.5f},{resolved_lon:.5f}"

    url = (
        f"{WEATHER_API_BASE}/forecast.json?key={key}"
        f"&q={urllib.parse.quote(weather_query)}&days=7&aqi=no&alerts=yes"
    )

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HorizonFireSpreadPrediction/1.0"},
    )

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"WeatherAPI request failed (HTTP {exc.code}): {exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not connect to WeatherAPI: {exc}") from exc

    location = data.get("location", {})
    current = data.get("current", {})
    forecast_days = data.get("forecast", {}).get("forecastday", [])

    # Format location display
    display_name = resolved_title

    current_fire_danger = calculate_fire_danger_score(
        temp_c=float(current.get("temp_c", 25.0)),
        humidity_pct=float(current.get("humidity", 50.0)),
        wind_kph=float(current.get("wind_kph", 15.0)),
        precip_mm=float(current.get("precip_mm", 0.0)),
    )

    days_forecast: list[dict[str, Any]] = []
    for fday in forecast_days:
        day_date = fday.get("date", "")
        day_info = fday.get("day", {})
        condition = day_info.get("condition", {})

        maxtemp = float(day_info.get("maxtemp_c", 25.0))
        mintemp = float(day_info.get("mintemp_c", 15.0))
        avgtemp = float(day_info.get("avgtemp_c", 20.0))
        humidity = float(day_info.get("avghumidity", 50.0))
        maxwind_kph = float(day_info.get("maxwind_kph", 15.0))
        maxwind_ms = round(maxwind_kph / 3.6, 1)
        precip_mm = float(day_info.get("totalprecip_mm", 0.0))
        rain_chance = int(day_info.get("daily_chance_of_rain", 0))
        will_it_rain = int(day_info.get("daily_will_it_rain", 0))

        # Categorize rainfall intensity
        if precip_mm >= 50.0:
            rain_category = "Violent Torrential Rain"
        elif precip_mm >= 25.0:
            rain_category = "Heavy Rain"
        elif precip_mm >= 7.5:
            rain_category = "Moderate Rain"
        elif precip_mm >= 2.5:
            rain_category = "Light Rain"
        elif precip_mm > 0.0 or rain_chance >= 30:
            rain_category = "Drizzle / Showers"
        else:
            rain_category = "No Rain Expected"

        fire_danger = calculate_fire_danger_score(
            temp_c=maxtemp,
            humidity_pct=humidity,
            wind_kph=maxwind_kph,
            precip_mm=precip_mm,
        )

        # Parse weekday name
        try:
            dt = datetime.strptime(day_date, "%Y-%m-%d")
            day_name = dt.strftime("%A")
            formatted_date = dt.strftime("%b %d, %Y")
        except Exception:
            day_name = day_date
            formatted_date = day_date

        days_forecast.append({
            "date": day_date,
            "day_name": day_name,
            "formatted_date": formatted_date,
            "max_temp_c": maxtemp,
            "min_temp_c": mintemp,
            "avg_temp_c": avgtemp,
            "humidity_pct": humidity,
            "max_wind_kph": maxwind_kph,
            "max_wind_ms": maxwind_ms,
            "precip_mm": precip_mm,
            "rain_chance_pct": rain_chance,
            "will_it_rain": will_it_rain,
            "rain_category": rain_category,
            "condition_text": condition.get("text", "Clear"),
            "condition_icon": condition.get("icon", ""),
            "uv_index": float(day_info.get("uv", 5.0)),
            "fire_danger": fire_danger,
        })

    return {
        "location": {
            "name": display_name,
            "station_name": location.get("name", clean_query),
            "region": location.get("region", ""),
            "country": location.get("country", ""),
            "latitude": resolved_lat,
            "longitude": resolved_lon,
            "localtime": location.get("localtime", ""),
        },
        "alternate_locations": alternate_locations,
        "current": {
            "temp_c": float(current.get("temp_c", 25.0)),
            "feelslike_c": float(current.get("feelslike_c", 25.0)),
            "humidity_pct": float(current.get("humidity", 50.0)),
            "wind_kph": float(current.get("wind_kph", 15.0)),
            "wind_speed_ms": round(float(current.get("wind_kph", 15.0)) / 3.6, 1),
            "wind_direction_deg": float(current.get("wind_degree", 0.0)),
            "wind_dir": current.get("wind_dir", "N"),
            "wind_gust_kph": float(current.get("gust_kph", current.get("wind_kph", 15.0))),
            "precip_mm": float(current.get("precip_mm", 0.0)),
            "condition_text": current.get("condition", {}).get("text", "Clear"),
            "condition_icon": current.get("condition", {}).get("icon", ""),
            "fire_danger": current_fire_danger,
        },
        "forecast_days": days_forecast,
        "days_count": len(days_forecast),
    }
