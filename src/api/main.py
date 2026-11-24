from __future__ import annotations

import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.api.data_loader import (
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    MAX_MAP_FEATURES,
    convert_to_geojson,
)
from src.api.fire_index import DEFAULT_INDEX_PATH, query_viewport, read_summary
from src.api.fire_weather import (
    MAX_RISK_FEATURES,
    query_historical_weather,
)
from src.api.firms_client import (
    DEFAULT_SOURCE,
    SUPPORTED_SOURCES,
    fetch_firms_area_hotspots,
    get_configured_map_key,
    set_configured_map_key,
    validate_firms_map_key,
)
from src.api.fire_spread import predict_fire_spread
from src.api.weather_client import fetch_7day_weather_forecast
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_PATH = PROJECT_ROOT / "src" / "frontend"
INDEX_HTML_PATH = FRONTEND_PATH / "index.html"

FIRMS_INPUT_PATH = Path(
    os.environ.get("FIRMS_INPUT_PATH", str(DEFAULT_INPUT_PATH))
).expanduser().resolve()
GEOJSON_PATH = DEFAULT_OUTPUT_PATH
INDEX_PATH = Path(
    os.environ.get("HORIZON_INDEX_PATH", str(DEFAULT_INDEX_PATH))
).expanduser().resolve()
_GEOJSON_LOCK = Lock()

app = FastAPI(title="HORIZON Satellite Fire Detection & Spread Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class KeyConfigRequest(BaseModel):
    map_key: str
    persist: bool = True


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    configured_key = get_configured_map_key()
    return {
        "status": "ok",
        "source_available": FIRMS_INPUT_PATH.is_file(),
        "index_available": INDEX_PATH.is_file(),
        "firms_map_key_configured": bool(configured_key),
    }


# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }


# NASA FIRMS MAP KEY & LIVE DATA ENDPOINTS
# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }



@app.get("/api/v1/firms/key-status")
def get_firms_key_status(verify: bool = False) -> dict[str, Any]:
    """Check whether a NASA FIRMS map key is configured and optionally test it."""
    key = get_configured_map_key()
    if not key:
        return {
            "configured": False,
            "masked_key": None,
            "message": "No NASA FIRMS MAP_KEY configured. Add it in .env or via the dashboard.",
        }

    masked = f"{key[:4]}...{key[-4:]}" if len(key) >= 8 else "***"
    result: dict[str, Any] = {
        "configured": True,
        "masked_key": masked,
    }
    if verify:
        verification = validate_firms_map_key(key)
        result["valid"] = verification.get("valid", False)
        result["message"] = verification.get("message", "")
    else:
        result["message"] = "MAP_KEY is configured in the environment."
    return result


@app.post("/api/v1/firms/key-config")
def save_firms_key(payload: KeyConfigRequest) -> dict[str, Any]:
    """Configure and optionally test the NASA FIRMS MAP_KEY."""
    clean_key = payload.map_key.strip()
    if not clean_key:
        raise HTTPException(status_code=400, detail="MAP_KEY cannot be empty.")

    verification = validate_firms_map_key(clean_key)
    if not verification.get("valid", False):
        # We still allow saving if network failed, but report warning
        msg = verification.get("message", "Validation failed.")
        if "invalid map_key" in msg.lower():
            raise HTTPException(status_code=400, detail=f"NASA FIRMS rejected MAP_KEY: {msg}")

    set_configured_map_key(clean_key, persist_to_env_file=payload.persist)
    masked = f"{clean_key[:4]}...{clean_key[-4:]}" if len(clean_key) >= 8 else "***"
    return {
        "status": "success",
        "masked_key": masked,
        "persisted": payload.persist,
        "message": "NASA FIRMS MAP_KEY successfully configured and saved.",
    }


@app.get("/api/v1/firms/live-fires")
def get_live_fires(
    west: float = Query(ge=-180, le=180),
    south: float = Query(ge=-90, le=90),
    east: float = Query(ge=-180, le=180),
    north: float = Query(ge=-90, le=90),
    day_range: int = Query(default=1, ge=1, le=1),
    source: str = Query(default=DEFAULT_SOURCE),
    map_key: str | None = Query(default=None),
) -> dict[str, Any]:
    """Query live satellite fire hotspots directly from NASA FIRMS API."""
    try:
        df = fetch_firms_area_hotspots(
            west=west,
            south=south,
            east=east,
            north=north,
            day_range=day_range,
            source=source,
            map_key=map_key,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    features = []
    for _, row in df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        brightness = row.get("brightness")
        frp = row.get("frp")
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
                "properties": {
                    "latitude": lat,
                    "longitude": lon,
                    "brightness_temperature": brightness,
                    "fire_radiative_power": frp,
                    "acquisition_date": str(row.get("acq_date", "")),
                    "acquisition_time": str(row.get("acq_time", "")),
                    "confidence": str(row.get("confidence", "")),
                    "brightness": row.get("brightness"),
                    "frp": row.get("frp"),
                    "satellite": str(row.get("satellite", "")),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "features": features,
        "source": source,
        "count": len(features),
    }


# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }


# 7-DAY WEATHER & WILDFIRE DANGER FORECAST ENDPOINT
# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }



@app.get("/api/v1/weather/forecast")
def get_weather_forecast_endpoint(
    query: str = Query(default="New Delhi", description="City, region, or latitude,longitude"),
) -> dict[str, Any]:
    """Query 7-day weather forecast and wildfire danger ratings for any area."""
    try:
        return fetch_7day_weather_forecast(query=query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/v1/predict/forecast")
def get_predict_forecast_endpoint(
    query: str = Query(default="New Delhi", description="City, region, or latitude,longitude"),
) -> dict[str, Any]:
    """Return 7-day weather plus ML rainfall / fire-danger when models are available."""
    try:
        raw = fetch_7day_weather_forecast(query=query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    days = raw.get("forecast_days", [])
    if not days:
        raise HTTPException(status_code=404, detail="No forecast data available.")

    available_weather_days = len(days)
    if available_weather_days < 7:
        # Some WeatherAPI plans return only three forecast days even when the
        # request asks for seven. Preserve the model's seven-day output by
        # carrying the final available weather conditions forward as inputs;
        # rainfall values for every date are still generated by our trained ML
        # models below, never copied from the provider.
        if not days[-1].get("date"):
            raise HTTPException(status_code=502, detail="Weather provider omitted forecast dates.")
        try:
            last_date = datetime.strptime(days[-1]["date"], "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(status_code=502, detail="Weather provider returned an invalid forecast date.") from exc
        last_weather_day = days[-1].copy()
        for offset in range(1, 8 - available_weather_days):
            extrapolated = last_weather_day.copy()
            next_date = last_date + timedelta(days=offset)
            extrapolated["date"] = next_date.isoformat()
            extrapolated["day_name"] = next_date.strftime("%A")
            extrapolated["formatted_date"] = next_date.strftime("%b %d, %Y")
            extrapolated["weather_input_extended"] = True
            days.append(extrapolated)
        raw["forecast_input_note"] = (
            f"WeatherAPI supplied {available_weather_days} days. For days {available_weather_days + 1}–7, "
            "the last available weather conditions are carried forward as model inputs; rainfall amounts "
            "and rain chances remain trained-model predictions."
        )
    raw["weather_days_available"] = available_weather_days

    from src.api.predictor import (
        predict_fire_danger,
        predict_rainfall,
        predict_rainfall_chance,
    )

    # Rain amounts shown by this endpoint must come from the trained model.
    # WeatherAPI values remain model inputs, but are never used as a rainfall
    # output fallback (which could make API rainfall look like model output).
    try:
        df = pd.DataFrame(days)
        location = raw.get("location", {})
        df["latitude"] = location.get("latitude")
        df["longitude"] = location.get("longitude")
        rain_preds = predict_rainfall(df)
        rain_chance_preds = predict_rainfall_chance(df)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Rainfall prediction model unavailable: {exc}",
        ) from exc

    for i, day in enumerate(days):
        day["model_rainfall_mm"] = rain_preds[i]
        day["model_rain_chance_pct"] = rain_chance_preds[i]

    try:
        fire_preds = predict_fire_danger(df)
        for i, day in enumerate(days):
            day["model_fire_danger"] = fire_preds[i]
    except Exception:
        for day in days:
            danger = day.get("fire_danger") or {}
            day["model_fire_danger"] = str(danger.get("level", "low")).lower()

    raw["model_used"] = {
        "rainfall_amount": "trained regression model",
        "rain_probability": "trained probability classifier",
    }
    raw["rainfall_output_source"] = "trained_model_only"

    # Do not return WeatherAPI's own rain amount/probability as display values
    # from the model endpoint. The model has already consumed its forecast
    # weather features above; only its rainfall estimate is exposed here.
    for day in days:
        for api_rain_field in ("precip_mm", "rain_chance_pct", "will_it_rain", "rain_category"):
            day.pop(api_rain_field, None)
    raw.get("current", {}).pop("precip_mm", None)

    raw["forecast_days"] = days
    raw["days_count"] = len(days)
    return raw


# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import (
        RAIN_CHANCE_MODEL_PATH,
        train_and_save_models,
    )
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "rain_chance_model_path": str(RAIN_CHANCE_MODEL_PATH),
        "fire_model_path": str(fire_model),
    }


# FIRE AREA SPREAD PREDICTION ENDPOINT
# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }



@app.get("/api/v1/fire-spread/predict")
def get_fire_spread_prediction(
    west: float = Query(default=-180.0, ge=-180, le=180),
    south: float = Query(default=-90.0, ge=-90, le=90),
    east: float = Query(default=180.0, ge=-180, le=180),
    north: float = Query(default=90.0, ge=-90, le=90),
    hours: float = Query(default=24.0, ge=1.0, le=72.0),
    weather_lat: float | None = Query(default=None, ge=-90.0, le=90.0),
    weather_lon: float | None = Query(default=None, ge=-180.0, le=180.0),
    wind_speed_ms: float = Query(default=4.5, ge=0.0, le=50.0),
    wind_direction_deg: float = Query(default=240.0, ge=0.0, le=360.0),
    temperature_c: float = Query(default=28.0, ge=-20.0, le=60.0),
    relative_humidity: float = Query(default=30.0, ge=1.0, le=100.0),
    forest_only: bool = Query(default=True),
    min_frp: float = Query(default=25.0, ge=0.0),
    min_brightness: float = Query(default=330.0, ge=200.0),
    min_confidence: str = Query(default="nominal"),
    source: str = Query(default=DEFAULT_SOURCE),
    use_live_firms: bool = Query(default=True),
    map_key: str | None = Query(default=None),
    selected_hotspots: list[str] = Query(default=[]),
) -> dict[str, Any]:
    """Generate fire area spread prediction polygons and risk metrics for active hotspots.

    Filters for true forest/wildland fires (excluding industrial flaring and low FRP noise).
    """
    key = map_key or get_configured_map_key()
    hotspots_df = pd.DataFrame()
    historical_hotspots_df = pd.DataFrame()
    analysis_hotspots_df = pd.DataFrame()
    live_firms_succeeded = False
    live_firms_error: str | None = None
    firms_history_error: str | None = None

    # Show only live NASA data on this live map. Never silently replace a failed
    # live query with stale archived detections.
    if use_live_firms and key:
        try:
            hotspots_df = fetch_firms_area_hotspots(
                west=west,
                south=south,
                east=east,
                north=north,
                day_range=1,
                source=source,
                map_key=key,
            )
            live_firms_succeeded = True
            try:
                if not selected_hotspots:
                    raise StopIteration
                history_margin_lat = 0.25  # about 28 km, covering the trend search radius
                edge_lat = max(abs(south), abs(north))
                history_margin_lon = min(
                    180.0,
                    history_margin_lat / max(0.05, abs(math.cos(math.radians(edge_lat)))),
                )
                historical_hotspots_df = fetch_firms_area_hotspots(
                    west=max(-180.0, west - history_margin_lon),
                    south=max(-90.0, south - history_margin_lat),
                    east=min(180.0, east + history_margin_lon),
                    north=min(90.0, north + history_margin_lat),
                    day_range=5,
                    source=source,
                    map_key=key,
                )
                current_dates = set(
                    hotspots_df.get("acq_date", pd.Series(dtype=str)).dropna().astype(str)
                )
                history_dates = historical_hotspots_df.get(
                    "acq_date", pd.Series(index=historical_hotspots_df.index, dtype=str)
                ).astype(str)
                analysis_hotspots_df = historical_hotspots_df.loc[history_dates.isin(current_dates)].copy()
            except StopIteration:
                analysis_hotspots_df = hotspots_df
            except Exception as exc:
                firms_history_error = str(exc)
                analysis_hotspots_df = hotspots_df
        except Exception as exc:
            hotspots_df = pd.DataFrame()
            analysis_hotspots_df = hotspots_df
            live_firms_error = str(exc)
    elif use_live_firms:
        analysis_hotspots_df = hotspots_df
        live_firms_error = "NASA FIRMS MAP_KEY is missing; configure NASA_FIRMS_MAP_KEY in .env."
    else:
        analysis_hotspots_df = hotspots_df

    prediction = predict_fire_spread(
        hotspots=hotspots_df,
        hours=hours,
        wind_speed_ms=wind_speed_ms,
        wind_direction_deg=wind_direction_deg,
        temperature_c=temperature_c,
        relative_humidity=relative_humidity,
        forest_only=forest_only,
        min_frp=min_frp,
        min_brightness=min_brightness,
        min_confidence=min_confidence,
        selected_hotspots=selected_hotspots,
        weather_lat=weather_lat,
        weather_lon=weather_lon,
        historical_hotspots=historical_hotspots_df,
        analysis_hotspots=analysis_hotspots_df,
    )
    prediction["properties"]["used_live_firms"] = live_firms_succeeded
    prediction["properties"]["fire_data_source"] = "NASA FIRMS MODIS_NRT (last 24 hours)" if live_firms_succeeded else "NASA FIRMS unavailable"
    if live_firms_error:
        prediction["properties"]["live_firms_error"] = live_firms_error
    if firms_history_error:
        prediction["properties"]["firms_history_error"] = firms_history_error
    prediction["properties"]["requested_horizon_hours"] = hours
    return prediction


# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }


# EXISTING ACTIVE FIRES & WEATHER ENDPOINTS
# -------------------------------------------------------------------------
# TRAIN MODELS ENDPOINT
# -------------------------------------------------------------------------
@app.post("/api/v1/predict/train")
def train_models_endpoint() -> dict[str, Any]:
    """Manually trigger training of the intermediate RandomForest models.

    The models are trained on the most recent 30 days of historic GRIB data
    (as in the automatic lazy‑load) and saved to the `models/` directory.
    """
    from src.api.predictor import train_and_save_models
    rain_model, fire_model = train_and_save_models()
    return {
        "status": "success",
        "message": "Models trained and persisted.",
        "rain_model_path": str(rain_model),
        "fire_model_path": str(fire_model),
    }



@app.get("/api/v1/active-fires", response_class=FileResponse)
def get_active_fires() -> FileResponse:
    """Stream the processed FIRMS hotspots as a GeoJSON FeatureCollection."""
    with _GEOJSON_LOCK:
        if not FIRMS_INPUT_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"FIRMS input file does not exist: {FIRMS_INPUT_PATH}",
            )
        input_is_newer = (
            GEOJSON_PATH.exists()
            and FIRMS_INPUT_PATH.stat().st_mtime_ns > GEOJSON_PATH.stat().st_mtime_ns
        )
        if not GEOJSON_PATH.is_file() or input_is_newer:
            convert_to_geojson(FIRMS_INPUT_PATH, GEOJSON_PATH)
    return FileResponse(GEOJSON_PATH, media_type="application/geo+json")


@app.get("/api/v1/active-fires/summary")
def get_active_fires_summary_endpoint() -> dict[str, int | float | None]:
    try:
        return read_summary(FIRMS_INPUT_PATH, INDEX_PATH)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/v1/active-fires/viewport")
def get_active_fires_viewport(
    west: float = Query(ge=-180, le=180),
    south: float = Query(ge=-90, le=90),
    east: float = Query(ge=-180, le=180),
    north: float = Query(ge=-90, le=90),
    limit: int = Query(default=1_500, ge=1, le=MAX_MAP_FEATURES),
) -> dict[str, object]:
    try:
        return query_viewport(
            west,
            south,
            east,
            north,
            limit=limit,
            input_path=FIRMS_INPUT_PATH,
            index_path=INDEX_PATH,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/fire-weather/retrospective")
def get_retrospective_fire_weather(
    west: float = Query(ge=-180, le=180),
    south: float = Query(ge=-90, le=90),
    east: float = Query(ge=-180, le=180),
    north: float = Query(ge=-90, le=90),
    limit: int = Query(default=1_500, ge=1, le=MAX_RISK_FEATURES),
) -> dict[str, object]:
    try:
        return query_historical_weather(
            west,
            south,
            east,
            north,
            limit=limit,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_PATH / "assets"),
    name="static",
)
