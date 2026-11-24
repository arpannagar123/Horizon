"""Satellite hotspot screening and potential fire spread prediction.

Screens NASA thermal anomalies for possible spread modeling. The heuristic
cannot verify forest land cover or distinguish every agricultural burn.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
import joblib
from shapely.geometry import MultiPolygon, Point, Polygon, mapping
from shapely.ops import unary_union
from pyproj import Geod
from sklearn.cluster import DBSCAN

from src.api.data_loader import PROJECT_ROOT
from src.api.weather_client import (
    fetch_fire_forecast_weather,
    get_configured_weather_api_key,
)

GFA_SPREAD_MODEL_PATH = PROJECT_ROOT / "models" / "gfa_fire_spread_speed.joblib"
_GFA_SPREAD_MODEL: tuple[int, dict[str, Any]] | None = None


def _predict_gfa_speed_km_day(
    lat: float,
    lon: float,
    date_value: Any,
    weather_inputs: dict[str, float] | None = None,
) -> float | None:
    """Return a validated GFA speed estimate when its required inputs exist."""
    global _GFA_SPREAD_MODEL
    if not GFA_SPREAD_MODEL_PATH.is_file():
        return None
    try:
        mtime = GFA_SPREAD_MODEL_PATH.stat().st_mtime_ns
        if _GFA_SPREAD_MODEL is None or _GFA_SPREAD_MODEL[0] != mtime:
            payload = joblib.load(GFA_SPREAD_MODEL_PATH)
            if (
                not isinstance(payload, dict)
                or payload.get("source") != "NASA Global Fire Atlas individual-fire perimeter attributes"
                or payload.get("model_beats_median_baseline") is not True
            ):
                return None
            _GFA_SPREAD_MODEL = (mtime, payload)
        payload = _GFA_SPREAD_MODEL[1]
        day = pd.to_datetime(date_value, errors="coerce")
        if pd.isna(day):
            day = pd.Timestamp.now(tz="UTC")
        lon_rad = math.radians(lon)
        doy_rad = 2 * math.pi * day.dayofyear / 366.0
        values = {
            "latitude": lat,
            "longitude_sin": math.sin(lon_rad),
            "longitude_cos": math.cos(lon_rad),
            "day_of_year_sin": math.sin(doy_rad),
            "day_of_year_cos": math.cos(doy_rad),
        }
        values.update(weather_inputs or {})
        feature_names = payload["feature_names"]
        if any(feature not in values for feature in feature_names):
            return None
        features = pd.DataFrame([{key: values[key] for key in feature_names}])
        speed = float(payload["model"].predict(features)[0])
        return max(0.0, min(500.0, speed)) if math.isfinite(speed) else None
    except Exception:
        return None


def _gfa_model_kind() -> str | None:
    if _GFA_SPREAD_MODEL is None:
        return None
    features = set(_GFA_SPREAD_MODEL[1].get("feature_names", []))
    return "era5_weather" if "temperature_c" in features else "seasonal_climatology"


def _row_number(row: pd.Series, column: str, default: float) -> float:
    value = row.get(column)
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _selection_id(lat: float, lon: float, date_value: Any, time_value: Any, frp: float) -> str:
    """Stable map ID based on the FIRMS pixel, resilient to row formatting."""
    return f"{lat:.5f}|{lon:.5f}"


def _observed_hotspot_growth(
    lat: float,
    lon: float,
    target_date: Any,
    target_time: Any,
    history: pd.DataFrame | None,
    radius_km: float = 20.0,
) -> dict[str, float] | None:
    """Estimate recent hotspot-envelope growth from time-stamped FIRMS pixels.

    This is an observation trend, not a measured fire perimeter. FIRMS revisit
    gaps, clouds, and neighboring events can all affect this estimate.
    """
    if history is None or history.empty:
        return None
    date = pd.to_datetime(target_date, errors="coerce", utc=True)
    try:
        hm = str(int(float(target_time))).zfill(4)
        date = date + pd.Timedelta(hours=int(hm[:2]), minutes=int(hm[2:]))
    except (TypeError, ValueError):
        return None
    if pd.isna(date):
        return None

    rows = history if "observed_at" in history.columns else _prepare_firms_history(history)
    if rows.empty:
        return None
    rows = rows.dropna(subset=["latitude", "longitude", "observed_at"])
    age_hours = (date - rows["observed_at"]).dt.total_seconds() / 3600.0
    rows = rows.loc[(age_hours >= 0.5) & (age_hours <= 120)].copy()
    if rows.empty:
        return None

    lat_delta_km = (rows["latitude"] - lat) * 111.0
    lon_delta_km = (rows["longitude"] - lon) * (111.0 * max(0.05, math.cos(math.radians(lat))))
    rows["distance_km"] = np.hypot(lat_delta_km, lon_delta_km)
    rows = rows.loc[rows["distance_km"] <= radius_km].copy()
    if rows.empty:
        return None
    rows["age_hours"] = (date - rows["observed_at"]).dt.total_seconds() / 3600.0
    rows["time_bin"] = np.floor(rows["age_hours"] / 12.0).astype(int)
    extents = rows.groupby("time_bin")["distance_km"].max().sort_index()
    if len(extents) < 2:
        return None

    # Positive outward changes over successive satellite windows only.
    rates: list[float] = []
    ordered = sorted(extents.items())  # age bin 0 is the newest window
    for (new_bin, new_extent), (old_bin, old_extent) in zip(ordered, ordered[1:]):
        elapsed = (old_bin - new_bin) * 12.0
        if elapsed > 0:
            rates.append(max(0.0, float(new_extent - old_extent)) / elapsed)
    if not rates:
        return None
    rate = max(0.0, min(3.0, float(np.median(rates))))
    return {"observed_growth_kmh": rate, "observed_edge_km": float(extents.iloc[0]), "history_windows": float(len(extents))}


def _prepare_firms_history(history: pd.DataFrame | None) -> pd.DataFrame:
    required = {"latitude", "longitude", "acq_date", "acq_time"}
    if history is None or history.empty or not required.issubset(history.columns):
        return pd.DataFrame(columns=["latitude", "longitude", "observed_at"])
    rows = history[["latitude", "longitude", "acq_date", "acq_time"]].copy()
    rows["latitude"] = pd.to_numeric(rows["latitude"], errors="coerce")
    rows["longitude"] = pd.to_numeric(rows["longitude"], errors="coerce")
    dates = pd.to_datetime(rows["acq_date"], errors="coerce", utc=True)
    times = pd.to_numeric(rows["acq_time"], errors="coerce")
    hours = (times // 100).fillna(-1).astype(int)
    minutes = (times % 100).fillna(-1).astype(int)
    valid_time = (hours >= 0) & (hours < 24) & (minutes >= 0) & (minutes < 60)
    rows["observed_at"] = dates + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")
    return rows.loc[valid_time].dropna(subset=["latitude", "longitude", "observed_at"])


def filter_strict_forest_fires(
    df: pd.DataFrame,
    min_cluster_frp: float = 25.0,
    min_single_hotspot_frp: float = 22.0,
    min_brightness_k: float = 330.0,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Screen satellite detections for possible vegetation-fire clusters.

    Forest fire criteria:
    1. Excludes static industrial flares and volcanoes (type != 0 when type is available).
    2. Multi-pixel cluster criteria: contiguous clusters with combined FRP
       above the configured threshold are eligible for spread modeling.
    4. Single-pixel criteria: Isolated single detections must have high energy
       (FRP >= 22 MW and Brightness >= 330 K).

    These are potential spread candidates, not confirmed forest fires. This
    function does not check vegetation or land-cover maps.
    """
    if df.empty or "latitude" not in df.columns or "longitude" not in df.columns:
        return pd.DataFrame(), []

    filtered = df.copy()

    # 1. Drop known non-vegetation sources (type 1 = volcano, 2 = industrial flare, 3 = offshore)
    if "type" in filtered.columns:
        type_num = pd.to_numeric(filtered["type"], errors="coerce")
        filtered = filtered.loc[type_num.isna() | (type_num == 0)]

    # Clean numeric fields
    filtered["latitude"] = pd.to_numeric(filtered["latitude"], errors="coerce")
    filtered["longitude"] = pd.to_numeric(filtered["longitude"], errors="coerce")
    if "brightness" in filtered.columns:
        filtered["brightness"] = pd.to_numeric(filtered["brightness"], errors="coerce").fillna(320.0)
    else:
        filtered["brightness"] = 320.0

    if "frp" in filtered.columns:
        filtered["frp"] = pd.to_numeric(filtered["frp"], errors="coerce").fillna(5.0)
    else:
        filtered["frp"] = 5.0

    filtered = filtered.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    if filtered.empty:
        return pd.DataFrame(), []

    # 3. Spatial clustering into wildfire complexes using DBSCAN (eps ~ 3 km -> ~0.027 degrees)
    coords = filtered[["latitude", "longitude"]].to_numpy()
    eps_deg = 0.028
    db = DBSCAN(eps=eps_deg, min_samples=1).fit(coords)
    filtered["cluster_id"] = db.labels_

    valid_indices: list[int] = []
    incidents: list[dict[str, Any]] = []

    for cluster_label, group in filtered.groupby("cluster_id"):
        cluster_size = len(group)
        total_frp = float(group["frp"].sum())
        max_frp = float(group["frp"].max())
        max_bright = float(group["brightness"].max())

        is_forest_wildfire = False

        if cluster_size >= 2:
            # Multi-pixel fire front: must have combined FRP >= min_cluster_frp (e.g. 25 MW)
            if total_frp >= min_cluster_frp:
                is_forest_wildfire = True
        else:
            # Single isolated hotspot: must be intense crown/canopy fire (FRP >= 22 MW and Brightness >= 330 K)
            if max_frp >= min_single_hotspot_frp and max_bright >= min_brightness_k:
                is_forest_wildfire = True

        if is_forest_wildfire:
            valid_indices.extend(group.index.tolist())
            center_lat = float(group["latitude"].mean())
            center_lon = float(group["longitude"].mean())
            incidents.append({
                "incident_id": int(cluster_label) + 1,
                "center_lat": round(center_lat, 5),
                "center_lon": round(center_lon, 5),
                "burning_cells_count": cluster_size,
                "total_frp_mw": round(total_frp, 1),
                "max_frp_mw": round(max_frp, 1),
                "peak_brightness_k": round(max_bright, 1),
                "severity": "extreme" if total_frp > 100 or cluster_size >= 5 else ("high" if total_frp > 40 else "moderate"),
            })

    forest_df = filtered.loc[valid_indices].copy().reset_index(drop=True)
    return forest_df, incidents


def _calculate_fire_spread_ellipse(
    lat: float,
    lon: float,
    hours: float,
    wind_speed_ms: float = 4.5,
    wind_direction_deg: float = 240.0,
    frp_mw: float = 25.0,
    brightness_k: float = 330.0,
    relative_humidity: float = 30.0,
    temperature_c: float = 28.0,
    num_points: int = 36,
    observed_growth_kmh: float | None = None,
    trained_speed_km_day: float | None = None,
) -> tuple[Polygon, dict[str, Any]]:
    """Compute an elliptical forward fire spread perimeter for a forest wildfire front."""
    blow_to_deg = (wind_direction_deg + 180.0) % 360.0
    blow_to_rad = math.radians(blow_to_deg)

    # Relative intensity adjustment: satellite FRP and brightness distinguish
    # detections under the same weather. This remains an uncalibrated heuristic.
    frp_factor = max(0.5, min(2.0, math.sqrt(max(1.0, frp_mw) / 25.0)))
    brightness_factor = max(0.5, min(1.5, (brightness_k - 300.0) / 40.0))
    intensity_factor = 0.65 * frp_factor + 0.35 * brightness_factor
    temp_factor = max(0.1, (temperature_c - 10.0) / 40.0)
    rh_factor = max(0.2, (100.0 - relative_humidity) / 80.0)
    base_ros = 0.25 * intensity_factor * temp_factor * rh_factor  # illustrative km/h

    # Wind factor (phi_w) and Length-to-Breadth ratio (L/B) for wildland fires
    u_kmh = max(0.5, wind_speed_ms * 3.6)
    lb_ratio = max(1.1, min(6.5, 1.0 + 0.14 * u_kmh))

    phi_w = 0.22 * (u_kmh ** 1.15)
    baseline_ros = base_ros * (1.0 + phi_w)
    ros_head = baseline_ros
    if trained_speed_km_day is not None:
        # GFA's observed daily mean speed is the learned rate; scale it to the
        # requested horizon while retaining the existing wind-shaped ellipse.
        ros_head = trained_speed_km_day / 24.0
        if observed_growth_kmh is not None:
            ros_head = 0.6 * max(0.0, observed_growth_kmh) + 0.4 * ros_head
    elif observed_growth_kmh is not None:
        # Blend sparse satellite-derived expansion with the weather/intensity
        # baseline so a single noisy 12-hour window cannot dominate.
        ros_head = 0.6 * max(0.0, observed_growth_kmh) + 0.4 * baseline_ros
    ros_head = max(0.01, min(5.0, ros_head))  # km/h, experimental
    ros_back = max(0.005, ros_head / (lb_ratio + math.sqrt(max(0.1, lb_ratio**2 - 1.0))))
    ros_flank = (ros_head + ros_back) / (2.0 * lb_ratio)

    d_head = ros_head * hours
    d_back = ros_back * hours
    semi_major = (d_head + d_back) / 2.0
    semi_minor = ros_flank * hours

    center_displacement = (d_head - d_back) / 2.0  # km
    spread_area_km2 = math.pi * semi_major * semi_minor

    km_per_lat = 111.0
    km_per_lon = max(1.0, 111.0 * math.cos(math.radians(lat)))

    center_dlat = (center_displacement * math.cos(blow_to_rad)) / km_per_lat
    center_dlon = (center_displacement * math.sin(blow_to_rad)) / km_per_lon
    c_lat = lat + center_dlat
    c_lon = lon + center_dlon

    coords = []
    for i in range(num_points):
        theta = 2.0 * math.pi * i / num_points
        x_km = semi_major * math.cos(theta)
        y_km = semi_minor * math.sin(theta)

        sin_a = math.sin(blow_to_rad)
        cos_a = math.cos(blow_to_rad)
        disp_north = x_km * cos_a - y_km * sin_a
        disp_east = x_km * sin_a + y_km * cos_a

        v_lat = c_lat + (disp_north / km_per_lat)
        v_lon = c_lon + (disp_east / km_per_lon)
        coords.append((round(v_lon, 6), round(v_lat, 6)))

    coords.append(coords[0])
    polygon = Polygon(coords)

    if ros_head < 0.4:
        risk_level = "moderate"
    elif ros_head < 1.2:
        risk_level = "high"
    else:
        risk_level = "extreme"

    props = {
        "spread_area_km2": round(spread_area_km2, 2),
        "head_ros_kmh": round(ros_head, 2),
        "flank_ros_kmh": round(ros_flank, 2),
        "max_forward_km": round(d_head, 2),
        "spread_direction_deg": round(blow_to_deg, 1),
        "risk_level": risk_level,
        "hours": hours,
        "frp_mw": frp_mw,
        "brightness_k": brightness_k,
        "frp_intensity_factor": round(frp_factor, 2),
        "brightness_intensity_factor": round(brightness_factor, 2),
        "observed_growth_kmh": round(observed_growth_kmh, 3) if observed_growth_kmh is not None else None,
        "trained_speed_km_day": round(trained_speed_km_day, 3) if trained_speed_km_day is not None else None,
    }
    return polygon, props


def predict_fire_spread(
    hotspots: pd.DataFrame,
    hours: float = 24.0,
    wind_speed_ms: float = 4.5,
    wind_direction_deg: float = 240.0,
    temperature_c: float = 28.0,
    relative_humidity: float = 30.0,
    forest_only: bool = True,
    min_cluster_frp: float = 25.0,
    min_single_hotspot_frp: float = 22.0,
    min_frp: float | None = None,
    min_brightness: float = 330.0,
    min_confidence: str = "nominal",
    max_hotspots_to_model: int = 150,
    selected_hotspots: list[str] | None = None,
    weather_lat: float | None = None,
    weather_lon: float | None = None,
    historical_hotspots: pd.DataFrame | None = None,
    analysis_hotspots: pd.DataFrame | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Generate fire spread prediction features strictly for forest wildfires."""
    if min_frp is not None:
        min_cluster_frp = float(min_frp)
        min_single_hotspot_frp = max(float(min_frp), min_single_hotspot_frp)
    raw_count = len(hotspots)
    selected_hotspot_ids = set(selected_hotspots or [])
    if hotspots.empty or "latitude" not in hotspots.columns or "longitude" not in hotspots.columns:
        return {
            "type": "FeatureCollection",
            "features": [],
            "properties": {
                "total_forest_hotspots": 0,
                "total_hotspots": 0,
                "forest_wildfire_incidents": 0,
                "spread_qualified_clusters": 0,
                "raw_detections": 0,
                "filtered_out_noise": 0,
                "projected_spread_area_km2": 0.0,
                "message": "No active thermal detections found in this region.",
            },
        }

    # Apply strict forest wildfire classification
    modeling_input = analysis_hotspots if analysis_hotspots is not None and not analysis_hotspots.empty else hotspots
    if forest_only:
        df, incidents = filter_strict_forest_fires(
            modeling_input,
            min_cluster_frp=min_cluster_frp,
            min_single_hotspot_frp=min_single_hotspot_frp,
            min_brightness_k=min_brightness,
        )
    else:
        df = modeling_input.copy()
        incidents = []

    forest_hotspots_count = len(df)
    filtered_out_count = raw_count - forest_hotspots_count

    # Evaluate area for every qualified detection at its actual coordinate.
    # Only the strongest candidates get individual map outlines to keep the
    # browser responsive; the aggregate area must never be limited to that
    # rendering sample.
    df_all = df.copy()
    if "cluster_id" not in df_all.columns:
        df_all["cluster_id"] = np.arange(len(df_all))
    df_sample = df_all.sort_values(by="frp", ascending=False).head(max_hotspots_to_model)

    features: list[dict[str, Any]] = []
    polygons_for_union: list[Polygon] = []
    total_spread_area = 0.0

    # 1. Forest Wildfire Incident Centroid Features
    for inc in incidents:
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [inc["center_lon"], inc["center_lat"]],
            },
            "properties": {
                "feature_type": "forest_wildfire_incident",
                "incident_id": inc["incident_id"],
                "cluster_id": inc["incident_id"],
                "spread_qualified": True,
                "burning_cells": inc["burning_cells_count"],
                "total_frp_mw": inc["total_frp_mw"],
                "max_frp_mw": inc["max_frp_mw"],
                "peak_brightness_k": inc["peak_brightness_k"],
                "fire_radiative_power_mw": inc["total_frp_mw"],
                "brightness_temperature_k": inc["peak_brightness_k"],
                "severity": inc["severity"],
            },
        })

    # 2. Show every NASA detection on the map, even when it does not pass the
    # stricter forest-fire filter used for spread modeling. This prevents the
    # map from appearing empty in areas where satellite hotspots exist but no
    # cluster meets the current spread thresholds.
    forest_coordinates = {
        (round(float(row["latitude"]), 5), round(float(row["longitude"]), 5))
        for _, row in df.iterrows()
    }
    display_df = hotspots.copy()
    display_df["latitude"] = pd.to_numeric(display_df.get("latitude"), errors="coerce")
    display_df["longitude"] = pd.to_numeric(display_df.get("longitude"), errors="coerce")
    display_df = display_df.dropna(subset=["latitude", "longitude"])

    for _, row in display_df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        brightness = _row_number(row, "brightness", 320.0)
        frp = _row_number(row, "frp", 10.0)
        conf = str(row.get("confidence", "nominal"))
        acq_date = str(row.get("acq_date", "recent"))
        acq_time = str(row.get("acq_time", ""))
        is_spread_qualified = forest_only and (round(lat, 5), round(lon, 5)) in forest_coordinates
        cluster_id = int(row.get("cluster_id", 0)) if is_spread_qualified else None

        point_feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [round(lon, 6), round(lat, 6)],
            },
            "properties": {
                "feature_type": "active_forest_hotspot" if is_spread_qualified else "active_hotspot",
                "hotspot_id": _selection_id(lat, lon, acq_date, acq_time, frp),
                "spread_qualified": is_spread_qualified,
                "land_cover_verified": False,
                "cluster_id": cluster_id,
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "brightness_temperature_k": round(brightness, 1),
                "fire_radiative_power_mw": round(frp, 1),
                "confidence": conf,
                "observation_date": acq_date,
                "observation_time": acq_time,
            },
        }
        features.append(point_feature)

    # One WeatherAPI request at the stable map reference keeps the map
    # responsive. The historical FIRMS trend below is location-specific.
    weather_source = "WeatherAPI unavailable; neutral weather assumptions used"
    live_weather_info: dict[str, Any] = {}
    weather_model_inputs: dict[str, float] | None = None
    temperature_c, relative_humidity = 20.0, 60.0
    wind_speed_ms, wind_direction_deg = 0.0, 0.0
    weather_error = None
    weather_key = get_configured_weather_api_key()
    if weather_key and not df_all.empty and selected_hotspot_ids:
        mean_lat = float(weather_lat if weather_lat is not None else df_sample["latitude"].mean())
        mean_lon = float(weather_lon if weather_lon is not None else df_sample["longitude"].mean())
        try:
            live_wx = fetch_fire_forecast_weather(
                mean_lat, mean_lon, hours_ahead=hours, api_key=weather_key
            )
            temperature_c = live_wx.get("temperature_c") if live_wx.get("temperature_c") is not None else temperature_c
            relative_humidity = live_wx.get("relative_humidity") if live_wx.get("relative_humidity") is not None else relative_humidity
            wind_speed_ms = live_wx.get("wind_speed_ms") if live_wx.get("wind_speed_ms") is not None else wind_speed_ms
            wind_direction_deg = live_wx.get("wind_direction_deg") if live_wx.get("wind_direction_deg") is not None else wind_direction_deg
            precipitation_mm = live_wx.get("precipitation_mm")
            if all(value is not None for value in (temperature_c, relative_humidity, wind_speed_ms, wind_direction_deg, precipitation_mm)):
                weather_model_inputs = {
                    "temperature_c": float(temperature_c),
                    "relative_humidity_pct": float(relative_humidity),
                    "wind_u_component_ms": -float(wind_speed_ms) * math.sin(math.radians(float(wind_direction_deg))),
                    "precipitation_mm": float(precipitation_mm),
                }
            weather_source = live_wx["source"]
            live_weather_info = {"station": live_wx["location_name"], "temp_c": temperature_c,
                "humidity_pct": relative_humidity, "wind_speed_ms": wind_speed_ms,
                "wind_direction_deg": wind_direction_deg, "precipitation_mm": precipitation_mm,
                "source": weather_source,
                "forecast_time": live_wx.get("forecast_time")}
        except Exception as exc:
            weather_error = str(exc)
            weather_source = "WeatherAPI forecast unavailable; neutral weather assumptions used"

    prepared_history = _prepare_firms_history(historical_hotspots)

    # 3. Fire Spread Ellipses
    for _, row in df_all.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        brightness = _row_number(row, "brightness", 320.0)
        frp = _row_number(row, "frp", 15.0)

        hotspot_id = _selection_id(
            lat, lon, str(row.get("acq_date", "recent")), str(row.get("acq_time", "")), frp
        )
        if hotspot_id not in selected_hotspot_ids:
            continue

        # Use one live weather observation for the visible region. Querying the
        # weather service once per hotspot made global/large-viewport requests
        # take minutes and could exhaust the API quota.
        point_temp = temperature_c
        point_rh = relative_humidity
        point_wind_speed = wind_speed_ms
        point_wind_dir = wind_direction_deg

        history_trend = _observed_hotspot_growth(
            lat=lat,
            lon=lon,
            target_date=row.get("acq_date"),
            target_time=row.get("acq_time"),
            history=prepared_history,
        )
        trained_speed = _predict_gfa_speed_km_day(
            lat, lon, row.get("acq_date"), weather_inputs=weather_model_inputs
        )
        poly, props = _calculate_fire_spread_ellipse(
            lat=lat,
            lon=lon,
            hours=hours,
            wind_speed_ms=point_wind_speed,
            wind_direction_deg=point_wind_dir,
            frp_mw=frp,
            brightness_k=brightness,
            relative_humidity=point_rh,
            temperature_c=point_temp,
            observed_growth_kmh=history_trend["observed_growth_kmh"] if history_trend else None,
            trained_speed_km_day=trained_speed,
        )
        if trained_speed is not None:
            model_kind = _gfa_model_kind() or "seasonal_climatology"
            props["prediction_model"] = f"nasa_global_fire_atlas_{model_kind}_speed_model"
        else:
            props["prediction_model"] = "nasa_firms_hotspot_trend_extrapolation" if history_trend else "weather_intensity_baseline"
        props["history_windows"] = int(history_trend["history_windows"]) if history_trend else 0
        polygons_for_union.append(poly)
        total_spread_area += props["spread_area_km2"]
        render_perimeter = True

        if render_perimeter:
            spread_feature = {
                "type": "Feature",
                "geometry": mapping(poly),
                "properties": {
                    "feature_type": "spread_perimeter",
                    "hotspot_id": hotspot_id,
                    "origin_latitude": round(lat, 5),
                    "origin_longitude": round(lon, 5),
                    "weather_source": weather_source,
                    **props,
                },
            }
            features.append(spread_feature)

    # 4. Unified Forest Wildfire Burn Perimeter
    merged_perimeter_area = 0.0
    if polygons_for_union:
        try:
            merged = unary_union(polygons_for_union)
            if not merged.is_empty:
                geodesic_area_m2, _ = Geod(ellps="WGS84").geometry_area_perimeter(merged)
                merged_perimeter_area = abs(float(geodesic_area_m2)) / 1_000_000.0

                unified_feature = {
                    "type": "Feature",
                    "geometry": mapping(merged),
                    "properties": {
                        "feature_type": "unified_spread_zone",
                        "hours": hours,
                        "projected_total_area_km2": round(merged_perimeter_area, 2),
                        "forest_hotspots_count": len(polygons_for_union),
                        "spread_candidate_clusters": len(incidents),
                        "individual_perimeters_rendered": len(polygons_for_union),
                        "risk_level": "extreme" if merged_perimeter_area > 300 else ("high" if merged_perimeter_area > 80 else "moderate"),
                    },
                }
                features.append(unified_feature)
        except Exception:
            merged_perimeter_area = total_spread_area

    final_area = round(merged_perimeter_area if merged_perimeter_area > 0 else total_spread_area, 2)
    return {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "total_forest_hotspots": forest_hotspots_count,
            "total_hotspots": forest_hotspots_count,
            "forest_wildfire_incidents": len(incidents),
            "spread_qualified_incidents": len(incidents),
            "spread_qualified_clusters": len(incidents),
            "raw_detections": raw_count,
            "filtered_out_noise": filtered_out_count,
            "modeled_hotspots": len(df_all),
            "rendered_spread_perimeters": len(polygons_for_union),
            "spread_area_population": "user-selected spread-qualified NASA FIRMS hotspots; overlapping estimate zones are merged",
            "forecast_hours": hours,
            "projected_spread_area_km2": final_area,
            "selected_hotspots_count": len(polygons_for_union),
            "summed_hotspot_ellipse_area_km2": round(total_spread_area, 2),
            "spread_area_method": "Geodesic union of projected ellipses for selected spread-qualified detections; overlapping zones count once. This is predicted new spread footprint, not existing burned area.",
            "wind_speed_ms": wind_speed_ms,
            "wind_direction_deg": wind_direction_deg,
            "temperature_c": temperature_c,
            "relative_humidity_pct": relative_humidity,
            "weather_source": weather_source,
            "spread_estimate_status": "experimental",
            "spread_estimate_method": "Trained NASA Global Fire Atlas speed model, ERA5-weather-conditioned when that validated artifact is available, optionally blended with recent FIRMS detection-envelope movement; otherwise experimental FIRMS trend and weather/intensity baseline.",
            "firms_history_days": 5,
            "spread_training_status": (
                "NASA Global Fire Atlas perimeter-speed model loaded; historical global fire-speed estimate, not a validated live-fire forecast."
                if GFA_SPREAD_MODEL_PATH.is_file()
                else "Not trained from perimeter labels: place NASA Global Fire Atlas yearly perimeter data under data/global_fire_atlas and run python train_fire_spread_model.py."
            ),
            "spread_estimate_assumptions": [
                "Current weather remains constant throughout the selected horizon.",
                "Wind direction is the reported direction from which wind blows; spread is projected downwind.",
                "Uniform fuel, terrain, and moisture are assumed; satellite detections do not confirm forest cover.",
            ],
            "spread_estimate_caveat": (
                "Not validated against observed perimeters; land cover, fuel type, and terrain are unavailable."
            ),
            "land_cover_verified": False,
            "live_weather": live_weather_info,
            "weather_error": weather_error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    }
