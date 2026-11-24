from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import eccodes
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.api.data_loader import PROJECT_ROOT, _resolve_fields

REQUIRED_FIELDS = ("10u", "2d", "2t", "tp")
EXPECTED_UNITS = {
    "10u": "m s**-1",
    "2d": "K",
    "2t": "K",
    "tp": "m",
}
GRID_ROWS = 721
GRID_COLUMNS = 1440
GRID_SPACING_DEGREES = 0.25
WEATHER_VALID_HOUR = 800
MAX_POSITIVE_SAMPLES_PER_DAY = 4_000
MAX_NEGATIVE_SAMPLES_PER_DAY = 12_000
FEATURE_NAMES = (
    "temperature_c",
    "relative_humidity_pct",
    "wind_u_component_ms",
    "previous_hour_precipitation_mm",
    "latitude",
    "longitude_sin",
    "longitude_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "previous_day_fire_detected",
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "fire_next_day_model.joblib"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "models" / "fire_next_day_training_report.json"
DEFAULT_PREDICTION_PATH = PROJECT_ROOT / "data" / "models" / "fire_next_day_predictions.geojson"
SAMPLE_SEED = 20261110
INDIA_WEST = 68.0
INDIA_SOUTH = 6.5
INDIA_EAST = 97.5
INDIA_NORTH = 37.5
_LOADED_MODEL: tuple[tuple[str, int], Any, dict[str, Any]] | None = None


def _find_grib_file() -> Path:
    configured = os.environ.get("HORIZON_FIRE_MODEL_GRIB_PATH")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GRIB weather file does not exist: {path}")
        return path

    candidates = sorted(
        (
            path.resolve()
            for pattern in ("*.grib", "*.grib2", "*.grb", "*.grb2")
            for path in PROJECT_ROOT.glob(pattern)
            if path.is_file()
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    if not candidates:
        raise FileNotFoundError(f"No GRIB weather file found in {PROJECT_ROOT}.")
    return candidates[-1]


def _scan_grib(source_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    index: dict[str, dict[str, dict[str, Any]]] = {}
    with source_path.open("rb") as stream:
        while True:
            offset = stream.tell()
            handle = eccodes.codes_grib_new_from_file(stream)
            if handle is None:
                break
            try:
                short_name = str(eccodes.codes_get(handle, "shortName"))
                if short_name not in REQUIRED_FIELDS:
                    continue
                valid_time = int(eccodes.codes_get(handle, "validityTime"))
                if valid_time != WEATHER_VALID_HOUR:
                    continue
                valid_date = int(eccodes.codes_get(handle, "validityDate"))
                date_key = datetime.strptime(
                    f"{valid_date:08d}", "%Y%m%d"
                ).date().isoformat()
                message = {
                    "offset": offset,
                    "units": str(eccodes.codes_get(handle, "units")),
                    "step_type": str(eccodes.codes_get(handle, "stepType")),
                    "start_step": int(eccodes.codes_get(handle, "startStep")),
                    "end_step": int(eccodes.codes_get(handle, "endStep")),
                    "data_type": str(eccodes.codes_get(handle, "dataType")),
                    "reference_date": int(eccodes.codes_get(handle, "dataDate")),
                    "reference_time": int(eccodes.codes_get(handle, "dataTime")),
                    "valid_date": valid_date,
                    "valid_time": valid_time,
                }
                messages_for_date = index.setdefault(date_key, {})
                if short_name in messages_for_date:
                    raise ValueError(
                        f"GRIB has duplicate {short_name} messages for "
                        f"{date_key} at {WEATHER_VALID_HOUR:04d} UTC."
                    )
                messages_for_date[short_name] = message
            finally:
                eccodes.codes_release(handle)

    complete_dates = {
        key: messages
        for key, messages in index.items()
        if all(field in messages for field in REQUIRED_FIELDS)
    }
    if not complete_dates:
        raise ValueError(
            "GRIB contains no complete 08:00 UTC daily snapshots for "
            + ", ".join(REQUIRED_FIELDS)
        )

    for day, messages in complete_dates.items():
        for field in REQUIRED_FIELDS:
            message = messages[field]
            if message["units"] != EXPECTED_UNITS[field]:
                raise ValueError(
                    f"Unexpected GRIB units for {field} on {day}: "
                    f"{message['units']!r}; expected {EXPECTED_UNITS[field]!r}."
                )
            expected_step_type = "accum" if field == "tp" else "instant"
            if message["step_type"] != expected_step_type:
                raise ValueError(
                    f"Unexpected step type for {field} on {day}: "
                    f"{message['step_type']!r}; expected {expected_step_type!r}."
                )
            if field == "tp" and (
                message["end_step"] - message["start_step"] != 1
            ):
                raise ValueError(
                    f"Precipitation on {day} must cover one hour; found steps "
                    f"{message['start_step']} to {message['end_step']}."
                )
    return complete_dates


def _read_weather_snapshot(
    stream: Any, messages: dict[str, dict[str, Any]]
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    grid_shape: tuple[int, int] | None = None
    expected_origin = (90.0, 0.0, -90.0, 359.75)
    for field in REQUIRED_FIELDS:
        stream.seek(messages[field]["offset"])
        handle = eccodes.codes_grib_new_from_file(stream)
        if handle is None:
            raise ValueError(f"Could not read the {field} GRIB message.")
        try:
            rows = int(eccodes.codes_get(handle, "Nj"))
            columns = int(eccodes.codes_get(handle, "Ni"))
            shape = (rows, columns)
            if shape != (GRID_ROWS, GRID_COLUMNS):
                raise ValueError(
                    f"Expected a {GRID_ROWS} x {GRID_COLUMNS} global grid; "
                    f"found {shape} for {field}."
                )
            spacing = (
                float(eccodes.codes_get(handle, "jDirectionIncrementInDegrees")),
                float(eccodes.codes_get(handle, "iDirectionIncrementInDegrees")),
            )
            if not np.allclose(spacing, GRID_SPACING_DEGREES, atol=1e-6):
                raise ValueError(
                    f"Expected 0.25-degree spacing for {field}; found {spacing}."
                )
            origin = (
                float(eccodes.codes_get(handle, "latitudeOfFirstGridPointInDegrees")),
                float(eccodes.codes_get(handle, "longitudeOfFirstGridPointInDegrees")),
                float(eccodes.codes_get(handle, "latitudeOfLastGridPointInDegrees")),
                float(eccodes.codes_get(handle, "longitudeOfLastGridPointInDegrees")),
            )
            if not np.allclose(origin, expected_origin, atol=1e-6):
                raise ValueError(
                    f"Unexpected global grid origin for {field}: {origin}."
                )
            if grid_shape is not None and shape != grid_shape:
                raise ValueError("Required GRIB fields use incompatible grids.")
            grid_shape = shape
            values = np.asarray(eccodes.codes_get_values(handle), dtype=np.float32)
            if values.size != rows * columns:
                raise ValueError(
                    f"Unexpected value count for {field}: {values.size}."
                )
            arrays[field] = values.reshape(shape)
        finally:
            eccodes.codes_release(handle)
    return arrays


def _read_fire_cell_ids(
    csv_paths: list[Path],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    parts: dict[str, list[np.ndarray]] = {}
    row_counts: dict[str, int] = {}
    for source_path in csv_paths:
        if not source_path.is_file():
            raise FileNotFoundError(f"FIRMS CSV does not exist: {source_path}")
        columns = pd.read_csv(source_path, nrows=0).columns
        fields = _resolve_fields(columns)
        if "latitude" not in fields or "longitude" not in fields:
            raise ValueError(
                f"FIRMS CSV must contain latitude and longitude: {source_path}"
            )
        selected = [
            fields["acquisition_date"],
            fields["latitude"],
            fields["longitude"],
        ]
        for chunk in pd.read_csv(
            source_path,
            usecols=selected,
            dtype={fields["acquisition_date"]: "string"},
            chunksize=500_000,
        ):
            date_values = chunk[fields["acquisition_date"]]
            valid_dates = date_values.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
            latitude = pd.to_numeric(
                chunk[fields["latitude"]], errors="coerce"
            ).to_numpy(dtype=np.float64)
            longitude = pd.to_numeric(
                chunk[fields["longitude"]], errors="coerce"
            ).to_numpy(dtype=np.float64)
            valid = (
                np.isfinite(latitude)
                & np.isfinite(longitude)
                & (latitude >= -90)
                & (latitude <= 90)
                & (longitude >= -180)
                & (longitude <= 180)
                & valid_dates.fillna(False).to_numpy(dtype=bool)
            )
            if not valid.any():
                continue
            dates = date_values.to_numpy(dtype=str)[valid]
            rows = np.clip(
                np.rint((90 - latitude[valid]) / GRID_SPACING_DEGREES),
                0,
                GRID_ROWS - 1,
            ).astype(np.int32)
            columns = (
                np.rint(
                    np.mod(longitude[valid], 360) / GRID_SPACING_DEGREES
                ).astype(np.int32)
                % GRID_COLUMNS
            )
            cell_ids = rows * GRID_COLUMNS + columns
            unique_dates, inverse = np.unique(dates, return_inverse=True)
            for group_index, day in enumerate(unique_dates):
                group_mask = inverse == group_index
                day_key = str(day)
                parts.setdefault(day_key, []).append(cell_ids[group_mask])
                row_counts[day_key] = row_counts.get(day_key, 0) + int(
                    group_mask.sum()
                )

    fire_cells = {
        day: np.unique(np.concatenate(day_parts)).astype(np.int32, copy=False)
        for day, day_parts in parts.items()
    }
    return fire_cells, row_counts


def _weather_features(
    weather: dict[str, np.ndarray], weather_day: date, previous_fire_ids: np.ndarray
) -> np.ndarray:
    temperature_c = weather["2t"] - np.float32(273.15)
    dewpoint_c = weather["2d"] - np.float32(273.15)
    wind_u = weather["10u"]
    precipitation_mm = np.maximum(weather["tp"], 0) * np.float32(1000)

    invalid = np.zeros(temperature_c.shape, dtype=bool)
    for values in (temperature_c, dewpoint_c, wind_u, precipitation_mm):
        invalid |= ~np.isfinite(values) | (np.abs(values) > 1_000_000)
    humidity = 100 * np.exp(
        (17.625 * dewpoint_c / (243.04 + dewpoint_c))
        - (17.625 * temperature_c / (243.04 + temperature_c))
    )
    humidity = np.clip(humidity, 0, 100)

    day_of_year = (weather_day + timedelta(days=1)).timetuple().tm_yday
    seasonal_angle = 2 * np.pi * day_of_year / 365.25
    latitude = (
        90
        - np.arange(GRID_ROWS, dtype=np.float32) * GRID_SPACING_DEGREES
    )
    longitude = (
        np.arange(GRID_COLUMNS, dtype=np.float32) * GRID_SPACING_DEGREES
    )
    longitude_angle = np.deg2rad(longitude)
    previous_day_fire = np.zeros(GRID_ROWS * GRID_COLUMNS, dtype=np.float32)
    previous_day_fire[previous_fire_ids] = 1

    features = np.empty((GRID_ROWS * GRID_COLUMNS, len(FEATURE_NAMES)), dtype=np.float32)
    features[:, 0] = temperature_c.reshape(-1)
    features[:, 1] = humidity.reshape(-1)
    features[:, 2] = wind_u.reshape(-1)
    features[:, 3] = precipitation_mm.reshape(-1)
    features[:, 4] = np.repeat(latitude, GRID_COLUMNS)
    features[:, 5] = np.tile(np.sin(longitude_angle), GRID_ROWS)
    features[:, 6] = np.tile(np.cos(longitude_angle), GRID_ROWS)
    features[:, 7] = np.float32(np.sin(seasonal_angle))
    features[:, 8] = np.float32(np.cos(seasonal_angle))
    features[:, 9] = previous_day_fire
    features[invalid.reshape(-1), :4] = np.nan
    return features


def predict_fire_probability_grid(
    model: Any,
    weather: dict[str, np.ndarray],
    weather_day: date,
    previous_day_fire_ids: np.ndarray,
) -> np.ndarray:
    """Score each grid cell for a FIRMS detection on the following UTC day."""
    features = _weather_features(weather, weather_day, previous_day_fire_ids)
    probabilities = np.full(features.shape[0], np.nan, dtype=np.float32)
    valid_ids = np.flatnonzero(np.isfinite(features[:, 0]))
    for offset in range(0, valid_ids.size, 250_000):
        batch_ids = valid_ids[offset : offset + 250_000]
        probabilities[batch_ids] = model.predict_proba(
            features[batch_ids]
        )[:, 1]
    return probabilities.reshape(GRID_ROWS, GRID_COLUMNS)


def load_trained_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the persisted next-day hotspot classifier."""
    global _LOADED_MODEL
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Trained fire model does not exist: {path}")
    identity = (str(path), path.stat().st_mtime_ns)
    if _LOADED_MODEL is not None and _LOADED_MODEL[0] == identity:
        return _LOADED_MODEL[1], _LOADED_MODEL[2]
    payload = joblib.load(path)
    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        metadata = payload.get("trained_with", {})
        if not isinstance(metadata, dict):
            metadata = {}
    else:
        model = payload
        metadata = {}
    _LOADED_MODEL = (identity, model, metadata)
    return model, metadata


def _find_fire_csv_files(
    fire_csv_paths: list[str | Path] | None = None,
) -> list[Path]:
    csv_paths = (
        [Path(path).expanduser().resolve() for path in fire_csv_paths]
        if fire_csv_paths is not None
        else sorted(PROJECT_ROOT.glob("fire_*.csv"))
    )
    if not csv_paths:
        raise FileNotFoundError(f"No FIRMS CSV files found in {PROJECT_ROOT}.")
    return csv_paths


def _cell_bounds(row: int, col: int) -> tuple[float, float, float, float]:
    north = 90.0 - row * GRID_SPACING_DEGREES
    south = north - GRID_SPACING_DEGREES
    west = col * GRID_SPACING_DEGREES
    east = west + GRID_SPACING_DEGREES
    if west >= 180.0:
        west -= 360.0
        east -= 360.0
    return west, south, east, north


def _bbox_cells(
    west: float, south: float, east: float, north: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_start = int(np.clip(np.floor((90.0 - north) / GRID_SPACING_DEGREES), 0, GRID_ROWS - 1))
    row_end = int(np.clip(np.ceil((90.0 - south) / GRID_SPACING_DEGREES), 0, GRID_ROWS - 1))
    west_360 = west % 360.0
    east_360 = east % 360.0
    col_start = int(np.clip(np.floor(west_360 / GRID_SPACING_DEGREES), 0, GRID_COLUMNS - 1))
    col_end = int(np.clip(np.ceil(east_360 / GRID_SPACING_DEGREES), 0, GRID_COLUMNS - 1))
    if col_end < col_start:
        col_end = col_start
    rows = np.arange(row_start, row_end + 1, dtype=np.int32)
    cols = np.arange(col_start, col_end + 1, dtype=np.int32)
    cell_rows, cell_cols = np.meshgrid(rows, cols, indexing="ij")
    cell_rows = cell_rows.ravel()
    cell_cols = cell_cols.ravel()
    cell_ids = cell_rows * GRID_COLUMNS + cell_cols
    return cell_ids, cell_rows, cell_cols


def _parse_grib_header(stream: Any, offset: int) -> dict[str, Any] | None:
    stream.seek(offset)
    handle = eccodes.codes_grib_new_from_file(stream)
    if handle is None:
        return None
    try:
        short_name = str(eccodes.codes_get(handle, "shortName"))
        if short_name not in REQUIRED_FIELDS:
            return None
        valid_time = int(eccodes.codes_get(handle, "validityTime"))
        if valid_time != WEATHER_VALID_HOUR:
            return None
        valid_date = int(eccodes.codes_get(handle, "validityDate"))
        date_key = datetime.strptime(f"{valid_date:08d}", "%Y%m%d").date().isoformat()
        return {
            "offset": offset,
            "short_name": short_name,
            "date_key": date_key,
            "units": str(eccodes.codes_get(handle, "units")),
            "step_type": str(eccodes.codes_get(handle, "stepType")),
            "start_step": int(eccodes.codes_get(handle, "startStep")),
            "end_step": int(eccodes.codes_get(handle, "endStep")),
            "data_type": str(eccodes.codes_get(handle, "dataType")),
        }
    except Exception:
        return None
    finally:
        eccodes.codes_release(handle)


def _latest_complete_weather_messages(source_path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """Find the newest complete 08:00 UTC snapshot by reading the end of the GRIB."""
    file_size = source_path.stat().st_size
    window = min(file_size, 80 * 1024 * 1024)
    with source_path.open("rb") as stream:
        stream.seek(file_size - window)
        blob = stream.read(window)
        start_offset = file_size - window
        positions: list[int] = []
        needle = b"GRIB"
        cursor = 0
        while True:
            found = blob.find(needle, cursor)
            if found < 0:
                break
            positions.append(start_offset + found)
            cursor = found + 4
        by_date: dict[str, dict[str, dict[str, Any]]] = {}
        for offset in positions:
            header = _parse_grib_header(stream, offset)
            if header is None:
                continue
            by_date.setdefault(header["date_key"], {})[header["short_name"]] = header
    complete = {
        day: messages
        for day, messages in by_date.items()
        if all(field in messages for field in REQUIRED_FIELDS)
    }
    if not complete:
        raise ValueError(
            "Could not find a complete 08:00 UTC weather snapshot near the end of the GRIB."
        )
    latest_day = max(complete)
    return latest_day, complete[latest_day]


def _read_fire_cell_ids_for_dates(
    csv_paths: list[Path],
    wanted_dates: set[str],
) -> dict[str, np.ndarray]:
    if not wanted_dates:
        return {}
    parts: dict[str, list[np.ndarray]] = {}
    for source_path in csv_paths:
        columns = pd.read_csv(source_path, nrows=0).columns
        fields = _resolve_fields(columns)
        selected = [
            fields["acquisition_date"],
            fields["latitude"],
            fields["longitude"],
        ]
        for chunk in pd.read_csv(
            source_path,
            usecols=selected,
            dtype={fields["acquisition_date"]: "string"},
            chunksize=500_000,
        ):
            date_values = chunk[fields["acquisition_date"]]
            in_window = date_values.isin(wanted_dates)
            if not bool(in_window.any()):
                continue
            subset = chunk.loc[in_window]
            latitude = pd.to_numeric(
                subset[fields["latitude"]], errors="coerce"
            ).to_numpy(dtype=np.float64)
            longitude = pd.to_numeric(
                subset[fields["longitude"]], errors="coerce"
            ).to_numpy(dtype=np.float64)
            dates = subset[fields["acquisition_date"]].to_numpy(dtype=str)
            valid = (
                np.isfinite(latitude)
                & np.isfinite(longitude)
                & (latitude >= -90)
                & (latitude <= 90)
                & (longitude >= -180)
                & (longitude <= 180)
            )
            if not valid.any():
                continue
            dates = dates[valid]
            rows = np.clip(
                np.rint((90 - latitude[valid]) / GRID_SPACING_DEGREES),
                0,
                GRID_ROWS - 1,
            ).astype(np.int32)
            columns_idx = (
                np.rint(np.mod(longitude[valid], 360) / GRID_SPACING_DEGREES).astype(
                    np.int32
                )
                % GRID_COLUMNS
            )
            cell_ids = rows * GRID_COLUMNS + columns_idx
            unique_dates, inverse = np.unique(dates, return_inverse=True)
            for group_index, day in enumerate(unique_dates):
                parts.setdefault(str(day), []).append(cell_ids[inverse == group_index])
    return {
        day: np.unique(np.concatenate(day_parts)).astype(np.int32, copy=False)
        for day, day_parts in parts.items()
    }


def predict_next_day_geojson(
    *,
    west: float = INDIA_WEST,
    south: float = INDIA_SOUTH,
    east: float = INDIA_EAST,
    north: float = INDIA_NORTH,
    min_probability: float = 0.03,
    max_features: int = 2_000,
    grib_path: str | Path | None = None,
    fire_csv_paths: list[str | Path] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    cache_path: str | Path = DEFAULT_PREDICTION_PATH,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Score the latest GRIB day and return high-probability 0.25-degree cells."""
    model, metadata = load_trained_model(model_path)
    source_path = (
        Path(grib_path).expanduser().resolve() if grib_path is not None else _find_grib_file()
    )
    cache_destination = Path(cache_path).expanduser().resolve()
    if use_cache and cache_destination.is_file():
        cached = json.loads(cache_destination.read_text(encoding="utf-8"))
        cached_props = cached.get("properties") or {}
        model_mtime = Path(model_path).expanduser().resolve().stat().st_mtime_ns
        if (
            cached_props.get("grib_file") == source_path.name
            and cached_props.get("model_mtime_ns") == model_mtime
            and cached_props.get("cached_west") <= west
            and cached_props.get("cached_south") <= south
            and cached_props.get("cached_east") >= east
            and cached_props.get("cached_north") >= north
        ):
            features = [
                feature
                for feature in cached.get("features", [])
                if _feature_intersects_bbox(feature, west, south, east, north)
                and float(feature.get("properties", {}).get("probability", 0))
                >= min_probability
            ]
            features.sort(
                key=lambda item: float(item.get("properties", {}).get("probability", 0)),
                reverse=True,
            )
            cached["features"] = features[:max_features]
            cached["count"] = len(cached["features"])
            return cached

    weather_day_text, messages = _latest_complete_weather_messages(source_path)
    weather_day = date.fromisoformat(weather_day_text)
    target_day = weather_day + timedelta(days=1)
    csv_paths = _find_fire_csv_files(fire_csv_paths)
    previous_cells = _read_fire_cell_ids_for_dates(csv_paths, {weather_day_text})
    previous_ids = previous_cells.get(weather_day_text, np.empty(0, dtype=np.int32))

    with source_path.open("rb") as stream:
        weather = _read_weather_snapshot(stream, messages)
    features = _weather_features(weather, weather_day, previous_ids)
    cell_ids, cell_rows, cell_cols = _bbox_cells(west, south, east, north)
    valid_mask = np.isfinite(features[cell_ids, 0])
    score_ids = cell_ids[valid_mask]
    score_rows = cell_rows[valid_mask]
    score_cols = cell_cols[valid_mask]
    probabilities = np.full(score_ids.size, np.nan, dtype=np.float32)
    for offset in range(0, score_ids.size, 250_000):
        batch = slice(offset, offset + 250_000)
        probabilities[batch] = model.predict_proba(features[score_ids[batch]])[:, 1]

    keep = np.isfinite(probabilities) & (probabilities >= min_probability)
    ranked = np.argsort(probabilities[keep])[::-1][:max_features]
    kept_rows = score_rows[keep][ranked]
    kept_cols = score_cols[keep][ranked]
    kept_probs = probabilities[keep][ranked]
    kept_prev = features[score_ids[keep][ranked], 9]

    geo_features: list[dict[str, Any]] = []
    for row, col, probability, previous_fire in zip(
        kept_rows, kept_cols, kept_probs, kept_prev
    ):
        cell_west, cell_south, cell_east, cell_north = _cell_bounds(int(row), int(col))
        center_lat = (cell_south + cell_north) / 2.0
        center_lon = (cell_west + cell_east) / 2.0
        risk = (
            "extreme"
            if probability >= 0.35
            else "high"
            if probability >= 0.15
            else "moderate"
            if probability >= 0.06
            else "watch"
        )
        geo_features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [round(cell_west, 4), round(cell_south, 4)],
                            [round(cell_east, 4), round(cell_south, 4)],
                            [round(cell_east, 4), round(cell_north, 4)],
                            [round(cell_west, 4), round(cell_north, 4)],
                            [round(cell_west, 4), round(cell_south, 4)],
                        ]
                    ],
                },
                "properties": {
                    "feature_type": "next_day_hotspot_probability",
                    "probability": round(float(probability), 4),
                    "probability_pct": round(float(probability) * 100.0, 1),
                    "risk_tier": risk,
                    "latitude": round(center_lat, 3),
                    "longitude": round(center_lon, 3),
                    "previous_day_fire_detected": bool(previous_fire >= 0.5),
                    "weather_day": weather_day_text,
                    "target_day": target_day.isoformat(),
                },
            }
        )

    finite = probabilities[np.isfinite(probabilities)]
    report_metrics: dict[str, Any] = {}
    report_path = DEFAULT_REPORT_PATH
    if report_path.is_file():
        try:
            report_metrics = json.loads(report_path.read_text(encoding="utf-8")).get(
                "metrics", {}
            )
        except json.JSONDecodeError:
            report_metrics = {}

    payload: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": geo_features,
        "count": len(geo_features),
        "properties": {
            "model_type": "HistGradientBoostingClassifier",
            "model_file": Path(model_path).name,
            "model_mtime_ns": Path(model_path).expanduser().resolve().stat().st_mtime_ns,
            "grib_file": source_path.name,
            "weather_day": weather_day_text,
            "target_day": target_day.isoformat(),
            "forecast_horizon": metadata.get(
                "forecast_horizon",
                "next UTC calendar day, approximately 16-40 hours",
            ),
            "previous_day_fire_cells": int(previous_ids.size),
            "scored_cells": int(score_ids.size),
            "cells_above_threshold": int(keep.sum()),
            "min_probability": min_probability,
            "max_probability": round(float(finite.max()) if finite.size else 0.0, 4),
            "mean_probability": round(float(finite.mean()) if finite.size else 0.0, 4),
            "cached_west": west,
            "cached_south": south,
            "cached_east": east,
            "cached_north": north,
            "training_metrics": report_metrics,
            "limitations": metadata.get("limitations", []),
        },
    }
    if use_cache:
        _atomic_json(cache_destination, payload)
    return payload


def _feature_intersects_bbox(
    feature: dict[str, Any],
    west: float,
    south: float,
    east: float,
    north: float,
) -> bool:
    props = feature.get("properties") or {}
    lat = props.get("latitude")
    lon = props.get("longitude")
    if lat is None or lon is None:
        return True
    return south <= float(lat) <= north and west <= float(lon) <= east


def _sample_day(
    features: np.ndarray,
    positive_ids: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    valid_ids = np.flatnonzero(np.isfinite(features[:, 0]))
    if valid_ids.size == 0:
        raise ValueError("Weather snapshot has no valid grid cells.")
    positive_mask = np.zeros(features.shape[0], dtype=bool)
    positive_mask[positive_ids] = True
    positive_ids = np.intersect1d(
        positive_ids, valid_ids, assume_unique=True
    )
    negative_ids = valid_ids[~positive_mask[valid_ids]]
    if positive_ids.size == 0 or negative_ids.size == 0:
        raise ValueError("Training day must contain both fire and no-fire cells.")

    positive_count = min(positive_ids.size, MAX_POSITIVE_SAMPLES_PER_DAY)
    negative_count = min(negative_ids.size, MAX_NEGATIVE_SAMPLES_PER_DAY)
    if positive_count < positive_ids.size:
        positive_ids = rng.choice(
            positive_ids, size=positive_count, replace=False
        )
    if negative_count < negative_ids.size:
        negative_ids = rng.choice(
            negative_ids, size=negative_count, replace=False
        )
    sample_ids = np.concatenate((positive_ids, negative_ids))
    labels = np.concatenate(
        (
            np.ones(positive_ids.size, dtype=np.uint8),
            np.zeros(negative_ids.size, dtype=np.uint8),
        )
    )
    weights = np.concatenate(
        (
            np.full(
                positive_ids.size,
                np.count_nonzero(positive_mask[valid_ids]) / positive_ids.size,
                dtype=np.float32,
            ),
            np.full(
                negative_ids.size,
                (valid_ids.size - np.count_nonzero(positive_mask[valid_ids]))
                / negative_ids.size,
                dtype=np.float32,
            ),
        )
    )
    return features[sample_ids], labels, weights, {
        "positive_cells": int(np.count_nonzero(positive_mask[valid_ids])),
        "negative_cells": int(
            valid_ids.size - np.count_nonzero(positive_mask[valid_ids])
        ),
        "positive_samples": int(positive_ids.size),
        "negative_samples": int(negative_ids.size),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def train_model(
    grib_path: str | Path | None = None,
    fire_csv_paths: list[str | Path] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    *,
    train_fraction: float = 0.8,
    random_seed: int = SAMPLE_SEED,
    max_iterations: int = 80,
) -> dict[str, Any]:
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    source_path = (
        Path(grib_path).expanduser().resolve()
        if grib_path is not None
        else _find_grib_file()
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"GRIB weather file does not exist: {source_path}")
    csv_paths = (
        [Path(path).expanduser().resolve() for path in fire_csv_paths]
        if fire_csv_paths is not None
        else sorted(PROJECT_ROOT.glob("fire_*.csv"))
    )
    if not csv_paths:
        raise FileNotFoundError(f"No FIRMS CSV files found in {PROJECT_ROOT}.")

    print(f"Indexing daily GRIB messages in {source_path.name}...", flush=True)
    weather_index = _scan_grib(source_path)
    print(
        f"Reading FIRMS detections from {len(csv_paths)} CSV file(s)...",
        flush=True,
    )
    fire_cells, fire_row_counts = _read_fire_cell_ids(csv_paths)
    weather_dates = set(weather_index)
    usable_targets = sorted(
        target_day
        for target_day in fire_cells
        if (date.fromisoformat(target_day) - timedelta(days=1)).isoformat()
        in weather_dates
    )
    if len(usable_targets) < 20:
        raise ValueError(
            "At least 20 next-day fire dates with aligned GRIB weather are "
            f"required; found {len(usable_targets)}."
        )

    split_index = max(
        1, min(len(usable_targets) - 1, int(len(usable_targets) * train_fraction))
    )
    train_dates = usable_targets[:split_index]
    test_dates = usable_targets[split_index:]
    split_target_date = test_dates[0]
    rng = np.random.default_rng(random_seed)
    features_by_split: dict[str, list[np.ndarray]] = {"train": [], "test": []}
    labels_by_split: dict[str, list[np.ndarray]] = {"train": [], "test": []}
    weights_by_split: dict[str, list[np.ndarray]] = {"train": [], "test": []}
    daily_sample_summary: dict[str, dict[str, int]] = {}

    with source_path.open("rb") as stream:
        for number, target_day_text in enumerate(usable_targets, start=1):
            target_day = date.fromisoformat(target_day_text)
            weather_day = target_day - timedelta(days=1)
            weather_day_text = weather_day.isoformat()
            weather = _read_weather_snapshot(
                stream, weather_index[weather_day_text]
            )
            previous_fire_ids = fire_cells.get(
                weather_day_text, np.empty(0, dtype=np.int32)
            )
            daily_features = _weather_features(
                weather, weather_day, previous_fire_ids
            )
            x_day, y_day, w_day, sample_summary = _sample_day(
                daily_features, fire_cells[target_day_text], rng
            )
            split = "train" if target_day_text in train_dates else "test"
            features_by_split[split].append(x_day)
            labels_by_split[split].append(y_day)
            weights_by_split[split].append(w_day)
            daily_sample_summary[target_day_text] = sample_summary
            if number % 25 == 0 or number == len(usable_targets):
                print(
                    f"Prepared {number}/{len(usable_targets)} target dates "
                    f"(target {target_day_text})",
                    flush=True,
                )

    x_train = np.concatenate(features_by_split["train"])
    y_train = np.concatenate(labels_by_split["train"])
    w_train = np.concatenate(weights_by_split["train"])
    x_test = np.concatenate(features_by_split["test"])
    y_test = np.concatenate(labels_by_split["test"])
    w_test = np.concatenate(weights_by_split["test"])
    if np.unique(y_train).size != 2 or np.unique(y_test).size != 2:
        raise ValueError(
            "Both temporal train and test splits must contain fire and no-fire "
            "samples."
        )

    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=max_iterations,
        max_leaf_nodes=15,
        max_bins=64,
        min_samples_leaf=100,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=random_seed,
    )
    print(
        f"Training on {len(y_train):,} sampled cells; "
        f"evaluating on {len(y_test):,} later sampled cells...",
        flush=True,
    )
    model.fit(x_train, y_train, sample_weight=w_train)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities, sample_weight=w_test)),
        "average_precision": float(
            average_precision_score(y_test, probabilities, sample_weight=w_test)
        ),
        "brier_score": float(
            brier_score_loss(y_test, probabilities, sample_weight=w_test)
        ),
        "weighted_test_prevalence": float(
            np.average(y_test, weights=w_test)
        ),
        "weighted_test_sample_count": float(w_test.sum()),
    }
    model_destination = Path(model_path).expanduser().resolve()
    report_destination = Path(report_path).expanduser().resolve()
    model_destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_model_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=model_destination.parent,
            suffix=".joblib",
            delete=False,
        ) as temporary_file:
            temporary_model_path = Path(temporary_file.name)
        joblib.dump(
            {
                "model": model,
                "feature_names": FEATURE_NAMES,
                "trained_with": {
                    "grib_file": source_path.name,
                    "grib_mtime_ns": source_path.stat().st_mtime_ns,
                    "firms_csv_files": [path.name for path in csv_paths],
                    "target_definition": (
                        "At least one FIRMS active-fire detection in the 0.25-degree "
                        "cell on the UTC calendar day after the weather snapshot."
                    ),
                    "weather_snapshot_time_utc": f"{WEATHER_VALID_HOUR:04d}",
                    "forecast_horizon": "next UTC calendar day, approximately 16-40 hours",
                    "training_period": [train_dates[0], train_dates[-1]],
                    "test_period": [test_dates[0], test_dates[-1]],
                    "split_target_date": split_target_date,
                    "features": list(FEATURE_NAMES),
                    "probabilities_are_calibrated": False,
                    "limitations": [
                        "FIRMS hotspot detections are a proxy label, not confirmed wildfire ignitions.",
                        "The GRIB has only the 10u wind component; 10v is absent.",
                        "The GRIB temperature, dewpoint, and wind fields are analyses, not operational forecasts.",
                        "The 0.25-degree grid is coarse and no land-cover or fuel-moisture data is included.",
                        "Date samples without any FIRMS rows were excluded because absence of a detection is not verified.",
                        "This model is an experimental baseline and is not for emergency decisions.",
                    ],
                    "random_seed": random_seed,
                    "max_iterations": max_iterations,
                },
            },
            temporary_model_path,
            compress=3,
        )
        os.replace(temporary_model_path, model_destination)
    finally:
        if temporary_model_path is not None:
            temporary_model_path.unlink(missing_ok=True)

    reported_dates = sorted(fire_cells)
    weather_days = sorted(weather_dates)
    missing_fire_dates = []
    date_cursor = date.fromisoformat(reported_dates[0])
    last_fire_date = date.fromisoformat(reported_dates[-1])
    while date_cursor <= last_fire_date:
        if date_cursor.isoformat() not in fire_cells:
            missing_fire_dates.append(date_cursor.isoformat())
        date_cursor += timedelta(days=1)

    report: dict[str, Any] = {
        "status": "experimental_baseline_trained",
        "model_type": "HistGradientBoostingClassifier",
        "target": "next-day FIRMS hotspot occurrence per 0.25-degree cell",
        "forecast_horizon": "next UTC calendar day, approximately 16-40 hours",
        "model_file": str(model_destination),
        "grib_file": str(source_path),
        "grib_valid_dates": [weather_days[0], weather_days[-1]],
        "grib_daily_snapshots": len(weather_index),
        "grib_field_types": {
            field: sorted(
                {
                    str(messages[field]["data_type"])
                    for messages in weather_index.values()
                }
            )
            for field in REQUIRED_FIELDS
        },
        "fire_csv_files": [str(path) for path in csv_paths],
        "fire_detection_rows": int(sum(fire_row_counts.values())),
        "fire_cell_day_labels": int(sum(len(cells) for cells in fire_cells.values())),
        "fire_dates_with_detections": len(fire_cells),
        "excluded_no_detection_dates": missing_fire_dates,
        "training_dates": [train_dates[0], train_dates[-1]],
        "test_dates": [test_dates[0], test_dates[-1]],
        "training_date_count": len(train_dates),
        "test_date_count": len(test_dates),
        "training_sample_count": int(len(y_train)),
        "test_sample_count": int(len(y_test)),
        "training_positive_cell_days": int(
            sum(
                daily_sample_summary[day]["positive_cells"]
                for day in train_dates
            )
        ),
        "test_positive_cell_days": int(
            sum(
                daily_sample_summary[day]["positive_cells"]
                for day in test_dates
            )
        ),
        "features": list(FEATURE_NAMES),
        "metrics": metrics,
        "limitations": [
            "FIRMS hotspots are observed satellite detections, not confirmed ignition labels.",
            "The newest GRIB has daily 08:00 UTC analyses for temperature, dewpoint, and 10u; it has no 10v wind component.",
            "Precipitation is a one-hour accumulation, not a future precipitation forecast.",
            "This is a coarse-grid, next-day experimental hotspot model, not an official fire-danger product.",
            "No land-cover, fuel-moisture, topography, drought, or human-ignition features are available.",
            "No rows on a date are treated as unknown, not as verified no-fire labels; those dates were excluded.",
            "This model does not forecast weather; live fire-risk forecasting requires forecast weather fields.",
            "Do not use the model for emergency response or life-safety decisions.",
        ],
    }
    _atomic_json(report_destination, report)
    print(f"Saved model: {model_destination}", flush=True)
    print(f"Saved training report: {report_destination}", flush=True)
    print(json.dumps({"metrics": metrics, "report": str(report_destination)}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train an experimental next-day FIRMS hotspot model from daily GRIB "
            "snapshots and all local FIRMS fire_*.csv files."
        )
    )
    parser.add_argument("--grib", type=Path, help="GRIB input; defaults to the newest local GRIB by modification time.")
    parser.add_argument(
        "--fires",
        nargs="+",
        type=Path,
        help="FIRMS CSV inputs; defaults to all fire_*.csv files in the project root.",
    )
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Score the latest GRIB day with the saved model instead of training.",
    )
    parser.add_argument("--min-probability", type=float, default=0.03)
    args = parser.parse_args()
    if args.predict:
        payload = predict_next_day_geojson(
            grib_path=args.grib,
            fire_csv_paths=args.fires,
            model_path=args.model_output,
            min_probability=args.min_probability,
            use_cache=True,
        )
        properties = payload.get("properties") or {}
        print(
            json.dumps(
                {
                    "target_day": properties.get("target_day"),
                    "weather_day": properties.get("weather_day"),
                    "count": payload.get("count"),
                    "max_probability": properties.get("max_probability"),
                    "mean_probability": properties.get("mean_probability"),
                    "cache": str(DEFAULT_PREDICTION_PATH),
                },
                indent=2,
            )
        )
        return
    train_model(
        args.grib,
        args.fires,
        args.model_output,
        args.report_output,
        train_fraction=args.train_fraction,
        random_seed=args.seed,
        max_iterations=args.max_iterations,
    )


if __name__ == "__main__":
    main()
