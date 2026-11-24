from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import eccodes
import numpy as np

from src.api.data_loader import PROJECT_ROOT

DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "historical_fire_weather.npz"
REQUIRED_FIELDS = ("10u", "10v", "2d", "2t", "tp")
EXPECTED_UNITS = {
    "10u": "m s**-1",
    "10v": "m s**-1",
    "2d": "K",
    "2t": "K",
    "tp": "m",
}
GRID_SPACING_DEGREES = 0.25
MAX_RISK_FEATURES = 2_500
_CACHE_LOCK = Lock()
_LOADED_CACHE_KEY: tuple[str, int, int] | None = None
_LOADED_GRID: dict[str, Any] | None = None


def _latest_common_valid_time(source_path: Path) -> tuple[int, int]:
    available_times: dict[str, set[tuple[int, int]]] = {
        field: set() for field in REQUIRED_FIELDS
    }
    with source_path.open("rb") as stream:
        while True:
            handle = eccodes.codes_grib_new_from_file(stream)
            if handle is None:
                break
            try:
                short_name = eccodes.codes_get(handle, "shortName")
                if short_name in available_times:
                    available_times[short_name].add(
                        (
                            int(eccodes.codes_get(handle, "validityDate")),
                            int(eccodes.codes_get(handle, "validityTime")),
                        )
                    )
            finally:
                eccodes.codes_release(handle)

    common_times = set.intersection(*(available_times[name] for name in REQUIRED_FIELDS))
    if not common_times:
        raise ValueError(
            f"GRIB file has no shared valid time for {', '.join(REQUIRED_FIELDS)}: "
            f"{source_path}"
        )
    return max(common_times)


@lru_cache(maxsize=4)
def _select_latest_grib(
    candidates: tuple[tuple[str, int, int], ...],
) -> Path:
    paths = [Path(path) for path, _, _ in candidates]
    return max(
        paths,
        key=lambda path: (
            _latest_common_valid_time(path),
            path.stat().st_mtime_ns,
        ),
    )


def find_grib_file() -> Path:
    configured = os.environ.get("HORIZON_GRIB_PATH")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"GRIB weather file does not exist: {path}")
        return path

    candidates = sorted(
        path.resolve()
        for pattern in ("*.grib", "*.grib2", "*.grb", "*.grb2")
        for path in PROJECT_ROOT.glob(pattern)
        if path.is_file()
    )
    if not candidates:
        raise FileNotFoundError(
            f"No GRIB weather file found in {PROJECT_ROOT}; "
            "set HORIZON_GRIB_PATH to its location."
        )
    signature = tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in candidates
    )
    return _select_latest_grib(signature)


def _read_latest_weather(
    source_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, int | str | bool]]:
    message_offsets: dict[tuple[str, int, int], int] = {}
    message_metadata: dict[tuple[str, int, int], dict[str, int | str]] = {}
    with source_path.open("rb") as stream:
        while True:
            offset = stream.tell()
            handle = eccodes.codes_grib_new_from_file(stream)
            if handle is None:
                break
            try:
                short_name = eccodes.codes_get(handle, "shortName")
                if short_name in REQUIRED_FIELDS:
                    date = int(eccodes.codes_get(handle, "validityDate"))
                    time = int(eccodes.codes_get(handle, "validityTime"))
                    key = (short_name, date, time)
                    if key in message_offsets:
                        raise ValueError(
                            "GRIB contains ambiguous duplicate messages for "
                            f"{short_name} at {date} {time:04d} UTC."
                        )
                    message_offsets[key] = offset
                    message_metadata[key] = {
                        "units": str(eccodes.codes_get(handle, "units")),
                        "step_type": str(eccodes.codes_get(handle, "stepType")),
                        "start_step": int(eccodes.codes_get(handle, "startStep")),
                        "end_step": int(eccodes.codes_get(handle, "endStep")),
                        "data_type": str(eccodes.codes_get(handle, "dataType")),
                        "data_date": int(eccodes.codes_get(handle, "dataDate")),
                        "data_time": int(eccodes.codes_get(handle, "dataTime")),
                    }
            finally:
                eccodes.codes_release(handle)

    available_times = [
        {
            (date, time)
            for name, date, time in message_offsets
            if name == required_name
        }
        for required_name in REQUIRED_FIELDS
    ]
    common_times = set.intersection(*available_times)
    if not common_times:
        raise ValueError(
            "GRIB must contain a shared valid time for "
            + ", ".join(REQUIRED_FIELDS)
        )

    valid_date, valid_time = max(common_times)
    for short_name in REQUIRED_FIELDS:
        message = message_metadata[(short_name, valid_date, valid_time)]
        if message["units"] != EXPECTED_UNITS[short_name]:
            raise ValueError(
                f"Unexpected GRIB units for {short_name}: {message['units']!r}; "
                f"expected {EXPECTED_UNITS[short_name]!r}."
            )
        expected_step_type = "accum" if short_name == "tp" else "instant"
        if message["step_type"] != expected_step_type:
            raise ValueError(
                f"Unexpected GRIB step type for {short_name}: "
                f"{message['step_type']!r}; expected {expected_step_type!r}."
            )
        if short_name == "tp":
            interval_hours = int(message["end_step"]) - int(message["start_step"])
            if interval_hours != 1:
                raise ValueError(
                    "Total precipitation must cover exactly one forecast hour; "
                    f"found steps {message['start_step']} to {message['end_step']}."
                )

    weather: dict[str, np.ndarray] = {}
    grid_shape: tuple[int, int] | None = None
    grid_spacing: tuple[float, float] | None = None
    grid_origin: tuple[float, float, float, float] | None = None
    with source_path.open("rb") as stream:
        for short_name in REQUIRED_FIELDS:
            offset = message_offsets[(short_name, valid_date, valid_time)]
            stream.seek(offset)
            handle = eccodes.codes_grib_new_from_file(stream)
            if handle is None:
                raise ValueError(
                    f"Could not read the {short_name} GRIB message at {offset}."
                )
            try:
                rows = int(eccodes.codes_get(handle, "Nj"))
                columns = int(eccodes.codes_get(handle, "Ni"))
                latitude_spacing = float(
                    eccodes.codes_get(
                        handle, "jDirectionIncrementInDegrees"
                    )
                )
                longitude_spacing = float(
                    eccodes.codes_get(
                        handle, "iDirectionIncrementInDegrees"
                    )
                )
                current_origin = (
                    float(
                        eccodes.codes_get(
                            handle, "latitudeOfFirstGridPointInDegrees"
                        )
                    ),
                    float(
                        eccodes.codes_get(
                            handle, "longitudeOfFirstGridPointInDegrees"
                        )
                    ),
                    float(
                        eccodes.codes_get(
                            handle, "latitudeOfLastGridPointInDegrees"
                        )
                    ),
                    float(
                        eccodes.codes_get(
                            handle, "longitudeOfLastGridPointInDegrees"
                        )
                    ),
                )
                current_shape = (rows, columns)
                current_spacing = (latitude_spacing, longitude_spacing)
                if grid_shape is None:
                    grid_shape = current_shape
                    grid_spacing = current_spacing
                    grid_origin = current_origin
                elif (
                    current_shape != grid_shape
                    or current_spacing != grid_spacing
                    or current_origin != grid_origin
                ):
                    raise ValueError(
                        "The required weather fields use incompatible GRIB grids."
                    )

                values = np.asarray(
                    eccodes.codes_get_values(handle), dtype=np.float32
                )
                if values.size != rows * columns:
                    raise ValueError(
                        f"Unexpected GRIB grid size for {short_name}: "
                        f"{values.size} values, expected {rows * columns}."
                    )
                weather[short_name] = values.reshape(current_shape)
            finally:
                eccodes.codes_release(handle)

    if grid_spacing is None or not np.allclose(
        grid_spacing, GRID_SPACING_DEGREES, atol=1e-6
    ):
        raise ValueError(
            "Only regular latitude/longitude GRIB grids with 0.25-degree "
            f"spacing are supported; found {grid_spacing}."
        )
    if grid_shape is None or grid_shape[1] != round(360 / GRID_SPACING_DEGREES):
        raise ValueError(
            f"Unexpected global GRIB grid shape: {grid_shape}."
        )
    expected_origin = (90.0, 0.0, -90.0, 359.75)
    if grid_origin is None or not np.allclose(
        grid_origin, expected_origin, atol=1e-6
    ):
        raise ValueError(
            "Expected a global 0.25-degree GRIB grid starting at 90N, 0E; "
            f"found origin metadata {grid_origin}."
        )

    latest_wind_metadata = message_metadata[("10u", valid_date, valid_time)]
    data_type = str(latest_wind_metadata["data_type"])
    reference_date = int(latest_wind_metadata["data_date"])
    reference_time = int(latest_wind_metadata["data_time"])
    lead_hours = int(latest_wind_metadata["end_step"])
    is_forecast = (
        data_type in {"fc", "cf", "pf"}
        and (reference_date, reference_time) != (valid_date, valid_time)
        and lead_hours > 0
    )
    metadata: dict[str, int | str | bool] = {
        "valid_time_utc": datetime.strptime(
            f"{valid_date:08d}{valid_time:04d}", "%Y%m%d%H%M"
        ).strftime("%Y-%m-%dT%H:%MZ"),
        "reference_time_utc": datetime.strptime(
            f"{reference_date:08d}{reference_time:04d}", "%Y%m%d%H%M"
        ).strftime("%Y-%m-%dT%H:%MZ"),
        "data_type": data_type,
        "is_forecast": is_forecast,
        "forecast_lead_hours": lead_hours,
        "valid_date": valid_date,
        "valid_time": valid_time,
        "rows": grid_shape[0],
        "columns": grid_shape[1],
    }
    return weather, metadata


def calculate_weather_index(
    weather: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Calculate an illustrative, uncalibrated fire-weather screening score."""
    required = set(REQUIRED_FIELDS)
    if not required.issubset(weather):
        missing = ", ".join(sorted(required - set(weather)))
        raise ValueError(f"Weather input is missing required fields: {missing}")

    temperatures = weather["2t"].astype(np.float32, copy=False) - np.float32(273.15)
    dewpoint = weather["2d"].astype(np.float32, copy=False) - np.float32(273.15)
    wind_speed = np.hypot(weather["10u"], weather["10v"]).astype(
        np.float32, copy=False
    )
    precipitation = np.maximum(weather["tp"], 0).astype(
        np.float32, copy=False
    ) * np.float32(1000)

    invalid = np.zeros(temperatures.shape, dtype=bool)
    for array in (temperatures, dewpoint, wind_speed, precipitation):
        invalid |= ~np.isfinite(array) | (np.abs(array) > 1_000_000)

    relative_humidity = (
        100
        * np.exp(
            (17.625 * dewpoint / (243.04 + dewpoint))
            - (17.625 * temperatures / (243.04 + temperatures))
        )
    )
    relative_humidity = np.clip(relative_humidity, 0, 100)

    temperature_component = np.clip((temperatures - 15) / 25, 0, 1)
    dryness_component = np.clip((65 - relative_humidity) / 55, 0, 1)
    wind_component = np.clip(wind_speed / 15, 0, 1)
    rain_suppression = 1 - 0.75 * np.clip(precipitation / 10, 0, 1)

    score = 100 * (
        0.35 * temperature_component
        + 0.40 * dryness_component
        + 0.25 * wind_component
    ) * rain_suppression

    arrays = {
        "score": np.where(invalid, np.nan, np.clip(score, 0, 100)).astype(
            np.float32
        ),
        "temperature_c": np.where(invalid, np.nan, temperatures).astype(
            np.float32
        ),
        "relative_humidity_pct": np.where(
            invalid, np.nan, relative_humidity
        ).astype(np.float32),
        "wind_speed_ms": np.where(invalid, np.nan, wind_speed).astype(
            np.float32
        ),
        "precipitation_mm": np.where(invalid, np.nan, precipitation).astype(
            np.float32
        ),
    }
    return {
        key: np.roll(value, shift=-(value.shape[1] // 2), axis=1)
        for key, value in arrays.items()
    }


def _cache_is_current(cache_path: Path, source_path: Path) -> bool:
    if not cache_path.is_file():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            return (
                str(cache["source_path"].item()) == str(source_path)
                and int(cache["source_mtime_ns"].item())
                == source_path.stat().st_mtime_ns
                and int(cache["source_size"].item()) == source_path.stat().st_size
                and str(cache["formula_version"].item()) == "2"
            )
    except (OSError, KeyError, ValueError):
        return False


def build_weather_cache(
    source_path: str | Path | None = None,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
) -> dict[str, int | str | bool]:
    grib_path = (
        Path(source_path).expanduser().resolve()
        if source_path is not None
        else find_grib_file()
    )
    destination = Path(cache_path).expanduser().resolve()
    if not grib_path.is_file():
        raise FileNotFoundError(f"GRIB weather file does not exist: {grib_path}")

    weather, metadata = _read_latest_weather(grib_path)
    arrays = calculate_weather_index(weather)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            suffix=".npz",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                **arrays,
                valid_time_utc=np.asarray(metadata["valid_time_utc"]),
                reference_time_utc=np.asarray(metadata["reference_time_utc"]),
                data_type=np.asarray(metadata["data_type"]),
                is_forecast=np.asarray(metadata["is_forecast"]),
                forecast_lead_hours=np.asarray(
                    metadata["forecast_lead_hours"], dtype=np.int64
                ),
                rows=np.asarray(metadata["rows"], dtype=np.int64),
                columns=np.asarray(metadata["columns"], dtype=np.int64),
                source_path=np.asarray(str(grib_path)),
                source_mtime_ns=np.asarray(grib_path.stat().st_mtime_ns),
                source_size=np.asarray(grib_path.stat().st_size),
                formula_version=np.asarray("2"),
            )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return metadata


def _load_weather_cache(
    source_path: Path, cache_path: Path
) -> dict[str, Any]:
    global _LOADED_CACHE_KEY, _LOADED_GRID

    with _CACHE_LOCK:
        if not _cache_is_current(cache_path, source_path):
            build_weather_cache(source_path, cache_path)

        key = (
            str(cache_path),
            cache_path.stat().st_mtime_ns,
            source_path.stat().st_mtime_ns,
        )
        if _LOADED_CACHE_KEY != key:
            with np.load(cache_path, allow_pickle=False) as cache:
                _LOADED_GRID = {name: cache[name] for name in cache.files}
            _LOADED_CACHE_KEY = key
        if _LOADED_GRID is None:
            raise RuntimeError("The historical weather cache could not be loaded.")
        return _LOADED_GRID


def query_historical_weather(
    west: float,
    south: float,
    east: float,
    north: float,
    *,
    limit: int = 1_500,
    source_path: str | Path | None = None,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
) -> dict[str, Any]:
    if not -180 <= west <= 180 or not -180 <= east <= 180:
        raise ValueError("west and east must be between -180 and 180")
    if not -90 <= south <= 90 or not -90 <= north <= 90 or south > north:
        raise ValueError("south and north must be valid latitudes with south <= north")
    if not 1 <= limit <= MAX_RISK_FEATURES:
        raise ValueError(f"limit must be between 1 and {MAX_RISK_FEATURES}")

    grib_path = (
        Path(source_path).expanduser().resolve()
        if source_path is not None
        else find_grib_file()
    )
    archive_path = Path(cache_path).expanduser().resolve()
    if not grib_path.is_file():
        raise FileNotFoundError(f"GRIB weather file does not exist: {grib_path}")
    grid = _load_weather_cache(grib_path, archive_path)

    score = grid["score"]
    row_centers = 90 - np.arange(score.shape[0]) * GRID_SPACING_DEGREES
    column_centers = -180 + np.arange(score.shape[1]) * GRID_SPACING_DEGREES
    half_cell = GRID_SPACING_DEGREES / 2
    row_mask = (
        (row_centers + half_cell >= south)
        & (row_centers - half_cell <= north)
    )
    if west <= east:
        column_mask = (
            (column_centers + half_cell >= west)
            & (column_centers - half_cell <= east)
        )
        column_mask |= (
            (column_centers == -180)
            & (east >= 180 - half_cell)
            & (west <= 180)
        )
    else:
        column_mask = (
            (column_centers >= west - half_cell)
            | (column_centers <= east + half_cell)
        )

    visible = (
        np.isfinite(score)
        & (score >= 25)
        & row_mask[:, None]
        & column_mask[None, :]
    )
    candidate_ids = np.flatnonzero(visible)
    flat_scores = score.ravel()
    if candidate_ids.size > limit:
        candidate_scores = flat_scores[candidate_ids]
        selected = np.argpartition(candidate_scores, -limit)[-limit:]
        candidate_ids = candidate_ids[selected]
    candidate_ids = candidate_ids[
        np.argsort(flat_scores[candidate_ids])[::-1]
    ]

    rows, columns = np.unravel_index(candidate_ids, score.shape)
    features = []
    for row, column in zip(rows.tolist(), columns.tolist()):
        latitude = float(row_centers[row])
        longitude = float(column_centers[column])
        west_edge = max(-180.0, longitude - GRID_SPACING_DEGREES / 2)
        east_edge = min(180.0, longitude + GRID_SPACING_DEGREES / 2)
        south_edge = max(-90.0, latitude - GRID_SPACING_DEGREES / 2)
        north_edge = min(90.0, latitude + GRID_SPACING_DEGREES / 2)
        cell_score = float(score[row, column])
        if cell_score < 25:
            category = "low"
        elif cell_score < 50:
            category = "moderate"
        elif cell_score < 75:
            category = "high"
        else:
            category = "very_high"

        if column == 0:
            cell_geometry = {
                "type": "MultiPolygon",
                "coordinates": [
                    [
                        [
                            [west_edge, south_edge],
                            [east_edge, south_edge],
                            [east_edge, north_edge],
                            [west_edge, north_edge],
                            [west_edge, south_edge],
                        ]
                    ],
                    [
                        [
                            [180 - GRID_SPACING_DEGREES / 2, south_edge],
                            [180.0, south_edge],
                            [180.0, north_edge],
                            [180 - GRID_SPACING_DEGREES / 2, north_edge],
                            [180 - GRID_SPACING_DEGREES / 2, south_edge],
                        ]
                    ],
                ],
            }
        else:
            cell_geometry = {
                "type": "Polygon",
                "coordinates": [
                    [
                        [west_edge, south_edge],
                        [east_edge, south_edge],
                        [east_edge, north_edge],
                        [west_edge, north_edge],
                        [west_edge, south_edge],
                    ]
                ],
            }

        features.append(
            {
                "type": "Feature",
                "geometry": cell_geometry,
                "properties": {
                    "score": round(cell_score, 1),
                    "category": category,
                    "temperature_c": round(
                        float(grid["temperature_c"][row, column]), 1
                    ),
                    "relative_humidity_pct": round(
                        float(grid["relative_humidity_pct"][row, column]), 1
                    ),
                    "wind_speed_ms": round(
                        float(grid["wind_speed_ms"][row, column]), 1
                    ),
                    "last_hour_precipitation_mm": round(
                        float(grid["precipitation_mm"][row, column]), 2
                    ),
                },
            }
        )

    is_forecast = bool(grid["is_forecast"].item())
    return {
        "type": "FeatureCollection",
        "valid_time_utc": str(grid["valid_time_utc"].item()),
        "reference_time_utc": str(grid["reference_time_utc"].item()),
        "data_type": str(grid["data_type"].item()),
        "is_forecast": is_forecast,
        "forecast_lead_hours": int(grid["forecast_lead_hours"].item()),
        "status_label": (
            "Forecast weather screen"
            if is_forecast
            else "Historical analysis (not a forecast)"
        ),
        "source_file": grib_path.name,
        "score_label": "Experimental weather screening index (0-100)",
        "disclaimer": (
            (
                "Experimental forecast-weather screen, not an ignition "
                "probability or validated fire-danger rating. It does not "
                "include fuel moisture, vegetation, terrain, or ignition sources."
            )
            if is_forecast
            else (
                "Retrospective weather-only screening index, not a forecast, "
                "ignition probability, or validated fire-danger rating. It does "
                "not include fuel moisture, vegetation, terrain, or ignition sources."
            )
        ),
        "features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the retrospective fire-weather screening grid from a GRIB file."
    )
    parser.add_argument("--input", type=Path, help="GRIB input; defaults to the unique project GRIB file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help=f"Compressed weather-grid cache (default: {DEFAULT_CACHE_PATH})",
    )
    args = parser.parse_args()
    metadata = build_weather_cache(args.input, args.output)
    print(
        f"Built retrospective weather index for {metadata['valid_time_utc']} "
        f"from {args.input or find_grib_file()}"
    )


if __name__ == "__main__":
    main()
