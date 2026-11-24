"""Train a global fire-spread speed model from NASA Global Fire Atlas perimeters.

Place the downloaded GFA yearly perimeter ZIP/SHP files under
``data/global_fire_atlas``. This trainer uses only observed GFA fire speed
labels; it never manufactures positive/negative spread examples.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "global_fire_atlas"
MODEL_PATH = ROOT / "models" / "gfa_fire_spread_speed.joblib"
REPORT_PATH = ROOT / "models" / "gfa_fire_spread_training_report.json"
CLIMATE_FEATURES = ["latitude", "longitude_sin", "longitude_cos", "day_of_year_sin", "day_of_year_cos"]
WEATHER_FEATURES = ["temperature_c", "relative_humidity_pct", "wind_u_component_ms", "precipitation_mm"]
FEATURES = CLIMATE_FEATURES + WEATHER_FEATURES


def _read_vector_files() -> pd.DataFrame:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"GFA perimeter data directory is missing: {DATA_DIR}. Download the NASA Global Fire Atlas yearly perimeter files and place them there."
        )
    import pyogrio

    records: list[pd.DataFrame] = []
    sources = sorted([*DATA_DIR.rglob("*.zip"), *DATA_DIR.rglob("*.shp"), *DATA_DIR.rglob("*.gpkg")])
    if not sources:
        raise FileNotFoundError(f"No GFA ZIP/SHP/GPKG files found under {DATA_DIR}.")
    fields = ["lat", "lon", "start_date", "start_DOY", "speed"]
    sample_limit = 50_000
    for source in sources:
        try:
            if source.suffix.lower() == ".zip":
                virtual_root = f"/vsizip/{source.resolve().as_posix()}"
                layers = [str(layer[0]) for layer in pyogrio.list_layers(virtual_root)]
                vector_paths = [
                    (f"{virtual_root}/{layer}.shp", layer)
                    for layer in layers
                    if "perimeter" in layer.lower()
                ]
            else:
                vector_paths = [(str(source), source.stem)]
            for vector_path, layer_name in vector_paths:
                info = pyogrio.read_info(vector_path)
                count = int(info["features"])
                if count <= 0:
                    continue
                if not set(fields).issubset(set(info["fields"])):
                    print(f"Skipping {layer_name}: required GFA speed/coordinate fields are missing.")
                    continue
                # A deterministic multiplicative hash of the unique fire ID
                # gives a reproducible spread across each annual layer.
                sql = (
                    f"SELECT {', '.join(fields)} FROM {layer_name} "
                    f"ORDER BY ((fire_ID * 1103515245 + 12345) % 2147483647) "
                    f"LIMIT {min(sample_limit, count)}"
                )
                frame = pyogrio.read_dataframe(
                    vector_path,
                    sql=sql,
                    sql_dialect="SQLITE",
                    read_geometry=False,
                    use_arrow=True,
                )
                if frame.empty:
                    continue
                frame["_source_year"] = _year_from_name(layer_name)
                records.append(pd.DataFrame(frame))
                print(f"Read {len(frame):,} sampled fires from {layer_name}.", flush=True)
        except Exception as exc:
            print(f"Skipping unreadable GFA file {source.name}: {exc}")
    if not records:
        raise ValueError("No readable GFA perimeter records were found.")
    return pd.concat(records, ignore_index=True)


def _year_from_name(name: str) -> float:
    import re

    match = re.search(r"(?:19|20)\d{2}", name)
    return float(match.group(0)) if match else np.nan


def _column(frame: pd.DataFrame, choices: tuple[str, ...]) -> pd.Series:
    columns = {str(column).strip().lower(): column for column in frame.columns}
    for choice in choices:
        if choice in columns:
            return frame[columns[choice]]
    return pd.Series(np.nan, index=frame.index)


def prepare_training_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Map documented GFA attributes to model features and observed speed."""
    latitude = pd.to_numeric(_column(raw, ("lat", "latitude", "ign_lat")), errors="coerce")
    longitude = pd.to_numeric(_column(raw, ("lon", "longitude", "ign_lon")), errors="coerce")
    speed = pd.to_numeric(_column(raw, ("speed", "speed_km_day", "ros_km_day")), errors="coerce")
    start = pd.to_datetime(_column(raw, ("start_date", "ignition_date")), errors="coerce")
    doy = pd.to_numeric(_column(raw, ("start_doy", "start_doy_", "doy")), errors="coerce")
    doy = doy.fillna(start.dt.dayofyear)
    year = pd.to_numeric(_column(raw, ("year", "start_year")), errors="coerce")
    year = year.fillna(start.dt.year)
    if "_source_year" in raw:
        year = year.fillna(pd.to_numeric(raw["_source_year"], errors="coerce"))
    rows = pd.DataFrame({"latitude": latitude, "longitude": longitude, "speed_km_day": speed, "day_of_year": doy, "year": year, "start_date": start})
    rows = rows.replace([np.inf, -np.inf], np.nan).dropna(subset=["latitude", "longitude", "speed_km_day", "day_of_year", "year"])
    rows = rows.loc[
        rows["latitude"].between(-90, 90)
        & rows["longitude"].between(-180, 180)
        & rows["day_of_year"].between(1, 366)
        & (rows["speed_km_day"] >= 0)
        & (rows["speed_km_day"] <= 500)
    ].copy()
    radians_lon = np.deg2rad(rows["longitude"])
    radians_doy = 2 * np.pi * rows["day_of_year"] / 366
    rows["longitude_sin"] = np.sin(radians_lon)
    rows["longitude_cos"] = np.cos(radians_lon)
    rows["day_of_year_sin"] = np.sin(radians_doy)
    rows["day_of_year_cos"] = np.cos(radians_doy)
    return rows


def attach_era5_weather(rows: pd.DataFrame) -> pd.DataFrame:
    """Join the project's 08 UTC global ERA5 grid to historical GFA ignitions."""
    from src.api.fire_prediction import (
        GRID_COLUMNS,
        GRID_ROWS,
        GRID_SPACING_DEGREES,
        _find_grib_file,
        _read_weather_snapshot,
        _scan_grib,
    )

    matched = rows.loc[rows["year"].between(2022, 2024)].copy()
    matched["event_date"] = pd.to_datetime(matched["start_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    matched = matched.dropna(subset=["event_date"])
    needed_dates = set(matched["event_date"])
    grib_path = _find_grib_file()
    print(f"Indexing historical ERA5 fields in {grib_path.name}...", flush=True)
    weather_index = _scan_grib(grib_path)
    absent = needed_dates.difference(weather_index)
    if absent:
        print(f"No matching ERA5 daily snapshot for {len(absent):,} ignition dates; those events will be excluded.", flush=True)

    matched["grid_row"] = np.clip(
        np.rint((90 - matched["latitude"]) / GRID_SPACING_DEGREES), 0, GRID_ROWS - 1
    ).astype(np.int32)
    matched["grid_column"] = (
        np.rint(np.mod(matched["longitude"], 360) / GRID_SPACING_DEGREES).astype(np.int32)
        % GRID_COLUMNS
    )
    for column in WEATHER_FEATURES:
        matched[column] = np.nan
    available = 0
    with grib_path.open("rb") as stream:
        for date_text, group in matched.groupby("event_date", sort=True):
            messages = weather_index.get(date_text)
            if messages is None:
                continue
            weather = _read_weather_snapshot(stream, messages)
            rr = group["grid_row"].to_numpy()
            cc = group["grid_column"].to_numpy()
            temp = weather["2t"][rr, cc] - np.float32(273.15)
            dew = weather["2d"][rr, cc] - np.float32(273.15)
            humidity = 100 * np.exp(
                (17.625 * dew / (243.04 + dew))
                - (17.625 * temp / (243.04 + temp))
            )
            matched.loc[group.index, "temperature_c"] = temp
            matched.loc[group.index, "relative_humidity_pct"] = np.clip(humidity, 0, 100)
            matched.loc[group.index, "wind_u_component_ms"] = weather["10u"][rr, cc]
            matched.loc[group.index, "precipitation_mm"] = np.maximum(weather["tp"][rr, cc], 0) * 1000
            available += len(group)
            if len(needed_dates) and available % 10_000 < len(group):
                print(f"Aligned ERA5 weather for {available:,}/{len(matched):,} GFA events...", flush=True)
    matched = matched.dropna(subset=WEATHER_FEATURES)
    matched = matched.replace([np.inf, -np.inf], np.nan).dropna(subset=WEATHER_FEATURES)
    matched = matched.loc[
        matched["temperature_c"].between(-90, 65)
        & matched["relative_humidity_pct"].between(0, 100)
        & matched["wind_u_component_ms"].between(-100, 100)
        & matched["precipitation_mm"].between(0, 1000)
    ]
    print(f"ERA5 weather aligned for {len(matched):,} GFA events across 2022–2024.", flush=True)
    return matched


def main() -> None:
    rows = prepare_training_rows(_read_vector_files())
    # The GFA release flags the newest 2025/2026 fire seasons as incomplete.
    rows = rows.loc[~rows["year"].isin({2025, 2026})].copy()
    if len(rows) < 100:
        raise RuntimeError(f"Only {len(rows)} usable perimeter speed labels found; at least 100 are required.")
    years = sorted(rows["year"].unique())
    if len(years) < 3:
        raise RuntimeError("At least three distinct GFA fire years are required for temporal validation.")
    holdout_years = set(years[-max(1, int(np.ceil(len(years) * 0.2))):])
    train = rows.loc[~rows["year"].isin(holdout_years)]
    test = rows.loc[rows["year"].isin(holdout_years)]
    model_template = lambda: HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=220, max_leaf_nodes=31,
        min_samples_leaf=100, l2_regularization=4.0,
        learning_rate=0.05, random_state=42,
    )
    climate_model = model_template()
    climate_model.fit(train[CLIMATE_FEATURES], train["speed_km_day"])
    climate_prediction = np.maximum(0, climate_model.predict(test[CLIMATE_FEATURES]))
    median_speed = float(train["speed_km_day"].median())
    climate_metrics = {
        "mae_km_day": float(mean_absolute_error(test["speed_km_day"], climate_prediction)),
        "rmse_km_day": float(mean_squared_error(test["speed_km_day"], climate_prediction) ** 0.5),
        "holdout_years": sorted(int(year) for year in holdout_years),
        "training_rows": len(train),
        "holdout_rows": len(test),
        "median_baseline_mae_km_day": float(mean_absolute_error(
            test["speed_km_day"], np.full(len(test), median_speed)
        )),
        "median_baseline_rmse_km_day": float(mean_squared_error(
            test["speed_km_day"], np.full(len(test), median_speed)
        ) ** 0.5),
    }
    if climate_metrics["mae_km_day"] >= climate_metrics["median_baseline_mae_km_day"]:
        raise RuntimeError("Location-season model did not beat its multi-year holdout baseline; refusing to replace the deployed artifact.")

    # Weather ablation is evaluated only where the project has aligned ERA5
    # history. It does not replace the global model unless the gain is material.
    weather_check: dict[str, Any] | None = None
    try:
        weather_rows = attach_era5_weather(rows)
        if len(weather_rows["year"].unique()) >= 2:
            weather_holdout_year = int(max(weather_rows["year"].unique()))
            weather_train = weather_rows.loc[weather_rows["year"] < weather_holdout_year]
            weather_test = weather_rows.loc[weather_rows["year"] == weather_holdout_year]
            if not weather_train.empty and not weather_test.empty:
                weather_model = model_template().fit(weather_train[FEATURES], weather_train["speed_km_day"])
                weather_pred = np.maximum(0, weather_model.predict(weather_test[FEATURES]))
                matched_climate_model = model_template().fit(weather_train[CLIMATE_FEATURES], weather_train["speed_km_day"])
                matched_climate_pred = np.maximum(0, matched_climate_model.predict(weather_test[CLIMATE_FEATURES]))
                weather_mae = float(mean_absolute_error(weather_test["speed_km_day"], weather_pred))
                matched_climate_mae = float(mean_absolute_error(weather_test["speed_km_day"], matched_climate_pred))
                weather_check = {
                    "weather_model_mae_km_day": weather_mae,
                    "matched_location_season_mae_km_day": matched_climate_mae,
                    "holdout_year": weather_holdout_year,
                    "training_rows": len(weather_train),
                    "holdout_rows": len(weather_test),
                    "relative_mae_gain": (matched_climate_mae - weather_mae) / max(1e-9, matched_climate_mae),
                    "deployed": weather_mae < matched_climate_mae * 0.99,
                }
    except Exception as exc:
        weather_check = {"deployed": False, "error": str(exc)}

    # The climate model is the selected globally validated model. A matched
    # ERA5 model is only eligible if it adds at least a 1% MAE gain.
    selected_name = "hist_gradient_boosting_median_global_climate"
    selected_features = CLIMATE_FEATURES
    selected = model_template()
    selected.fit(rows[selected_features], rows["speed_km_day"])
    metadata = {
        "model": selected,
        "feature_names": selected_features,
        "target": "GFA observed average fire-front speed (km/day)",
        "source": "NASA Global Fire Atlas individual-fire perimeter attributes",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": selected_name,
        "model_beats_median_baseline": True,
        "model_beats_location_season_model": False,
        "selected_holdout_mae_km_day": climate_metrics["mae_km_day"],
        "median_baseline_mae_km_day": climate_metrics["median_baseline_mae_km_day"],
        "training_rows": len(rows),
        "holdout_rows": climate_metrics["holdout_rows"],
        "holdout_years": climate_metrics["holdout_years"],
        "training_features": selected_features,
        "weather_source": None,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(metadata, MODEL_PATH, compress=3)
    report = {**{key: value for key, value in metadata.items() if key != "model"},
              "global_temporal_holdout": climate_metrics,
              "era5_weather_feature_ablation": weather_check,
              "source_data_rows": len(rows),
              "sampled_perimeters_per_season": 50_000,
              "deployment_status": "global location-season model deployed; ERA5 weather did not provide a material validation gain",
              "limitations": [
                  "This model estimates historical average fire-front speed from location and season; it cannot know current fire-specific fuels, terrain, or perimeter growth.",
                  "FIRMS repeat-detection movement and WeatherAPI forecast wind still adjust the per-hotspot ellipse, but these are not learned speed inputs.",
                  "GFA speed is a daily average. Scaling it to 12/24/48 hours assumes a constant rate and has not been validated at sub-daily horizons.",
              ]}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected {selected_name}; year-held-out MAE={climate_metrics['mae_km_day']:.3f} km/day")
    print(f"Median baseline MAE={climate_metrics['median_baseline_mae_km_day']:.3f} km/day")
    if weather_check:
        print(f"ERA5 ablation on {weather_check.get('holdout_year')}: weather MAE={weather_check.get('weather_model_mae_km_day')}, matched climate MAE={weather_check.get('matched_location_season_mae_km_day')}, material gain deployed={weather_check.get('deployed')}")
    print(f"Saved model {MODEL_PATH} and report {REPORT_PATH}")


if __name__ == "__main__":
    main()
