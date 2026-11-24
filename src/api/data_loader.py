from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import IO, Iterable, Iterator

import geopandas as gpd
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "fire_nrt_SV-C2_839609.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "active_fires.geojson"
CSV_CHUNK_SIZE = 100_000
MAX_MAP_FEATURES = 5_000

FIELD_ALIASES = {
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "long"),
    "brightness_temperature": (
        "brightness_temperature",
        "brightness",
        "bright_ti4",
        "bright_t31",
    ),
    "acquisition_date": ("acquisition_date", "acq_date", "date"),
}


def _resolve_fields(columns: Iterable[object]) -> dict[str, str]:
    available = {str(column).strip().lower(): str(column) for column in columns}
    resolved: dict[str, str] = {}
    for field, aliases in FIELD_ALIASES.items():
        match = next((available[alias] for alias in aliases if alias in available), None)
        if match is not None:
            resolved[field] = match
        elif field not in ("latitude", "longitude"):
            choices = ", ".join(aliases)
            raise ValueError(f"Input data is missing {field}; expected one of: {choices}")

    return resolved


def _normalise_rows(
    frame: pd.DataFrame,
    fields: dict[str, str],
    geometry: gpd.GeoSeries | None = None,
) -> gpd.GeoDataFrame:
    if geometry is None:
        latitude = pd.to_numeric(frame[fields["latitude"]], errors="coerce")
        longitude = pd.to_numeric(frame[fields["longitude"]], errors="coerce")
    else:
        latitude = geometry.y
        longitude = geometry.x

    brightness = pd.to_numeric(
        frame[fields["brightness_temperature"]], errors="coerce"
    )
    dates = pd.to_datetime(
        frame[fields["acquisition_date"]], errors="coerce", utc=True
    ).dt.strftime("%Y-%m-%d")
    valid = (
        latitude.between(-90, 90)
        & longitude.between(-180, 180)
        & brightness.abs().lt(float("inf"))
        & dates.notna()
    )

    rows = pd.DataFrame(
        {
            "latitude": latitude,
            "longitude": longitude,
            "brightness_temperature": brightness,
            "acquisition_date": dates,
        },
        index=frame.index,
    ).loc[valid]

    if geometry is None:
        points = gpd.points_from_xy(rows["longitude"], rows["latitude"], crs="EPSG:4326")
    else:
        points = geometry.loc[valid]

    return gpd.GeoDataFrame(rows, geometry=points, crs="EPSG:4326").reset_index(
        drop=True
    )


def _write_features(
    geo_data: gpd.GeoDataFrame, output: IO[str], first_feature: bool
) -> tuple[bool, int]:
    count = 0
    for feature in geo_data.iterfeatures(na="drop", drop_id=True):
        if not first_feature:
            output.write(",")
        output.write(json.dumps(feature, separators=(",", ":"), allow_nan=False))
        first_feature = False
        count += 1
    return first_feature, count


def _iter_valid_rows(input_path: Path, chunk_size: int) -> Iterator[gpd.GeoDataFrame]:
    extension = input_path.suffix.lower()
    if extension == ".csv":
        columns = pd.read_csv(input_path, nrows=0).columns
        fields = _resolve_fields(columns)
        if "latitude" not in fields or "longitude" not in fields:
            raise ValueError("CSV input must contain latitude and longitude columns")

        for chunk in pd.read_csv(
            input_path,
            usecols=list(fields.values()),
            chunksize=chunk_size,
        ):
            yield _normalise_rows(chunk, fields)
        return

    if extension == ".shp":
        source = gpd.read_file(input_path)
        if source.crs is None:
            raise ValueError(f"Shapefile has no coordinate reference system: {input_path}")

        fields = _resolve_fields(source.columns)
        geographic = source.to_crs("EPSG:4326")
        is_point = (
            geographic.geometry.notna()
            & ~geographic.geometry.is_empty
            & geographic.geometry.geom_type.eq("Point")
        )
        point_rows = geographic.loc[is_point]
        yield _normalise_rows(point_rows, fields, point_rows.geometry)
        return

    raise ValueError("Input must be a FIRMS CSV file or Shapefile (.shp)")


def _write_geojson(input_path: Path, output: IO[str], chunk_size: int) -> int:
    count = 0
    first_feature = True
    for rows in _iter_valid_rows(input_path, chunk_size):
        first_feature, written = _write_features(rows, output, first_feature)
        count += written
    return count


def get_active_fires_in_bounds(
    input_path: str | Path,
    west: float,
    south: float,
    east: float,
    north: float,
    *,
    limit: int = MAX_MAP_FEATURES,
    chunk_size: int = CSV_CHUNK_SIZE,
) -> gpd.GeoDataFrame:
    """Return up to the hottest valid hotspots inside a WGS84 map viewport."""
    source_path = Path(input_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"FIRMS input file does not exist: {source_path}")
    if not -180 <= west <= 180 or not -180 <= east <= 180:
        raise ValueError("west and east must be between -180 and 180")
    if not -90 <= south <= 90 or not -90 <= north <= 90 or south > north:
        raise ValueError("south and north must be valid latitudes with south <= north")
    if not 1 <= limit <= MAX_MAP_FEATURES:
        raise ValueError(f"limit must be between 1 and {MAX_MAP_FEATURES}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    top: gpd.GeoDataFrame | None = None
    for rows in _iter_valid_rows(source_path, chunk_size):
        if west <= east:
            in_longitude = rows["longitude"].between(west, east)
        else:
            in_longitude = (rows["longitude"] >= west) | (rows["longitude"] <= east)
        visible = rows.loc[
            in_longitude & rows["latitude"].between(south, north)
        ]
        if visible.empty:
            continue

        candidates = visible if top is None else pd.concat([top, visible], ignore_index=True)
        candidates = gpd.GeoDataFrame(
            candidates, geometry="geometry", crs="EPSG:4326"
        )
        top = (
            candidates.sort_values("brightness_temperature", ascending=False)
            .head(limit)
            .reset_index(drop=True)
        )

    if top is not None:
        return top
    return gpd.GeoDataFrame(
        columns=[
            "latitude",
            "longitude",
            "brightness_temperature",
            "acquisition_date",
        ],
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )


def get_active_fires_summary(
    input_path: str | Path, *, chunk_size: int = CSV_CHUNK_SIZE
) -> dict[str, int | float | None]:
    """Count valid hotspots and find their highest brightness temperature."""
    source_path = Path(input_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"FIRMS input file does not exist: {source_path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    total = 0
    highest: float | None = None
    for rows in _iter_valid_rows(source_path, chunk_size):
        total += len(rows)
        if not rows.empty:
            chunk_highest = float(rows["brightness_temperature"].max())
            highest = chunk_highest if highest is None else max(highest, chunk_highest)

    return {
        "total_active_fires": total,
        "highest_brightness_temperature": highest,
    }


def convert_to_geojson(
    input_path: str | Path,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    chunk_size: int = CSV_CHUNK_SIZE,
) -> int:
    """Convert FIRMS CSV or point Shapefile data to a filtered GeoJSON file."""
    source_path = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"FIRMS input file does not exist: {source_path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    extension = source_path.suffix.lower()
    if extension not in {".csv", ".shp"}:
        raise ValueError("Input must be a FIRMS CSV file or Shapefile (.shp)")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            output.write('{"type":"FeatureCollection","features":[')
            count = _write_geojson(source_path, output, chunk_size)
            output.write("]}")

        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a NASA FIRMS CSV or Shapefile into filtered GeoJSON."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"CSV or .shp input (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"GeoJSON output (default: {DEFAULT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    count = convert_to_geojson(args.input, args.output)
    print(f"Wrote {count:,} valid fire hotspots to {args.output}")


if __name__ == "__main__":
    main()
