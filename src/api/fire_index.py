from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import Any

from src.api.data_loader import (
    DEFAULT_INPUT_PATH,
    PROJECT_ROOT,
    _iter_valid_rows,
)

DEFAULT_INDEX_PATH = PROJECT_ROOT / "data" / "active_fires.sqlite"
_INDEX_LOCK = Lock()
_SCHEMA_VERSION = "1"
_COORDINATE_PADDING = 0.00001


def _is_current(index_path: Path, source_path: Path) -> bool:
    if not index_path.is_file():
        return False
    try:
        with closing(sqlite3.connect(index_path)) as connection:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    except sqlite3.Error:
        return False

    return (
        metadata.get("schema_version") == _SCHEMA_VERSION
        and metadata.get("source_path") == str(source_path)
        and metadata.get("source_mtime_ns") == str(source_path.stat().st_mtime_ns)
        and metadata.get("source_size") == str(source_path.stat().st_size)
    )


def _build_index(source_path: Path, index_path: Path, chunk_size: int) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=index_path.parent, suffix=".sqlite.tmp", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        with closing(sqlite3.connect(temporary_path)) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute(
                "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                """
                CREATE TABLE fires (
                    id INTEGER PRIMARY KEY,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    brightness_temperature REAL NOT NULL,
                    acquisition_date TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE fire_bounds USING rtree(
                    id, min_longitude, max_longitude, min_latitude, max_latitude
                )
                """
            )

            next_id = 1
            for rows in _iter_valid_rows(source_path, chunk_size):
                records: list[tuple[int, float, float, float, str]] = []
                bounds: list[tuple[int, float, float, float, float]] = []
                for latitude, longitude, brightness, date in rows[
                    [
                        "latitude",
                        "longitude",
                        "brightness_temperature",
                        "acquisition_date",
                    ]
                ].itertuples(index=False, name=None):
                    record_id = next_id
                    next_id += 1
                    latitude = float(latitude)
                    longitude = float(longitude)
                    records.append(
                        (record_id, latitude, longitude, float(brightness), str(date))
                    )
                    bounds.append(
                        (
                            record_id,
                            longitude - _COORDINATE_PADDING,
                            longitude + _COORDINATE_PADDING,
                            latitude - _COORDINATE_PADDING,
                            latitude + _COORDINATE_PADDING,
                        )
                    )

                connection.executemany(
                    """
                    INSERT INTO fires (
                        id, latitude, longitude, brightness_temperature, acquisition_date
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    records,
                )
                connection.executemany(
                    "INSERT INTO fire_bounds VALUES (?, ?, ?, ?, ?)", bounds
                )

            connection.execute(
                """
                CREATE INDEX fires_by_brightness
                ON fires (brightness_temperature DESC)
                """
            )
            connection.executemany(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                [
                    ("schema_version", _SCHEMA_VERSION),
                    ("source_path", str(source_path)),
                    ("source_mtime_ns", str(source_path.stat().st_mtime_ns)),
                    ("source_size", str(source_path.stat().st_size)),
                ],
            )
            connection.commit()

        os.replace(temporary_path, index_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def ensure_index(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    *,
    chunk_size: int = 100_000,
) -> Path:
    source_path = Path(input_path).expanduser().resolve()
    destination = Path(index_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"FIRMS input file does not exist: {source_path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    with _INDEX_LOCK:
        if not _is_current(destination, source_path):
            _build_index(source_path, destination, chunk_size)
    return destination


def read_summary(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, int | float | None]:
    path = ensure_index(input_path, index_path)
    with closing(sqlite3.connect(path)) as connection:
        total, highest = connection.execute(
            "SELECT COUNT(*), MAX(brightness_temperature) FROM fires"
        ).fetchone()
    return {
        "total_active_fires": int(total),
        "highest_brightness_temperature": (
            float(highest) if highest is not None else None
        ),
    }


def query_viewport(
    west: float,
    south: float,
    east: float,
    north: float,
    *,
    limit: int = 1_500,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, Any]:
    if not -180 <= west <= 180 or not -180 <= east <= 180:
        raise ValueError("west and east must be between -180 and 180")
    if not -90 <= south <= 90 or not -90 <= north <= 90 or south > north:
        raise ValueError("south and north must be valid latitudes with south <= north")
    if not 1 <= limit <= 5_000:
        raise ValueError("limit must be between 1 and 5000")

    path = ensure_index(input_path, index_path)
    conditions = [
        "bounds.max_latitude >= ?",
        "bounds.min_latitude <= ?",
        "fires.latitude BETWEEN ? AND ?",
    ]
    parameters: list[float | int] = [south, north, south, north]
    if west > east:
        conditions.extend(
            [
                "("
                "(bounds.max_longitude >= ? AND bounds.min_longitude <= ?) "
                "OR (bounds.max_longitude >= ? AND bounds.min_longitude <= ?)"
                ")",
                "(fires.longitude >= ? OR fires.longitude <= ?)",
            ]
        )
        parameters.extend((west, 180, -180, east, west, east))
    else:
        conditions.extend(
            [
                "bounds.max_longitude >= ?",
                "bounds.min_longitude <= ?",
                "fires.longitude BETWEEN ? AND ?",
            ]
        )
        parameters.extend((west, east, west, east))
    parameters.append(limit)

    query = f"""
        SELECT fires.latitude, fires.longitude,
               fires.brightness_temperature, fires.acquisition_date
        FROM fires INDEXED BY fires_by_brightness
        JOIN fire_bounds AS bounds ON fires.id = bounds.id
        WHERE {" AND ".join(conditions)}
        ORDER BY fires.brightness_temperature DESC
        LIMIT ?
    """

    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(query, parameters).fetchall()

    features = []
    for latitude, longitude, brightness, acquisition_date in rows:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [longitude, latitude],
                },
                "properties": {
                    "latitude": latitude,
                    "longitude": longitude,
                    "brightness_temperature": brightness,
                    "acquisition_date": acquisition_date,
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}
