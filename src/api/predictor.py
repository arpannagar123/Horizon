"""Predictor module — intermediate RandomForest models.

Rainfall regression and rain-chance classification artifacts are trained from
global ERA5 history by ``train_models.py``. WeatherAPI supplies live forecast
conditions at prediction time; its rainfall amounts and chance are not model
outputs. Fire-danger models retain their existing training path.
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR    = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RAIN_MODEL_PATH = MODEL_DIR / "rainfall_model.joblib"
RAIN_CHANCE_MODEL_PATH = MODEL_DIR / "rainfall_chance_model.joblib"
FIRE_MODEL_PATH = MODEL_DIR / "fire_danger_model.joblib"

# Features used when training the RandomForest models in this module.
FEATURE_COLS = ["2t", "2d", "10u", "10v", "tp", "wind_speed",
                "fire_count", "avg_frp", "max_brightness"]

# Persisted stacking models were trained on a richer weather-derived set.
RAIN_MODEL_FEATURES = [
    "temp_c", "temp_max_c", "temp_min_c", "humidity", "wind_kph",
    "wind_speed", "temp_dew_diff", "wind_fire_idx", "latitude",
    "longitude_sin", "longitude_cos", "day_of_year_sin", "day_of_year_cos",
]
RAIN_CHANCE_MODEL_FEATURES = [
    feature for feature in RAIN_MODEL_FEATURES if feature != "rain_chance"
]
FIRE_MODEL_FEATURES = [
    "temp_k", "dew_point", "wind_u", "wind_v", "wind_speed", "wind_kph",
    "precip_mm", "rain_chance", "uv_index", "fire_count", "avg_frp",
    "max_brightness", "temp_c", "humidity", "temp_dew_diff", "wind_fire_idx",
    "nesterov_idx",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _col(df: pd.DataFrame, names: list[str], default: float = 0.0) -> pd.Series:
    """Return the first matching column, otherwise a constant series."""
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def _dew_point_c(temp_c: pd.Series, humidity: pd.Series) -> pd.Series:
    """Magnus approximation of dew point (°C)."""
    rh = humidity.clip(lower=1.0, upper=99.9)
    a, b = 17.27, 237.7
    gamma = (a * temp_c) / (b + temp_c) + np.log(rh / 100.0)
    return (b * gamma) / (a - gamma)


def _build_inference_features(forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize live forecast / training rows into the columns saved models expect."""
    df = forecast_df.copy()
    temp_c = _col(df, ["temp_c", "avg_temp_c"])
    temp_max_c = _col(df, ["max_temp_c", "temperature_2m_max"], default=0.0)
    temp_min_c = _col(df, ["min_temp_c", "temperature_2m_min"], default=0.0)
    if temp_max_c.eq(0).all():
        temp_max_c = temp_c
    if temp_min_c.eq(0).all():
        temp_min_c = temp_c
    if "2t" in df.columns and temp_c.eq(0).all():
        temp_c = pd.to_numeric(df["2t"], errors="coerce").fillna(293.15) - 273.15
    humidity = _col(df, ["humidity", "humidity_pct", "2d"], default=50.0)
    wind_kph = _col(df, ["wind_kph", "max_wind_kph"], default=15.0)
    precip_mm = _col(df, ["precip_mm", "tp"])
    rain_chance = _col(df, ["rain_chance", "rain_chance_pct"])
    uv_index = _col(df, ["uv_index", "uv"], default=5.0)
    fire_count = _col(df, ["fire_count"])
    avg_frp = _col(df, ["avg_frp"])
    max_brightness = _col(df, ["max_brightness"])
    latitude = _col(df, ["latitude", "lat"])
    longitude = _col(df, ["longitude", "lon"])
    if "date" in df.columns:
        day_of_year = pd.to_datetime(df["date"], errors="coerce").dt.dayofyear
        day_of_year = day_of_year.fillna(1).astype(float)
    else:
        day_of_year = pd.Series(1.0, index=df.index)

    wind_ms = wind_kph / 3.6
    dew_point = _dew_point_c(temp_c, humidity)
    out = pd.DataFrame({
        "temp_c": temp_c,
        "temp_max_c": temp_max_c,
        "temp_min_c": temp_min_c,
        "temp_k": temp_c + 273.15,
        "humidity": humidity,
        "dew_point": dew_point,
        "temp_dew_diff": temp_c - dew_point,
        "wind_kph": wind_kph,
        "wind_speed": wind_ms,
        "wind_u": wind_ms * 0.7071,
        "wind_v": wind_ms * 0.7071,
        "precip_mm": precip_mm,
        "tp": precip_mm,
        "rain_chance": rain_chance,
        "uv_index": uv_index,
        "fire_count": fire_count,
        "avg_frp": avg_frp,
        "max_brightness": max_brightness,
        "wind_fire_idx": wind_kph * ((100.0 - humidity).clip(lower=0.0) / 100.0),
        "latitude": latitude,
        "longitude_sin": np.sin(np.deg2rad(longitude)),
        "longitude_cos": np.cos(np.deg2rad(longitude)),
        "day_of_year_sin": np.sin(2.0 * np.pi * day_of_year / 365.25),
        "day_of_year_cos": np.cos(2.0 * np.pi * day_of_year / 365.25),
        "nesterov_idx": np.maximum(0.0, temp_c * (temp_c - dew_point)) * np.where(precip_mm >= 3.0, 0.0, 1.0),
        "2t": temp_c + 273.15,
        "2d": humidity,
        "10u": wind_ms * 0.7071,
        "10v": wind_ms * 0.7071,
    }, index=df.index)
    return out


def _features_for_model(model, forecast_df: pd.DataFrame) -> pd.DataFrame:
    """Select columns in the exact order the loaded estimator was trained with."""
    engineered = _build_inference_features(forecast_df)
    names_in = getattr(model, "feature_names_in_", None)
    expected = list(names_in) if names_in is not None else []
    if not expected:
        expected = [c for c in FEATURE_COLS if c in engineered.columns] or FEATURE_COLS
    for col in expected:
        if col not in engineered.columns:
            engineered[col] = 0.0
    return engineered[expected]


def _ensure_feature_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing training feature columns as zeros."""
    df = df.copy()
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    if "wind_speed" not in df.columns or df["wind_speed"].isna().all():
        if "10u" in df.columns and "10v" in df.columns:
            df["wind_speed"] = np.sqrt(df["10u"] ** 2 + df["10v"] ** 2)
        else:
            df["wind_speed"] = 0.0
    return df


def _train_rainfall_model(df: pd.DataFrame) -> RandomForestRegressor:
    df = _ensure_feature_cols(df)
    X = df[FEATURE_COLS]
    y = df["tp"]   # actual daily rainfall (mm)
    if len(X) < 10:
        raise RuntimeError(f"Too few training samples ({len(X)}). Need ≥10.")
    test_sz = 0.15 if len(X) >= 50 else 0.1
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=test_sz, random_state=42)
    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    mae = mean_absolute_error(y_val, model.predict(X_val))
    print(f"  [Rainfall model]    MAE = {mae:.2f} mm   (val n={len(y_val)})")
    return model


def _train_fire_danger_model(df: pd.DataFrame) -> RandomForestClassifier:
    df = _ensure_feature_cols(df)
    X = df[FEATURE_COLS]
    risk_map = {"low": 0, "moderate": 1, "high": 2, "extreme": 3}
    y = df["risk_level"].map(risk_map).fillna(0).astype(int)
    if len(X) < 10:
        raise RuntimeError(f"Too few training samples ({len(X)}). Need ≥10.")
    test_sz = 0.15 if len(X) >= 50 else 0.1
    can_stratify = all(c >= 2 for c in y.value_counts())
    if can_stratify:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=test_sz, random_state=42, stratify=y)
    else:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=test_sz, random_state=42)
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_val, model.predict(X_val))
    print(f"  [Fire-danger model] Accuracy = {acc:.2%}   (val n={len(y_val)})")
    print(f"  [Fire-danger model] Class distribution: {df['risk_level'].value_counts().to_dict()}")
    return model


def _train_rain_chance_model(df: pd.DataFrame) -> RandomForestClassifier:
    """Train probability of measurable rain from historical observed rain labels."""
    df = _ensure_feature_cols(df)
    features = [feature for feature in FEATURE_COLS if feature != "tp"]
    usable = pd.to_numeric(df["tp"], errors="coerce").notna()
    X = df.loc[usable, features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = (pd.to_numeric(df.loc[usable, "tp"], errors="coerce") >= 0.1).astype(int)
    if len(X) < 30 or y.nunique() < 2:
        raise RuntimeError("Rain-chance training needs at least 30 rows and both wet and dry days.")

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=8,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def train_and_save_models() -> tuple[RandomForestRegressor, RandomForestClassifier]:
    """Fetch 30-day historical data and train + save both models."""
    from src.api.historical_fetcher import build_training_dataframe
    print("\n>>> Building training dataset from WeatherAPI + NASA FIRMS...")
    df = build_training_dataframe(weather_days=30)
    print("\n>>> Training models...")
    rain_model = _train_rainfall_model(df)
    fire_model = _train_fire_danger_model(df)
    rain_chance_model = _train_rain_chance_model(df)
    joblib.dump(rain_model, RAIN_MODEL_PATH)
    joblib.dump(fire_model, FIRE_MODEL_PATH)
    joblib.dump(rain_chance_model, RAIN_CHANCE_MODEL_PATH)
    _load_saved_models.cache_clear()
    _load_saved_rain_chance_model.cache_clear()
    print(f"\n>>> Models saved to {MODEL_DIR}")
    return rain_model, fire_model


@lru_cache(maxsize=1)
def _load_saved_models():
    """Load persisted models without triggering a slow retrain."""
    if RAIN_MODEL_PATH.is_file() and FIRE_MODEL_PATH.is_file():
        return joblib.load(RAIN_MODEL_PATH), joblib.load(FIRE_MODEL_PATH)
    return None, None


def get_models() -> tuple[RandomForestRegressor, RandomForestClassifier]:
    """Return cached models, training if not yet available."""
    loaded = _load_saved_models()
    if loaded[0] is not None and loaded[1] is not None:
        return loaded
    return train_and_save_models()


def predict_rainfall(forecast_df: pd.DataFrame) -> list[float]:
    """Predict daily rainfall (mm) for each row in forecast_df."""
    rain_model, _ = _load_saved_models()
    if rain_model is None:
        raise FileNotFoundError(f"Rainfall model not found at {RAIN_MODEL_PATH}")
    X = _features_for_model(rain_model, forecast_df)
    preds = rain_model.predict(X)
    return [round(max(0.0, float(p)), 1) for p in preds]


def predict_rainfall_chance(forecast_df: pd.DataFrame) -> list[float]:
    """Return model-estimated chance (%) of at least 0.1 mm daily rain."""
    model = _load_saved_rain_chance_model()
    engineered = _build_inference_features(forecast_df)
    expected = list(getattr(model, "feature_names_in_", RAIN_CHANCE_MODEL_FEATURES))
    for column in expected:
        if column not in engineered:
            engineered[column] = 0.0
    # Never pass WeatherAPI's rain_chance value into the probability model.
    X = engineered[expected].drop(columns=["rain_chance"], errors="ignore")
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("Rain-chance model has no measurable-rain class.")
    probabilities = model.predict_proba(X)[:, classes.index(1)]
    return [round(min(100.0, max(0.0, float(probability) * 100.0)), 1) for probability in probabilities]


@lru_cache(maxsize=1)
def _load_saved_rain_chance_model():
    """Load the trained rain-probability estimator once per server process."""
    if not RAIN_CHANCE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Rain-chance model not found at {RAIN_CHANCE_MODEL_PATH}")
    return joblib.load(RAIN_CHANCE_MODEL_PATH)


def predict_fire_danger(forecast_df: pd.DataFrame) -> list[str]:
    """Predict fire-danger tier for each row in forecast_df."""
    _, fire_model = _load_saved_models()
    if fire_model is None:
        raise FileNotFoundError(f"Fire-danger model not found at {FIRE_MODEL_PATH}")
    X = _features_for_model(fire_model, forecast_df)
    inv_map = {0: "low", 1: "moderate", 2: "high", 3: "extreme"}
    classes = list(getattr(fire_model, "classes_", []))
    if hasattr(fire_model, "predict_proba") and len(classes) == 2:
        proba = fire_model.predict_proba(X)
        # Binary models score "elevated risk"; map probability onto 4 advisory tiers.
        risk_idx = 1 if len(classes) > 1 else 0
        scores = proba[:, risk_idx]
        tiers = []
        for score in scores:
            if score < 0.25:
                tiers.append("low")
            elif score < 0.50:
                tiers.append("moderate")
            elif score < 0.75:
                tiers.append("high")
            else:
                tiers.append("extreme")
        return tiers
    pred_int = fire_model.predict(X)
    return [inv_map.get(int(i), "low") for i in pred_int]

# End of predictor.py
