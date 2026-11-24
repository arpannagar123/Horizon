"""Fit rainfall models on global ERA5 historical weather data.

The fire spread regressor is already trained and saved in models/; its
supervised targets are not present in the rainfall archive, so this script
checks and retains that artifact instead of overwriting it with synthetic labels.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.predictor import (
    _build_inference_features,
    RAIN_CHANCE_MODEL_PATH,
    RAIN_MODEL_PATH,
)
CACHE_PATH = PROJECT_ROOT / "data" / "global_era5_rainfall_cache.csv.gz"
SPREAD_MODEL_PATH = PROJECT_ROOT / "models" / "fire_spread_model.joblib"
REPORT_PATH = PROJECT_ROOT / "models" / "training_report.json"
FEATURES = [
    "temp_c", "temp_max_c", "temp_min_c", "humidity", "wind_kph",
    "wind_speed", "temp_dew_diff", "wind_fire_idx", "latitude",
    "longitude_sin", "longitude_cos", "day_of_year_sin", "day_of_year_cos",
]


def main() -> None:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(
            f"Global ERA5 training cache not found: {CACHE_PATH}. "
            "Run `python fetch_global_rainfall_data.py` first."
        )

    raw = pd.read_csv(CACHE_PATH)
    required = {
        "date", "location", "latitude", "longitude", "avg_temp_c",
        "max_temp_c", "min_temp_c", "humidity", "max_wind_kph", "precip_mm",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Weather cache is missing columns: {sorted(missing)}")
    raw = raw.dropna(subset=["date", "precip_mm"]).copy()
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date"]).sort_values("date")
    raw["wind_kph"] = raw["max_wind_kph"]
    raw["rain_chance"] = 0.0

    engineered = _build_inference_features(raw)
    X = engineered[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = pd.to_numeric(raw["precip_mm"], errors="coerce").clip(lower=0)
    usable = y.notna()
    X, y, dates = X.loc[usable], y.loc[usable], raw.loc[usable, "date"]
    if len(X) < 100:
        raise RuntimeError(f"Need at least 100 usable weather history rows; found {len(X)}")

    unique_dates = np.sort(dates.unique())
    holdout_days = min(365, max(90, int(np.ceil(len(unique_dates) * 0.35))))
    if len(unique_dates) <= holdout_days + 9:
        raise RuntimeError("Need at least 10 dates before the final holdout for temporal validation.")
    split_date = unique_dates[-holdout_days]
    train_mask = dates < split_date
    test_mask = ~train_mask

    # Compare models on expanding-window date folds inside the development
    # period, then keep the most recent dates untouched for final evaluation.
    candidates = {
        "extra_trees_leaf3": ExtraTreesRegressor(
            n_estimators=120, min_samples_leaf=5, max_features=0.8,
            random_state=42, n_jobs=-1,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=5, max_features=0.8,
            random_state=42, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=31, min_samples_leaf=30,
            l2_regularization=2.0, learning_rate=0.08, random_state=42,
        ),
    }
    development_dates = unique_dates[unique_dates < split_date]
    fold_starts = sorted(set([
        max(365, int(len(development_dates) * 0.50)),
        max(365, int(len(development_dates) * 0.67)),
        max(365, int(len(development_dates) * 0.83)),
    ]))
    fold_results: dict[str, list[dict[str, float]]] = {name: [] for name in candidates}
    for start in fold_starts:
        validation_dates = development_dates[start:min(start + 90, len(development_dates))]
        if len(validation_dates) == 0 or start < 365:
            continue
        fold_train = dates.isin(development_dates[:start])
        fold_valid = dates.isin(validation_dates)
        candidate_train = X.loc[fold_train]
        candidate_target = y.loc[fold_train]
        if len(candidate_train) > 100_000:
            sample_index = candidate_train.sample(n=100_000, random_state=42).index
            candidate_train = candidate_train.loc[sample_index]
            candidate_target = candidate_target.loc[sample_index]
        for name, candidate in candidates.items():
            candidate.fit(candidate_train, candidate_target)
            pred = np.maximum(0.0, candidate.predict(X.loc[fold_valid]))
            fold_results[name].append({
                "mae_mm": float(mean_absolute_error(y.loc[fold_valid], pred)),
                "rmse_mm": float(mean_squared_error(y.loc[fold_valid], pred) ** 0.5),
            })

    results = {
        name: {
            "rolling_validation_mae_mm": round(float(np.mean([item["mae_mm"] for item in folds])), 4),
            "rolling_validation_rmse_mm": round(float(np.mean([item["rmse_mm"] for item in folds])), 4),
            "folds": [{key: round(value, 4) for key, value in item.items()} for item in folds],
        }
        for name, folds in fold_results.items() if folds
    }
    best_name = min(results, key=lambda name: results[name]["rolling_validation_mae_mm"])
    selected = candidates[best_name]
    selected.fit(X.loc[train_mask], y.loc[train_mask])
    holdout_prediction = np.maximum(0.0, selected.predict(X.loc[test_mask]))
    zero_prediction = np.zeros(int(test_mask.sum()), dtype=float)
    holdout_metrics = {
        "mae_mm": round(float(mean_absolute_error(y.loc[test_mask], holdout_prediction)), 4),
        "rmse_mm": round(float(mean_squared_error(y.loc[test_mask], holdout_prediction) ** 0.5), 4),
        "wet_day_mae_mm": round(float(mean_absolute_error(
            y.loc[test_mask & (y >= 0.1)],
            holdout_prediction[(y.loc[test_mask] >= 0.1).to_numpy()],
        )), 4) if bool((test_mask & (y >= 0.1)).any()) else None,
        "zero_rain_baseline_mae_mm": round(float(mean_absolute_error(y.loc[test_mask], zero_prediction)), 4),
        "zero_rain_baseline_rmse_mm": round(float(mean_squared_error(y.loc[test_mask], zero_prediction) ** 0.5), 4),
        "test_rows": int(test_mask.sum()),
        "test_start_date": pd.Timestamp(split_date).date().isoformat(),
        "test_end_date": pd.Timestamp(unique_dates[-1]).date().isoformat(),
    }
    print(f"Selected {best_name} by rolling date MAE")
    for name, result in results.items():
        print(f"{name}: rolling MAE={result['rolling_validation_mae_mm']:.3f} mm, RMSE={result['rolling_validation_rmse_mm']:.3f} mm")
    print(f"Final time holdout: MAE={holdout_metrics['mae_mm']:.3f} mm, RMSE={holdout_metrics['rmse_mm']:.3f} mm; zero baseline MAE={holdout_metrics['zero_rain_baseline_mae_mm']:.3f} mm")

    # Final artifact uses all available rows after the untouched holdout has
    # been scored. Its published metrics remain those from the held-out dates.
    best = candidates[best_name]
    best.fit(X, y)
    # Trees on global samples are sizeable; compression keeps API startup and
    # local deployment downloads manageable without changing predictions.
    joblib.dump(best, RAIN_MODEL_PATH, compress=3)

    # Train a separate rain-probability estimator from observed rain/no-rain
    # labels. Exclude WeatherAPI's rain_chance field to prevent target leakage.
    chance_features = [feature for feature in FEATURES if feature != "rain_chance"]
    y_wet = (y >= 0.1).astype(int)
    X_chance = X[chance_features]
    chance_candidates = {
        "random_forest_classifier": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            max_features="sqrt", random_state=42, n_jobs=-1,
        ),
        "hist_gradient_boosting_classifier": HistGradientBoostingClassifier(
            max_iter=200, l2_regularization=1.0, random_state=42,
        ),
    }
    chance_validation = {}
    best_chance_name, best_chance_score = None, float("inf")
    for name, candidate in chance_candidates.items():
        candidate.fit(X_chance.loc[train_mask], y_wet.loc[train_mask])
        classes = list(candidate.classes_)
        wet_index = classes.index(1)
        probabilities = candidate.predict_proba(X_chance.loc[test_mask])[:, wet_index]
        actual = y_wet.loc[test_mask]
        brier = float(brier_score_loss(actual, probabilities))
        metrics = {
            "validation_brier_score": round(brier, 4),
            "validation_log_loss": round(float(log_loss(actual, probabilities, labels=[0, 1])), 4),
            "validation_roc_auc": round(float(roc_auc_score(actual, probabilities)), 4),
            "validation_average_precision": round(float(average_precision_score(actual, probabilities)), 4),
        }
        chance_validation[name] = metrics
        print(f"{name}: temporal validation Brier={brier:.4f}, ROC-AUC={metrics['validation_roc_auc']:.3f}")
        if brier < best_chance_score:
            best_chance_name, best_chance_score = name, brier

    best_chance = chance_candidates[best_chance_name]
    best_chance.fit(X_chance, y_wet)
    joblib.dump(best_chance, RAIN_CHANCE_MODEL_PATH)
    if not SPREAD_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained fire spread model missing: {SPREAD_MODEL_PATH}")
    spread_model = joblib.load(SPREAD_MODEL_PATH)
    if len(getattr(spread_model, "estimators_", [])) != 2:
        raise ValueError("Saved fire spread model does not expose both expected spread outputs")

    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "rainfall": {
            "model": best_name,
            "training_rows": int(len(X)),
            "training_source": "Open-Meteo Historical Weather API ERA5 global reanalysis; daily rain_sum labels",
            "validation_method": "expanding-window rolling date folds on development period; final most-recent dates held out",
            "validation": results,
            "final_time_holdout": holdout_metrics,
            "unique_dates": int(len(unique_dates)),
            "unique_locations": int(raw["location"].nunique()) if "location" in raw else None,
            "limitations": "ERA5 is reanalysis, not a direct station observation; point sampling, limited locations, and differences from WeatherAPI forecast inputs may limit local accuracy. Performance on unseen locations is unverified.",
            "artifact": str(RAIN_MODEL_PATH),
        },
        "rain_chance": {
            "model": best_chance_name,
            "training_rows": int(len(X_chance)),
            "training_source": "Global ERA5 reanalysis cache; target is rain_sum >= 0.1 mm/day",
            "validation_split": "most recent year held out",
            "input_excludes_weatherapi_rain_chance": True,
            "validation": chance_validation,
            "artifact": str(RAIN_CHANCE_MODEL_PATH),
        },
        "fire_spread": {
            "model": type(spread_model).__name__,
            "status": "existing trained artifact validated and retained",
            "artifact": str(SPREAD_MODEL_PATH),
            "outputs": 2,
            "note": "Spread training labels are not available in the weather history cache; no synthetic retraining performed.",
        },
        "data_coverage": {
            "source": "Open-Meteo Historical Weather API (ERA5 global reanalysis)",
            "attribution": "Open-Meteo, ERA5 reanalysis data, CC BY 4.0",
            "rows": int(len(raw)),
            "locations": int(raw["location"].nunique()),
            "date_start": pd.Timestamp(raw["date"].min()).date().isoformat(),
            "date_end": pd.Timestamp(raw["date"].max()).date().isoformat(),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSelected rainfall model: {best_name}; saved {RAIN_MODEL_PATH}")
    print(f"Selected rain-chance model: {best_chance_name}; saved {RAIN_CHANCE_MODEL_PATH}")
    print(f"Fire spread model ready: {SPREAD_MODEL_PATH}")
    print(f"Training report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
