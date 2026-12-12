from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from configs.settings import get_settings


FEATURE_NUM_COLS = [
    "avg_temp_c",
    "avg_dew_temp_c",
    "avg_occupancy_pct",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "lag_1h_kwh",
    "lag_24h_kwh",
    "rolling_24h_mean_kwh",
]
FEATURE_CAT_COLS = ["building_id"]
TARGET_COL = "total_kwh"


def _build_regressor():
    try:
        from xgboost import XGBRegressor  # type: ignore

        return (
            "xgboost_v1",
            XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.9,
                random_state=42,
            ),
        )
    except Exception:
        return (
            "hist_gbdt_v1",
            HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=6,
                learning_rate=0.06,
                random_state=42,
            ),
        )


def _log_to_mlflow(model_name: str, metrics: dict[str, float]) -> None:
    try:
        import mlflow  # type: ignore

        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("bdg2_energy_forecasting")
        with mlflow.start_run(run_name=f"{model_name}_{datetime.utcnow().strftime('%Y%m%d_%H%M')}"):
            mlflow.log_param("model_family", model_name)
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not math.isnan(v):
                    mlflow.log_metric(k, float(v))
    except Exception:
        # Fallback metrics artifact is always saved locally
        pass


def train_forecaster(gold_parquet: Optional[Path] = None) -> dict[str, object]:
    settings = get_settings()
    gold_path = gold_parquet or (settings.local_lake_dir / "gold" / "hourly_building_kpis" / "part-0000.parquet")
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold dataset not found at {gold_path}. Run ETL first.")

    df = pd.read_parquet(gold_path).sort_values(["hour_utc", "building_id"]).dropna(
        subset=["lag_1h_kwh", "lag_24h_kwh", TARGET_COL]
    )

    if len(df) < 40:
        raise ValueError("Not enough Gold rows after lag filtering to train forecaster.")

    # Chronological 80/20 split to prevent time-series leakage
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train = train_df[FEATURE_CAT_COLS + FEATURE_NUM_COLS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_CAT_COLS + FEATURE_NUM_COLS]
    y_test = test_df[TARGET_COL]

    model_version, regressor = _build_regressor()
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_CAT_COLS),
            ("num", "passthrough", FEATURE_NUM_COLS),
        ]
    )
    pipeline = Pipeline([("prep", preprocessor), ("reg", regressor)])
    pipeline.fit(X_train, y_train)

    preds = np.clip(pipeline.predict(X_test), 0.0, None)
    rmse = float(root_mean_squared_error(y_test, preds))
    mae = float(mean_absolute_error(y_test, preds))
    mape = float(mean_absolute_percentage_error(np.maximum(y_test, 1.0), preds) * 100.0)
    residual_std = float(np.std(y_test.to_numpy() - preds))

    model_path = settings.artifacts_dir / "energy_forecaster.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "model_version": model_version,
            "residual_std": residual_std,
            "trained_at_utc": datetime.utcnow().isoformat(),
        },
        model_path,
    )

    metrics = {
        "model_version": model_version,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "rmse_kwh": round(rmse, 3),
        "mae_kwh": round(mae, 3),
        "mape_pct": round(mape, 2),
        "residual_std_kwh": round(residual_std, 3),
        "model_path": str(model_path),
    }

    metrics_path = settings.artifacts_dir / "forecast_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _log_to_mlflow(model_version, {"rmse_kwh": rmse, "mae_kwh": mae, "mape_pct": mape})
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_forecaster(), indent=2))
