from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from configs.settings import get_settings
from src.forecasting.train import FEATURE_CAT_COLS, FEATURE_NUM_COLS
from src.models.db import insert_forecasts
from src.models.domain import EnergyForecast


def generate_24h_forecasts(
    horizon_hours: int = 24, gold_parquet: Optional[Path] = None
) -> dict[str, object]:
    settings = get_settings()
    model_path = settings.artifacts_dir / "energy_forecaster.joblib"
    gold_path = gold_parquet or (
        settings.local_lake_dir / "gold" / "hourly_building_kpis" / "part-0000.parquet"
    )
    if not model_path.exists():
        raise FileNotFoundError("Trained model not found. Run src.forecasting.train first.")
    if not gold_path.exists():
        raise FileNotFoundError("Gold dataset not found. Run ETL first.")

    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    model_version = str(bundle["model_version"])
    residual_std = float(bundle.get("residual_std", 15.0))
    z_90 = 1.645

    gold_df = pd.read_parquet(gold_path).sort_values(["building_id", "hour_utc"])
    created_at = datetime.utcnow()
    forecasts: list[EnergyForecast] = []

    for building_id, b_df in gold_df.groupby("building_id"):
        history = b_df.tail(24).copy()
        last_ts = pd.to_datetime(history["hour_utc"].iloc[-1]).to_pydatetime().replace(tzinfo=None)
        recent_kwh = list(history["total_kwh"].astype(float))
        base_temp = float(history["avg_temp_c"].mean())

        for step in range(1, horizon_hours + 1):
            target_ts = last_ts + timedelta(hours=step)
            hour = target_ts.hour
            dow = target_ts.weekday()
            is_weekend = 1 if dow >= 5 else 0
            occ = (85.0 if not is_weekend else 15.0) if 8 <= hour <= 18 else 10.0
            est_temp = base_temp + 5.5 * math.sin((hour - 9) * math.pi / 12.0)

            lag_1h = recent_kwh[-1]
            lag_24h = recent_kwh[-24] if len(recent_kwh) >= 24 else recent_kwh[0]
            rolling_24h = sum(recent_kwh[-24:]) / min(len(recent_kwh), 24)

            row = pd.DataFrame(
                [
                    {
                        "building_id": building_id,
                        "avg_temp_c": est_temp,
                        "avg_dew_temp_c": est_temp - 8.0,
                        "avg_occupancy_pct": occ,
                        "hour_of_day": hour,
                        "day_of_week": dow,
                        "is_weekend": is_weekend,
                        "lag_1h_kwh": lag_1h,
                        "lag_24h_kwh": lag_24h,
                        "rolling_24h_mean_kwh": rolling_24h,
                    }
                ]
            )[FEATURE_CAT_COLS + FEATURE_NUM_COLS]

            pred = max(1.0, float(pipeline.predict(row)[0]))
            recent_kwh.append(pred)

            margin = z_90 * residual_std * (1.0 + 0.02 * step)
            forecasts.append(
                EnergyForecast(
                    forecast_id=f"{building_id}_{target_ts.strftime('%Y%m%d%H')}",
                    building_id=str(building_id),
                    target_timestamp_utc=target_ts,
                    predicted_kwh=round(pred, 2),
                    lower_ci_kwh=round(max(0.0, pred - margin), 2),
                    upper_ci_kwh=round(pred + margin, 2),
                    model_version=model_version,
                    created_at_utc=created_at,
                )
            )

    inserted = insert_forecasts(forecasts)
    return {
        "forecasts_generated": inserted,
        "buildings": int(gold_df["building_id"].nunique()),
        "horizon_hours": horizon_hours,
        "model_version": model_version,
    }


if __name__ == "__main__":
    print(json.dumps(generate_24h_forecasts(), indent=2))
