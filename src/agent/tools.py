from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.models.db import get_connection
from src.models.domain import Appliance, ApplianceCategory


def get_building_context(building_id: str, db_path: Optional[Path] = None) -> dict[str, object]:
    with get_connection(db_path) as conn:
        b_row = conn.execute(
            "SELECT * FROM buildings WHERE building_id = ?", (building_id,)
        ).fetchone()
        if not b_row:
            return {}
        apps = conn.execute(
            "SELECT * FROM appliances WHERE building_id = ?", (building_id,)
        ).fetchall()
        return {
            "building": dict(b_row),
            "appliances": [dict(a) for a in apps],
        }


def get_telemetry_summary(building_id: str, db_path: Optional[Path] = None) -> dict[str, object]:
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_rows,
                ROUND(SUM(energy_kwh), 2) AS total_kwh,
                ROUND(SUM(energy_kwh * tariff_rate_usd_kwh), 2) AS total_cost_usd,
                ROUND(MAX(active_power_kw), 2) AS peak_kw,
                ROUND(AVG(ambient_temp_c), 2) AS avg_temp_c,
                SUM(is_anomaly) AS anomaly_events
            FROM energy_readings
            WHERE building_id = ?
            """,
            (building_id,),
        ).fetchone()

        anomaly_rows = conn.execute(
            """
            SELECT appliance_id, timestamp_utc, energy_kwh, occupancy_pct, tariff_rate_usd_kwh
            FROM energy_readings
            WHERE building_id = ? AND is_anomaly = 1
            ORDER BY timestamp_utc DESC
            LIMIT 8
            """,
            (building_id,),
        ).fetchall()

        by_app = conn.execute(
            """
            SELECT appliance_id,
                   ROUND(SUM(energy_kwh), 2) AS kwh,
                   ROUND(SUM(energy_kwh * tariff_rate_usd_kwh), 2) AS cost_usd,
                   SUM(is_anomaly) AS anomaly_count
            FROM energy_readings
            WHERE building_id = ?
            GROUP BY appliance_id
            ORDER BY kwh DESC
            """,
            (building_id,),
        ).fetchall()

    return {
        "metrics": dict(agg) if agg else {},
        "by_appliance": [dict(r) for r in by_app],
        "recent_anomalies": [dict(r) for r in anomaly_rows],
    }


def get_forecast_summary(building_id: str, db_path: Optional[Path] = None) -> dict[str, object]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT target_timestamp_utc, predicted_kwh, lower_ci_kwh, upper_ci_kwh, model_version
            FROM energy_forecasts
            WHERE building_id = ?
            ORDER BY target_timestamp_utc ASC
            LIMIT 24
            """,
            (building_id,),
        ).fetchall()
    items = [dict(r) for r in rows]
    if not items:
        return {"horizon_hours": 0, "total_predicted_kwh": 0.0, "peak_predicted_kwh": 0.0, "points": []}
    return {
        "horizon_hours": len(items),
        "model_version": items[0]["model_version"],
        "total_predicted_kwh": round(sum(i["predicted_kwh"] for i in items), 2),
        "peak_predicted_kwh": round(max(i["predicted_kwh"] for i in items), 2),
        "points": items,
    }


def row_to_appliance(row: dict[str, object]) -> Appliance:
    return Appliance(
        appliance_id=str(row["appliance_id"]),
        building_id=str(row["building_id"]),
        name=str(row["name"]),
        category=ApplianceCategory(str(row["category"])),
        rated_kw=float(row["rated_kw"]),
        controllable=bool(row["controllable"]),
        min_setpoint_c=float(row["min_setpoint_c"]) if row["min_setpoint_c"] is not None else None,
        max_setpoint_c=float(row["max_setpoint_c"]) if row["max_setpoint_c"] is not None else None,
        equipment_manual_doc_id=str(row["equipment_manual_doc_id"]) if row["equipment_manual_doc_id"] else None,
    )
