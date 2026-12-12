from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from configs.settings import get_settings
from src.models.domain import (
    Appliance,
    ApprovalStatus,
    Building,
    EnergyForecast,
    EnergyReading,
    OptimizationRecommendation,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS buildings (
    building_id TEXT PRIMARY KEY,
    site_id TEXT NOT NULL,
    name TEXT NOT NULL,
    facility_type TEXT NOT NULL,
    area_sqm REAL NOT NULL,
    year_built INTEGER,
    floor_count INTEGER NOT NULL DEFAULT 1,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    tariff_plan_id TEXT NOT NULL,
    baseline_kwh_daily REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS appliances (
    appliance_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    rated_kw REAL NOT NULL,
    controllable INTEGER NOT NULL DEFAULT 1,
    min_setpoint_c REAL,
    max_setpoint_c REAL,
    equipment_manual_doc_id TEXT,
    FOREIGN KEY (building_id) REFERENCES buildings(building_id)
);

CREATE TABLE IF NOT EXISTS energy_readings (
    reading_id TEXT PRIMARY KEY,
    meter_id TEXT NOT NULL,
    building_id TEXT NOT NULL,
    appliance_id TEXT,
    meter_type TEXT NOT NULL DEFAULT 'electricity',
    timestamp_utc TEXT NOT NULL,
    active_power_kw REAL NOT NULL,
    energy_kwh REAL NOT NULL,
    voltage_v REAL NOT NULL,
    current_a REAL NOT NULL,
    power_factor REAL NOT NULL,
    ambient_temp_c REAL NOT NULL,
    dew_temp_c REAL NOT NULL,
    occupancy_pct REAL NOT NULL,
    tariff_rate_usd_kwh REAL NOT NULL,
    is_anomaly INTEGER NOT NULL DEFAULT 0,
    quality_flag TEXT NOT NULL DEFAULT 'VALID'
);

CREATE INDEX IF NOT EXISTS idx_readings_bldg_ts
    ON energy_readings (building_id, timestamp_utc);

CREATE TABLE IF NOT EXISTS energy_forecasts (
    forecast_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL,
    target_timestamp_utc TEXT NOT NULL,
    predicted_kwh REAL NOT NULL,
    lower_ci_kwh REAL NOT NULL,
    upper_ci_kwh REAL NOT NULL,
    model_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forecasts_bldg_ts
    ON energy_forecasts (building_id, target_timestamp_utc);

CREATE TABLE IF NOT EXISTS optimization_recommendations (
    rec_id TEXT PRIMARY KEY,
    building_id TEXT NOT NULL,
    appliance_id TEXT,
    action_summary TEXT NOT NULL,
    rationale TEXT NOT NULL,
    recommended_setpoint_c REAL,
    estimated_savings_kwh_day REAL NOT NULL,
    estimated_cost_savings_usd_day REAL NOT NULL,
    confidence_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    policy_citations TEXT NOT NULL,
    guardrail_passed INTEGER NOT NULL,
    guardrail_notes TEXT NOT NULL,
    approval_status TEXT NOT NULL DEFAULT 'pending',
    reviewed_by TEXT,
    reviewed_at_utc TEXT,
    rejection_reason TEXT,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hitl_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rec_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    operator_id TEXT NOT NULL,
    reason TEXT,
    decided_at_utc TEXT NOT NULL
);
"""


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    path = db_path or get_settings().database_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(_resolve_db_path(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def upsert_buildings(buildings: list[Building], db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO buildings (
                building_id, site_id, name, facility_type, area_sqm,
                year_built, floor_count, timezone, tariff_plan_id, baseline_kwh_daily
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    b.building_id,
                    b.site_id,
                    b.name,
                    b.facility_type.value,
                    b.area_sqm,
                    b.year_built,
                    b.floor_count,
                    b.timezone,
                    b.tariff_plan_id,
                    b.baseline_kwh_daily,
                )
                for b in buildings
            ],
        )
    return len(buildings)


def upsert_appliances(appliances: list[Appliance], db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO appliances (
                appliance_id, building_id, name, category, rated_kw,
                controllable, min_setpoint_c, max_setpoint_c, equipment_manual_doc_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    a.appliance_id,
                    a.building_id,
                    a.name,
                    a.category.value,
                    a.rated_kw,
                    int(a.controllable),
                    a.min_setpoint_c,
                    a.max_setpoint_c,
                    a.equipment_manual_doc_id,
                )
                for a in appliances
            ],
        )
    return len(appliances)


def insert_readings(readings: list[EnergyReading], db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO energy_readings (
                reading_id, meter_id, building_id, appliance_id, meter_type,
                timestamp_utc, active_power_kw, energy_kwh, voltage_v, current_a,
                power_factor, ambient_temp_c, dew_temp_c, occupancy_pct,
                tariff_rate_usd_kwh, is_anomaly, quality_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.reading_id,
                    r.meter_id,
                    r.building_id,
                    r.appliance_id,
                    r.meter_type,
                    r.timestamp_utc.isoformat(),
                    r.active_power_kw,
                    r.energy_kwh,
                    r.voltage_v,
                    r.current_a,
                    r.power_factor,
                    r.ambient_temp_c,
                    r.dew_temp_c,
                    r.occupancy_pct,
                    r.tariff_rate_usd_kwh,
                    int(r.is_anomaly),
                    r.quality_flag,
                )
                for r in readings
            ],
        )
    return len(readings)


def insert_forecasts(forecasts: list[EnergyForecast], db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO energy_forecasts (
                forecast_id, building_id, target_timestamp_utc, predicted_kwh,
                lower_ci_kwh, upper_ci_kwh, model_version, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    f.forecast_id,
                    f.building_id,
                    f.target_timestamp_utc.isoformat(),
                    f.predicted_kwh,
                    f.lower_ci_kwh,
                    f.upper_ci_kwh,
                    f.model_version,
                    f.created_at_utc.isoformat(),
                )
                for f in forecasts
            ],
        )
    return len(forecasts)


def insert_recommendation(
    rec: OptimizationRecommendation, db_path: Optional[Path] = None
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO optimization_recommendations (
                rec_id, building_id, appliance_id, action_summary, rationale,
                recommended_setpoint_c, estimated_savings_kwh_day,
                estimated_cost_savings_usd_day, confidence_score, risk_level,
                policy_citations, guardrail_passed, guardrail_notes,
                approval_status, reviewed_by, reviewed_at_utc,
                rejection_reason, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.rec_id,
                rec.building_id,
                rec.appliance_id,
                rec.action_summary,
                rec.rationale,
                rec.recommended_setpoint_c,
                rec.estimated_savings_kwh_day,
                rec.estimated_cost_savings_usd_day,
                rec.confidence_score,
                rec.risk_level.value,
                json.dumps(rec.policy_citations),
                int(rec.guardrail_passed),
                rec.guardrail_notes,
                rec.approval_status.value,
                rec.reviewed_by,
                rec.reviewed_at_utc.isoformat() if rec.reviewed_at_utc else None,
                rec.rejection_reason,
                rec.created_at_utc.isoformat(),
            ),
        )


def decide_recommendation(
    rec_id: str,
    decision: ApprovalStatus,
    operator_id: str,
    reason: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> bool:
    now_iso = datetime.utcnow().isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE optimization_recommendations
            SET approval_status = ?,
                reviewed_by = ?,
                reviewed_at_utc = ?,
                rejection_reason = ?
            WHERE rec_id = ?
            """,
            (
                decision.value,
                operator_id,
                now_iso,
                reason if decision == ApprovalStatus.REJECTED else None,
                rec_id,
            ),
        )
        if cur.rowcount == 0:
            return False
        conn.execute(
            """
            INSERT INTO hitl_audit_log (rec_id, decision, operator_id, reason, decided_at_utc)
            VALUES (?, ?, ?, ?, ?)
            """,
            (rec_id, decision.value, operator_id, reason, now_iso),
        )
    return True
