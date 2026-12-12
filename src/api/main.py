from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from configs.settings import BASE_DIR, get_settings
from src.agent.optimizer_agent import EnergyOptimizationAgent
from src.etl.medallion_pipeline import run_medallion_etl
from src.forecasting.predict import generate_24h_forecasts
from src.forecasting.train import train_forecaster
from src.ingestion.kafka_producer import run_ingestion
from src.llmops.telemetry import LLMOpsMonitor
from src.models.db import decide_recommendation, get_connection, init_db
from src.models.domain import ApprovalStatus


app = FastAPI(
    title="Intelligent Energy Management & GenAI Optimization API",
    version="0.1.0",
)

DASHBOARD_DIR = BASE_DIR / "dashboard"
if (DASHBOARD_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(DASHBOARD_DIR / "css")), name="css")
if (DASHBOARD_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(DASHBOARD_DIR / "js")), name="js")


class AnalyzeRequest(BaseModel):
    building_id: str
    query: str = Field(
        default="Analyze recent consumption anomalies and suggest safe cost-saving actions."
    )


class DecisionRequest(BaseModel):
    decision: ApprovalStatus
    operator_id: str = Field(default="facility_eng_01", min_length=2)
    reason: Optional[str] = None


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = DASHBOARD_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health() -> dict[str, object]:
    settings = get_settings()
    with get_connection() as conn:
        b_cnt = conn.execute("SELECT COUNT(*) FROM buildings").fetchone()[0]
        r_cnt = conn.execute("SELECT COUNT(*) FROM energy_readings").fetchone()[0]
        f_cnt = conn.execute("SELECT COUNT(*) FROM energy_forecasts").fetchone()[0]
    return {
        "status": "ok",
        "env": settings.app_env,
        "llm_provider": settings.llm_provider,
        "buildings": b_cnt,
        "readings": r_cnt,
        "forecasts": f_cnt,
        "model_ready": (settings.artifacts_dir / "energy_forecaster.joblib").exists(),
    }


@app.post("/api/pipeline/run")
def run_full_pipeline() -> dict[str, object]:
    ingest_res = run_ingestion(days=14, prefer_real_bdg2=True)
    etl_res = run_medallion_etl()
    train_res = train_forecaster()
    fc_res = generate_24h_forecasts(horizon_hours=24)
    return {
        "ingestion": ingest_res,
        "etl": etl_res,
        "training": train_res,
        "forecasting": fc_res,
    }


@app.get("/api/buildings")
def list_buildings() -> dict[str, object]:
    with get_connection() as conn:
        buildings = [
            dict(r)
            for r in conn.execute("SELECT * FROM buildings ORDER BY building_id").fetchall()
        ]
        appliances = [
            dict(r)
            for r in conn.execute("SELECT * FROM appliances ORDER BY building_id, appliance_id").fetchall()
        ]
    return {"buildings": buildings, "appliances": appliances}


@app.get("/api/telemetry/{building_id}")
def get_telemetry(
    building_id: str, hours: int = Query(default=72, ge=6, le=720)
) -> dict[str, object]:
    with get_connection() as conn:
        hourly_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    strftime('%Y-%m-%dT%H:00:00', timestamp_utc) AS hour_utc,
                    ROUND(SUM(energy_kwh), 2) AS total_kwh,
                    ROUND(SUM(energy_kwh * tariff_rate_usd_kwh), 2) AS total_cost_usd,
                    ROUND(AVG(ambient_temp_c), 2) AS avg_temp_c,
                    ROUND(AVG(occupancy_pct), 1) AS avg_occupancy_pct,
                    MAX(is_anomaly) AS has_anomaly
                FROM energy_readings
                WHERE building_id = ?
                GROUP BY strftime('%Y-%m-%dT%H:00:00', timestamp_utc)
                ORDER BY hour_utc DESC
                LIMIT ?
                """,
                (building_id, hours),
            ).fetchall()
        ]
        hourly_rows.reverse()

        by_app = [
            dict(r)
            for r in conn.execute(
                """
                SELECT r.appliance_id,
                       COALESCE(a.category, 'General') AS category,
                       COALESCE(a.name, r.appliance_id) AS name,
                       ROUND(SUM(r.energy_kwh), 2) AS total_kwh,
                       ROUND(SUM(r.energy_kwh * r.tariff_rate_usd_kwh), 2) AS total_cost_usd,
                       SUM(r.is_anomaly) AS anomaly_count
                FROM energy_readings r
                LEFT JOIN appliances a ON r.appliance_id = a.appliance_id
                WHERE r.building_id = ?
                GROUP BY r.appliance_id
                ORDER BY total_kwh DESC
                """,
                (building_id,),
            ).fetchall()
        ]

    total_kwh = round(sum(r["total_kwh"] for r in hourly_rows), 2)
    total_cost = round(sum(r["total_cost_usd"] for r in hourly_rows), 2)
    peak_kw = round(max((r["total_kwh"] for r in hourly_rows), default=0.0), 2)
    anomalies = sum(int(r["has_anomaly"]) for r in hourly_rows)

    return {
        "building_id": building_id,
        "hours": hours,
        "kpis": {
            "total_kwh": total_kwh,
            "total_cost_usd": total_cost,
            "peak_kw": peak_kw,
            "anomaly_hours": anomalies,
        },
        "hourly": hourly_rows,
        "by_appliance": by_app,
    }


@app.get("/api/forecasts/{building_id}")
def get_forecasts(building_id: str) -> dict[str, object]:
    settings = get_settings()
    with get_connection() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT target_timestamp_utc, predicted_kwh, lower_ci_kwh, upper_ci_kwh, model_version
                FROM energy_forecasts
                WHERE building_id = ?
                ORDER BY target_timestamp_utc ASC
                LIMIT 24
                """,
                (building_id,),
            ).fetchall()
        ]
    metrics_path = settings.artifacts_dir / "forecast_metrics.json"
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )
    return {
        "building_id": building_id,
        "forecasts": rows,
        "model_metrics": metrics,
    }


@app.post("/api/agent/analyze")
def analyze_building(req: AnalyzeRequest) -> dict[str, object]:
    agent = EnergyOptimizationAgent()
    try:
        return agent.analyze(building_id=req.building_id, user_query=req.query)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/recommendations")
def list_recommendations(
    status: str = Query(default="all"),
    building_id: Optional[str] = Query(default=None),
) -> dict[str, object]:
    clauses: list[str] = []
    params: list[object] = []
    if status != "all":
        clauses.append("approval_status = ?")
        params.append(status)
    if building_id:
        clauses.append("building_id = ?")
        params.append(building_id)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM optimization_recommendations {where_sql} ORDER BY created_at_utc DESC",
                params,
            ).fetchall()
        ]
        audit = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM hitl_audit_log ORDER BY audit_id DESC LIMIT 20"
            ).fetchall()
        ]

    for row in rows:
        row["policy_citations"] = json.loads(row.get("policy_citations") or "[]")
        row["guardrail_passed"] = bool(row.get("guardrail_passed"))

    return {"recommendations": rows, "audit_log": audit}


@app.post("/api/recommendations/{rec_id}/decide")
def decide(rec_id: str, req: DecisionRequest) -> dict[str, object]:
    if req.decision == ApprovalStatus.PENDING:
        raise HTTPException(status_code=400, detail="Decision must be approved or rejected.")
    if req.decision == ApprovalStatus.REJECTED and not (req.reason and req.reason.strip()):
        raise HTTPException(
            status_code=400,
            detail="Responsible AI audit requires a reason when rejecting a recommendation.",
        )
    ok = decide_recommendation(
        rec_id=rec_id,
        decision=req.decision,
        operator_id=req.operator_id,
        reason=req.reason,
    )
    if not ok:
        raise HTTPException(status_code=404, detail=f"Recommendation {rec_id} not found.")
    return {"rec_id": rec_id, "approval_status": req.decision.value, "operator_id": req.operator_id}


@app.get("/api/llmops/metrics")
def llmops_metrics() -> dict[str, object]:
    monitor = LLMOpsMonitor()
    settings = get_settings()
    eval_path = settings.artifacts_dir / "rag_eval_report.json"
    eval_report = (
        json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    )
    return {
        "traces": monitor.summary(),
        "evaluation": eval_report,
    }
