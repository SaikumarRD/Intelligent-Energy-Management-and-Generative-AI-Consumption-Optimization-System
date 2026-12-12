from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from configs.settings import get_settings
from src.agent.guardrails import validate_recommendation_guardrails
from src.agent.optimizer_agent import EnergyOptimizationAgent
from src.api.main import app
from src.etl.medallion_pipeline import run_medallion_etl
from src.evaluation.eval_rag_agent import evaluate_rag_suite
from src.finetuning.prepare_dataset import build_sft_jsonl
from src.forecasting.predict import generate_24h_forecasts
from src.forecasting.train import train_forecaster
from src.ingestion.kafka_producer import run_ingestion
from src.models.domain import (
    Appliance,
    ApplianceCategory,
    ApprovalStatus,
    OptimizationRecommendation,
    RiskLevel,
)
from src.rag.retriever import PolicyRAGRetriever


class TestEnergyPlatformEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ingest_res = run_ingestion(days=7, prefer_real_bdg2=False)
        cls.etl_res = run_medallion_etl()
        cls.train_res = train_forecaster()
        cls.fc_res = generate_24h_forecasts(horizon_hours=24)
        cls.eval_res = evaluate_rag_suite()
        cls.client = TestClient(app)

    def test_01_ingestion_and_medallion_etl(self) -> None:
        self.assertEqual(self.ingest_res["buildings"], 3)
        self.assertGreater(self.ingest_res["readings_ingested"], 500)
        self.assertGreater(self.etl_res["gold_rows"], 100)
        self.assertTrue(Path(self.etl_res["gold_path"]).exists())

    def test_02_ml_forecasting_metrics_and_predictions(self) -> None:
        self.assertGreater(self.train_res["test_rows"], 10)
        self.assertLess(self.train_res["mape_pct"], 40.0)
        self.assertEqual(self.fc_res["forecasts_generated"], 3 * 24)

    def test_03_rag_retrieval_and_eval(self) -> None:
        retriever = PolicyRAGRetriever()
        hits = retriever.retrieve("unoccupied night setback cooling setpoint ASHRAE", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(self.eval_res["avg_context_recall"], 1.0)

    def test_04_responsible_ai_guardrails(self) -> None:
        hvac = Appliance(
            appliance_id="TEST-HVAC-1",
            building_id="Panther_office_Catherine",
            name="Test AHU",
            category=ApplianceCategory.HVAC,
            rated_kw=50.0,
            controllable=True,
            min_setpoint_c=19.0,
            max_setpoint_c=26.5,
        )
        unsafe_rec = OptimizationRecommendation(
            rec_id="rec-unsafe",
            building_id="Panther_office_Catherine",
            appliance_id="TEST-HVAC-1",
            action_summary="Raise cooling setpoint to 30C",
            rationale="Extreme save",
            recommended_setpoint_c=30.0,
            estimated_savings_kwh_day=40.0,
            estimated_cost_savings_usd_day=8.0,
            confidence_score=0.9,
            risk_level=RiskLevel.LOW,
            policy_citations=[],
            approval_status=ApprovalStatus.APPROVED,  # agent attempt should be overridden
            created_at_utc=datetime.utcnow(),
        )
        checked = validate_recommendation_guardrails(
            unsafe_rec, appliance=hvac, valid_chunk_ids={"ashrae_energy_policy#0"}
        )
        self.assertFalse(checked.guardrail_passed)
        self.assertEqual(checked.approval_status, ApprovalStatus.PENDING)

    def test_05_agent_and_hitl_api_workflow(self) -> None:
        # Dashboard HTML/CSS/JS endpoints
        root_resp = self.client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("GridPulse AI", root_resp.text)
        self.assertEqual(self.client.get("/css/styles.css").status_code, 200)
        self.assertEqual(self.client.get("/js/app.js").status_code, 200)

        health_resp = self.client.get("/api/health")
        self.assertEqual(health_resp.status_code, 200)
        self.assertEqual(health_resp.json()["status"], "ok")

        # Telemetry & forecasts
        tel_resp = self.client.get("/api/telemetry/Panther_office_Catherine?hours=48")
        self.assertEqual(tel_resp.status_code, 200)
        self.assertGreater(tel_resp.json()["kpis"]["total_kwh"], 0)

        fc_resp = self.client.get("/api/forecasts/Panther_office_Catherine")
        self.assertEqual(fc_resp.status_code, 200)
        self.assertEqual(len(fc_resp.json()["forecasts"]), 24)

        # Agent analysis creates pending recommendation
        analyze_resp = self.client.post(
            "/api/agent/analyze",
            json={
                "building_id": "Panther_office_Catherine",
                "query": "Diagnose off-hours HVAC waste and suggest safe savings.",
            },
        )
        self.assertEqual(analyze_resp.status_code, 200)
        recs = analyze_resp.json()["recommendations"]
        self.assertGreaterEqual(len(recs), 1)
        rec_id = recs[0]["rec_id"]
        self.assertEqual(recs[0]["approval_status"], "pending")
        self.assertTrue(recs[0]["guardrail_passed"])

        # Reject without reason must fail (Responsible AI audit requirement)
        bad_reject = self.client.post(
            f"/api/recommendations/{rec_id}/decide",
            json={"decision": "rejected", "operator_id": "eng_01", "reason": ""},
        )
        self.assertEqual(bad_reject.status_code, 400)

        # Approve recommendation and verify audit log
        approve_resp = self.client.post(
            f"/api/recommendations/{rec_id}/decide",
            json={"decision": "approved", "operator_id": "eng_01"},
        )
        self.assertEqual(approve_resp.status_code, 200)
        self.assertEqual(approve_resp.json()["approval_status"], "approved")

        # LLMOps metrics endpoint
        llmops_resp = self.client.get("/api/llmops/metrics")
        self.assertEqual(llmops_resp.status_code, 200)
        self.assertGreaterEqual(llmops_resp.json()["traces"]["total_runs"], 1)

    def test_06_finetuning_dataset_builder(self) -> None:
        sft_path = build_sft_jsonl()
        self.assertTrue(sft_path.exists())
        lines = sft_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertGreaterEqual(len(lines), 3)
        parsed = json.loads(lines[0])
        self.assertEqual(len(parsed["messages"]), 3)


if __name__ == "__main__":
    unittest.main()
