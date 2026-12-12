from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from configs.settings import get_settings
from src.agent.guardrails import validate_recommendation_guardrails
from src.agent.tools import (
    get_building_context,
    get_forecast_summary,
    get_telemetry_summary,
    row_to_appliance,
)
from src.llmops.telemetry import LLMOpsMonitor, LLMOpsTrace, Timer
from src.models.db import insert_recommendation
from src.models.domain import OptimizationRecommendation, RiskLevel
from src.rag.retriever import PolicyRAGRetriever


def _load_prompt_spec() -> dict[str, str]:
    prompt_path = get_settings().prompts_dir / "energy_analysis.yaml"
    return yaml.safe_load(prompt_path.read_text(encoding="utf-8"))


def _extract_json_block(raw_text: str) -> dict[str, object]:
    raw_text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw_text, re.DOTALL)
    candidate = fence.group(1) if fence else raw_text
    return json.loads(candidate)


class EnergyOptimizationAgent:
    """
    AI Energy Analyst Agent combining SQL telemetry tools, ML forecasts,
    RAG policy citations, and Responsible AI HITL guardrails.
    """

    def __init__(
        self,
        retriever: Optional[PolicyRAGRetriever] = None,
        monitor: Optional[LLMOpsMonitor] = None,
    ) -> None:
        self.settings = get_settings()
        self.retriever = retriever or PolicyRAGRetriever()
        self.monitor = monitor or LLMOpsMonitor()
        self.prompt_spec = _load_prompt_spec()

    def _call_llm(self, system_prompt: str, user_prompt: str) -> Optional[dict[str, object]]:
        provider = self.settings.llm_provider.lower()
        try:
            if provider == "gemini" and self.settings.gemini_api_key:
                from google import genai  # type: ignore

                client = genai.Client(api_key=self.settings.gemini_api_key)
                resp = client.models.generate_content(
                    model=self.settings.llm_model,
                    contents=f"{system_prompt}\n\n{user_prompt}",
                )
                return _extract_json_block(resp.text or "")

            if provider == "openai" and self.settings.openai_api_key:
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=self.settings.openai_api_key)
                resp = client.chat.completions.create(
                    model=self.settings.llm_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                )
                return _extract_json_block(resp.choices[0].message.content or "")

            if provider == "ollama":
                import httpx

                resp = httpx.post(
                    f"{self.settings.ollama_base_url}/api/generate",
                    json={
                        "model": self.settings.llm_model,
                        "prompt": f"{system_prompt}\n\n{user_prompt}",
                        "stream": False,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                return _extract_json_block(resp.json().get("response", ""))
        except Exception:
            return None
        return None

    def _grounded_fallback_analysis(
        self,
        building_id: str,
        bldg_ctx: dict[str, object],
        telemetry: dict[str, object],
        forecast: dict[str, object],
        retrieved: list[dict[str, object]],
        user_query: str,
    ) -> dict[str, object]:
        metrics = telemetry.get("metrics", {}) or {}
        anomalies = telemetry.get("recent_anomalies", []) or []
        appliances = bldg_ctx.get("appliances", []) or []
        controllable_apps = [a for a in appliances if a.get("controllable")]
        primary_app = controllable_apps[0] if controllable_apps else (appliances[0] if appliances else None)

        chunk_ids = [str(c["chunk_id"]) for c in retrieved]
        anomaly_count = int(metrics.get("anomaly_events") or 0)
        total_kwh = float(metrics.get("total_kwh") or 0.0)
        peak_kw = float(metrics.get("peak_kw") or 0.0)
        pred_24h = float(forecast.get("total_predicted_kwh") or 0.0)

        recs: list[dict[str, object]] = []
        if anomaly_count > 0 and primary_app:
            est_kwh = round(max(12.0, total_kwh * 0.012), 1)
            est_usd = round(est_kwh * 0.18, 2)
            recs.append(
                {
                    "appliance_id": primary_app["appliance_id"],
                    "action_summary": (
                        f"Apply unoccupied night setback (26.0°C) and schedule reset on {primary_app['name']}"
                    ),
                    "rationale": (
                        f"Detected {anomaly_count} anomaly intervals (peak {peak_kw} kW) while occupancy was low "
                        f"or during high-tariff windows. Aligns with retrieved ASHRAE & chiller guidelines."
                    ),
                    "recommended_setpoint_c": 25.5,
                    "estimated_savings_kwh_day": est_kwh,
                    "estimated_cost_savings_usd_day": est_usd,
                    "confidence_score": 0.87,
                    "risk_level": "low",
                    "policy_citations": chunk_ids[:2] if chunk_ids else ["ashrae_energy_policy#0"],
                }
            )
        elif primary_app:
            est_kwh = round(max(8.0, total_kwh * 0.008), 1)
            recs.append(
                {
                    "appliance_id": primary_app["appliance_id"],
                    "action_summary": (
                        f"Pre-cool 1.0°C before 14:00 and shift auxiliary load out of 14:00-19:00 TOU peak"
                    ),
                    "rationale": (
                        f"Next-24h ML forecast projects {pred_24h} kWh total demand. Peak-shaving reduces "
                        f"$0.24/kWh TOU charges without breaching comfort bounds."
                    ),
                    "recommended_setpoint_c": 24.5,
                    "estimated_savings_kwh_day": est_kwh,
                    "estimated_cost_savings_usd_day": round(est_kwh * 0.16, 2),
                    "confidence_score": 0.81,
                    "risk_level": "low",
                    "policy_citations": chunk_ids[:2] if chunk_ids else ["tariff_demand_policy#0"],
                }
            )

        diagnosis = (
            f"Building {building_id} consumed {total_kwh:.1f} kWh (peak {peak_kw:.1f} kW) across the "
            f"observed window with {anomaly_count} anomalous intervals; 24h ML forecast is {pred_24h:.1f} kWh. "
            f"Query focus: '{user_query}'."
        )
        root_causes = [
            f"{anomaly_count} off-hours / peak-tariff consumption anomalies identified in telemetry."
            if anomaly_count > 0
            else "High mid-afternoon cooling & auxiliary load coincidence during $0.24/kWh peak window.",
            "Chilled water / AHU schedule not dynamically tracking occupancy & TOU tariff tiers.",
        ]
        if anomalies:
            first = anomalies[0]
            root_causes.append(
                f"Latest spike on {first.get('appliance_id')} at {first.get('timestamp_utc')} "
                f"({first.get('energy_kwh')} kWh at {first.get('occupancy_pct')}% occupancy)."
            )

        return {
            "diagnosis": diagnosis,
            "root_causes": root_causes,
            "recommendations": recs,
            "uncertainty_note": (
                "Savings are estimated from hourly BDG2-disaggregated telemetry and ML forecasts; "
                "operator verification against BMS live damper/chiller state is required before actuation."
            ),
        }

    def analyze(
        self,
        building_id: str,
        user_query: str = "Identify energy wastage and propose safe cost-saving actions.",
        db_path: Optional[Path] = None,
    ) -> dict[str, object]:
        timer = Timer()
        trace_id = f"trace-{uuid.uuid4().hex[:10]}"

        bldg_ctx = get_building_context(building_id, db_path=db_path)
        if not bldg_ctx:
            raise ValueError(f"Unknown building_id: {building_id}")

        telemetry = get_telemetry_summary(building_id, db_path=db_path)
        forecast = get_forecast_summary(building_id, db_path=db_path)
        rag_query = f"{user_query} {bldg_ctx['building']['facility_type']} HVAC chiller peak tariff setpoint"
        retrieved = self.retriever.retrieve(rag_query, top_k=3)
        valid_chunks = {c.chunk_id for c in self.retriever.chunks}

        b_info = bldg_ctx["building"]
        context_text = "\n\n".join(
            f"[{c['chunk_id']}] ({c['source_file']}):\n{c['text']}" for c in retrieved
        )
        user_prompt = self.prompt_spec["analysis_template"].format(
            building_id=building_id,
            building_name=b_info["name"],
            facility_type=b_info["facility_type"],
            area_sqm=b_info["area_sqm"],
            tariff_summary=f"{b_info['tariff_plan_id']} ($0.08 off-peak / $0.14 mid / $0.24 peak)",
            telemetry_summary=json.dumps(telemetry, indent=2),
            forecast_summary=json.dumps(
                {k: v for k, v in forecast.items() if k != "points"}, indent=2
            ),
            retrieved_context=context_text,
            user_query=user_query,
        )

        llm_output = self._call_llm(self.prompt_spec["system_prompt"], user_prompt)
        used_provider = self.settings.llm_provider if llm_output else "grounded_policy_engine"
        parsed = llm_output or self._grounded_fallback_analysis(
            building_id, bldg_ctx, telemetry, forecast, retrieved, user_query
        )

        app_map = {
            str(a["appliance_id"]): row_to_appliance(a)
            for a in bldg_ctx.get("appliances", [])
        }
        now = datetime.utcnow()
        saved_recs: list[dict[str, object]] = []
        guardrail_pass_count = 0

        for raw_rec in parsed.get("recommendations", []):
            app_id = raw_rec.get("appliance_id")
            rec = OptimizationRecommendation(
                rec_id=f"rec-{uuid.uuid4().hex[:8]}",
                building_id=building_id,
                appliance_id=str(app_id) if app_id else None,
                action_summary=str(raw_rec.get("action_summary", "Review HVAC schedule")),
                rationale=str(raw_rec.get("rationale", "")),
                recommended_setpoint_c=(
                    float(raw_rec["recommended_setpoint_c"])
                    if raw_rec.get("recommended_setpoint_c") is not None
                    else None
                ),
                estimated_savings_kwh_day=float(raw_rec.get("estimated_savings_kwh_day", 0.0)),
                estimated_cost_savings_usd_day=float(
                    raw_rec.get("estimated_cost_savings_usd_day", 0.0)
                ),
                confidence_score=float(raw_rec.get("confidence_score", 0.75)),
                risk_level=RiskLevel(str(raw_rec.get("risk_level", "low")).lower()),
                policy_citations=[str(c) for c in raw_rec.get("policy_citations", [])],
                created_at_utc=now,
            )
            checked = validate_recommendation_guardrails(
                rec,
                appliance=app_map.get(rec.appliance_id) if rec.appliance_id else None,
                valid_chunk_ids=valid_chunks,
            )
            if checked.guardrail_passed:
                guardrail_pass_count += 1
            insert_recommendation(checked, db_path=db_path)
            saved_recs.append(checked.model_dump(mode="json"))

        latency_ms = timer.elapsed_ms()
        self.monitor.record_trace(
            LLMOpsTrace(
                trace_id=trace_id,
                building_id=building_id,
                provider=used_provider,
                model=self.settings.llm_model,
                prompt_version=str(self.prompt_spec.get("version", "1.0.0")),
                latency_ms=latency_ms,
                retrieved_chunks=[str(c["chunk_id"]) for c in retrieved],
                recommendations_count=len(saved_recs),
                guardrail_pass_count=guardrail_pass_count,
            )
        )

        return {
            "trace_id": trace_id,
            "building_id": building_id,
            "provider": used_provider,
            "prompt_version": self.prompt_spec.get("version"),
            "latency_ms": latency_ms,
            "diagnosis": parsed.get("diagnosis", ""),
            "root_causes": parsed.get("root_causes", []),
            "uncertainty_note": parsed.get("uncertainty_note", ""),
            "retrieved_policies": retrieved,
            "recommendations": saved_recs,
        }
