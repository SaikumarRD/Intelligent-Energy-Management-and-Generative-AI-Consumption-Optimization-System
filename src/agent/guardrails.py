from __future__ import annotations

from typing import Optional

from src.models.domain import Appliance, ApprovalStatus, OptimizationRecommendation, RiskLevel


MIN_SAFE_SETPOINT_C = 19.0
MAX_SAFE_SETPOINT_C = 26.5


def validate_recommendation_guardrails(
    rec: OptimizationRecommendation,
    appliance: Optional[Appliance] = None,
    valid_chunk_ids: Optional[set[str]] = None,
) -> OptimizationRecommendation:
    """
    Enforce Responsible AI rules before surfacing any recommendation to operators:
    1. All AI-generated actions remain `pending` until a human approves.
    2. HVAC/Chiller setpoints stay within ASHRAE comfort/safety bounds.
    3. Non-controllable industrial lines cannot be automatically scheduled for shed.
    4. Recommendations must carry grounded policy/manual citations.
    """
    issues: list[str] = []
    passed = True

    # Mandatory HITL enforcement
    rec.approval_status = ApprovalStatus.PENDING

    if rec.recommended_setpoint_c is not None:
        low = appliance.min_setpoint_c if (appliance and appliance.min_setpoint_c is not None) else MIN_SAFE_SETPOINT_C
        high = appliance.max_setpoint_c if (appliance and appliance.max_setpoint_c is not None) else MAX_SAFE_SETPOINT_C
        if rec.recommended_setpoint_c < low or rec.recommended_setpoint_c > high:
            passed = False
            issues.append(
                f"Setpoint {rec.recommended_setpoint_c}°C violates comfort/equipment bounds [{low}°C, {high}°C]."
            )

    if appliance is not None and not appliance.controllable:
        passed = False
        rec.risk_level = RiskLevel.HIGH
        issues.append(
            f"Appliance {appliance.appliance_id} is marked non-controllable; manual engineering sign-off required."
        )

    if not rec.policy_citations:
        passed = False
        issues.append("Missing RAG policy/equipment manual citations.")
    elif valid_chunk_ids is not None:
        unknown = [c for c in rec.policy_citations if c not in valid_chunk_ids]
        if unknown:
            passed = False
            issues.append(f"Unverified citation IDs removed/flagged: {unknown}")

    if rec.confidence_score < 0.60:
        if rec.risk_level == RiskLevel.LOW:
            rec.risk_level = RiskLevel.MEDIUM
        issues.append("Low model confidence (<0.60); verify meter baseline before approval.")

    rec.guardrail_passed = passed
    rec.guardrail_notes = " | ".join(issues) if issues else "Passed all Responsible AI & ASHRAE safety checks."
    return rec
