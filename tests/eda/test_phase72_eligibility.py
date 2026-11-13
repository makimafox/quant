"""Phase72 operation-scoped gate and Phase71 compatibility tests."""
from __future__ import annotations

from quant.eda.features.benchmark.eligibility import EligibilityEvidence, evaluate_eligibility


def test_phase71_descriptive_eligibility_contract_remains_compatible() -> None:
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices",
        feature_engineering_verified=True,
        source_lineage_verified=True,
        dataset_authorized=True,
        authorization_by_operation={"descriptive_feature_engineering": True},
    )
    result = evaluate_eligibility(evidence, operation="descriptive_feature_engineering")
    assert result["status"] == "ELIGIBLE"
    assert result["gates"]["G3_historical_pit_verified"]["status"] == "UNKNOWN"
    assert result["gates"]["G5_target_construction_eligible"]["status"] == "NOT_APPLICABLE"
    assert result["gates"]["G8_independent_research_audit"]["status"] == "NOT_APPLICABLE"


def test_missing_predictive_authorization_blocks_model_execution() -> None:
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices",
        feature_engineering_verified=True,
        source_lineage_verified=True,
        historical_pit_verified=True,
        dataset_authorized=True,
        authorization_by_operation={"descriptive_feature_engineering": True},
        target_construction_eligible=True,
        evaluation_interval_integrity_verified=True,
        evaluation_interval_previously_exposed=False,
        model_execution_eligible=True,
    )
    result = evaluate_eligibility(evidence, operation="model_execution")
    assert result["status"] == "INELIGIBLE"
    assert result["gates"]["G4_dataset_and_operation_authorized"]["status"] == "UNKNOWN"


def test_explicitly_denied_operation_authorization_fails_closed() -> None:
    evidence = EligibilityEvidence(
        dataset_id="public.market_prices",
        feature_engineering_verified=True,
        source_lineage_verified=True,
        historical_pit_verified=True,
        dataset_authorized=True,
        authorization_by_operation={"model_execution": False},
        target_construction_eligible=True,
        evaluation_interval_integrity_verified=True,
        evaluation_interval_previously_exposed=False,
        model_execution_eligible=True,
    )
    result = evaluate_eligibility(evidence, operation="model_execution")
    assert result["status"] == "INELIGIBLE"
    assert result["gates"]["G4b_operation_authorized"]["status"] == "FAIL"


def test_unknown_or_exposed_test_interval_cannot_pass_g6() -> None:
    unknown = EligibilityEvidence(
        dataset_id="public.market_prices", evaluation_interval_integrity_verified=True,
        evaluation_interval_previously_exposed=None,
    )
    exposed = EligibilityEvidence(
        dataset_id="public.market_prices", evaluation_interval_integrity_verified=True,
        evaluation_interval_previously_exposed=True,
    )
    assert evaluate_eligibility(unknown, operation="model_execution")["gates"][
        "G6_evaluation_interval_integrity_verified"]["status"] == "UNKNOWN"
    assert evaluate_eligibility(exposed, operation="model_execution")["gates"][
        "G6_evaluation_interval_integrity_verified"]["status"] == "FAIL"


def test_g8_cannot_pass_before_completed_evaluation_or_without_independent_audit() -> None:
    before = EligibilityEvidence(
        dataset_id="public.market_prices", evaluation_completed=False,
        independent_research_audit_completed=True,
    )
    pending = EligibilityEvidence(
        dataset_id="public.market_prices", evaluation_completed=True,
        independent_research_audit_completed=None,
    )
    passed = EligibilityEvidence(
        dataset_id="public.market_prices", evaluation_completed=True,
        independent_research_audit_completed=True,
    )
    assert evaluate_eligibility(before, operation="research_acceptance")["gates"][
        "G8_independent_research_audit"]["status"] == "NOT_APPLICABLE"
    assert evaluate_eligibility(pending, operation="research_acceptance")["gates"][
        "G8_independent_research_audit"]["status"] == "UNKNOWN"
    assert evaluate_eligibility(passed, operation="research_acceptance")["gates"][
        "G8_independent_research_audit"]["status"] == "PASS"
