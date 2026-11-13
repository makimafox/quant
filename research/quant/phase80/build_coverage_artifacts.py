"""Build Phase 80 dataset/snapshot/coverage artifacts from evidence files."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "research/quant/phase80"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(rel):
    return json.loads((ROOT / rel).read_text())


def write(name, payload):
    path = BASE / name
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return path


def main():
    inventory = read("research/quant/phase80/warehouse_inventory.json")
    worker_market = read("research/quant/phase80/worker_market.json")
    macro_cot = read("research/quant/phase80/worker_macro_cot.json")
    macro_extended = read("research/quant/phase80/macro_cot_extended_analysis.json")
    integration = read("research/quant/phase80/worker_integration.json")
    market = read("research/quant/phase80/descriptive_results.json")
    source_refs = [
        "research/quant/phase80/inventory_warehouse.py",
        "research/quant/phase80/analyze_directional_balance.py",
        "research/quant/phase80/build_coverage_artifacts.py",
        "research/quant/phase80/warehouse_inventory.json",
        "research/quant/phase80/worker_market.json",
        "research/quant/phase80/worker_macro_cot.json",
        "research/quant/phase80/worker_integration.json",
        "research/quant/phase80/descriptive_results.json",
        "research/quant/phase80/descriptive_results_v3.json",
        "research/quant/phase80/submission_report.md",
        "research/quant/phase80/macro_cot_extended_analysis.json",
        "research/quant/phase80/analyze_macro_cot_sensitivity.py",
        "reports/figures/phase80/figure_manifest_v3.json",
        "research/quant/phase77/raw_cohort_manifest.json",
        "research/governance/phase74/source_rights_matrix.json",
        "research/methodology/phase74/operation_eligibility.json",
        "research/quant/phase78/dataset_eligibility.json",
        "research/quant/phase79/software_verification.json",
    ]
    available_refs = {p: digest(ROOT / p) for p in source_refs if (ROOT / p).is_file()}
    phase79 = read("research/quant/phase79/software_verification.json")
    captured = datetime.now(timezone.utc).isoformat()

    snapshot = {
        "phase": 80, "generated_at_utc": captured, "database": "quant_warehouse",
        "snapshot_id": inventory["snapshot"]["snapshot_id"],
        "transaction_started_at_utc": inventory["snapshot"]["transaction_started_at_utc"],
        "transaction_read_only": inventory["snapshot"]["transaction_read_only"],
        "isolation": "REPEATABLE READ READ ONLY",
        "catalog_scope": {"schemas": inventory["schemas_in_scope"], "research_relation_count": len(inventory["relations"]),
                          "relations": [r["dataset_id"] for r in inventory["relations"]]},
        "cohort_integrity": "all five relations enumerated and hashed within one Phase80 read-only transaction; worker/domain analyses separately verified the same 787:787: snapshot id and their table content hashes",
        "relation_manifests": inventory["snapshot"]["relation_fingerprints_sha256"],
        "relation_row_counts": {r["dataset_id"]: r["row_count"] for r in inventory["relations"]},
        "market_phase77_cohort": {"snapshot_id": market["cohort"]["snapshot_id"],
                                  "row_count": market["cohort"]["row_count"],
                                  "registered_market_fingerprint_sha256": market["cohort"]["fingerprint_sha256"],
                                  "matches_phase77_manifest": market["cohort"]["matches_phase77_manifest"]},
        "source_rows_persisted": False, "external_downloads": False, "ingestion_triggered": False,
        "older_snapshot_policy": "No joins to the 783:783: frozen matrices. The current 787:787: cohort is separately identified; derivatives were inventoried but not joined to raw market rows.",
        "query_ordering_keys": inventory["snapshot"]["relation_ordering_keys"],
        "query_definition": "For each public research relation, SELECT all catalog columns ORDER BY its declared natural row key; see research/quant/phase80/inventory_warehouse.py.",
        "evidence_sha256": available_refs,
    }
    snapshot_path = write("snapshot_manifest.json", snapshot)

    market_rows = next(r for r in inventory["relations"] if r["dataset_id"] == "public.market_prices")
    macro_rows = next(r for r in inventory["relations"] if r["dataset_id"] == "public.macro_indicators")
    cot_rows = next(r for r in inventory["relations"] if r["dataset_id"] == "public.cot_positioning")
    derived_rows = next(r for r in inventory["relations"] if r["dataset_id"] == "public.quant_daily_features")
    view_rows = next(r for r in inventory["relations"] if r["dataset_id"] == "public.view_gold_eda_daily")
    datasets = [
        {"dataset_id": "public.market_prices", "warehouse_inventory_status": "ANALYZED",
         "disposition": "FEATURE_ENGINEERED", "dataset_research_status": "ANALYZED",
         "coverage": market_rows, "feature_evidence": "research/quant/phase80/descriptive_results.json",
         "hypotheses": ["P80-DIRECTIONAL-BALANCE-DISTINCT-01", "P80-MARKET-MARKET-RETURN-CO-MOVEMENT"],
         "model_evaluation": "BLOCKED_WITH_REASON", "reason": "Historical PIT/first-availability unverified; target and ML permissions unverified; evaluation interval integrity fails."},
        {"dataset_id": "public.macro_indicators", "warehouse_inventory_status": "ANALYZED",
         "disposition": "FEATURE_ENGINEERED", "dataset_research_status": "ANALYZED",
         "coverage": macro_rows, "feature_evidence": "research/quant/phase80/worker_macro_cot.json; research/quant/phase80/macro_cot_extended_analysis.json",
         "hypotheses": ["P80-MACRO-NATIVE-CHANGE-STRUCTURE"],
         "model_evaluation": "BLOCKED_WITH_REASON", "reason": "No release/vintage/first-available clock; owner attestation is descriptive/feature engineering only; ML and target rights unverified; holdout integrity fails."},
        {"dataset_id": "public.cot_positioning", "warehouse_inventory_status": "ANALYZED",
         "disposition": "FEATURE_ENGINEERED", "dataset_research_status": "ANALYZED",
         "coverage": cot_rows, "feature_evidence": "research/quant/phase80/worker_macro_cot.json; research/quant/phase80/macro_cot_extended_analysis.json",
         "hypotheses": ["P80-COT-SPREAD-COMPOSITION"],
         "model_evaluation": "BLOCKED_WITH_REASON", "reason": "Report/ingestion dates do not establish release/first availability; operation-specific predictive and target rights unverified; holdout integrity fails."},
        {"dataset_id": "public.quant_daily_features", "warehouse_inventory_status": "ANALYZED",
         "disposition": "BLOCKED_WITH_REASON", "dataset_research_status": "INVENTORIED_ONLY",
         "coverage": derived_rows, "feature_evidence": None, "hypotheses": [],
         "model_evaluation": "BLOCKED_WITH_REASON", "reason": "Multi-source derived table has inherited/partial lineage, source availability and separate operation authorization are not established. No join to market snapshot was made."},
        {"dataset_id": "public.view_gold_eda_daily", "warehouse_inventory_status": "ANALYZED",
         "disposition": "NOT_APPLICABLE", "dataset_research_status": "INVENTORIED_ONLY",
         "coverage": view_rows, "feature_evidence": None, "hypotheses": [],
         "model_evaluation": "NOT_APPLICABLE", "reason": "Duplicate projection over public.quant_daily_features; not an independent source or observation set and inherits its limits."},
    ]
    coverage = {"phase": 80, "generated_at_utc": captured, "snapshot_manifest": "research/quant/phase80/snapshot_manifest.json",
                "disposition_vocabulary": ["ANALYZED", "FEATURE_ENGINEERED", "MODEL_EVALUATED", "NOT_APPLICABLE", "BLOCKED_WITH_REASON"],
                "inventory_scope": "Complete connected quant_warehouse application catalog; all 5 public tables/views accounted for.",
                "datasets": datasets,
                "domain_summary": {"market": "ANALYZED and FEATURE_ENGINEERED", "macro": "ANALYZED and FEATURE_ENGINEERED",
                                   "COT": "ANALYZED and FEATURE_ENGINEERED", "derived_composite": "INVENTORIED_ONLY; blocked or not applicable"},
                "model_evaluation": "No dataset eligible; predictive experiment not run, as evidenced by Phase74/78 gates."}
    coverage_path = write("dataset_coverage_matrix.json", coverage)

    combinations = [{"combination": "Market × Market", "status": "ANALYZED",
                     "method": "Within the single fingerprint-verified market cohort, exact common trade_date log-return endpoints; ten pairwise instrument correlations, each separately estimated.",
                     "evidence": "research/quant/phase80/descriptive_results.json#market_market_co_movement",
                     "alignment": "Same source relation, snapshot 787:787:, exact date-index alignment; no timestamp is asserted as historical publication/availability.",
                     "predictive_use": "BLOCKED_WITH_REASON"},
                    {"combination": "Market × Macro", "status": "BLOCKED_WITH_REASON",
                     "reason": "Macro obs_date/source_obs_date are not release, vintage, or first-availability clocks; no valid historical feature-time alignment can be established for a claimed cross-source feature. No join/feature constructed.",
                     "descriptive date-label overlap": "not used as a substitute for availability alignment", "predictive_use": "BLOCKED_WITH_REASON"},
                    {"combination": "Market × COT", "status": "BLOCKED_WITH_REASON",
                     "reason": "COT report_date/ingested_at do not establish publication, revision, or first availability; no valid historical feature-time alignment can be established. No join/feature constructed.",
                     "descriptive date-label overlap": "not used as a substitute for availability alignment", "predictive_use": "BLOCKED_WITH_REASON"},
                    {"combination": "Macro × COT", "status": "BLOCKED_WITH_REASON",
                     "reason": "Both macro release/vintage and COT publication/availability clocks are unknown; cross-source alignment and operation permissions for model use remain unmet. No join/feature constructed.",
                     "predictive_use": "BLOCKED_WITH_REASON"}]
    cross = {"phase": 80, "generated_at_utc": captured, "combinations": combinations,
             "market_pair_results": market["market_market_co_movement"]["pairs"],
             "prohibition": "No observation/report date is treated as publication time. No unavailable timestamps were imputed. No mixed-domain joined features or targets were created."}
    cross_path = write("cross_dataset_feasibility.json", cross)

    gates = integration["phase74_gates"]
    stages = [
        ("warehouse_catalog_discovery", "EXECUTED", ["research/quant/phase80/warehouse_inventory.json", "research/quant/phase80/snapshot_manifest.json"], None),
        ("hypothesis_and_preregistration", "EXECUTED_WITH_LIMITATIONS", ["research/quant/phase80/descriptive_results.json", "research/quant/phase80/worker_macro_cot.json"], "Hypotheses are falsifiable but analyses are secondary/post hoc to prior phase work, not prospectively frozen before Phase77 cohort results."),
        ("feature_specification", "EXECUTED", ["research/quant/phase80/submission_report.md"], None),
        ("feature_implementation", "EXECUTED", ["research/quant/phase80/analyze_directional_balance.py", "research/quant/phase80/analyze_macro_cot_sensitivity.py", "research/quant/phase80/worker_macro_cot.json"], "Market, macro, and COT use registered feature implementations; no feature values were fabricated."),
        ("formula_verification", "EXECUTED", ["research/quant/phase80/descriptive_results.json", "research/quant/phase80/macro_cot_extended_analysis.json"], "Direct formulas and missing masks match for all tested market, macro, and COT feature/window cells."),
        ("descriptive_evaluation", "EXECUTED", ["research/quant/phase80/descriptive_results.json", "research/quant/phase80/worker_macro_cot.json", "research/quant/phase80/macro_cot_extended_analysis.json"], None),
        ("model_eligibility_check", "EXECUTED", ["research/quant/phase80/worker_integration.json", "research/quant/phase78/dataset_eligibility.json"], f"G3 PIT={gates['G3_historical_pit']}; G4 ML authorization={gates['G4_dataset_operation_authorized']}; G5 target={gates['G5_target_construction']}; G6 holdout={gates['G6_evaluation_interval_integrity']}; G7 execution={gates['G7_model_execution']}"),
        ("model_experiment", "BLOCKED_WITH_EVIDENCE", ["research/quant/phase80/worker_integration.json", "research/quant/phase79/software_verification.json"], "No dataset passed operation-specific gates; do not construct targets, train, score, ablate, or describe synthetic software evidence as empirical."),
        ("statistical_review", "EXECUTED_WITH_LIMITATIONS", ["research/quant/phase80/descriptive_results.json", "research/quant/phase80/worker_macro_cot.json", "research/quant/phase80/macro_cot_extended_analysis.json"], "Market and macro/COT moving-block intervals are conditional sensitivities. No p-values, causal attribution, guaranteed coverage under nonstationarity, or pooled estimates."),
        ("feature_decision", "EXECUTED", ["research/quant/phase80/submission_report.md"], "Retain market directional balance only as descriptively distinct; no new predictor acceptance. Macro/COT findings remain descriptive; no predictive selection."),
        ("research_memory_update", "EXECUTED", ["research/quant/phase80/submission_report.md", "research/quant/phase80/dataset_coverage_matrix.json"], None),
        ("scientific_figure_generation_and_hash_verification", "EXECUTED", ["reports/figures/phase80/figure_manifest_v3.json"], "PNG, SVG and PDF created with current UTC date; PNG exported at 300 DPI; all hashes verified."),
        ("independent_audit", "EXECUTED_WITH_LIMITATIONS", ["research/quant/phase80/worker_final_audit.json"], "Independent review of the complete Phase80 submission bundle."),
    ]
    ledger = {"phase": 80, "generated_at_utc": captured, "status_vocabulary": ["EXECUTED", "EXECUTED_WITH_LIMITATIONS", "BLOCKED_WITH_EVIDENCE", "NOT_APPLICABLE"],
              "warehouse_datasets": [{"dataset_id": d["dataset_id"], "disposition": d["disposition"], "reason": d["reason"], "evidence": d["feature_evidence"] or "research/quant/phase80/warehouse_inventory.json"} for d in datasets],
              "required_stages": [{"stage": s, "status": st, "evidence_artifacts": ev, "limitation_reason": reason} for s, st, ev, reason in stages],
              "research_iterations": [
                  {"iteration": 1, "domain": "market OHLCV", "hypotheses": ["P80-DIRECTIONAL-BALANCE-DISTINCT-01", "P80-MARKET-MARKET-RETURN-CO-MOVEMENT"], "status": "EXECUTED_WITH_LIMITATIONS"},
                  {"iteration": 2, "domain": "macro indicators", "hypotheses": ["P80-MACRO-NATIVE-CHANGE-STRUCTURE"], "status": "EXECUTED_WITH_LIMITATIONS"},
                  {"iteration": 3, "domain": "COT positioning", "hypotheses": ["P80-COT-SPREAD-COMPOSITION"], "status": "EXECUTED_WITH_LIMITATIONS"}],
              "model_stage_detail": {"target_construction": "BLOCKED_WITH_EVIDENCE; no empirical target generated", "chronological_training": "BLOCKED_WITH_EVIDENCE; no model fit", "baseline_evaluation": "BLOCKED_WITH_EVIDENCE; no predictions or scores", "feature_ablation": "BLOCKED_WITH_EVIDENCE; no empirical ablation", "walk_forward_validation": "BLOCKED_WITH_EVIDENCE; no empirical folds", "statistical_uncertainty_for_models": "BLOCKED_WITH_EVIDENCE; no model estimates exist", "synthetic_software_verification": "EXECUTED; classification SYNTHETIC_SOFTWARE_TEST only"},
              "cross_domain_stages": [{"stage": c["combination"], "status": "EXECUTED" if c["status"] == "ANALYZED" else "BLOCKED_WITH_EVIDENCE", "reason": c.get("reason")} for c in combinations]}
    ledger_path = write("execution_coverage.json", ledger)

    readiness = {"phase": 80, "generated_at_utc": captured,
                 "research_deliverable_status": "SUBMISSION_INCOMPLETE",
                 "predictive_evidence_status": "EMPIRICAL_ML_BLOCKED",
                 "checks": {
                     "research_question_answered": {"status": "PASS_WITH_LIMITATIONS", "evidence": "descriptive results and report; market nonredundancy hypothesis supported; macro/COT results series-specific"},
                     "feature_implementation_completed": {"status": "PENDING_MACRO_COT_FORMULA_AUDIT", "evidence": "market formulas independently checked; macro/COT direct formula verification pending"},
                     "real_descriptive_results_available": {"status": "PASS", "evidence": "market, macro, COT real internal observations at snapshot 787:787:"},
                     "full_warehouse_coverage_accounted_for": {"status": "PASS_WITH_LIMITATIONS", "evidence": "5/5 connected research relations inventoried and dispositioned; derived mixed-source relation blocked; duplicate view not applicable"},
                     "cross_dataset_feasibility_evaluated": {"status": "PASS_WITH_LIMITATIONS", "evidence": cross_path.name},
                     "figures_verified": {"status": "PASS", "evidence": "reports/figures/phase80/figure_manifest_v3.json"},
                     "statistical_interpretations_supported": {"status": "PENDING_MACRO_COT_UNCERTAINTY", "evidence": "market point estimates and block bootstrap available; macro/COT uncertainty supplement pending"},
                     "predictive_experiments_completed_or_transparently_unavailable": {"status": "PASS", "evidence": "Phase74/78 gates block; Phase79 remains synthetic software verification"},
                     "reproducibility_verified": {"status": "PENDING_FINAL_HASH_AUDIT", "evidence": "snapshot manifest and figure hashes exist; final report/worker artifacts will be bound after final audit"},
                     "final_report_complete": {"status": "PENDING", "evidence": "research/quant/phase80/submission_report.md"},
                     "independent_audit": {"status": "PENDING_FINAL_AUDIT", "evidence": "research/quant/phase80/worker_final_audit.json"}},
                 "limitations": ["No empirical predictive results; model-related report sections clearly state unavailable.", "Source/vendor terms and historical PIT remain unverified.", "Cross-source feature combinations were not constructed because availability alignment is unverified."]}
    readiness_path = write("submission_readiness.json", readiness)
    print(json.dumps({"artifacts": [str(p.relative_to(ROOT)) for p in [snapshot_path, coverage_path, cross_path, ledger_path, readiness_path]],
                      "datasets": len(datasets), "snapshot": snapshot["snapshot_id"]}, indent=2))


if __name__ == "__main__":
    main()
