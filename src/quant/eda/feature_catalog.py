"""Candidate feature catalog and validation based shortlist for local-file EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.eda.volatility import _safe_float


def _feature_coverage(frame: pd.DataFrame | None, name: str) -> dict[str, Any] | None:
    if frame is None or name not in frame:
        return None
    observed = frame[name].notna()
    result: dict[str, Any] = {
        "available_rows": int(observed.sum()),
        "total_rows": int(len(frame)),
        "fraction_available": _safe_float(observed.mean()) if len(frame) else None,
    }
    if "evaluation_partition" in frame:
        result["by_partition"] = {}
        for partition, indices in frame.groupby(
            "evaluation_partition", sort=True
        ).groups.items():
            part_observed = frame.loc[indices, name].notna()
            result["by_partition"][str(partition)] = {
                "available_rows": int(part_observed.sum()),
                "total_rows": int(len(indices)),
                "fraction_available": _safe_float(part_observed.mean())
                if len(indices)
                else None,
            }
    return result


def _feature_catalog(
    evaluation: dict[str, Any],
    horizon: int,
    cross_specs: dict[str, dict[str, Any]],
    feature_frame: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    specs = {
        "return_lag_1": (
            "log(close[t-1]/close[t-2])",
            "1 prior native return",
            "past return history; actual bar availability unverified",
        ),
        "return_lag_2": (
            "log(close[t-2]/close[t-3])",
            "2 prior native returns",
            "past return history; actual bar availability unverified",
        ),
        "return_lag_5": (
            "log(close[t-5]/close[t-6])",
            "5 prior native returns",
            "past return history; actual bar availability unverified",
        ),
        "return_lag_20": (
            "log(close[t-20]/close[t-21])",
            "20 prior native returns",
            "past return history; actual bar availability unverified",
        ),
        "momentum_5": (
            "sum of five log returns ending at t-1",
            "5 native observations",
            "past-only; actual bar availability unverified",
        ),
        "momentum_20": (
            "sum of twenty log returns ending at t-1",
            "20 native observations",
            "past-only; actual bar availability unverified",
        ),
        "momentum_60": (
            "sum of sixty log returns ending at t-1",
            "60 native observations",
            "past-only; actual bar availability unverified",
        ),
        "volatility_5": (
            "sample standard deviation of prior five log returns",
            "5 native observations",
            "past-only; actual bar availability unverified",
        ),
        "volatility_20": (
            "sample standard deviation of prior twenty log returns",
            "20 native observations",
            "past-only; actual bar availability unverified",
        ),
        "volatility_60": (
            "sample standard deviation of prior sixty log returns",
            "60 native observations",
            "past-only; actual bar availability unverified",
        ),
        "mean_reversion_z_20": (
            "(close[t-1] - mean(close[t-20:t-1])) / std(close[t-20:t-1])",
            "20 prior closes",
            "past-only; actual bar availability unverified",
        ),
        "drawdown_20": (
            "close[t-1] / max(close[t-20:t-1]) - 1",
            "20 prior closes",
            "past-only; actual bar availability unverified",
        ),
        "absolute_return_q95_60": (
            "95th percentile of absolute log returns over t-60..t-1",
            "60 prior returns",
            "past-only; actual bar availability unverified",
        ),
        "return_autocorr_20": (
            "Pearson correlation of adjacent returns within returns t-20..t-1",
            "20 prior log returns",
            "past-only; actual bar availability unverified",
        ),
        "high_volatility_regime": (
            "volatility_20[t] > trailing 75th percentile of prior volatility_20 values",
            "20-return volatility; threshold uses up to 252 prior observations",
            "past-only; actual bar availability unverified",
        ),
        "weekday_sin": (
            "sin(2*pi*weekday(timestamp[t])/7)",
            "current date label",
            "date label only; provider session timezone and weekday calendar meaning unverified",
        ),
        "weekday_cos": (
            "cos(2*pi*weekday(timestamp[t])/7)",
            "current date label",
            "date label only; provider session timezone and weekday calendar meaning unverified",
        ),
        "month_sin": (
            "sin(2*pi*(month(timestamp[t])-1)/12)",
            "current date label",
            "date label only; provider session timezone and calendar meaning unverified",
        ),
        "month_cos": (
            "cos(2*pi*(month(timestamp[t])-1)/12)",
            "current date label",
            "date label only; provider session timezone and calendar meaning unverified",
        ),
    }
    evidence = {row["feature"]: row for row in evaluation.get("features", [])}
    catalog = []
    for name, (formula, window, availability) in specs.items():
        calendar_feature = name in {
            "weekday_sin",
            "weekday_cos",
            "month_sin",
            "month_cos",
        }
        rationale = (
            "Tests recurring weekday or month seasonality using a continuous cyclic encoding."
            if calendar_feature
            else "Tests whether lagged volatility state contributes to next-return prediction."
            if name == "high_volatility_regime"
            else "Tests whether distance from a recent prior peak contains information about future return or risk."
            if name == "drawdown_20"
            else "Tests whether the trailing upper tail of absolute returns contains information about future risk."
            if name == "absolute_return_q95_60"
            else "Tests whether short-run linear dependence in prior returns contains information about future returns."
            if name == "return_autocorr_20"
            else "Tests whether the prior close's deviation from its trailing mean predicts reversal or continuation."
            if name == "mean_reversion_z_20"
            else "Prespecified univariate price-history hypothesis for descriptive screening."
        )
        catalog.append(
            {
                "feature": name,
                "formula": formula,
                "input_columns": ["timestamp"] if calendar_feature else ["close"],
                "window": window,
                "target": f"future_log_return_{horizon}",
                "horizon_native_observations": horizon,
                "availability_lag": availability,
                "rationale": rationale,
                "coverage": _feature_coverage(feature_frame, name),
                "oos_evidence": evidence.get(name, {}),
                "stability_concerns": [
                    "three expanding validation folds may disagree",
                    "nonstationarity and regime drift",
                    "many correlated candidate tests",
                ],
                "caveat": (
                    "Candidate only; session timezone and calendar meaning are unverified, and execution timing, turnover and profitability are not established."
                    if calendar_feature
                    else "Candidate only; forecast availability, execution timing, turnover and profitability are not established."
                ),
                "decision": "exploratory_candidate_not_selected",
            }
        )
    for name, spec in cross_specs.items():
        catalog.append(
            {
                "feature": name,
                "formula": spec["formula"],
                "input_columns": spec["input_columns"],
                "window": spec["window"],
                "target": f"future_log_return_{horizon}",
                "horizon_native_observations": horizon,
                "availability_lag": spec["availability"],
                "coverage": _feature_coverage(feature_frame, name),
                "rationale": spec["rationale"],
                "oos_evidence": evidence.get(name, {}),
                "stability_concerns": spec["stability_concerns"],
                "caveat": spec["caveat"],
                "decision": "exploratory_candidate_not_selected",
            }
        )
    for row in catalog:
        row["origin_time_semantics"] = (
            "timestamp is the input observation label; it is not asserted to be a decision time"
        )
        row["decision_time_column"] = "decision_time"
        row["decision_time_status"] = "unknown_source_availability"
        calendar_feature = row["feature"].startswith(("weekday_", "month_"))
        cross_asset = row["feature"].startswith(("cross_", "relative_", "spread_"))
        name = row["feature"]
        if calendar_feature:
            failure_modes = [
                "date label may not match the provider session calendar or local timezone",
                "cyclic calendar patterns can be unstable and are exposed to multiple testing",
            ]
            leakage_checks = [
                "derived only from the current date label",
                "no future price values enter the encoding",
            ]
        elif cross_asset:
            failure_modes = [
                "source sessions may be asynchronous or mismatched",
                "prior date label does not prove source observation was available",
                "stale cross-asset observations can distort the relationship",
            ]
            leakage_checks = [
                "source date label is strictly before gold origin",
                "cross-asset observation age is capped at three calendar days",
                "source finalization and available_at remain unverified",
            ]
        elif name == "log_volume_lag_1":
            failure_modes = [
                "provider volume may not represent executable liquidity",
                "missing, non-positive or non-observed volume excludes the candidate",
            ]
            leakage_checks = [
                "volume is shifted by one native row",
                "only positive observed volume is admitted",
                "bar completion remains unverified",
            ]
        elif name == "parkinson_volatility_20":
            failure_modes = [
                "invalid or session-misaligned high/low values distort the range estimator",
                "the estimator omits drift and may be biased under jumps",
                "OHLC source provenance and bar completion remain unverified",
            ]
            leakage_checks = [
                "feature uses the 20 high/low ranges strictly before the origin row",
                "invalid OHLC observations create missing windows rather than being filled",
                "source availability and bar completion remain unverified",
            ]
        elif name == "drawdown_20":
            failure_modes = [
                "short lookback can make drawdown highly path-dependent",
                "20-row close history inherits any source-session or revision errors",
            ]
            leakage_checks = [
                "rolling peak uses only closes from t-20 through t-1",
                "current and future closes are excluded from the predictor",
            ]
        elif name == "absolute_return_q95_60":
            failure_modes = [
                "upper-tail quantile is noisy with a 60-observation window",
                "one extreme return can dominate the estimate",
                "historical bar timing remains unverified",
            ]
            leakage_checks = [
                "absolute-return sample uses returns t-60 through t-1",
                "current and future returns are excluded from the predictor",
            ]
        elif name == "return_autocorr_20":
            failure_modes = [
                "lag-one correlation is noisy with only 19 adjacent return pairs",
                "near-constant returns make the statistic undefined",
                "linear dependence may miss nonlinear predictability",
            ]
            leakage_checks = [
                "20-return window contains only returns t-20 through t-1",
                "current and future returns are excluded from the predictor",
                "zero-variance pair sequences remain missing",
            ]
        elif name == "mean_reversion_z_20":
            failure_modes = [
                "price levels may be nonstationary",
                "rolling mean and scale can shift across regimes",
                "near-zero rolling scale may make z-scores unstable",
            ]
            leakage_checks = [
                "window contains only the 20 prior closes through t-1",
                "feature is not fit using validation or diagnostic rows",
            ]
        elif name == "high_volatility_regime":
            failure_modes = [
                "threshold may drift as volatility regimes change",
                "state classification can be sensitive to the trailing sample",
            ]
            leakage_checks = [
                "volatility uses prior returns",
                "75th-percentile threshold uses only trailing prior volatility observations",
            ]
        elif name.startswith("volatility_"):
            failure_modes = [
                "sample standard deviation is sensitive to outliers",
                "volatility clustering and regime changes can weaken stability",
            ]
            leakage_checks = [
                "rolling sample uses only prior returns ending at t-1",
                "scaling/selection is computed within training partitions",
            ]
        else:
            failure_modes = [
                "return predictability may be weak or nonstationary",
                "overlapping targets and correlated candidate tests reduce effective information",
            ]
            leakage_checks = [
                "input returns end before origin t",
                "chronological folds purge overlapping label intervals",
            ]
        row.update(
            {
                "source_dataset": "timestamp_labels"
                if calendar_feature
                else "market_prices"
                if not cross_asset
                else "cross_asset_market_prices",
                "source_key": "timestamp" if calendar_feature else "asset,timestamp",
                "source_grain": "date-label observation"
                if calendar_feature
                else "native asset observation",
                "units": "dimensionless cyclic encoding"
                if calendar_feature
                else "log return / decimal-price-derived statistic",
                "clock_semantics": "date label only; source clock and available_at unknown",
                "structural_timing_status": "date_label_only"
                if calendar_feature
                else "uses_prior_rows_by_construction",
                "uses_only_prior_rows": not calendar_feature,
                "point_in_time_status": "UNVERIFIED",
                "predictive_eligibility": "BLOCKED",
                "eligibility_reason": "source bar completion and per-record available_at are not authenticated",
                "maximum_observation_age": row.get("availability_lag", "unknown"),
                "null_policy": "retain missing values; report coverage; no silent forward fill or imputation",
                "missingness": {
                    "coverage": row.get("coverage"),
                    "policy": "retain missing values and report overall/partition coverage; no silent forward fill or imputation",
                },
                "revision_policy": "unknown; source vintage and correction history unavailable",
                "expected_latency": "unknown",
                "compute_cost": "O(n) rolling features; exact per-feature cost depends on window",
                "computational_cost": {
                    "time_complexity": "O(n) over selected native observations",
                    "memory_complexity": "O(n) for the materialized feature column",
                    "notes": "cross-asset candidates also require keyed time alignment"
                    if cross_asset
                    else "rolling window sizes are fixed in the candidate definition",
                },
                "timing_assumption": row.get("availability_lag"),
                "expected_mechanism": row.get("rationale"),
                "failure_modes": failure_modes,
                "leakage_checks": leakage_checks,
                "label_interval": f"(timestamp[t], timestamp[t+{horizon}]] native observations",
                "execution_delay": "unknown; no executable decision/fill timestamp",
            }
        )
    return catalog


def _prioritized_shortlist(
    evaluation: dict[str, Any], catalog: list[dict[str, Any]], limit: int = 5
) -> dict[str, Any]:
    """Create an explicit research queue from validation rankings without selecting features."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    catalog_by_name = {row["feature"]: row for row in catalog}
    ranked = sorted(
        (
            row
            for row in evaluation.get("features", [])
            if row.get("status") == "completed"
        ),
        key=lambda row: row.get("validation_improvement_vs_baseline", -np.inf),
        reverse=True,
    )
    candidates = []
    for rank, evidence in enumerate(ranked[:limit], start=1):
        spec = catalog_by_name.get(evidence["feature"], {})
        candidates.append(
            {
                "rank": rank,
                "feature": evidence["feature"],
                "formula": spec.get("formula"),
                "input_columns": spec.get("input_columns"),
                "window": spec.get("window"),
                "availability_lag": spec.get("availability_lag"),
                "target": spec.get("target"),
                "horizon_native_observations": spec.get("horizon_native_observations"),
                "rationale": spec.get("rationale"),
                "coverage": spec.get("coverage"),
                "validation_rmse_improvement_vs_baseline": evidence.get(
                    "validation_improvement_vs_baseline"
                ),
                "folds_with_positive_improvement": evidence.get(
                    "folds_with_positive_improvement"
                ),
                "fold_count": evidence.get("fold_count"),
                "validation_loss_p_value_holm": evidence.get(
                    "validation_loss_p_value_holm"
                ),
                "research_history_holm_p_value": evidence.get(
                    "research_history_holm_p_value"
                ),
                "multi_horizon_holm_p_value": evidence.get(
                    "multi_horizon_holm_p_value"
                ),
                "research_suite_history_holm_p_value": evidence.get(
                    "research_suite_history_holm_p_value"
                ),
                "fold_evidence": evidence.get("folds"),
                "stability_concerns": spec.get("stability_concerns"),
                "caveat": spec.get("caveat"),
                "decision": "exploratory_research_queue_not_selected",
            }
        )
    return {
        "status": "completed" if candidates else "skipped",
        "ranking_basis": evaluation.get("ranking_basis"),
        "limit": limit,
        "multiplicity_context": {
            "within_run": evaluation.get("multiple_testing"),
            "persisted_matching_history": {
                key: evaluation.get("persisted_search_history_adjustment", {}).get(key)
                for key in (
                    "family_scope",
                    "matching_prior_run_count",
                    "matching_prior_candidate_count",
                    "family_hypothesis_count",
                    "reported_raw_p_value_count",
                    "unavailable_p_values_counted_as_one",
                    "limitations",
                )
            },
            "persisted_garch_fold_history": {
                key: evaluation.get("persisted_garch_search_adjustment", {}).get(key)
                for key in (
                    "family_scope",
                    "matching_prior_run_count",
                    "matching_prior_fold_hypothesis_count",
                    "family_hypothesis_count",
                    "reported_raw_p_value_count",
                    "unavailable_p_values_counted_as_one",
                    "limitations",
                )
            },
            "multi_horizon_suite": {
                key: evaluation.get("multi_horizon_search_adjustment", {}).get(key)
                for key in (
                    "suite_id",
                    "family_scope",
                    "horizons_native_observations",
                    "family_hypothesis_count",
                    "reported_raw_p_value_count",
                    "unavailable_p_values_counted_as_one",
                    "limitations",
                )
            },
            "persisted_suite_history": {
                key: evaluation.get("persisted_suite_history_adjustment", {}).get(key)
                for key in (
                    "family_scope",
                    "matching_prior_suite_count",
                    "matching_prior_run_count",
                    "matching_prior_hypothesis_count",
                    "current_hypothesis_count",
                    "family_hypothesis_count",
                    "reported_raw_p_value_count",
                    "unavailable_p_values_counted_as_one",
                    "limitations",
                )
            },
        },
        "selection_status": "No feature is selected by this shortlist; candidates require independent availability validation and prospective confirmation.",
        "candidates": candidates,
    }
