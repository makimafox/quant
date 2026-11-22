"""Local-file financial EDA with causal candidate features and run-scoped artifacts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "quant-eda-mplconfig")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from quant.eda.precommitted_holdout import (  # noqa: E402
    run_precommitted_holdout_eda_impl as _run_precommitted_holdout_eda,
)
from quant.eda.local_data import load_series_impl as _load_local_series  # noqa: E402
from quant.eda.history_adjustment import (  # noqa: E402
    _persisted_garch_search_adjustment as _persisted_garch_search_adjustment,
    _persisted_search_history_adjustment as _persisted_search_history_adjustment,
    _persisted_suite_history_adjustment as _persisted_suite_history_adjustment,
)
from quant.eda.diagnostics import (  # noqa: E402
    _seasonality_diagnostics as _seasonality_diagnostics,
    build_cross_asset_analysis as _build_cross_asset_analysis,
)
from quant.eda.provenance import (  # noqa: E402
    PIT_SOURCE_CONTRACTS as PIT_SOURCE_CONTRACTS,
    _holdout_collection_plan as _holdout_collection_plan,
    _observed_clock_metadata as _observed_clock_metadata,
    _portable_path as _portable_path,
    _sha256 as _sha256,
    _source_provenance as _source_provenance,
    _timing_schema_audit as _timing_schema_audit,
)
from quant.eda.feature_catalog import (  # noqa: E402
    _feature_catalog as _feature_catalog,
    _feature_coverage as _feature_coverage,
    _prioritized_shortlist as _prioritized_shortlist,
)
from quant.eda.evaluation import (  # noqa: E402
    _cost_sensitivity as _cost_sensitivity,
    _evaluate as _evaluate,
    _evaluate_external_holdout as _evaluate_external_holdout,
    _evaluation_partitions as _evaluation_partitions,
    _highly_correlated_pairs as _highly_correlated_pairs,
)
from quant.eda.volatility import (  # noqa: E402
    _fit_garch11 as _fit_garch11,
    _garch_volatility_walk_forward as _garch_volatility_walk_forward,
    _hac_mean_test as _hac_mean_test,
    _holm_adjust as _holm_adjust,
    _holm_adjust_garch_folds as _holm_adjust_garch_folds,
    _safe_float as _safe_float,
    _stationarity as _stationarity,
    _variance_break_diagnostics as _variance_break_diagnostics,
    _volatility_regime_diagnostics as _volatility_regime_diagnostics,
    _volatility_regime_metrics as _volatility_regime_metrics,
)
from quant.eda.plotting import (  # noqa: E402
    _make_figures as _render_make_figures,
    _plot as _render_plot,
    _save_figure as _render_save_figure,
)
from quant.eda.feature_engineering import (  # noqa: E402
    SOURCE_AUDIT_COLUMNS as SOURCE_AUDIT_COLUMNS,
    add_bar_field_features as _add_bar_field_features,
    add_cross_asset_features as _add_cross_asset_features,
    build_features as _build_market_features,
)
from quant.eda.datasets.pit_joins import (  # noqa: E402
    _strict_utc_series as _dataset_strict_utc_series,
    pit_asof_join as _dataset_pit_asof_join,
)
from quant.eda.source_metadata import (  # noqa: E402
    _ingestion_timing_audit as _source_ingestion_timing_audit,
    _observed_source_metadata as _source_observed_metadata,
    _timestamp_label_profile as _source_timestamp_label_profile,
)
from quant.eda.supplemental import (  # noqa: E402
    audit_fred_vintage_snapshots,
    audit_historical_stationarity_search,
    audit_supplemental_inputs,
)
from quant.eda.provenance_contract import audit_market_time_contract  # noqa: E402
from quant.eda.forward import (  # noqa: E402
    claim_one_time_unseal,
    forward_collection_status,
    record_one_time_evaluation_outcome,
    verify_precommit_protocol,
)


RUN_ID_FORMAT = "%Y-%m-%d_%H-%M-%S"

# Row-level source labels retained for audit only; none are predictor inputs.


@dataclass(frozen=True)
class EDAConfig:
    input_path: Path
    date_column: str = "trade_date"
    value_column: str = "close"
    asset_column: str | None = "symbol"
    asset: str | None = "XAUUSD"
    horizon: int = 1
    rolling_window: int = 20
    macro_input_path: Path | None = None
    cot_input_path: Path | None = None
    holdout_input_path: Path | None = None
    fred_vintages_input_path: Path | None = None


def _utc_run_start(run_start: datetime | None = None) -> datetime:
    value = run_start or datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("run_start must be timezone-aware")
    return value.astimezone(timezone.utc).replace(microsecond=0)


def _runtime_environment() -> dict[str, Any]:
    versions = {}
    for package in (
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
        "statsmodels",
        "tvDatafeed",
        "yfinance",
        "requests",
    ):
        try:
            versions[package] = package_version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": sys.version.split()[0], "packages": versions}


def _strict_utc_series(values: pd.Series, field_name: str) -> pd.Series:
    """Compatibility wrapper for strict timezone-aware timestamp parsing."""
    return _dataset_strict_utc_series(values, field_name)


def pit_asof_join(
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    decision_time_column: str,
    event_time_column: str,
    available_at_column: str,
    key_columns: list[str],
    value_columns: list[str],
    complete_column: str | None = None,
    max_age: str | pd.Timedelta | None = None,
    published_at_column: str | None = None,
    ingested_at_column: str | None = None,
    vintage_id_column: str | None = None,
) -> pd.DataFrame:
    """Compatibility entry point for dataset PIT as-of joining."""
    return _dataset_pit_asof_join(
        decisions,
        observations,
        decision_time_column=decision_time_column,
        event_time_column=event_time_column,
        available_at_column=available_at_column,
        key_columns=key_columns,
        value_columns=value_columns,
        complete_column=complete_column,
        max_age=max_age,
        published_at_column=published_at_column,
        ingested_at_column=ingested_at_column,
        vintage_id_column=vintage_id_column,
    )


def _output_inventory(run_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(run_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    ]


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=str) + "\n"
    )
    temporary.replace(path)


def _status_only_holdout(
    path: Path,
    date_column: str,
    asset_column: str | None,
    asset: str | None,
    development_end: Any,
) -> dict[str, Any]:
    """Read only keys for a safe coverage report; never load prices or targets."""
    header = pd.read_csv(path, nrows=0).columns
    required = [date_column] + ([asset_column] if asset_column else [])
    missing = [column for column in required if column not in header]
    if missing:
        return {
            "status": "BLOCKED_INVALID_STATUS_INPUT",
            "blocking_reasons": [f"missing columns: {missing}"],
        }
    rows = pd.read_csv(path, usecols=required)
    if asset_column and asset and asset_column in rows:
        rows = rows.loc[rows[asset_column].astype(str).eq(str(asset))]
    timestamps = pd.to_datetime(rows[date_column], errors="coerce", utc=True)
    valid = timestamps.dropna()
    overlap_count = int((valid <= pd.Timestamp(development_end)).sum())
    reasons = []
    if valid.empty:
        reasons.append("no parseable timestamp labels")
    if overlap_count:
        reasons.append("one or more timestamp labels overlap the development period")
    return {
        "status": "BLOCKED_STATUS_ONLY"
        if reasons or len(valid) < len(rows)
        else "BLOCKED_UNVERIFIED_SOURCE_AND_GOVERNANCE",
        "rows": int(len(rows)),
        "timestamp_rows": int(len(valid)),
        "observed_date_min": valid.min().isoformat() if len(valid) else None,
        "observed_date_max": valid.max().isoformat() if len(valid) else None,
        "overlap_rows_vs_development": overlap_count,
        "blocking_reasons": reasons
        or [
            "source identity, completion/availability clocks, revisions, and untouched governance are unverified"
        ],
        "performance_visibility": "PROHIBITED",
    }


def _write_failure_manifest(run_dir: Path, failure: dict[str, Any]) -> bool:
    """Persist failure evidence atomically, with a direct-write fallback."""
    path = run_dir / "failure_manifest.json"
    failure["failure_manifest_write_mode"] = "atomic"
    try:
        _write_json_atomic(path, failure)
        return True
    except Exception as atomic_error:
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        failure["failure_manifest_write_mode"] = "direct_fallback"
        failure["failure_manifest_atomic_write_error"] = {
            "type": type(atomic_error).__name__,
            "message": str(atomic_error)[:500],
        }
        try:
            path.write_text(
                json.dumps(failure, indent=2, allow_nan=False, default=str) + "\n"
            )
            return True
        except Exception:
            return False


def run_eda_horizons(
    config: EDAConfig,
    output_root: Path,
    horizons: list[int],
    *,
    _unsealed_holdout: pd.DataFrame | None = None,
    _forward_protocol_sha256: str | None = None,
    _forward_collection_root: Path | None = None,
    _forward_embargo_native_observations: int = 0,
) -> list[dict[str, Any]]:
    """Run a declared horizon suite and jointly adjust its return-feature hypotheses."""
    if not horizons or any(
        not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1
        for horizon in horizons
    ):
        raise ValueError("horizons must contain one or more positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be distinct")

    results = [
        run_eda(
            replace(config, horizon=horizon),
            output_root,
            _unsealed_holdout=_unsealed_holdout,
            _forward_protocol_sha256=_forward_protocol_sha256,
            _forward_collection_root=_forward_collection_root,
            _forward_embargo_native_observations=_forward_embargo_native_observations,
        )
        for horizon in horizons
    ]
    family: list[dict[str, Any]] = []
    for result in results:
        for index, feature in enumerate(result["evaluation"].get("features", [])):
            family.append(
                {
                    "horizon_native_observations": result["manifest"]["config"][
                        "horizon"
                    ],
                    "target": result["evaluation"].get("target"),
                    "feature": feature.get("feature"),
                    "status": feature.get("status"),
                    "raw_p_value": feature.get("validation_loss_p_value"),
                    "current_feature_index": index,
                    "run_id": result["run_id"],
                }
            )
    _holm_adjust(family)
    suite_id = hashlib.sha256(
        json.dumps(
            {"run_ids": [result["run_id"] for result in results], "horizons": horizons},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:16]
    records = [
        {
            key: row[key]
            for key in (
                "horizon_native_observations",
                "target",
                "feature",
                "status",
                "raw_p_value",
                "holm_adjustment_input_p_value",
                "holm_adjustment_input_status",
                "validation_loss_p_value_holm",
                "run_id",
            )
        }
        for row in family
    ]
    suite_history = _persisted_suite_history_adjustment(
        output_root, family, results[0]["manifest"]
    )
    reported = sum(row["raw_p_value"] is not None for row in family)
    suite = {
        "suite_id": suite_id,
        "adjustment": "Holm-Bonferroni step-down",
        "family_scope": "all current return-feature hypotheses across the explicitly declared horizons in this suite; each horizon has a separately constructed target, chronological folds, and label purge",
        "horizons_native_observations": horizons,
        "family_hypothesis_count": len(family),
        "reported_raw_p_value_count": reported,
        "unavailable_p_values_counted_as_one": len(family) - reported,
        "hypotheses": records,
        "limitations": [
            "same-root prior declared suites are included in research_suite_history_adjustment; other roots, notebooks and manual hypotheses remain outside the family",
            "horizons have different overlapping targets and remain exploratory; h>1 costs are not portfolio P&L",
        ],
    }
    for result in results:
        evaluation = result["evaluation"]
        for row in family:
            if row["run_id"] == result["run_id"]:
                evaluation["features"][row["current_feature_index"]][
                    "multi_horizon_holm_p_value"
                ] = row["validation_loss_p_value_holm"]
                evaluation["features"][row["current_feature_index"]][
                    "research_suite_history_holm_p_value"
                ] = row["research_suite_history_holm_p_value"]
        evaluation["multi_horizon_search_adjustment"] = suite
        evaluation["persisted_suite_history_adjustment"] = suite_history
        run_dir = result["run_dir"]
        _write_json_atomic(run_dir / "evaluation.json", evaluation)
        catalog_path = run_dir / "feature_catalog.json"
        catalog = json.loads(catalog_path.read_text())
        evidence_by_name = {
            row["feature"]: row for row in evaluation.get("features", [])
        }
        for item in catalog:
            evidence = evidence_by_name.get(item.get("feature"))
            if evidence is not None:
                item["oos_evidence"] = evidence
        _write_json_atomic(catalog_path, catalog)
        _write_json_atomic(
            run_dir / "prioritized_shortlist.json",
            _prioritized_shortlist(evaluation, catalog),
        )
        manifest = result["manifest"]
        manifest["multi_horizon_suite"] = {
            key: value for key, value in suite.items() if key != "hypotheses"
        }
        manifest["multi_horizon_suite"]["hypotheses"] = records
        manifest["persisted_suite_history_adjustment"] = {
            key: value
            for key, value in suite_history.items()
            if key != "prior_hypotheses"
        }
        manifest["output_inventory"] = _output_inventory(run_dir)
        _write_json_atomic(run_dir / "manifest.json", manifest)
        result["manifest"] = manifest
    return results


def _save_figure(
    fig: plt.Figure, path: Path, filename: str, skipped: list[dict[str, str]]
) -> bool:
    """Compatibility entry point for saving an EDA figure."""
    return _render_save_figure(fig, path, filename, skipped)


def create_run_dir(
    output_root: Path, run_start: datetime | None = None
) -> tuple[str, Path]:
    """Create a unique immutable UTC run directory; add deterministic collision suffixes."""
    start = _utc_run_start(run_start)
    base_id = start.strftime(RUN_ID_FORMAT)
    for suffix in range(10000):
        run_id = base_id if suffix == 0 else f"{base_id}_{suffix:02d}"
        path = Path(output_root) / run_id
        try:
            path.mkdir(parents=True, exist_ok=False)
            return run_id, path
        except FileExistsError:
            continue
    raise FileExistsError(
        f"Could not allocate a unique EDA run directory for {base_id}"
    )


def _ingestion_timing_audit(raw: pd.DataFrame) -> dict[str, Any]:
    return _source_ingestion_timing_audit(raw, safe_float=_safe_float)


def _observed_source_metadata(raw: pd.DataFrame) -> dict[str, Any]:
    return _source_observed_metadata(raw, runtime_environment=_runtime_environment)


def _timestamp_label_profile(raw: pd.DataFrame, date_column: str) -> dict[str, Any]:
    return _source_timestamp_label_profile(raw, date_column)


def load_series(config: EDAConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compatibility wrapper retaining the pipeline's metadata helper patch points."""
    return _load_local_series(
        config,
        ingestion_timing_audit=_ingestion_timing_audit,
        observed_source_metadata=_observed_source_metadata,
        timestamp_label_profile=_timestamp_label_profile,
        safe_float=_safe_float,
    )


def build_features(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Compatibility entry point for causal EDA feature construction."""
    return _build_market_features(frame, horizon)


def add_cross_asset_features(
    features: pd.DataFrame, config: EDAConfig, market_data: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compatibility entry point for lagged cross-asset feature construction."""
    return _add_cross_asset_features(features, config, market_data)


def add_bar_field_features(
    features: pd.DataFrame, config: EDAConfig, market_data: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Compatibility entry point for prior-bar OHLC and volume features."""
    return _add_bar_field_features(features, config, market_data)


def _plot(
    figures: dict[str, Any],
    path: Path,
    skipped: list[dict[str, str]],
    filename: str,
    title: str,
) -> None:
    """Compatibility entry point for rendering one EDA figure."""
    return _render_plot(figures, path, skipped, filename, title)


def _make_figures(
    frame: pd.DataFrame, returns: pd.Series, config: EDAConfig, path: Path
) -> tuple[list[str], list[dict[str, str]]]:
    """Compatibility entry point for the EDA figure set."""
    return _render_make_figures(frame, returns, config, path, plotter=_plot)


def _cross_asset_analysis(
    config: EDAConfig, path: Path
) -> tuple[dict[str, Any], list[str], list[dict[str, str]]]:
    """Compatibility wrapper retaining the pipeline figure-save patch point."""
    return _build_cross_asset_analysis(config, path, _save_figure)


def _run_eda_impl(
    config: EDAConfig,
    output_root: Path,
    run_start: datetime | None = None,
    run_context: dict[str, Any] | None = None,
    unsealed_holdout: pd.DataFrame | None = None,
    forward_protocol_sha256: str | None = None,
    forward_embargo_native_observations: int = 0,
) -> dict[str, Any]:
    started_at = _utc_run_start(run_start)
    if config.horizon < 1:
        raise ValueError("horizon must be >= 1")
    if config.rolling_window < 2:
        raise ValueError("rolling_window must be >= 2")
    frame, quality = load_series(config)
    external_frame: pd.DataFrame | None = None
    external_quality: dict[str, Any] | None = None
    market_data: pd.DataFrame | None = None
    feature_source = frame
    if unsealed_holdout is not None:
        required = {"timestamp", "close"}
        missing = sorted(required - set(unsealed_holdout.columns))
        if missing:
            raise ValueError(
                f"unsealed forward data is missing scoring columns: {missing}"
            )
        external_frame = unsealed_holdout.copy().reset_index(drop=True)
        external_frame["timestamp"] = _strict_utc_series(
            external_frame["timestamp"], "forward bar_start"
        )
        if (
            external_frame.empty
            or external_frame["timestamp"].min() <= frame["timestamp"].max()
        ):
            raise ValueError(
                "unsealed forward bars must be non-empty and strictly later than development"
            )
        if (
            external_frame["timestamp"].duplicated().any()
            or not external_frame["timestamp"].is_monotonic_increasing
        ):
            raise ValueError(
                "unsealed forward bars must have unique, increasing timestamps"
            )
        feature_source = (
            pd.concat([frame, external_frame], ignore_index=True, sort=False)
            .sort_values("timestamp", kind="stable")
            .reset_index(drop=True)
        )
        external_quality = {
            "status": "UNSEALED_ONCE",
            "rows": int(len(external_frame)),
            "observed_date_min": external_frame["timestamp"].min().isoformat(),
            "observed_date_max": external_frame["timestamp"].max().isoformat(),
            "performance_visibility": "ONE_TIME_EVALUATION",
        }
    if config.holdout_input_path is not None:
        development_end = frame["timestamp"].max()
        external_quality = _status_only_holdout(
            config.holdout_input_path,
            config.date_column,
            config.asset_column,
            config.asset,
            development_end,
        )
    run_id, run_dir = create_run_dir(output_root, started_at)
    if run_context is not None:
        run_context.update(
            {
                "run_id": run_id,
                "run_dir": run_dir,
                "started_at": started_at.isoformat(),
                "failed_phase": "analysis",
            }
        )
    returns = np.log(frame["close"] / frame["close"].shift(1))
    features = build_features(feature_source, config.horizon)
    features, cross_feature_specs = add_cross_asset_features(
        features, config, market_data
    )
    features, bar_feature_specs, bar_skipped = add_bar_field_features(
        features, config, market_data
    )
    development_end = frame["timestamp"].max()
    development_context = features.loc[features["timestamp"] <= development_end].copy()
    development_boundary_crossing = development_context["label_end"] > development_end
    development_features = development_context.loc[
        ~development_boundary_crossing
    ].copy()
    external_features = (
        features.loc[features["timestamp"] > development_end].copy()
        if external_frame is not None
        else None
    )
    regime_diagnostics = _volatility_regime_diagnostics(development_context)
    break_diagnostics = _variance_break_diagnostics(frame)
    extra_feature_specs = cross_feature_specs | bar_feature_specs
    clean_returns = returns.dropna()
    quantiles = clean_returns.quantile([0.01, 0.05, 0.5, 0.95, 0.99]).to_dict()
    return_q1, return_q3 = clean_returns.quantile([0.25, 0.75])
    return_iqr = return_q3 - return_q1
    outlier_lower, outlier_upper = (
        return_q1 - 1.5 * return_iqr,
        return_q3 + 1.5 * return_iqr,
    )
    stats_summary = {
        "n_returns": int(len(clean_returns)),
        "mean": _safe_float(clean_returns.mean()),
        "std": _safe_float(clean_returns.std()),
        "skew": _safe_float(clean_returns.skew()),
        "excess_kurtosis": _safe_float(clean_returns.kurtosis()),
        "normaltest_p_value": _safe_float(stats.normaltest(clean_returns).pvalue)
        if len(clean_returns) >= 8
        else None,
        "quantiles": {str(k): _safe_float(v) for k, v in quantiles.items()},
        "squared_return_lag1_autocorrelation": _safe_float(
            clean_returns.pow(2).autocorr(1)
        )
        if len(clean_returns) >= 3
        else None,
        "iqr_outlier_flags": int(
            (clean_returns.lt(outlier_lower) | clean_returns.gt(outlier_upper)).sum()
        ),
        "iqr_outlier_fences": {
            "lower": _safe_float(outlier_lower),
            "upper": _safe_float(outlier_upper),
            "policy": "descriptive 1.5*IQR; rows are flagged, never removed",
        },
        "return_mean_by_weekday": {
            str(k): _safe_float(v)
            for k, v in pd.DataFrame(
                {"return": returns, "weekday": frame["timestamp"].dt.day_name()}
            )
            .groupby("weekday")["return"]
            .mean()
            .items()
        },
    }
    seasonality = _seasonality_diagnostics(frame, returns)
    stationarity, warnings = _stationarity(returns)
    if run_context is not None:
        run_context["failed_phase"] = "generating figures and diagnostics"
    figures, skipped = _make_figures(frame, returns, config, run_dir)
    garch_summary, garch_volatility = _fit_garch11(returns)
    if garch_summary.get("status") == "completed":
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(
            frame["timestamp"],
            garch_volatility,
            label="GARCH(1,1) conditional volatility",
        )
        ax.set_title(
            f"{config.asset or 'Selected asset'} in-sample GARCH(1,1) volatility"
        )
        ax.set_xlabel("Date label (normalized to UTC)")
        ax.set_ylabel(
            "Conditional std. dev. of log returns (decimal per native observation)"
        )
        ax.legend()
        fig.tight_layout()
        if _save_figure(fig, run_dir, "garch_conditional_volatility.png", skipped):
            figures.append("garch_conditional_volatility.png")
    else:
        skipped.append(
            {
                "analysis": "GARCH_model",
                "reason": garch_summary.get("reason", "estimation unavailable"),
            }
        )
    cross_asset, cross_figures, cross_skipped = _cross_asset_analysis(config, run_dir)
    figures.extend(cross_figures)
    skipped.extend(cross_skipped)
    skipped.extend(bar_skipped)
    supplemental = audit_supplemental_inputs(
        config.macro_input_path, config.cot_input_path, run_dir
    )
    fred_vintage_audit = audit_fred_vintage_snapshots(config.fred_vintages_input_path)
    repository_root = Path(__file__).resolve().parents[3]
    historical_stationarity_path = (
        repository_root / "EDA/Time_Series/Stationarity_Tests.csv"
    )
    historical_stationarity_audit = audit_historical_stationarity_search(
        historical_stationarity_path
    )
    for dataset in supplemental["datasets"].values():
        if dataset.get("path"):
            dataset["path"] = _portable_path(Path(dataset["path"]))
    figures.extend(supplemental["figures"])
    skipped.extend(supplemental["skipped_analyses"])
    skipped.extend(
        [
            {
                "analysis": "cointegration_tests",
                "reason": "no prespecified pair and integration-order analysis was requested",
            },
            {
                "analysis": "formal_regime_model",
                "reason": "no latent-state model was prespecified; the variance-break scan is descriptive only; see regime_diagnostics.json and break_diagnostics.json",
            },
        ]
    )
    if break_diagnostics.get("status") != "completed":
        skipped.append(
            {
                "analysis": "variance_break_diagnostic",
                "reason": break_diagnostics.get("reason", "unavailable"),
            }
        )
    feature_names = [
        name
        for name in development_features
        if name
        not in {
            "timestamp",
            "close",
            "decision_time",
            "decision_time_status",
            *SOURCE_AUDIT_COLUMNS.values(),
            f"future_log_return_{config.horizon}",
            "label_start",
            "label_end",
        }
        and not name.endswith("_source_timestamp")
    ]
    evaluation = _evaluate(development_features, config.horizon, feature_names)
    if config.holdout_input_path is not None:
        evaluation["external_holdout"] = {
            "status": "STATUS_ONLY",
            "coverage": external_quality,
            "purpose": "coverage/schema status only; no target, feature, or performance values are read or computed",
            "performance_visibility": "PROHIBITED_UNTIL_PRECOMMITTED_ONE_TIME_UNSEAL",
        }
    elif external_features is not None:
        evaluation["external_holdout"] = _evaluate_external_holdout(
            development_features,
            external_features,
            feature_names,
            config.horizon,
            embargo_native_observations=forward_embargo_native_observations,
        )
        evaluation["external_holdout"]["status"] = (
            "ONE_TIME_DIAGNOSTIC_SCORED"
            if evaluation["external_holdout"].get("status") == "completed"
            else "ONE_TIME_DIAGNOSTIC_SKIPPED"
        )
        evaluation["external_holdout"]["protocol_sha256"] = forward_protocol_sha256
        evaluation["external_holdout"]["interpretation"] = (
            "One-time diagnostic under an explicitly claimed precommitted protocol. Metrics do not select/reorder features, authenticate source claims, establish PIT readiness, or demonstrate profitability."
        )
    if evaluation.get("status") == "completed":
        evaluation["tested_search_space"]["excluded_source_hypotheses"] = [
            {
                "feature": item.get("feature"),
                "eligibility": item.get("eligibility"),
                "source_family": (
                    "macro"
                    if item.get("feature", "").startswith(("DFII10", "DFF", "CPI"))
                    else "cot"
                ),
                "reason": "excluded before predictive screening because publication/availability/vintage timing is not established",
            }
            for item in supplemental["blocked_feature_hypotheses"]
        ]
        evaluation["persisted_search_history_adjustment"] = (
            _persisted_search_history_adjustment(
                output_root, evaluation, config, _sha256(config.input_path)
            )
        )
        evaluation["persisted_garch_search_adjustment"] = (
            _persisted_garch_search_adjustment(
                output_root, evaluation, config, _sha256(config.input_path)
            )
        )
    fit_target_column = f"future_log_return_{config.horizon}"
    fit_dataset_columns = [
        "timestamp",
        *[
            column
            for column in SOURCE_AUDIT_COLUMNS.values()
            if column in development_features
        ],
        "decision_time",
        "decision_time_status",
        "label_start",
        "label_end",
        *feature_names,
        fit_target_column,
    ]
    fit_metadata_columns = [
        column
        for column in fit_dataset_columns
        if column not in feature_names and column != fit_target_column
    ]
    fit_dataset = pd.DataFrame(columns=fit_dataset_columns)
    fit_dataset_status = "skipped"
    fit_dataset_reason = evaluation.get("reason", "walk-forward evaluation unavailable")
    if evaluation.get("status") == "completed":
        split = evaluation["split"]
        diagnostic_start = pd.to_datetime(split["diagnostic_start"], utc=True)
        first_diagnostic_label_start = pd.to_datetime(
            split["first_diagnostic_label_start"], utc=True
        )
        target = fit_target_column
        fit_rows = development_features.dropna(subset=feature_names + [target]).copy()
        fit_rows = fit_rows.loc[
            (fit_rows["timestamp"] < diagnostic_start)
            & (fit_rows["label_end"] < first_diagnostic_label_start)
        ]
        fit_dataset = fit_rows.loc[:, fit_dataset_columns].reset_index(drop=True)
        fit_dataset_status = "completed"
        fit_dataset_reason = None
        if len(fit_dataset) != split["train_rows_final_fit"]:
            raise RuntimeError(
                "Development fit dataset does not match the final chronological training split"
            )
    fit_dataset_path = run_dir / "development_fit_dataset.csv"
    if run_context is not None:
        run_context["failed_phase"] = "writing run datasets and reports"
    fit_dataset.to_csv(fit_dataset_path, index=False)
    if evaluation.get("status") != "completed":
        skipped.append(
            {
                "analysis": "walk_forward_screen",
                "reason": evaluation.get("reason", "unavailable"),
            }
        )
    features["evaluation_partition"] = _evaluation_partitions(features, evaluation)
    if external_frame is not None:
        crosses_external_boundary = (features["timestamp"] <= development_end) & (
            features["label_end"] > development_end
        )
        features.loc[crosses_external_boundary, "evaluation_partition"] = (
            "development_label_crosses_external_holdout_unscored"
        )
        features.loc[
            features["timestamp"] > development_end, "evaluation_partition"
        ] = "external_holdout_scored_once"
    feature_path = run_dir / "candidate_features.csv"
    features.to_csv(feature_path, index=False)
    outlier_path = run_dir / "return_outlier_flags.csv"
    pd.DataFrame(
        {
            "timestamp": frame["timestamp"],
            "log_return": returns,
            "iqr_outlier_flag": (
                returns.lt(outlier_lower) | returns.gt(outlier_upper)
            ).fillna(False),
        }
    ).to_csv(outlier_path, index=False)
    catalog = _feature_catalog(
        evaluation, config.horizon, extra_feature_specs, features
    )
    catalog_path = run_dir / "feature_catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n")
    shortlist_path = run_dir / "prioritized_shortlist.json"
    shortlist_path.write_text(
        json.dumps(
            _prioritized_shortlist(evaluation, catalog), indent=2, allow_nan=False
        )
        + "\n"
    )
    supplemental_path = run_dir / "supplemental_eda.json"
    supplemental_path.write_text(
        json.dumps(
            {
                "datasets": supplemental["datasets"],
                "descriptives": supplemental["descriptives"],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    blocked_path = run_dir / "blocked_feature_hypotheses.json"
    blocked_path.write_text(
        json.dumps(
            supplemental["blocked_feature_hypotheses"], indent=2, allow_nan=False
        )
        + "\n"
    )
    fred_vintage_path = run_dir / "fred_vintage_audit.json"
    fred_vintage_path.write_text(
        json.dumps(fred_vintage_audit, indent=2, allow_nan=False) + "\n"
    )
    historical_stationarity_path_out = run_dir / "legacy_stationarity_search_audit.json"
    historical_stationarity_path_out.write_text(
        json.dumps(historical_stationarity_audit, indent=2, allow_nan=False) + "\n"
    )
    evaluation_path = run_dir / "evaluation.json"
    evaluation_path.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n")
    garch_path = run_dir / "volatility_model.json"
    garch_path.write_text(json.dumps(garch_summary, indent=2, allow_nan=False) + "\n")
    regime_path = run_dir / "regime_diagnostics.json"
    regime_path.write_text(
        json.dumps(regime_diagnostics, indent=2, allow_nan=False) + "\n"
    )
    break_path = run_dir / "break_diagnostics.json"
    break_path.write_text(
        json.dumps(break_diagnostics, indent=2, allow_nan=False) + "\n"
    )
    seasonality_path = run_dir / "seasonality_diagnostics.json"
    seasonality_path.write_text(
        json.dumps(seasonality, indent=2, allow_nan=False) + "\n"
    )
    source_bytes = config.input_path.read_bytes()
    fingerprint = hashlib.sha256(source_bytes).hexdigest()
    holdout_plan = _holdout_collection_plan(
        config, development_end, fingerprint, external_quality
    )
    if unsealed_holdout is not None:
        holdout_plan["sealed_forward_collection"] = {
            "status": "ONE_TIME_UNSEALED_FOR_DIAGNOSTIC",
            "protocol_sha256": forward_protocol_sha256,
            "rows_scored": int(len(unsealed_holdout)),
            "performance_visibility": "ONE_TIME_EVALUATION",
            "readiness_effect": "does not change G1/G2/G5 or model/trading readiness",
        }
    holdout_plan_path = run_dir / "holdout_collection_plan.json"
    holdout_plan_path.write_text(
        json.dumps(holdout_plan, indent=2, allow_nan=False) + "\n"
    )
    input_manifest_path = _portable_path(config.input_path)
    implementation_files = {}
    for filename in (
        "__init__.py",
        "cli.py",
        "pipeline.py",
        "supplemental.py",
        "forward.py",
        "provenance_contract.py",
        "pit_features.py",
    ):
        path = Path(__file__).resolve().with_name(filename)
        implementation_files[f"src/quant/eda/{filename}"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    repository_root = Path(__file__).resolve().parents[3]
    source_implementation_files = {}
    for relative in (
        "src/quant/data/sources/base.py",
        "src/quant/data/sources/tradingview_fetch.py",
        "src/quant/data/sources/yfinance_fetch.py",
        "src/quant/data/sources/fred_fetch.py",
        "src/quant/data/sources/cftc_fetch.py",
        "src/quant/data/pipeline/clean_pipeline.py",
        "src/quant/data/pipeline/raw_ingestion.py",
    ):
        path = repository_root / relative
        if path.is_file():
            source_implementation_files[relative] = _sha256(path)
    implementation_dependencies = {
        "src/quant/eda/source_metadata.py": _sha256(
            Path(__file__).resolve().with_name("source_metadata.py")
        ),
        "src/quant/eda/datasets/pit_joins.py": _sha256(
            Path(__file__).resolve().parent / "datasets" / "pit_joins.py"
        ),
        "src/quant/eda/feature_engineering.py": _sha256(
            Path(__file__).resolve().with_name("feature_engineering.py")
        ),
        "src/quant/eda/plotting.py": _sha256(
            Path(__file__).resolve().with_name("plotting.py")
        ),
        "src/quant/eda/volatility.py": _sha256(
            Path(__file__).resolve().with_name("volatility.py")
        ),
        "src/quant/eda/evaluation.py": _sha256(
            Path(__file__).resolve().with_name("evaluation.py")
        ),
        "src/quant/eda/feature_catalog.py": _sha256(
            Path(__file__).resolve().with_name("feature_catalog.py")
        ),
        "src/quant/eda/provenance.py": _sha256(
            Path(__file__).resolve().with_name("provenance.py")
        ),
        "src/quant/eda/diagnostics.py": _sha256(
            Path(__file__).resolve().with_name("diagnostics.py")
        ),
        "src/quant/eda/history_adjustment.py": _sha256(
            Path(__file__).resolve().with_name("history_adjustment.py")
        ),
        "src/quant/eda/precommitted_holdout.py": _sha256(
            Path(__file__).resolve().with_name("precommitted_holdout.py")
        ),
        "src/quant/eda/local_data.py": _sha256(
            Path(__file__).resolve().with_name("local_data.py")
        ),
    }
    manifest = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "timezone": "UTC",
        "implementation": {"package": "quant.eda", "sha256": implementation_files},
        "implementation_dependencies": {"sha256": implementation_dependencies},
        "upstream_data_implementation": {
            "sha256": source_implementation_files,
            "scope": "source connector and cleaned-input pipeline code fingerprints; does not authenticate provider data semantics",
        },
        "runtime_environment": _runtime_environment(),
        "input": {
            "path": input_manifest_path,
            "sha256": fingerprint,
            "asset_column": config.asset_column,
            "asset": config.asset,
            "date_column": config.date_column,
            "value_column": config.value_column,
            "source_identifier": config.asset or config.input_path.name,
        },
        "config": {
            "input_path": input_manifest_path,
            "date_column": config.date_column,
            "value_column": config.value_column,
            "asset_column": config.asset_column,
            "asset": config.asset,
            "horizon": config.horizon,
            "rolling_window": config.rolling_window,
            "macro_input_path": _portable_path(config.macro_input_path),
            "cot_input_path": _portable_path(config.cot_input_path),
            "holdout_input_path": _portable_path(config.holdout_input_path),
            "fred_vintages_input_path": _portable_path(config.fred_vintages_input_path),
        },
        "quality": quality,
        "return_statistics": stats_summary,
        "stationarity_tests": stationarity,
        "volatility_model": garch_summary,
        "cross_asset_analysis": cross_asset,
        "external_holdout_input": (
            {
                "path": _portable_path(config.holdout_input_path),
                "sha256": hashlib.sha256(
                    config.holdout_input_path.read_bytes()
                ).hexdigest(),
                "quality": external_quality,
                "role": "status-only input; performance evaluation requires sealed one-time protocol",
            }
            if config.holdout_input_path is not None
            else None
        ),
        "sealed_forward_evaluation": (
            {
                "status": "ONE_TIME_DIAGNOSTIC",
                "protocol_sha256": forward_protocol_sha256,
                "rows": int(len(external_frame)),
                "embargo_native_observations": int(forward_embargo_native_observations),
                "bar_start_min": external_frame["timestamp"].min().isoformat(),
                "bar_start_max": external_frame["timestamp"].max().isoformat(),
                "role": "sealed forward diagnostic; never used to rank, select, or tune features",
            }
            if unsealed_holdout is not None
            else None
        ),
        "fred_vintages_input": (
            {
                "path": _portable_path(config.fred_vintages_input_path),
                "sha256": _sha256(config.fred_vintages_input_path),
                "audit_status": fred_vintage_audit.get("status"),
                "rows": fred_vintage_audit.get("rows"),
                "role": "date-level revision snapshot audit only; not admitted to predictive features",
            }
            if config.fred_vintages_input_path is not None
            else None
        ),
        "supplemental_datasets": {
            name: {
                "path": item["path"],
                "sha256": item["sha256"],
                "schema_valid": item["schema_valid"],
                "rows": item.get("rows"),
                "date_min": item.get("date_min"),
                "date_max": item.get("date_max"),
                "source_identifiers": item.get("source_identifiers", []),
            }
            for name, item in supplemental["datasets"].items()
        },
        "blocked_feature_hypotheses": len(supplemental["blocked_feature_hypotheses"]),
        "generated_figures": [f"{run_id}/{name}" for name in figures],
        "skipped_analyses": skipped,
        "warnings": warnings
        + [
            "External feature availability and actual completed-bar times are unauthenticated; outputs are research-only.",
            "Candidate feature ranking is exploratory and does not establish trading profitability.",
        ],
        "artifacts": {
            "candidate_features": "candidate_features.csv",
            "return_outlier_flags": "return_outlier_flags.csv",
            "feature_catalog": "feature_catalog.json",
            "prioritized_shortlist": "prioritized_shortlist.json",
            "evaluation": "evaluation.json",
            "volatility_model": "volatility_model.json",
            "regime_diagnostics": "regime_diagnostics.json",
            "break_diagnostics": "break_diagnostics.json",
            "development_fit_dataset": "development_fit_dataset.csv",
            "seasonality_diagnostics": "seasonality_diagnostics.json",
            "supplemental_eda": "supplemental_eda.json",
            "fred_vintage_audit": "fred_vintage_audit.json",
            "legacy_stationarity_search_audit": "legacy_stationarity_search_audit.json",
            "holdout_collection_plan": "holdout_collection_plan.json",
            "blocked_feature_hypotheses": "blocked_feature_hypotheses.json",
            "asset_return_correlations": "asset_return_correlations.csv"
            if cross_asset
            else None,
        },
        "development_fit_dataset": {
            "path": "development_fit_dataset.csv",
            "status": fit_dataset_status,
            "rows": int(len(fit_dataset)),
            "features": feature_names,
            "metadata_columns": fit_metadata_columns,
            "target": fit_target_column,
            "target_column": fit_target_column,
            "target_definition": f"log(close[t+{config.horizon}] / close[t]); label interval (t, t+{config.horizon}] native observations",
            "construction": "complete candidate-feature and target rows strictly before the diagnostic segment, with labels ending before the diagnostic label interval; external-boundary-crossing labels excluded",
            "point_in_time_status": "unverified; source completion/availability and instrument provenance are not authenticated",
            "reason": fit_dataset_reason,
        },
    }
    manifest["config_sha256"] = hashlib.sha256(
        json.dumps(
            manifest["config"], sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
    ).hexdigest()
    try:
        manifest["code_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["code_revision"] = None
    provenance = _source_provenance(
        config, quality, supplemental, external_quality, fred_vintage_audit
    )
    raw_market = pd.read_csv(config.input_path)
    if config.asset_column and config.asset and config.asset_column in raw_market:
        raw_market = raw_market.loc[
            raw_market[config.asset_column].astype(str).eq(str(config.asset))
        ].copy()
    market_time_contract = audit_market_time_contract(raw_market)
    row_statuses = market_time_contract.pop("row_statuses", [])
    row_status_counts: dict[str, int] = {}
    row_reason_counts: dict[str, int] = {}
    for row_status in row_statuses:
        status = row_status.get("status", "UNKNOWN")
        row_status_counts[status] = row_status_counts.get(status, 0) + 1
        for reason in set(row_status.get("blocking_reasons", [])):
            row_reason_counts[reason] = row_reason_counts.get(reason, 0) + 1
    market_time_contract["row_status_summary"] = {
        "rows_audited": len(row_statuses),
        "status_counts": row_status_counts,
        "blocking_reason_row_counts": row_reason_counts,
        "detail_policy": "aggregate counts only; per-row blockers are omitted to keep the run audit compact",
    }
    point_in_time_audit = {
        "schema_version": 1,
        "market_time_contract": market_time_contract,
        "feature_availability": {
            "status": "BLOCKED",
            "predictive_eligibility": "BLOCKED",
            "reason": "No authenticated row-level available_at, bar_completed_at, and explicit decision_time are present in the current input; per-feature windows cannot be admitted.",
            "structural_feature_lagging": "Candidate formulas are structurally lagged, but this does not establish source-time availability.",
        },
        "overall_predictive_eligibility": "BLOCKED",
    }
    if run_context is not None:
        run_context["failed_phase"] = "writing provenance and final manifest"
    provenance_path = run_dir / "source_provenance_pit.json"
    provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    pit_audit_path = run_dir / "point_in_time_audit.json"
    pit_audit_path.write_text(
        json.dumps(point_in_time_audit, indent=2, allow_nan=False, default=str) + "\n"
    )
    manifest["artifacts"]["point_in_time_audit"] = "point_in_time_audit.json"
    manifest["point_in_time_audit"] = {
        "status": "BLOCKED",
        "overall_predictive_eligibility": "BLOCKED",
    }
    manifest["artifacts"]["source_provenance_pit"] = "source_provenance_pit.json"
    manifest["source_provenance_pit"] = {
        "overall_g1_source_provenance": provenance["overall_g1_source_provenance"],
        "overall_g2_point_in_time": provenance["overall_g2_point_in_time"],
    }
    manifest["output_inventory"] = _output_inventory(run_dir)
    manifest_path = run_dir / "manifest.json"
    temporary_manifest = run_dir / ".manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, allow_nan=False, default=str) + "\n"
    )
    temporary_manifest.replace(manifest_path)
    if run_context is not None:
        run_context["failed_phase"] = "completed"
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "manifest": manifest,
        "evaluation": evaluation,
    }


def run_eda(
    config: EDAConfig,
    output_root: Path,
    run_start: datetime | None = None,
    *,
    _unsealed_holdout: pd.DataFrame | None = None,
    _forward_protocol_sha256: str | None = None,
    _forward_collection_root: Path | None = None,
    _forward_embargo_native_observations: int = 0,
) -> dict[str, Any]:
    """Run EDA and leave a checksummed failure record if artifact generation aborts."""
    started_at = _utc_run_start(run_start)
    if _unsealed_holdout is not None:
        if _forward_collection_root is None or _forward_protocol_sha256 is None:
            raise ValueError(
                "unsealed holdout scoring requires a persisted one-time claim"
            )
        claim_path = Path(_forward_collection_root) / "unseal-claim.json"
        if not claim_path.is_file():
            raise ValueError(
                "unsealed holdout scoring requires a persisted one-time claim"
            )
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
        claim_body = {
            key: value for key, value in claim.items() if key != "marker_sha256"
        }
        if claim.get("protocol_sha256") != _forward_protocol_sha256 or hashlib.sha256(
            json.dumps(
                claim_body, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest() != claim.get("marker_sha256"):
            raise ValueError(
                "persisted one-time claim does not match this forward scoring protocol"
            )
    context: dict[str, Any] = {"failed_phase": "input validation and loading"}
    try:
        return _run_eda_impl(
            config,
            output_root,
            started_at,
            context,
            unsealed_holdout=_unsealed_holdout,
            forward_protocol_sha256=_forward_protocol_sha256,
            forward_embargo_native_observations=_forward_embargo_native_observations,
        )
    except Exception as exc:
        run_dir = context.get("run_dir")
        if isinstance(run_dir, Path) and run_dir.is_dir():
            try:
                failure = {
                    "status": "FAILED",
                    "run_id": context.get("run_id"),
                    "started_at": context.get("started_at"),
                    "failed_phase": context.get("failed_phase", "unknown"),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                    "config": {
                        "input_path": _portable_path(config.input_path),
                        "asset": config.asset,
                        "horizon": config.horizon,
                        "rolling_window": config.rolling_window,
                    },
                    "partial_output_inventory": _output_inventory(run_dir),
                    "interpretation": "This run is incomplete and must not be used as a successful EDA result.",
                }
                _write_failure_manifest(run_dir, failure)
            except Exception:
                # Preserve the original exception if the filesystem also rejects
                # writing the failure record.
                pass
        raise


def _forward_reference_fingerprints(reference_run_dirs: list[Path]) -> dict[str, Any]:
    if not reference_run_dirs:
        raise ValueError(
            "completed frozen reference runs are required for forward scoring"
        )
    entries = []
    for run_dir in reference_run_dirs:
        manifest_path, catalog_path = (
            run_dir / "manifest.json",
            run_dir / "feature_catalog.json",
        )
        if not manifest_path.is_file() or not catalog_path.is_file():
            raise ValueError(f"reference run is missing required artifacts: {run_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        catalog_hash = _sha256(catalog_path)
        inventory = {
            item.get("path"): item for item in manifest.get("output_inventory", [])
        }
        if inventory.get("feature_catalog.json", {}).get("sha256") != catalog_hash:
            raise ValueError(f"reference feature catalog checksum mismatch: {run_dir}")
        entries.append((int(manifest["config"]["horizon"]), manifest, catalog_hash))
    entries.sort(key=lambda item: item[0])
    horizons = [item[0] for item in entries]
    if len(set(horizons)) != len(horizons):
        raise ValueError("reference run horizons must be unique")
    input_hashes = {item[1].get("input", {}).get("sha256") for item in entries}
    code_maps = [
        item[1].get("implementation", {}).get("sha256", {}) for item in entries
    ]
    if (
        len(input_hashes) != 1
        or None in input_hashes
        or not code_maps[0]
        or any(m != code_maps[0] for m in code_maps[1:])
    ):
        raise ValueError(
            "reference runs must share development input and EDA implementation fingerprints"
        )
    for relative, expected in code_maps[0].items():
        code_path = Path(relative)
        if not code_path.is_file() or _sha256(code_path) != expected:
            raise ValueError(
                f"current EDA implementation differs from frozen reference: {relative}"
            )
    configs = [item[1]["config"] for item in entries]

    def canonical_hash(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()

    return {
        "horizons": horizons,
        "development_input_sha256": next(iter(input_hashes)),
        "code_sha256": canonical_hash(code_maps[0]),
        "feature_catalog_sha256": canonical_hash(
            [{"horizon": h, "sha256": catalog_hash} for h, _, catalog_hash in entries]
        ),
        "scoring_config_sha256": canonical_hash(configs),
        "configs": configs,
    }


def run_precommitted_holdout_eda(
    config: EDAConfig,
    output_root: Path,
    horizons: list[int],
    *,
    collection_root: Path,
    protocol: dict[str, Any],
    confirmation_protocol_sha256: str,
    reference_run_dirs: list[Path],
) -> list[dict[str, Any]]:
    """Compatibility entrypoint for the sealed one-time scoring workflow."""
    return _run_precommitted_holdout_eda(
        config,
        output_root,
        horizons,
        collection_root=collection_root,
        protocol=protocol,
        confirmation_protocol_sha256=confirmation_protocol_sha256,
        reference_run_dirs=reference_run_dirs,
        forward_reference_fingerprints=_forward_reference_fingerprints,
        portable_path=_portable_path,
        sha256=_sha256,
        claim_one_time_unseal=claim_one_time_unseal,
        forward_collection_status=forward_collection_status,
        record_one_time_evaluation_outcome=record_one_time_evaluation_outcome,
        verify_precommit_protocol=verify_precommit_protocol,
        run_eda=run_eda,
        run_eda_horizons=run_eda_horizons,
        replace_config=replace,
    )
