"""Synthetic-only walk-forward engineering runner for Phase 15.1.

This module intentionally generates its own fixture and accepts no market-data
path, so it cannot accidentally score the restricted local TradingView data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.target_research import build_targets
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation
from quant.models.volatility_baseline import (
    score_variance_forecasts,
    variance_baseline_forecasts,
)


HORIZONS = (1, 5, 20)
CLASSIFICATION = "SYNTHETIC_TEST_ONLY"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    )


def _distribution(values: np.ndarray) -> dict[str, float | int]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    return {
        "count": int(clean.size),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=0)),
        "min": float(np.min(clean)),
        "q05": float(np.quantile(clean, 0.05)),
        "median": float(np.median(clean)),
        "q95": float(np.quantile(clean, 0.95)),
        "max": float(np.max(clean)),
        "zero_count": int(np.count_nonzero(clean == 0.0)),
    }


def _synthetic_data_audit(bars: pd.DataFrame) -> dict:
    date = pd.to_datetime(bars["trade_date"], errors="raise")
    ohlc = bars[["open", "high", "low", "close"]].to_numpy(dtype=float)
    opened, high, low, close = (
        bars[name].to_numpy(dtype=float) for name in ("open", "high", "low", "close")
    )
    coherent = (low <= np.minimum(opened, close)) & (high >= np.maximum(opened, close))
    positive = (ohlc > 0).all(axis=1)
    finite = np.isfinite(ohlc).all(axis=1)
    return {
        "classification": CLASSIFICATION,
        "source": "generated seeded fixture; no external market files opened",
        "rows": int(len(bars)),
        "date_label_start": date.min().date().isoformat(),
        "date_label_end": date.max().date().isoformat(),
        "date_labels_unique": bool(date.is_unique),
        "date_labels_increasing": bool(date.is_monotonic_increasing),
        "observation_schedule": "synthetic pandas business-day labels; not an exchange/session calendar",
        "ohlc_missing_or_nonfinite_rows": int((~finite).sum()),
        "ohlc_nonpositive_rows": int((~positive).sum()),
        "ohlc_ordering_violations": int((~coherent).sum()),
        "duplicate_date_labels": int(date.duplicated().sum()),
        "source_rights": "synthetic fixture only",
        "known_at": "not applicable to generated fixture; not PIT evidence",
    }


def _target_diagnostics(bars: pd.DataFrame) -> dict:
    dates = pd.DatetimeIndex(
        pd.to_datetime(bars["trade_date"], utc=True, errors="raise")
    )
    close = pd.Series(bars["close"].to_numpy(dtype=float), index=dates)
    targets = build_targets(close, HORIZONS)
    details = {}
    for horizon in HORIZONS:
        rv = targets[f"forward_realized_volatility_h{horizon}"].to_numpy(dtype=float)
        valid = np.isfinite(rv)
        variance = np.square(rv[valid])
        details[str(horizon)] = {
            "target_id": f"forward_realized_variance_h{horizon}",
            "formula": "sum_{j=1..h} log(close[t+j]/close[t+j-1])^2",
            "units": "cumulative squared log returns; not annualized",
            "origin_assumption": "after synthetic close at t",
            "endpoint": "observation row t+h",
            "overlap": f"Adjacent h={horizon} labels share up to h-1 return increments; folds purge intersecting closed intervals.",
            "valid_origins": int(valid.sum()),
            "unavailable_trailing_origins": int((~valid).sum()),
            "realized_volatility_distribution_root_variance": _distribution(rv[valid]),
            "realized_variance_distribution": _distribution(variance),
        }
    return {
        "classification": CLASSIFICATION,
        "target_families": 1,
        "horizons_observations": list(HORIZONS),
        "targets": details,
        "interpretation": "Target diagnostics on generated data are engineering checks only.",
    }


def _lag_sensitivity(bars: pd.DataFrame) -> dict:
    source = np.square(np.log(bars["high"].to_numpy() / bars["low"].to_numpy())) / (
        4.0 * np.log(2.0)
    )
    changed_high = bars["high"].to_numpy(dtype=float).copy()
    changed_low = bars["low"].to_numpy(dtype=float).copy()
    cut = len(bars) // 2
    changed_high[cut:] *= 1.1
    changed_low[cut:] /= 1.1
    changed = np.square(np.log(changed_high / changed_low)) / (4.0 * np.log(2.0))
    checks = []
    origins = np.arange(len(bars))
    for lag in (1, 2, 3):
        baseline_feature = pd.Series(source).shift(lag).to_numpy()
        changed_feature = pd.Series(changed).shift(lag).to_numpy()
        uses_pre_cut_bar = origins - lag < cut
        equal = np.isclose(
            baseline_feature[uses_pre_cut_bar],
            changed_feature[uses_pre_cut_bar],
            equal_nan=True,
        )
        checks.append(
            {
                "lag_completed_bars": lag,
                "feature": "Parkinson single-bar variance contribution",
                "formula": "log(high/low)^2/(4*ln(2)) at source row t-lag",
                "future_mutation_cut_row": cut,
                "origin_rows_checked": int(uses_pre_cut_bar.sum()),
                "passed_rows": int(equal.sum()),
                "passed": bool(equal.all()),
                "claim_limit": "synthetic causality test only; lag does not authenticate historical availability",
            }
        )
    return {
        "classification": CLASSIFICATION,
        "scored_feature_candidates": 0,
        "scenarios": checks,
    }


def _cumulative_experiment_ledger() -> list[dict]:
    """Carry forward chief-recorded decisions without reprocessing old metrics."""
    return [
        {
            "phase": "9",
            "family": "market returns and gold-relative spreads",
            "recorded_outcome": "did not beat training-mean baselines",
            "candidate_count": None,
            "source_record": "EDA_MISSION.md Phase 15 cumulative negative-results map; Phase 9 checkpoint",
            "interpretation": "historical adaptive development; exact lifetime count not reconciled here",
        },
        {
            "phase": "10-11",
            "family": "close-derived features and baseline models",
            "recorded_outcome": "no selected feature; later Phase 11 G1 rejected redundant candidates and failed gates",
            "candidate_count": None,
            "source_record": "EDA_MISSION.md Phase 10/11 checkpoints",
            "interpretation": "historical adaptive development; not independent validation",
        },
        {
            "phase": "12",
            "family": "prior-bar OHLC body/range for return and realized volatility",
            "recorded_outcome": "2 feature definitions; 6 candidate-target-horizon hypotheses; 4 inconclusive, 2 redundancy rejected, 0 promising",
            "candidate_count": 2,
            "comparison_count": 6,
            "source_record": "EDA_MISSION.md Phase 12 G1 result; STOP_NO_EVIDENCE",
            "interpretation": "must not be relabeled as a new OHLC feature hypothesis",
        },
        {
            "phase": "14.1",
            "family": "gold/VIX multi-source volatility interactions",
            "recorded_outcome": "0/54 development gates passed; 18 configurations and 216 paired comparisons recorded",
            "candidate_count": 18,
            "comparison_count": 216,
            "source_record": "EDA_MISSION.md Phase 14.1 terminal-run checkpoint",
            "interpretation": "historical adaptive development; all gates failed",
        },
        {
            "phase": "15.0",
            "family": "h5 future-risk-state classifier",
            "recorded_outcome": "no selected feature; RESEARCH_PAUSED_NO_NEW_INFORMATION",
            "candidate_count": 1,
            "configuration_count": 8,
            "comparison_count": 5,
            "source_record": "EDA_MISSION.md Phase 15 Cycle 1 execution and evidence",
            "interpretation": "do not rebrand as a new continuous-volatility result",
        },
        {
            "phase": "15.1",
            "family": "real daily XAU volatility candidate search",
            "recorded_outcome": "BLOCKED_SOURCE_RIGHTS; no real-data scoring",
            "candidate_count": 0,
            "comparison_count": 0,
            "source_record": "reports/figures/2026-11-06_23-33-43_xauusd_phase15_1_daily_volatility/source_rights_audit.json",
            "interpretation": "synthetic engineering checks are excluded from predictive experiment counts",
        },
    ]


def generate_synthetic_ohlc(*, seed: int = 151, rows: int = 1400) -> pd.DataFrame:
    """Generate a deterministic, GARCH-like fixture with explicit synthetic lineage."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 800:
        raise ValueError("rows must be an integer >= 800 for the frozen nested folds")
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=rows)
    log_returns = np.zeros(rows, dtype=float)
    conditional_variance = np.zeros(rows, dtype=float)
    conditional_variance[0] = 0.0001
    for i in range(1, rows):
        conditional_variance[i] = (
            0.000002
            + 0.08 * log_returns[i - 1] ** 2
            + 0.90 * conditional_variance[i - 1]
        )
        log_returns[i] = np.sqrt(conditional_variance[i]) * innovations[i]
    close = 1800.0 * np.exp(np.cumsum(log_returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.008, 0.004, rows))
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    bars = pd.DataFrame(
        {
            "trade_date": pd.date_range("2018-01-01", periods=rows, freq="B"),
            "symbol": "SYNTHETIC_XAUUSD",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "source": "synthetic_fixture_only",
        }
    )
    if not (
        (bars.low <= bars[["open", "close"]].min(axis=1))
        & (bars.high >= bars[["open", "close"]].max(axis=1))
    ).all():
        raise RuntimeError("synthetic OHLC coherence check failed")
    return bars


def benchmark_synthetic_bars(bars: pd.DataFrame) -> dict:
    """Exercise nested chronological baselines using only an explicit fixture."""
    required = {"trade_date", "symbol", "open", "high", "low", "close", "source"}
    if not required.issubset(bars.columns):
        raise ValueError(
            f"synthetic bars missing columns: {sorted(required - set(bars.columns))}"
        )
    if set(bars["source"].astype(str)) != {"synthetic_fixture_only"}:
        raise ValueError("synthetic runner refuses non-synthetic source labels")
    dates = pd.DatetimeIndex(
        pd.to_datetime(bars["trade_date"], utc=True, errors="raise")
    )
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError(
            "synthetic observation dates must be strictly increasing and unique"
        )
    close = pd.Series(
        pd.to_numeric(bars["close"], errors="raise").to_numpy(dtype=float), index=dates
    )
    targets = build_targets(close, HORIZONS)
    daily_variance = np.square(
        np.diff(np.log(close.to_numpy()), prepend=np.log(close.iloc[0]))
    )
    results = {}
    all_predictions = []
    for horizon in HORIZONS:
        ends = pd.DatetimeIndex(
            pd.Series(dates, index=np.arange(len(dates))).shift(-horizon)
        )
        target_variance = np.square(
            targets[f"forward_realized_volatility_h{horizon}"].to_numpy(dtype=float)
        )
        eligible = np.flatnonzero(
            (dates < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
            & (ends < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
            & np.isfinite(target_variance)
        )
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            ends[eligible],
            horizon=horizon,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        actual_parts: list[np.ndarray] = []
        forecast_parts: dict[str, list[np.ndarray]] = {}
        folds = []
        for fold_index, fold in enumerate(nested.outer_folds):
            train_ids = np.asarray(fold.train_indices, dtype=int)
            validation_ids = np.asarray(fold.evaluation_indices, dtype=int)
            original_validation_ids = eligible[validation_ids]
            forecasts = variance_baseline_forecasts(
                target_variance[eligible[train_ids]],
                [daily_variance[: origin + 1] for origin in original_validation_ids],
                horizon=horizon,
            )
            actual = target_variance[original_validation_ids]
            fold_metrics = score_variance_forecasts(actual, forecasts)
            folds.append(
                {
                    "fold": int(fold.fold),
                    "train_rows": int(len(train_ids)),
                    "validation_rows": int(len(validation_ids)),
                    "purged_train_rows": int(len(fold.purged_indices)),
                    "inner_folds": len(nested.inner_folds[fold_index]),
                    "metrics": fold_metrics,
                }
            )
            end_dates = dates[original_validation_ids + horizon]
            for row, origin in enumerate(original_validation_ids):
                prediction_row = {
                    "horizon": int(horizon),
                    "fold": int(fold.fold),
                    "origin_date": dates[origin].date().isoformat(),
                    "target_end_date": end_dates[row].date().isoformat(),
                    "training_rows": int(len(train_ids)),
                    "actual_variance": float(actual[row]),
                }
                prediction_row.update(
                    {name: float(values[row]) for name, values in forecasts.items()}
                )
                all_predictions.append(prediction_row)
            actual_parts.append(actual)
            for name, prediction in forecasts.items():
                forecast_parts.setdefault(name, []).append(prediction)
        pooled = score_variance_forecasts(
            np.concatenate(actual_parts),
            {name: np.concatenate(values) for name, values in forecast_parts.items()},
        )
        results[str(horizon)] = {
            "outer_folds": folds,
            "pooled_metrics": pooled,
            "eligible_origins": int(len(eligible)),
            "target_units": "cumulative squared log returns; not annualized",
            "target_formula": "sum_{j=1..h} log(close[t+j]/close[t+j-1])^2",
        }
    return {
        "classification": CLASSIFICATION,
        "horizons_observations": list(HORIZONS),
        "target_type": "forward realized variance; targets only",
        "target_origin": "After synthetic close at t; assumption for engineering only.",
        "baselines": [
            "training_mean_variance",
            "training_median_variance",
            "last_daily_variance_persistence",
            "rolling_daily_variance",
            "ewma_daily_variance",
        ],
        "losses": ["QLIKE", "RMSE", "MAE"],
        "folds": results,
        "fold_predictions": all_predictions,
        "model_fitting": False,
        "candidate_features_scored": 0,
        "interpretation": "Synthetic software-path check only; not market evidence, PIT verification, independent validation, or trading evidence.",
    }


def _allocate_run_dir(root: Path, now: datetime | None = None) -> Path:
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Asia/Bangkok"))
    stamp = local.strftime("%Y-%m-%d_%H-%M-%S")
    base = root / f"{stamp}_xauusd_phase15_1_daily_volatility"
    candidate, suffix = base, 1
    while candidate.exists():
        candidate = root / f"{stamp}_{suffix:02d}_xauusd_phase15_1_daily_volatility"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def run_synthetic_validation(
    output_root: str | Path,
    *,
    seed: int = 151,
    rows: int = 1400,
    now: datetime | None = None,
) -> Path:
    """Write a reproducible synthetic-only nested baseline run and manifest."""
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    run = _allocate_run_dir(output, now)
    bars = generate_synthetic_ohlc(seed=seed, rows=rows)
    input_path = run / "synthetic_input.csv"
    bars.to_csv(input_path, index=False, float_format="%.17g")
    input_hash = _sha256(input_path.read_bytes())
    code_path = Path(__file__).resolve()
    baseline_path = Path(variance_baseline_forecasts.__code__.co_filename).resolve()
    ledger = _cumulative_experiment_ledger()
    ledger_path = run / "experiment_ledger.jsonl"
    ledger_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in ledger)
    )
    prior_rights_audit = (
        output
        / "2026-11-06_23-33-43_xauusd_phase15_1_daily_volatility"
        / "source_rights_audit.json"
    )
    if prior_rights_audit.is_file():
        shutil.copyfile(prior_rights_audit, run / "source_rights_audit.json")
    else:
        _write_json(
            run / "source_rights_gate.json",
            {
                "decision": "BLOCKED_SOURCE_RIGHTS",
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "restricted_local_source": "TradingView-labeled XAUUSD snapshot",
                "reason": "No separate written authorization is evidenced in project documentation; current official terms reviewed in the project audit restrict ML training/testing use.",
                "official_terms": "https://www.tradingview.com/policies/",
                "scope": "Exclude local snapshot from model scoring unless eligible license/permission or a different lawful source is evidenced.",
                "synthetic_run_effect": "This run uses generated data only and is not a substitute for source eligibility or PIT verification.",
            },
        )
    ledger_hash = _sha256(ledger_path.read_bytes())
    protocol = {
        "status": "FROZEN_BEFORE_SYNTHETIC_SCORING",
        "classification": CLASSIFICATION,
        "seed": seed,
        "rows": rows,
        "synthetic_input_sha256": input_hash,
        "cumulative_experiment_ledger_sha256": ledger_hash,
        "source_rights_decision": "BLOCKED_SOURCE_RIGHTS for local TradingView-labeled XAUUSD snapshot; source rights artifact records rationale",
        "session_budget": {
            "max_generations": 3,
            "max_new_feature_definitions": 12,
            "max_target_families": 2,
            "max_new_model_families": 2,
            "max_model_bootstrap_cpu_minutes": 30,
        },
        "synthetic_work_accounting": {
            "candidate_generations": 0,
            "new_candidate_features_scored": 0,
            "target_families": 1,
            "new_model_families": 0,
            "baselines_only": True,
        },
        "horizons_observations": list(HORIZONS),
        "target": "forward cumulative squared close-to-close log returns",
        "target_units": "cumulative squared log returns; not annualized",
        "purging": "nested chronological folds purge overlapping closed outcome intervals",
        "outer_folds": 3,
        "inner_folds_per_outer": 2,
        "baselines": [
            "training mean variance",
            "training median variance",
            "last daily variance x h",
            "trailing-20 daily variance mean x h",
            "EWMA daily variance x h (decay=0.94)",
        ],
        "primary_loss": "QLIKE = mean(log(max(forecast, 1e-12)) + actual/max(forecast, 1e-12))",
        "secondary_losses": ["RMSE", "MAE"],
        "lag_sensitivity_bars": [1, 2, 3],
        "lag_sensitivity_method": "Synthetic Parkinson feature future-mutation check at 1/2/3 completed-bar delays; not an availability proof.",
        "code_sha256": {
            "phase15_1_synthetic.py": _sha256(code_path.read_bytes()),
            "volatility_baseline.py": _sha256(baseline_path.read_bytes()),
        },
        "non_goals": [
            "No real market data",
            "No candidate feature scoring",
            "No trading or PIT claim",
        ],
    }
    protocol_path = run / "frozen_protocol.json"
    _write_json(protocol_path, protocol)
    protocol_hash = _sha256(protocol_path.read_bytes())
    protocol_path.chmod(0o444)
    if _sha256(protocol_path.read_bytes()) != protocol_hash:
        raise RuntimeError("frozen synthetic protocol hash changed")

    results = benchmark_synthetic_bars(bars)
    fold_predictions = results.pop("fold_predictions")
    metrics_path = run / "fold_metrics.json"
    _write_json(metrics_path, results)
    predictions_path = run / "fold_predictions.csv"
    pd.DataFrame(fold_predictions).to_csv(
        predictions_path, index=False, float_format="%.17g"
    )

    data_audit = _synthetic_data_audit(bars)
    target_diagnostics = _target_diagnostics(bars)
    lag_sensitivity = _lag_sensitivity(bars)
    _write_json(run / "synthetic_data_audit.json", data_audit)
    _write_json(run / "target_diagnostics.json", target_diagnostics)
    _write_json(run / "lag_sensitivity.json", lag_sensitivity)
    _write_json(
        run / "feature_catalog.json",
        {
            "classification": CLASSIFICATION,
            "candidate_features_scored": 0,
            "engineering_feature": {
                "id": "SYNTH_PARKINSON_SINGLE_BAR_DELAY",
                "formula": "log(high[t-lag]/low[t-lag])^2/(4*ln(2))",
                "source_fields": ["high", "low"],
                "availability_contract": "synthetic prior bar only; test does not authenticate real source known_at",
                "lag_scenarios": [1, 2, 3],
                "status": "ENGINEERING_TEST_ONLY_NOT_SCORED",
            },
            "feature_clustering": {
                "status": "NOT_APPLICABLE",
                "reason": "no predictive feature candidates were evaluated under the source-rights block",
            },
        },
    )
    _write_json(
        run / "fold_coverage.json",
        {
            horizon: [
                {
                    "fold": fold["fold"],
                    "train_rows": fold["train_rows"],
                    "validation_rows": fold["validation_rows"],
                    "purged_train_rows": fold["purged_train_rows"],
                    "inner_folds": fold["inner_folds"],
                }
                for fold in item["outer_folds"]
            ]
            for horizon, item in results["folds"].items()
        },
    )
    cards = run / "model_cards"
    cards.mkdir()
    for horizon, item in results["folds"].items():
        baseline_names = list(item["pooled_metrics"])
        for baseline_name in baseline_names:
            _write_json(
                cards / f"h{horizon}_{baseline_name}.json",
                {
                    "classification": CLASSIFICATION,
                    "warning": "SYNTHETIC ENGINEERING CHECK ONLY / NOT MARKET EVIDENCE / NOT FOR TRADING",
                    "model_or_baseline": baseline_name,
                    "horizon_observations": int(horizon),
                    "target_units": "cumulative squared log returns; not annualized",
                    "fold_metrics": [
                        {
                            "fold": fold["fold"],
                            "metrics": fold["metrics"][baseline_name],
                        }
                        for fold in item["outer_folds"]
                    ],
                    "pooled_metrics": item["pooled_metrics"][baseline_name],
                    "model_fitted": False,
                    "real_data_scored": False,
                },
            )

    plots = run / "plots"
    plots.mkdir()
    target_fig, target_axes = plt.subplots(
        1, 3, figsize=(12, 3.5), constrained_layout=True
    )
    for ax, horizon in zip(target_axes, HORIZONS):
        target_rv = np.sqrt(
            np.square(
                build_targets(
                    pd.Series(
                        bars["close"].to_numpy(),
                        index=pd.DatetimeIndex(
                            pd.to_datetime(bars["trade_date"], utc=True)
                        ),
                    ),
                    HORIZONS,
                )[f"forward_realized_volatility_h{horizon}"]
                .dropna()
                .to_numpy()
            )
        )
        ax.hist(target_rv, bins=35, color="#4472C4", alpha=0.85)
        ax.set_title(f"h={horizon} synthetic RV")
        ax.set_xlabel("root sum squared log returns")
    target_axes[0].set_ylabel("Count")
    target_fig.suptitle("Synthetic target distributions — engineering only")
    target_fig.savefig(plots / "synthetic_target_distributions.png", dpi=130)
    plt.close(target_fig)

    closes = bars["close"].to_numpy(dtype=float)
    returns = np.diff(np.log(closes), prepend=np.log(closes[0]))
    rolling_rv20 = (
        pd.Series(np.square(returns))
        .rolling(20, min_periods=20)
        .mean()
        .pow(0.5)
        .to_numpy()
    )
    vol_fig, vol_axes = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, constrained_layout=True
    )
    vol_axes[0].plot(bars["trade_date"], returns, linewidth=0.6)
    vol_axes[0].set_ylabel("Daily log return")
    vol_axes[1].plot(bars["trade_date"], rolling_rv20, color="#C0504D", linewidth=0.8)
    vol_axes[1].set_ylabel("Trailing 20-observation RV")
    vol_axes[1].set_xlabel("Synthetic business-day label")
    vol_fig.suptitle("Synthetic volatility panel — no market source")
    vol_fig.savefig(plots / "synthetic_volatility_panel.png", dpi=130)
    plt.close(vol_fig)

    coverage_fig, coverage_ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    horizons = list(results["folds"])
    x = np.arange(len(horizons), dtype=float)
    width = 0.18
    for offset, (field, label) in enumerate(
        (
            ("train_rows", "Outer train"),
            ("validation_rows", "Outer validation"),
            ("purged_train_rows", "Purged"),
        )
    ):
        counts = [
            sum(fold[field] for fold in results["folds"][h]["outer_folds"]) / 3
            for h in horizons
        ]
        coverage_ax.bar(x + (offset - 1) * width, counts, width, label=label)
    coverage_ax.set_xticks(x, [f"h={h}" for h in horizons])
    coverage_ax.set_ylabel("Mean rows per outer fold")
    coverage_ax.set_title("Synthetic nested walk-forward fold coverage")
    coverage_ax.legend()
    coverage_fig.savefig(plots / "synthetic_fold_coverage.png", dpi=130)
    plt.close(coverage_fig)

    baseline_names = list(results["folds"]["20"]["pooled_metrics"])
    baseline_labels = [
        "Train mean",
        "Train median",
        "Last obs × h",
        "Rolling 20 × h",
        "EWMA × h",
    ]
    metric_fig, metric_axes = plt.subplots(
        1, 3, figsize=(14, 4), constrained_layout=True
    )
    metric_values = {}
    for ax, horizon in zip(metric_axes, horizons):
        raw_values = [
            results["folds"][horizon]["pooled_metrics"][name]["qlike"]
            for name in baseline_names
        ]
        metric_values[horizon] = dict(zip(baseline_names, raw_values))
        clipped = np.clip(raw_values, -10.0, 10.0)
        plotted = ax.bar(baseline_labels, clipped)
        ax.set_ylim(-10, 10)
        ax.set_title(f"h={horizon}")
        ax.tick_params(axis="x", labelrotation=22)
        for bar, value in zip(plotted, raw_values):
            if abs(value) > 10:
                ax.annotate(
                    f"{value:.2g}",
                    (bar.get_x() + bar.get_width() / 2, np.sign(value) * 9.4),
                    ha="center",
                    va="bottom" if value > 0 else "top",
                    fontsize=7,
                )
    metric_axes[0].set_ylabel("QLIKE (display clipped at ±10; exact values in JSON)")
    metric_fig.suptitle("Synthetic cumulative-variance baselines — engineering only")
    metric_fig.savefig(plots / "synthetic_baseline_qlike.png", dpi=130)
    plt.close(metric_fig)
    _write_json(
        run / "figure_data.json",
        {
            "classification": CLASSIFICATION,
            "qlike_by_horizon": metric_values,
            "display_clip": [-10, 10],
            "exact_metrics_artifact": "fold_metrics.json",
        },
    )

    ledger_status = "BLOCKED_SOURCE_RIGHTS"
    ledger_summary = {
        "prior_phase_records": len(ledger),
        "phase15_1_real_candidates_scored": 0,
        "phase15_1_synthetic_baseline_checks": 5 * len(HORIZONS),
        "synthetic_checks_count_as_predictive_hypotheses": False,
        "current_status": ledger_status,
    }
    summary = {
        "run_id": run.name,
        "classification": CLASSIFICATION,
        "status": ledger_status,
        "warning": "UNVERIFIED_EXPLORATORY_REAL; NOT INDEPENDENTLY VALIDATED; NOT FOR TRADING. This run contains synthetic engineering checks only.",
        "input_sha256": input_hash,
        "protocol_sha256": protocol_hash,
        "cumulative_experiment_ledger": ledger_summary,
        "horizons_observations": list(HORIZONS),
        "target_definition": "forward sum of squared close-to-close log returns; cumulative and not annualized",
        "baseline_names": baseline_names,
        "selected_features": [],
        "real_data_scored": False,
        "verified_pit": False,
        "independently_validated": False,
        "trading_ready": False,
        "artifact_roles": {
            "synthetic_input.csv": "generated test fixture",
            "fold_predictions.csv": "synthetic out-of-fold baseline predictions",
            "fold_metrics.json": "synthetic engineering-only metrics",
            "experiment_ledger.jsonl": "cumulative prior search registry plus current blocked decision",
            "source_rights_audit.json or source_rights_gate.json": "reason real data were excluded",
            "plots/": "synthetic diagnostics",
        },
    }
    _write_json(run / "run_summary.json", summary)
    inventory = {}
    for path in sorted(run.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        payload = path.read_bytes()
        inventory[str(path.relative_to(run))] = {
            "bytes": len(payload),
            "sha256": _sha256(payload),
        }
    _write_json(
        run / "manifest.json",
        {
            "classification": CLASSIFICATION,
            "status": ledger_status,
            "warning": summary["warning"],
            "input": {
                "path": input_path.name,
                "sha256": input_hash,
                "bytes": input_path.stat().st_size,
            },
            "protocol_sha256": protocol_hash,
            "artifacts": inventory,
        },
    )
    return run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="reports/figures")
    parser.add_argument("--seed", type=int, default=151)
    parser.add_argument("--rows", type=int, default=1400)
    args = parser.parse_args(argv)
    run = run_synthetic_validation(args.output_root, seed=args.seed, rows=args.rows)
    print(
        json.dumps(
            {
                "event": "phase15_1_synthetic_validation_complete",
                "run_dir": str(run),
                "classification": CLASSIFICATION,
                "market_claims": False,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
