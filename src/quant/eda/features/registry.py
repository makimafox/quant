"""Versioned, causal feature definitions and candidate feature builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

FEATURE_REGISTRY_VERSION = "1.5.0"


@dataclass(frozen=True)
class FeatureDefinition:
    feature_id: str
    semantic_version: str
    formula: str
    required_inputs: tuple[str, ...]
    sampling_frequency: str
    units: str
    lookback: int
    minimum_history: int
    dependency_offsets: tuple[int, ...] | None
    fill_policy: str
    lag_offset: int
    transformation_fit_period: str
    computation_time: str
    earliest_availability_rule: str
    decision_time_rule: str
    known_at_rule: str
    known_at_status: str
    availability_assumption: str
    expected_failure_modes: tuple[str, ...]
    parameter_grid: tuple[tuple[str, tuple[int | float, ...]], ...]
    applicable_markets: tuple[str, ...]
    pit_assumptions: tuple[str, ...]
    lineage: tuple[str, ...]
    eligible_for_predictive_screening: bool
    eligibility_reason: str
    availability_evidence: str


def _definition(
    feature_id: str,
    formula: str,
    required: tuple[str, ...],
    lookback: int,
    units: str = "dimensionless",
    *,
    enabled: bool = True,
    finite_history: bool = True,
    dependency_lookback: int | None = None,
    semantic_version: str = "1.0.0",
    reason: str = "Candidate only; requires independent source/PIT audit.",
    parameter_grid: tuple[tuple[str, tuple[int | float, ...]], ...] | None = None,
    failure_modes: tuple[str, ...] = (),
) -> FeatureDefinition:
    dependency_lookback = (
        lookback if dependency_lookback is None else dependency_lookback
    )
    declared_grid = parameter_grid or (("lookback_rows", (lookback,)),)
    return FeatureDefinition(
        feature_id=feature_id,
        semantic_version=semantic_version,
        formula=formula,
        required_inputs=required,
        sampling_frequency="input row frequency",
        units=units,
        lookback=lookback,
        minimum_history=dependency_lookback + 1,
        fill_policy="preserve NaN warmup; no fill",
        dependency_offsets=tuple(range(-dependency_lookback, 1))
        if finite_history
        else None,
        lag_offset=0,
        transformation_fit_period="none; trailing transform",
        computation_time="after all required input bars complete",
        earliest_availability_rule="max(available_at of every dependency); must be <= decision_time",
        decision_time_rule="Explicit caller-supplied forecast origin for the row; never infer it from an observation-date label.",
        known_at_rule="max(available_at) across every required observation in dependency_offsets, after the source bar is complete.",
        known_at_status="ASSUMED",
        availability_assumption=(
            "Required observations are assumed available after bar completion; this catalog carries no authenticated "
            "per-row available_at evidence."
        ),
        expected_failure_modes=(
            "Missing or incomplete bars can make row-based windows span a different elapsed interval than intended.",
            "Late publication, ingestion, or historical revision can make a value unavailable at decision_time.",
            "Insufficient history yields warmup NaN values, which must remain missing.",
            *failure_modes,
        ),
        parameter_grid=declared_grid,
        applicable_markets=("market data with verified bar semantics",),
        pit_assumptions=(
            "chronological rows",
            "bar availability precedes decision time",
        ),
        lineage=required,
        eligible_for_predictive_screening=enabled,
        eligibility_reason=reason,
        availability_evidence="No source evidence is attached by this registry; audit each dataset separately.",
    )


FEATURE_REGISTRY: dict[str, FeatureDefinition] = {
    "log_return_1": _definition(
        "log_return_1",
        "log(close_t / close_{t-1})",
        ("close",),
        1,
        "log return",
        parameter_grid=(("lag_rows", (1,)),),
    ),
    "log_return_5": _definition(
        "log_return_5",
        "log(close_t / close_{t-5})",
        ("close",),
        5,
        "log return",
        parameter_grid=(("lag_rows", (5,)),),
    ),
    "momentum_20": _definition(
        "momentum_20",
        "close_t / close_{t-20} - 1",
        ("close",),
        20,
        parameter_grid=(("lookback_rows", (20,)),),
    ),
    "sma_gap_20": _definition(
        "sma_gap_20",
        "close_t / mean(close[t-19:t]) - 1",
        ("close",),
        20,
        dependency_lookback=19,
        semantic_version="1.0.1",
    ),
    "ema_gap_20": _definition(
        "ema_gap_20",
        "close_t / EMA_20(close)_t - 1",
        ("close",),
        20,
        enabled=False,
        finite_history=False,
        reason="Recursive EMA depends on all earlier closes; the fixed-window PIT auditor cannot certify its full state history.",
    ),
    "realized_volatility_20": _definition(
        "realized_volatility_20",
        "sqrt(sum(log_return_1^2, trailing 20))",
        ("close",),
        20,
        "log return",
    ),
    "ewma_volatility_20": _definition(
        "ewma_volatility_20",
        "sqrt(EWMA(log_return_1^2, span=20, adjust=False))",
        ("close",),
        20,
        "log return",
        enabled=False,
        finite_history=False,
        reason="Recursive EWMA depends on all earlier returns; the fixed-window PIT auditor cannot certify its full state history.",
    ),
    "downside_semivolatility_20": _definition(
        "downside_semivolatility_20",
        "sqrt(mean(min(log_return_1, 0)^2, trailing 20))",
        ("close",),
        20,
        "log return",
    ),
    "drawdown_20": _definition(
        "drawdown_20",
        "close_t / max(close[t-19:t]) - 1",
        ("close",),
        20,
        dependency_lookback=19,
        semantic_version="1.0.1",
    ),
    "return_skew_60": _definition(
        "return_skew_60", "sample_skew(log_return_1, trailing 60)", ("close",), 60
    ),
    "return_excess_kurtosis_60": _definition(
        "return_excess_kurtosis_60",
        "Fisher excess kurtosis(log_return_1, trailing 60)",
        ("close",),
        60,
    ),
    "absolute_return_q95_60": _definition(
        "absolute_return_q95_60",
        "quantile(abs(log_return_1), 0.95, trailing 60)",
        ("close",),
        60,
        "log return",
    ),
    "return_autocorrelation_1_60": _definition(
        "return_autocorrelation_1_60",
        "lag-1 autocorrelation of log_return_1 over trailing 60 returns [t-59:t]",
        ("close",),
        60,
        dependency_lookback=60,
        semantic_version="1.0.1",
        parameter_grid=(("autocorrelation_lag_rows", (1,)), ("window_rows", (60,))),
    ),
    "variance_ratio_5_60": _definition(
        "variance_ratio_5_60",
        "var(sum(log_return_1 over 5), trailing 60) / (5 * var(log_return_1, trailing 60))",
        ("close",),
        64,
        parameter_grid=(("aggregation_rows", (5,)), ("variance_window_rows", (60,))),
        failure_modes=(
            "Zero return variance makes the ratio undefined and is preserved as NaN.",
        ),
    ),
    "return_zscore_20": _definition(
        "return_zscore_20",
        "(log_return_1_t - trailing_mean_20) / trailing_std_20",
        ("close",),
        20,
    ),
    "volatility_regime_ratio_20_60": _definition(
        "volatility_regime_ratio_20_60",
        "sqrt(mean(log_return_1^2, trailing 20)) / sqrt(mean(log_return_1^2, trailing 60))",
        ("close",),
        60,
        "dimensionless volatility ratio",
        parameter_grid=(("short_window_rows", (20,)), ("long_window_rows", (60,))),
        failure_modes=(
            "Zero long-window volatility makes the ratio undefined and is preserved as NaN.",
        ),
    ),
    "range_ratio": _definition(
        "range_ratio",
        "(high_t - low_t) / close_t",
        ("high", "low", "close"),
        1,
        dependency_lookback=0,
        semantic_version="1.0.1",
        enabled=False,
        reason="Range feature requires authenticated OHLC semantics and bar availability.",
    ),
    "close_location_value": _definition(
        "close_location_value",
        "(2 * close_t - high_t - low_t) / (high_t - low_t)",
        ("high", "low", "close"),
        1,
        units="bounded range position [-1, 1]",
        dependency_lookback=0,
        enabled=False,
        reason="Snapshot-scoped descriptive transform only; daily bar completion and historical point-in-time availability are unauthenticated.",
        failure_modes=("A zero high-low range is undefined and remains missing.",),
    ),
    "weekday_sin": _definition(
        "weekday_sin",
        "sin(2*pi*UTC-index-weekday/7)",
        ("decision_time",),
        0,
        enabled=False,
        reason="Timestamp labels and trading sessions are not authenticated; descriptive only.",
    ),
    "weekday_cos": _definition(
        "weekday_cos",
        "cos(2*pi*UTC-index-weekday/7)",
        ("decision_time",),
        0,
        enabled=False,
        reason="Timestamp labels and trading sessions are not authenticated; descriptive only.",
    ),
    "elapsed_calendar_days_since_prior_bar": _definition(
        "elapsed_calendar_days_since_prior_bar",
        "(decision_time_t - decision_time_{t-1}) in calendar days",
        ("decision_time",),
        1,
        "calendar days",
        enabled=False,
        reason="Timestamp event semantics and expected trading sessions are not authenticated; reports elapsed time only, not a missing-bar/session gap.",
    ),
    "cross_asset_return_spread": _definition(
        "cross_asset_return_spread",
        "asset_A_return_t-1 - asset_B_return_t-1",
        ("close_A", "close_B", "available_at_A", "available_at_B"),
        1,
        enabled=False,
        reason="Requires verified cross-asset alignment, calendars, and decision-time availability.",
    ),
    "macro_release_value": _definition(
        "macro_release_value",
        "latest first-release macro vintage available by decision_time",
        ("release_time", "available_at", "vintage_id", "value"),
        1,
        enabled=False,
        reason="Macro vintages, release clocks, and revision history are not verified.",
    ),
    "cot_vintage_change": _definition(
        "cot_vintage_change",
        "latest available COT vintage change as of decision_time",
        ("report_period", "available_at", "vintage_id", "position"),
        1,
        enabled=False,
        reason="COT release availability and historical revisions are not verified.",
    ),
}


def feature_catalog() -> list[dict[str, Any]]:
    """Return JSON-serializable catalog records in stable feature order."""
    records = []
    for key in sorted(FEATURE_REGISTRY):
        record = asdict(FEATURE_REGISTRY[key])
        record["parameter_grid"] = {
            parameter: list(values) for parameter, values in record["parameter_grid"]
        }
        records.append(record)
    return records


def build_candidate_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Build supported trailing close-based candidates without fitting on future rows.

    Input order is preserved but must already be strictly chronological. OHLC
    range is included only when its required columns exist and remains marked
    ineligible by the registry until source semantics are independently proved.
    """
    if "close" not in bars:
        raise ValueError("bars must contain close")
    if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
        raise ValueError("bars must be in strictly increasing chronological order")
    close = pd.to_numeric(bars["close"], errors="coerce").astype(float)
    if (close.dropna() <= 0).any():
        raise ValueError("close must be positive where present")
    log_close = np.log(close)
    ret = log_close.diff()
    out = pd.DataFrame(index=bars.index)
    out["log_return_1"] = ret
    out["log_return_5"] = log_close.diff(5)
    out["momentum_20"] = close.div(close.shift(20)).sub(1)
    out["sma_gap_20"] = close.div(close.rolling(20, min_periods=20).mean()).sub(1)
    out["ema_gap_20"] = close.div(
        close.ewm(span=20, adjust=False, min_periods=20).mean()
    ).sub(1)
    out["realized_volatility_20"] = (
        ret.pow(2).rolling(20, min_periods=20).sum().pow(0.5)
    )
    out["ewma_volatility_20"] = (
        ret.pow(2).ewm(span=20, adjust=False, min_periods=20).mean().pow(0.5)
    )
    out["downside_semivolatility_20"] = (
        ret.clip(upper=0).pow(2).rolling(20, min_periods=20).mean().pow(0.5)
    )
    out["drawdown_20"] = close.div(close.rolling(20, min_periods=20).max()).sub(1)
    out["return_skew_60"] = ret.rolling(60, min_periods=60).skew()
    out["return_excess_kurtosis_60"] = ret.rolling(60, min_periods=60).kurt()
    out["absolute_return_q95_60"] = ret.abs().rolling(60, min_periods=60).quantile(0.95)
    out["return_autocorrelation_1_60"] = ret.rolling(60, min_periods=60).apply(
        lambda window: pd.Series(window).autocorr(lag=1), raw=False
    )
    five_return = ret.rolling(5, min_periods=5).sum()
    numerator = five_return.rolling(60, min_periods=60).var(ddof=1)
    denominator = 5 * ret.rolling(60, min_periods=60).var(ddof=1)
    out["variance_ratio_5_60"] = numerator.div(denominator.where(denominator > 0))
    ret_mean = ret.rolling(20, min_periods=20).mean()
    ret_std = ret.rolling(20, min_periods=20).std(ddof=1)
    out["return_zscore_20"] = ret.sub(ret_mean).div(ret_std.where(ret_std > 0))
    short_rms = ret.pow(2).rolling(20, min_periods=20).mean().pow(0.5)
    long_rms = ret.pow(2).rolling(60, min_periods=60).mean().pow(0.5)
    out["volatility_regime_ratio_20_60"] = short_rms.div(long_rms.where(long_rms > 0))
    if isinstance(bars.index, pd.DatetimeIndex) and bars.index.tz is not None:
        weekday = bars.index.dayofweek.to_numpy(dtype=float)
        out["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
        out["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
        elapsed = (
            bars.index.to_series()
            .diff()
            .dt.total_seconds()
            .div(86_400)
            .to_numpy(dtype=float)
        )
        out["elapsed_calendar_days_since_prior_bar"] = elapsed
    if {"high", "low"}.issubset(bars.columns):
        out["range_ratio"] = (
            pd.to_numeric(bars["high"], errors="coerce")
            - pd.to_numeric(bars["low"], errors="coerce")
        ).div(close)
        high = pd.to_numeric(bars["high"], errors="coerce")
        low = pd.to_numeric(bars["low"], errors="coerce")
        width = high - low
        out["close_location_value"] = (2 * close - high - low).div(
            width.where(width > 0)
        )
    return out.replace([np.inf, -np.inf], np.nan)
