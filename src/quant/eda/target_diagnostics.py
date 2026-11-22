"""Descriptive diagnostics for close-to-close forward log-return labels.

Observation labels are used only to preserve row chronology. They are not
interpreted as decision, bar-completion, or feature-availability clocks.
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd


def _stationarity_drift(values: pd.Series) -> dict[str, object]:
    """Small-sample-aware descriptive checks; never used for model selection."""
    y = values.dropna().to_numpy(dtype=float)
    result: dict[str, object] = {
        "classification": "DESCRIPTIVE_ONLY_ADAPTIVE_EXPLORATORY",
        "n": int(len(y)),
        "drift": None,
        "stationarity_tests": None,
    }
    if len(y) >= 2:
        split = len(y) // 2
        first, second = y[:split], y[split:]
        result["drift"] = {
            "method": "chronological first-half vs second-half descriptive comparison",
            "first_half_n": int(len(first)),
            "second_half_n": int(len(second)),
            "first_half_mean": float(first.mean()),
            "second_half_mean": float(second.mean()),
            "mean_difference_second_minus_first": float(second.mean() - first.mean()),
            "first_half_std": float(first.std(ddof=1)) if len(first) > 1 else None,
            "second_half_std": float(second.std(ddof=1)) if len(second) > 1 else None,
            "inference": "none; no significance or predictive claim",
        }
    if len(y) < 20:
        result["stationarity_tests"] = {
            "status": "SKIPPED",
            "reason": "fewer than 20 nonmissing observations",
        }
        return result
    if not np.isfinite(y).all() or np.ptp(y) == 0:
        result["stationarity_tests"] = {
            "status": "SKIPPED",
            "reason": "constant or nonfinite target series",
        }
        return result
    try:
        from statsmodels.tsa.stattools import adfuller, kpss

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            adf = adfuller(y, regression="c", autolag="AIC", result_object=False)
            kp = kpss(y, regression="c", nlags="auto", result_object=False)
        result["stationarity_tests"] = {
            "status": "COMPUTED_DESCRIPTIVE_ONLY",
            "adf": {
                "statistic": float(adf[0]),
                "pvalue": float(adf[1]),
                "used_lags": int(adf[2]),
                "nobs": int(adf[3]),
                "null": "unit root",
            },
            "kpss": {
                "statistic": float(kp[0]),
                "pvalue": float(kp[1]),
                "used_lags": int(kp[2]),
                "null": "level stationarity",
            },
            "warnings": sorted({str(item.message) for item in captured}),
            "caveat": "single-sample descriptive tests; serial dependence, overlap, adaptive history, and regime changes limit interpretation",
        }
    except ImportError:
        result["stationarity_tests"] = {
            "status": "SKIPPED",
            "reason": "statsmodels unavailable",
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["stationarity_tests"] = {
            "status": "SKIPPED",
            "reason": f"test failed: {type(exc).__name__}",
        }
    return result


DEFAULT_HORIZONS = (1, 5, 20)


def _observation_index(
    values: Sequence[object] | pd.Index | None, length: int
) -> pd.DatetimeIndex:
    if values is None:
        return pd.date_range("1970-01-01", periods=length, freq="D", name="row")
    raw = pd.Index(values)
    # Date-only observations are labels, not clocks. Timestamp strings with a
    # time component must carry an explicit UTC offset.
    for value in raw:
        if pd.isna(value):
            raise ValueError(
                "observation labels must be present and chronologically ordered"
            )
        if isinstance(value, str) and len(value.strip()) > 10:
            parsed = pd.Timestamp(value)
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError(
                    "ambiguous/naive timestamp supplied; provide an explicit UTC offset"
                )
        elif isinstance(value, pd.Timestamp) and value.tzinfo is None:
            # Date midnight values are not allowed to masquerade as date-only strings.
            raise ValueError(
                "naive datetime supplied; use date-only observation labels or timezone-aware timestamps"
            )
    idx = pd.DatetimeIndex(pd.to_datetime(raw, errors="raise"))
    if idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("observation labels must be unique and strictly chronological")
    return idx


def build_forward_log_returns(
    close: Sequence[float] | pd.Series,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    observation_labels: Sequence[object] | pd.Index | None = None,
) -> pd.DataFrame:
    """Return ``log(close[t+h] / close[t])`` aligned to origin row ``t``."""
    prices = pd.Series(close, dtype="float64").reset_index(drop=True)
    if prices.empty or not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("close must contain finite positive prices")
    hs = tuple(horizons)
    if not hs or any(
        isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1 for h in hs
    ):
        raise ValueError("horizons must be positive integers")
    if len(set(hs)) != len(hs):
        raise ValueError("horizons must be unique")
    idx = _observation_index(observation_labels, len(prices))
    result = pd.DataFrame(index=idx)
    for h in hs:
        result[f"h{h}"] = np.log(prices.shift(-h).to_numpy() / prices.to_numpy())
    result.index.name = "observation_label"
    return result


def diagnose_targets(
    close: Sequence[float] | pd.Series,
    observation_labels: Sequence[object] | pd.Index | None = None,
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    decision_times: Sequence[object] | None = None,
    rolling_window: int = 20,
    feature_warmup_rows: int = 64,
    frozen_split_purge_rows: int = 1,
    previously_inspected_tail_rows: int = 504,
) -> dict[str, object]:
    """Summarize target alignment, distribution, dependence and overlap.

    ``decision_times`` is rejected unless timezone-aware and is otherwise not
    used to infer semantics; current exploratory labels do not contain one.
    """
    prices = pd.Series(close, dtype="float64").reset_index(drop=True)
    if decision_times is not None:
        clocks = pd.to_datetime(pd.Index(decision_times), errors="raise")
        if clocks.isna().any() or getattr(clocks, "tz", None) is None:
            raise ValueError(
                "decision_times must be timezone-aware; naive clocks are ambiguous"
            )
    idx = _observation_index(observation_labels, len(prices))
    targets = build_forward_log_returns(prices, horizons, observation_labels)
    if rolling_window < 2:
        raise ValueError("rolling_window must be at least 2")
    if (
        isinstance(previously_inspected_tail_rows, bool)
        or not isinstance(previously_inspected_tail_rows, int)
        or previously_inspected_tail_rows < 0
    ):
        raise ValueError("previously_inspected_tail_rows must be a nonnegative integer")
    if (
        isinstance(feature_warmup_rows, bool)
        or not isinstance(feature_warmup_rows, int)
        or feature_warmup_rows < 0
    ):
        raise ValueError("feature_warmup_rows must be a nonnegative integer")
    if (
        isinstance(frozen_split_purge_rows, bool)
        or not isinstance(frozen_split_purge_rows, int)
        or frozen_split_purge_rows < 0
    ):
        raise ValueError("frozen_split_purge_rows must be a nonnegative integer")
    rows: dict[str, object] = {}
    for h in horizons:
        name = f"h{h}"
        y = targets[name]
        valid = y.dropna()
        # Frozen prior diagnostic segment is excluded from these development
        # summaries. This is a descriptive restriction, not a new evaluation.
        # Hold the raw-row split boundary fixed and purge any training origin
        # whose h-step outcome would cross that boundary.
        dev_end = max(
            0,
            len(y) - int(h) - previously_inspected_tail_rows - frozen_split_purge_rows,
        )
        dev = y.iloc[min(feature_warmup_rows, dev_end) : dev_end].dropna()
        quantiles = valid.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        abs_y = valid.abs()
        rolling_scale = valid.rolling(rolling_window, min_periods=rolling_window).std()
        # Classify each origin's trailing scale using only thresholds estimated
        # from earlier scale observations. Require a minimum history first.
        daily_abs = np.log(prices / prices.shift(1)).abs()
        past_scale = (
            daily_abs.shift(1).rolling(rolling_window, min_periods=rolling_window).std()
        )
        aligned_scale = past_scale.set_axis(idx).loc[valid.index]
        regime_names = pd.Series(index=valid.index, dtype="object")
        historical_scales: list[float] = []
        min_regime_history = max(10, rolling_window)
        for label, scale in aligned_scale.items():
            if pd.notna(scale) and len(historical_scales) >= min_regime_history:
                q1, q2 = np.quantile(historical_scales, [1 / 3, 2 / 3])
                regime_names.loc[label] = (
                    "low" if scale <= q1 else ("mid" if scale <= q2 else "high")
                )
            if pd.notna(scale):
                historical_scales.append(float(scale))
        regime_scale = {
            str(k): {
                "n": int(len(group)),
                "target_std": float(group.std(ddof=1)) if len(group) > 1 else None,
            }
            for k, group in valid.groupby(regime_names, observed=True)
        }
        acf = {
            str(lag): float(valid.autocorr(lag=lag))
            if len(valid) > lag + 1 and valid.std(ddof=0) > 0
            else None
            for lag in range(1, min(11, len(valid) - 1))
        }
        # Adjacent h-period labels share h-1 close-to-close increments.
        rows[name] = {
            "horizon_observations": int(h),
            "equation": f"y[t,{h}] = ln(close[t+{h}] / close[t])",
            "units": "dimensionless log return (fractional; not percent)",
            "convention": "close-to-close forward log return; origin-row aligned",
            "prediction_time": "UNKNOWN; observation label is not a decision clock",
            "feature_observation_cutoff": "origin close observation label; availability unverified",
            "entry_assumption": "input close at origin observation label; execution/source semantics unverified",
            "valid_exit_observation_label": "origin label shifted forward by h rows",
            "observations": int(len(valid)),
            "missing": int(y.isna().sum()),
            "feature_warmup_rows_excluded": int(min(feature_warmup_rows, len(y))),
            "tail_rows_unavailable": int(min(h, len(y))),
            "mean": float(valid.mean()),
            "median": float(valid.median()),
            "std": float(valid.std(ddof=1)),
            "skew": float(valid.skew()),
            "excess_kurtosis": float(valid.kurt()),
            "quantiles": {str(k): float(v) for k, v in quantiles.items()},
            "zero_count": int((valid == 0).sum()),
            "extreme_abs_gt_3sd_count": int((abs_y > 3 * valid.std(ddof=1)).sum()),
            "extreme_abs_gt_3sd_fraction": float(
                (abs_y > 3 * valid.std(ddof=1)).mean()
            ),
            "first_valid_observation_label": str(valid.index[0])
            if len(valid)
            else None,
            "last_valid_observation_label": str(valid.index[-1])
            if len(valid)
            else None,
            "autocorrelation": acf,
            "rolling_target_scale": {
                "window_observations": int(rolling_window),
                "nonmissing": int(rolling_scale.notna().sum()),
                "mean": float(rolling_scale.mean())
                if rolling_scale.notna().any()
                else None,
            },
            "overlap": {
                "adjacent_labels_share_increment_intervals": bool(h > 1),
                "shared_increments_for_adjacent_labels": max(0, int(h - 1)),
                "fraction_of_increment_span_shared": max(0.0, (h - 1) / h),
            },
            "past_scale_regimes": {
                "threshold_method": "expanding prior-only terciles of trailing scale; thresholds at t use valid scale observations strictly before t",
                "minimum_prior_scale_observations": int(min_regime_history),
                "unclassified_initial_labels": int(regime_names.isna().sum()),
                "summary": regime_scale,
                "labels": {
                    str(k): (str(v) if pd.notna(v) else None)
                    for k, v in regime_names.items()
                },
            },
            "stationarity_and_drift": {
                "full_history": _stationarity_drift(valid),
                "development_window": _stationarity_drift(dev),
            },
            "claims": "DESCRIPTIVE_ONLY; no predictive performance claim",
            "full_history_scope": "Includes history from the previously inspected diagnostic segment; descriptive only, not evaluation evidence",
            "development_window": {
                "rows_after_feature_warmup_before_inspected_tail": int(
                    max(0, dev_end - feature_warmup_rows)
                ),
                "previously_inspected_tail_rows_excluded": int(
                    min(previously_inspected_tail_rows, len(y))
                ),
                "frozen_split_purge_rows_excluded": int(
                    min(frozen_split_purge_rows, len(y))
                ),
                "observations": int(len(dev)),
                "mean": float(dev.mean()) if len(dev) else None,
                "std": float(dev.std(ddof=1)) if len(dev) > 1 else None,
                "claims": "ADAPTIVE_EXPLORATORY; excludes the previously inspected 504-row diagnostic segment",
            },
        }
    return {
        "schema_version": "1.0.0",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": "NOT VALIDATED / NOT FOR TRADING",
        "observation_labels_are_clocks": False,
        "chronology": "strictly increasing, unique observation labels; elapsed-time/session semantics unknown",
        "horizons": rows,
        "alignment_check": "target at row t uses close[t+h], never close[t+h-1]; final h rows unavailable",
    }
