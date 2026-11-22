"""Causal feature engineering for the local-file EDA pipeline."""

from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np
import pandas as pd


class FeatureConfig(Protocol):
    input_path: Any
    asset_column: str | None
    asset: str | None
    date_column: str
    value_column: str


SOURCE_AUDIT_COLUMNS = {
    "source": "source_identity_observed",
    "provider_symbol": "provider_symbol_observed",
    "source_exchange": "source_exchange_observed",
    "source_interval": "source_interval_observed",
    "provider_timestamp_raw": "provider_timestamp_observed_raw",
    "source_timestamp_th": "source_timestamp_observed_raw",
    "timestamp_utc": "timestamp_utc_observed_raw",
    "ingested_at": "ingested_at_observed_raw",
}


def build_features(frame: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build features from observations strictly before origin t and a forward label."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    source_audit_columns = [
        column for column in SOURCE_AUDIT_COLUMNS.values() if column in frame
    ]
    result = frame[["timestamp", "close", *source_audit_columns]].copy()
    # An observation label is not a known tradable decision clock. Keep this
    # explicitly missing until source-backed availability is supplied.
    result["decision_time"] = pd.Series(
        pd.NaT, index=result.index, dtype="datetime64[ns, UTC]"
    )
    result["decision_time_status"] = "unknown_source_availability"
    weekday_phase = 2 * np.pi * result["timestamp"].dt.dayofweek / 7
    month_phase = 2 * np.pi * (result["timestamp"].dt.month - 1) / 12
    result["weekday_sin"] = np.sin(weekday_phase)
    result["weekday_cos"] = np.cos(weekday_phase)
    result["month_sin"] = np.sin(month_phase)
    result["month_cos"] = np.cos(month_phase)
    returns = np.log(result["close"] / result["close"].shift(1))
    prior = returns.shift(1)
    for lag in (1, 2, 5, 20):
        result[f"return_lag_{lag}"] = returns.shift(lag)
    for window in (5, 20, 60):
        result[f"momentum_{window}"] = prior.rolling(window, min_periods=window).sum()
        result[f"volatility_{window}"] = prior.rolling(window, min_periods=window).std(
            ddof=1
        )
    prior_close = result["close"].shift(1)
    mean_20 = prior_close.rolling(20, min_periods=20).mean()
    std_20 = prior_close.rolling(20, min_periods=20).std(ddof=1)
    result["mean_reversion_z_20"] = (prior_close - mean_20) / std_20
    peak_20 = prior_close.rolling(20, min_periods=20).max()
    result["drawdown_20"] = prior_close / peak_20 - 1
    result["absolute_return_q95_60"] = (
        prior.abs().rolling(60, min_periods=60).quantile(0.95)
    )

    def lag1_autocorrelation(values: np.ndarray) -> float:
        left, right = values[:-1], values[1:]
        if np.std(left) == 0 or np.std(right) == 0:
            return np.nan
        return float(np.corrcoef(left, right)[0, 1])

    result["return_autocorr_20"] = prior.rolling(20, min_periods=20).apply(
        lag1_autocorrelation, raw=True
    )
    volatility_20 = result["volatility_20"]
    trailing_volatility_q75 = (
        volatility_20.shift(1).rolling(252, min_periods=60).quantile(0.75)
    )
    result["high_volatility_regime"] = (
        (volatility_20 > trailing_volatility_q75)
        .astype(float)
        .where(trailing_volatility_q75.notna())
    )
    result[f"future_log_return_{horizon}"] = np.log(
        result["close"].shift(-horizon) / result["close"]
    )
    result["label_start"] = result["timestamp"].shift(-1)
    result["label_end"] = result["timestamp"].shift(-horizon)
    return result


def add_cross_asset_features(
    features: pd.DataFrame,
    config: FeatureConfig,
    market_data: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Add prior-date, bounded-age market returns; date labels do not prove availability."""
    if not config.asset_column or config.asset is None:
        return features, {}
    raw = (
        pd.read_csv(
            config.input_path,
            usecols=[config.asset_column, config.date_column, config.value_column],
        )
        if market_data is None
        else market_data[
            [config.asset_column, config.date_column, config.value_column]
        ].copy()
    )
    raw["timestamp"] = pd.to_datetime(
        raw[config.date_column], errors="coerce", utc=True
    )
    raw["close"] = pd.to_numeric(raw[config.value_column], errors="coerce")
    raw = raw.dropna(subset=[config.asset_column, "timestamp", "close"])
    raw = raw.loc[raw["close"] > 0]
    raw = raw.sort_values([config.asset_column, "timestamp"])
    additions = features.sort_values("timestamp", kind="stable").copy()
    specs: dict[str, dict[str, Any]] = {}
    for asset, series in raw.groupby(config.asset_column, sort=True):
        if str(asset) == config.asset:
            continue
        returns = np.log(series["close"] / series["close"].shift(1))
        column = "asset_return_" + re.sub(r"[^A-Za-z0-9]+", "_", str(asset)).strip("_")
        right = pd.DataFrame(
            {
                "source_timestamp": series["timestamp"].to_numpy(),
                column: returns.to_numpy(),
            }
        )
        joined = pd.merge_asof(
            additions[["timestamp"]],
            right.dropna(subset=[column]).sort_values("source_timestamp"),
            left_on="timestamp",
            right_on="source_timestamp",
            direction="backward",
            allow_exact_matches=False,
            tolerance=pd.Timedelta(days=3),
        )
        additions[column] = joined[column].to_numpy()
        additions[f"{column}_source_timestamp"] = joined["source_timestamp"].to_numpy()
        specs[column] = {
            "formula": f"latest {asset} log return with source date strictly before origin",
            "input_columns": [f"{asset}.close"],
            "window": "latest prior native return, maximum 3 calendar days old",
            "availability": "source date strictly before gold date label; historical session finalization remains unverified",
            "rationale": "Cross-market return hypothesis motivated by descriptive same-label relationships.",
            "stability_concerns": [
                "calendar/session mismatch",
                "historical availability unverified",
                "fold-to-fold variation",
                "multiple comparisons",
            ],
            "caveat": "Date-label lag is not proof of point-in-time availability or profitability.",
        }
        spread_column = "relative_return_spread_" + re.sub(
            r"[^A-Za-z0-9]+", "_", str(asset)
        ).strip("_")
        additions[spread_column] = additions["return_lag_1"] - additions[column]
        specs[spread_column] = {
            "formula": f"gold return_lag_1 minus latest {asset} log return with source date strictly before gold origin",
            "input_columns": ["XAUUSD.close", f"{asset}.close"],
            "window": "one prior return per asset; cross-asset observation maximum 3 calendar days old",
            "availability": "both source date labels precede gold origin; actual close finalization and cross-market clock remain unverified",
            "rationale": "Lagged relative strength/spread hypothesis between gold and a supported native market series.",
            "stability_concerns": [
                "cross-asset session/calendar mismatch",
                "historical availability unverified",
                "fold-to-fold variation",
                "redundancy with component returns",
                "multiple comparisons",
            ],
            "caveat": "A date-label spread is not an executable spread or proof of predictive value.",
        }
    return additions, specs


def add_bar_field_features(
    features: pd.DataFrame,
    config: FeatureConfig,
    market_data: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, str]]]:
    """Add prior-bar OHLC range and volume candidates when their source fields are valid."""
    raw = pd.read_csv(config.input_path) if market_data is None else market_data.copy()
    if config.asset_column and config.asset is not None:
        raw = raw.loc[raw[config.asset_column].astype(str).eq(config.asset)].copy()
    if config.date_column not in raw:
        return (
            features,
            {},
            [
                {
                    "analysis": "bar_field_features",
                    "reason": "input has no selected-asset date field",
                }
            ],
        )
    raw["timestamp"] = pd.to_datetime(
        raw[config.date_column], errors="coerce", utc=True
    )
    raw = raw.sort_values("timestamp")
    additions = features.copy()
    specs: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []

    if "volume" not in raw:
        skipped.append(
            {
                "analysis": "volume_feature",
                "reason": "input has no selected-asset volume field",
            }
        )
    else:
        raw["volume"] = pd.to_numeric(raw["volume"], errors="coerce")
        status_ok = (
            "volume_status" not in raw or raw["volume_status"].eq("observed").all()
        )
        if raw["volume"].isna().any() or not raw["volume"].gt(0).all() or not status_ok:
            skipped.append(
                {
                    "analysis": "volume_feature",
                    "reason": "volume includes missing, non-positive, or non-observed values",
                }
            )
        else:
            aligned = pd.merge(
                features[["timestamp"]],
                raw[["timestamp", "volume"]],
                on="timestamp",
                how="left",
                validate="one_to_one",
            )
            additions["log_volume_lag_1"] = (
                np.log(aligned["volume"]).shift(1).to_numpy()
            )
            specs["log_volume_lag_1"] = {
                "formula": "log(volume[t-1])",
                "input_columns": ["volume"],
                "window": "one prior native bar",
                "availability": "prior date label only; volume units and historical bar finalization remain unverified",
                "rationale": "Candidate activity proxy where positive observed volume exists.",
                "stability_concerns": [
                    "provider volume semantics",
                    "fold-to-fold variation",
                    "multiple comparisons",
                ],
                "caveat": "Volume is not certified executable liquidity; prediction use remains blocked.",
            }

    if not {"high", "low"}.issubset(raw.columns):
        skipped.append(
            {
                "analysis": "range_volatility_feature",
                "reason": "input has no selected-asset high/low fields",
            }
        )
    else:
        ohlc = raw[["timestamp", "high", "low"]].copy()
        ohlc["high"] = pd.to_numeric(ohlc["high"], errors="coerce")
        ohlc["low"] = pd.to_numeric(ohlc["low"], errors="coerce")
        valid = (
            ohlc["high"].notna()
            & ohlc["low"].notna()
            & np.isfinite(ohlc["high"])
            & np.isfinite(ohlc["low"])
            & ohlc["low"].gt(0)
            & ohlc["high"].ge(ohlc["low"])
        )
        if "ohlc_valid" in raw:
            raw_ohlc_valid = raw["ohlc_valid"]
            if not pd.api.types.is_bool_dtype(raw_ohlc_valid):
                raw_ohlc_valid = (
                    raw_ohlc_valid.astype(str)
                    .str.strip()
                    .str.lower()
                    .isin({"true", "1"})
                )
            valid &= raw_ohlc_valid.fillna(False).to_numpy()
        if not valid.any():
            skipped.append(
                {
                    "analysis": "range_volatility_feature",
                    "reason": "no valid positive high/low observations",
                }
            )
        else:
            ohlc["log_high_low"] = np.log(ohlc["high"] / ohlc["low"]).where(valid)
            aligned = pd.merge(
                features[["timestamp"]],
                ohlc[["timestamp", "log_high_low"]],
                on="timestamp",
                how="left",
                validate="one_to_one",
            )
            prior_range_square = aligned["log_high_low"].pow(2).shift(1)
            additions["parkinson_volatility_20"] = np.sqrt(
                prior_range_square.rolling(20, min_periods=20).mean() / (4 * np.log(2))
            ).to_numpy()
            specs["parkinson_volatility_20"] = {
                "formula": "sqrt(mean(log(high[t-k]/low[t-k])^2, k=1..20) / (4*log(2)))",
                "input_columns": ["high", "low"],
                "window": "20 prior native OHLC bars; per-bar Parkinson volatility, not annualized",
                "availability": "uses only high/low values from 20 prior date-label rows; source bar completion and available_at remain unverified",
                "rationale": "Range-based volatility uses intrabar high-low information and complements close-to-close return volatility.",
                "stability_concerns": [
                    "sensitive to bad or session-misaligned OHLC ranges",
                    "estimator omits drift and may be biased under jumps",
                    "fold-to-fold variation",
                    "multiple comparisons",
                ],
                "caveat": "Exploratory candidate only; OHLC provenance and bar finalization remain unauthenticated, so predictive eligibility stays blocked.",
            }
    return additions, specs, skipped
