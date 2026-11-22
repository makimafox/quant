"""Point-in-time-conscious Gold feature generation from cleaned warehouse data.

The builder uses the cleaned source tables, not ``quant_daily_features``.  Its
rows are gold trading dates.  Price and market features describe information
available after that gold session; future labels belong in the training-set
builder, not here.  Cross-market and macro data are delayed conservatively
because the warehouse stores observation dates, not verified publication or
bar-close timestamps.

Run from the repository root with::

    PYTHONPATH=src python -m quant.features.gold

This reads the warehouse and writes ``data/processed/gold_features.csv``.
Use ``--output`` to choose another destination.  The warehouse loaders issue
SELECT queries; only the requested output CSV is written.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# Feature groups are exposed so a training pipeline can run ablations instead
# of assuming every candidate is useful.  All values returned by the builder
# are candidates; none has yet earned a claim of out-of-sample importance.
GOLD_PRICE_FEATURES = (
    "gold_log_return_1",
    "gold_momentum_5",
    "gold_momentum_20",
    "gold_momentum_60",
    "gold_momentum_accel_5v20",
    "gold_ema20_distance",
    "gold_directional_balance_20",
    "gold_path_efficiency_20",
    "gold_rsi_14",
    "gold_drawdown_60",
    "gold_sessions_since_rolling_peak_60",
    "gold_failed_high_breakout_20",
    "gold_ohlc_gap_return",
    "gold_ohlc_log_range",
    "gold_ohlc_close_location",
    "gold_ohlc_upper_wick_fraction",
    "gold_ohlc_lower_wick_fraction",
)

GOLD_RISK_FEATURES = (
    "gold_realized_volatility_5",
    "gold_realized_volatility_20",
    "gold_realized_volatility_60",
    "gold_volatility_ratio_5_60",
    "gold_downside_variance_share_20",
    "gold_atr14_pct",
    "gold_downside_shock_z",
    "gold_return_past_q05",
    "gold_return_past_q95",
    "gold_is_downside_tail_252",
    "gold_is_upside_tail_252",
)

GOLD_CROSS_ASSET_FEATURES = (
    "gold_silver_return_1_lagged",
    "gold_silver_momentum_5_lagged",
    "gold_silver_momentum_20_lagged",
    "gold_silver_relative_momentum_20_lagged",
    "gold_silver_ratio_z252_lagged",
    "gold_silver_return_correlation_60_lagged",
    "gold_silver_return_beta_120_lagged",
    "gold_dxy_return_1_lagged",
    "gold_dxy_momentum_5_lagged",
    "gold_dxy_momentum_20_lagged",
    "gold_sp500_return_1_lagged",
    "gold_sp500_momentum_5_lagged",
    "gold_sp500_momentum_20_lagged",
    "gold_vix_change_1_lagged",
    "gold_vix_change_5_lagged",
    "gold_vix_z252_lagged",
    "gold_gold_minus_sp500_momentum20_lagged",
)

GOLD_MACRO_FEATURES = (
    "gold_real_yield_10y_pct",
    "gold_real_yield_change_1obs_bps",
    "gold_real_yield_change_5obs_bps",
    "gold_real_yield_change_20obs_bps",
    "gold_fed_funds_rate_pct",
    "gold_fed_funds_change_1obs_bps",
    "gold_fed_funds_change_20obs_bps",
    "gold_cpi_level",
    "gold_cpi_mom_pct",
    "gold_cpi_yoy_pct",
    "gold_cpi_yoy_change_3m_pp",
    "gold_approx_real_policy_rate_pp",
)

GOLD_COT_FEATURES = (
    "gold_cot_net_spec_share_of_oi",
    "gold_cot_noncomm_gross_share_of_oi",
    "gold_cot_net_spec_share_change_1w",
    "gold_cot_net_spec_share_change_4w",
    "gold_cot_noncomm_long_share_change_4w",
    "gold_cot_noncomm_short_share_change_4w",
    "gold_cot_open_interest_change_4w_pct",
    "gold_cot_net_spec_share_percentile_156",
    "gold_cot_extreme_long_crowding",
    "gold_cot_extreme_short_crowding",
    "gold_cot_gold_momentum_4w_at_report",
    "gold_cot_position_price_divergence_4w",
)

GOLD_INTERACTION_FEATURES = (
    "gold_usd_real_yield_joint_headwind",
    "gold_usd_real_yield_joint_tailwind",
    "gold_resilience_during_joint_headwind",
    "gold_sp500_down_vix_up_risk_state",
    "gold_cot_crowded_long_yield_rise",
    "gold_cot_crowded_short_yield_fall",
)

GOLD_CORE_FEATURES = GOLD_PRICE_FEATURES + GOLD_RISK_FEATURES
GOLD_EXPERIMENTAL_FEATURES = (
    GOLD_CROSS_ASSET_FEATURES
    + GOLD_MACRO_FEATURES
    + GOLD_COT_FEATURES
    + GOLD_INTERACTION_FEATURES
)
GOLD_FEATURE_COLUMNS = GOLD_CORE_FEATURES + GOLD_EXPERIMENTAL_FEATURES
GOLD_METADATA_COLUMNS = (
    "trade_date",
    "gold_price_status",
    "gold_ohlc_valid",
    "silver_source_obs_date",
    "silver_age_days",
    "dxy_source_obs_date",
    "dxy_age_days",
    "sp500_source_obs_date",
    "sp500_age_days",
    "vix_source_obs_date",
    "vix_age_days",
    "real_yield_source_obs_date",
    "real_yield_age_days",
    "fed_funds_source_obs_date",
    "fed_funds_age_days",
    "cpi_source_obs_date",
    "cpi_age_days",
    "cpi_vintage_status",
    "gold_cot_report_date",
    "gold_cot_available_date",
    "gold_cot_age_days",
    "gold_cot_timing_method",
    "feature_timing_assumption",
)

_SYMBOLS = {
    "gold": "XAUUSD",
    "silver": "XAGUSD",
    "dxy": "DX-Y.NYB",
    "sp500": "^GSPC",
    "vix": "^VIX",
}


def _dates(frame: pd.DataFrame, column: str) -> pd.Series:
    """Convert a warehouse date column to timezone-naive normalized dates."""
    values = pd.to_datetime(frame[column], errors="coerce", utc=True)
    return values.dt.tz_convert(None).dt.normalize()


def _clean_market_rows(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Select usable, unique observations for one symbol."""
    if frame.empty or "symbol" not in frame.columns:
        return pd.DataFrame()
    rows = frame.loc[frame["symbol"].astype(str).eq(symbol)].copy()
    if rows.empty:
        return rows
    required = {"trade_date", "close"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(
            f"market_prices is missing required columns: {sorted(missing)}"
        )
    rows["trade_date"] = _dates(rows, "trade_date")
    rows["close"] = pd.to_numeric(rows["close"], errors="coerce")
    if "price_status" in rows.columns:
        rows = rows.loc[rows["price_status"].astype(str).eq("observed")]
    rows = rows.loc[rows["trade_date"].notna() & rows["close"].gt(0)]
    if rows["trade_date"].duplicated().any():
        raise ValueError(f"market_prices has duplicate dates for {symbol}")
    rows = rows.sort_values("trade_date").reset_index(drop=True)
    rows["price_status"] = "observed"
    return rows


def _asof_attach(
    base: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    feature_columns: Iterable[str],
    source_date_column: str,
    available_date_column: str,
    metadata_prefix: str,
    max_age_days: int,
) -> pd.DataFrame:
    """Backward join only; stale values become null while audit dates remain."""
    feature_columns = list(feature_columns)
    if panel.empty:
        for column in feature_columns:
            base[column] = np.nan
        base[f"{metadata_prefix}_source_obs_date"] = pd.NaT
        base[f"{metadata_prefix}_age_days"] = np.nan
        return base

    left = base[["trade_date"]].copy()
    left["__row_order"] = np.arange(len(left))
    right = panel.copy()
    right[source_date_column] = pd.to_datetime(
        right[source_date_column], errors="coerce"
    )
    right[available_date_column] = pd.to_datetime(
        right[available_date_column], errors="coerce"
    )
    right = right.dropna(subset=[available_date_column]).sort_values(
        available_date_column
    )
    joined = pd.merge_asof(
        left.sort_values("trade_date"),
        right,
        left_on="trade_date",
        right_on=available_date_column,
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("__row_order")
    source_dates = pd.to_datetime(joined[source_date_column], errors="coerce")
    age = (joined["trade_date"] - source_dates).dt.days
    stale = age.isna() | age.gt(max_age_days)
    for column in feature_columns:
        if column not in joined.columns:
            base[column] = np.nan
        else:
            base[column] = joined[column].where(~stale).to_numpy()
    base[f"{metadata_prefix}_source_obs_date"] = source_dates.to_numpy()
    base[f"{metadata_prefix}_age_days"] = age.to_numpy()
    return base


def _lagged_market_panel(
    prices: pd.DataFrame,
    symbol: str,
    prefix: str,
) -> pd.DataFrame:
    """Build native-row market signals, available one calendar day later."""
    rows = _clean_market_rows(prices, symbol)
    if rows.empty:
        return pd.DataFrame()
    close = rows["close"].astype(float)
    log_close = np.log(close)
    panel = pd.DataFrame({"source_obs_date": rows["trade_date"]})
    panel["available_date"] = rows["trade_date"] + pd.Timedelta(days=1)

    if prefix in {"silver", "dxy", "sp500"}:
        panel[f"gold_{prefix}_return_1_lagged"] = log_close.diff(1).to_numpy()
        panel[f"gold_{prefix}_momentum_5_lagged"] = log_close.diff(5).to_numpy()
        panel[f"gold_{prefix}_momentum_20_lagged"] = log_close.diff(20).to_numpy()
    elif prefix == "vix":
        panel["gold_vix_change_1_lagged"] = close.diff(1).to_numpy()
        panel["gold_vix_change_5_lagged"] = close.diff(5).to_numpy()
        mean = close.rolling(252, min_periods=126).mean().shift(1)
        std = close.rolling(252, min_periods=126).std(ddof=0).shift(1)
        panel["gold_vix_z252_lagged"] = (
            (close - mean) / std.replace(0, np.nan)
        ).to_numpy()
    if prefix == "silver":
        panel["silver_close_lagged"] = close.to_numpy()
    return panel


def _macro_rows(frame: pd.DataFrame, series_id: str) -> pd.DataFrame:
    if frame.empty or not {"series_id", "obs_date", "value"}.issubset(frame.columns):
        return pd.DataFrame()
    rows = frame.loc[frame["series_id"].astype(str).eq(series_id)].copy()
    if rows.empty:
        return rows
    rows["obs_date"] = _dates(rows, "obs_date")
    rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
    if "value_status" in rows.columns:
        rows = rows.loc[rows["value_status"].astype(str).eq("observed")]
    rows = rows.dropna(subset=["obs_date", "value"]).sort_values("obs_date")
    if rows["obs_date"].duplicated().any():
        raise ValueError(f"macro_indicators has duplicate dates for {series_id}")
    return rows.reset_index(drop=True)


def _cpi_panel(frame: pd.DataFrame, delay_days: int) -> pd.DataFrame:
    rows = _macro_rows(frame, "CPIAUCSL")
    if rows.empty:
        return pd.DataFrame()
    rows["month"] = rows["obs_date"].dt.to_period("M")
    if rows["month"].duplicated().any():
        raise ValueError("CPIAUCSL has more than one value in a calendar month")
    monthly = rows.set_index("month")["value"].astype(float)
    full_months = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(full_months)
    mom = (monthly / monthly.shift(1) - 1.0) * 100.0
    yoy = (monthly / monthly.shift(12) - 1.0) * 100.0
    panel = pd.DataFrame(
        {
            "month": full_months,
            "gold_cpi_level": monthly.to_numpy(),
            "gold_cpi_mom_pct": mom.to_numpy(),
            "gold_cpi_yoy_pct": yoy.to_numpy(),
            "gold_cpi_yoy_change_3m_pp": (yoy - yoy.shift(3)).to_numpy(),
        }
    )
    # CPI observation dates are month labels, so retain that exact label and
    # wait 45 days before making the month's value available to a gold row.
    obs_dates = panel["month"].dt.to_timestamp()
    panel["source_obs_date"] = obs_dates
    panel["available_date"] = obs_dates + pd.Timedelta(days=delay_days)
    panel = panel.drop(columns="month")
    # Missing months are not release events.  Keeping them in the as-of join
    # would replace a still-usable older CPI reading with a row of nulls.
    return panel.loc[panel["gold_cpi_level"].notna()].reset_index(drop=True)


def _cot_panel(
    cot: pd.DataFrame,
    gold_history: pd.DataFrame,
    *,
    release_delay_days: int,
) -> pd.DataFrame:
    if cot.empty or not {"report_date", "open_interest"}.issubset(cot.columns):
        return pd.DataFrame()
    rows = cot.copy()
    if "commodity" in rows.columns:
        rows = rows.loc[rows["commodity"].astype(str).str.upper().eq("GOLD")]
    rows["report_date"] = _dates(rows, "report_date")
    if rows["report_date"].duplicated().any():
        raise ValueError("cot_positioning has duplicate GOLD report dates")
    numeric_columns = (
        "open_interest",
        "net_speculative_position",
        "noncomm_long",
        "noncomm_short",
        "comm_long",
        "comm_short",
    )
    for column in numeric_columns:
        if column in rows.columns:
            rows[column] = pd.to_numeric(rows[column], errors="coerce")
        else:
            rows[column] = np.nan
    rows = rows.loc[rows["report_date"].notna() & rows["open_interest"].gt(0)]
    rows = rows.sort_values("report_date").reset_index(drop=True)
    oi = rows["open_interest"].astype(float)
    panel = pd.DataFrame(
        {
            "gold_cot_report_date": rows["report_date"],
            "source_obs_date": rows["report_date"],
        }
    )
    panel["gold_cot_net_spec_share_of_oi"] = rows["net_speculative_position"] / oi
    panel["gold_cot_noncomm_gross_share_of_oi"] = (
        rows["noncomm_long"] + rows["noncomm_short"]
    ) / oi
    net_share = panel["gold_cot_net_spec_share_of_oi"]
    panel["gold_cot_net_spec_share_change_1w"] = net_share.diff(1)
    panel["gold_cot_net_spec_share_change_4w"] = net_share.diff(4)
    panel["gold_cot_noncomm_long_share_change_4w"] = (
        rows["noncomm_long"].div(oi).diff(4)
    )
    panel["gold_cot_noncomm_short_share_change_4w"] = (
        rows["noncomm_short"].div(oi).diff(4)
    )
    panel["gold_cot_open_interest_change_4w_pct"] = (
        oi.pct_change(4, fill_method=None) * 100.0
    )
    panel["gold_cot_net_spec_share_percentile_156"] = net_share.rolling(
        156, min_periods=104
    ).apply(lambda values: float(np.mean(values <= values[-1])), raw=True)
    percentile = panel["gold_cot_net_spec_share_percentile_156"]
    panel["gold_cot_extreme_long_crowding"] = (
        ((percentile >= 0.90) & (net_share > 0)).astype(float).where(percentile.notna())
    )
    panel["gold_cot_extreme_short_crowding"] = (
        ((percentile <= 0.10) & (net_share < 0)).astype(float).where(percentile.notna())
    )

    # The report's Tuesday date is not its publication date.  Use an actual
    # publication/availability column if one exists, plus one safety day;
    # otherwise wait seven calendar days after the report date.
    actual_date_column = next(
        (
            name
            for name in ("release_date", "available_date", "publication_date")
            if name in rows.columns
        ),
        None,
    )
    if actual_date_column:
        actual_release = _dates(rows, actual_date_column)
        panel["available_date"] = actual_release + pd.Timedelta(days=1)
        panel["gold_cot_timing_method"] = f"{actual_date_column}_plus_1_day"
    else:
        panel["available_date"] = rows["report_date"] + pd.Timedelta(
            days=release_delay_days
        )
        panel["gold_cot_timing_method"] = (
            f"report_date_plus_{release_delay_days}_days_proxy"
        )
    panel["gold_cot_available_date"] = panel["available_date"]

    if not gold_history.empty:
        gold = (
            gold_history[["trade_date", "gold_momentum_20"]]
            .dropna(subset=["trade_date"])
            .sort_values("trade_date")
        )
        aligned = pd.merge_asof(
            rows[["report_date"]].sort_values("report_date"),
            gold,
            left_on="report_date",
            right_on="trade_date",
            direction="backward",
        )
        panel["gold_cot_gold_momentum_4w_at_report"] = aligned[
            "gold_momentum_20"
        ].to_numpy()
    else:
        panel["gold_cot_gold_momentum_4w_at_report"] = np.nan
    cot_change = panel["gold_cot_net_spec_share_change_4w"]
    gold_momentum = panel["gold_cot_gold_momentum_4w_at_report"]
    panel["gold_cot_position_price_divergence_4w"] = (
        ((cot_change * gold_momentum) < 0)
        .astype(float)
        .where(cot_change.notna() & gold_momentum.notna())
    )
    return panel


def build_gold_features(
    market_prices: pd.DataFrame,
    macro_indicators: pd.DataFrame | None = None,
    cot_positioning: pd.DataFrame | None = None,
    *,
    max_market_age_days: int = 3,
    daily_macro_delay_days: int = 1,
    max_daily_macro_age_days: int = 10,
    cpi_delay_days: int = 45,
    max_cpi_age_days: int = 75,
    cot_release_delay_days: int = 7,
    max_cot_age_days: int = 21,
) -> pd.DataFrame:
    """Create one gold-session row of candidate model inputs per observed bar.

    Args:
        market_prices: Clean ``market_prices`` rows in the warehouse's long form.
        macro_indicators: Clean FRED rows; missing data is allowed.
        cot_positioning: Clean CFTC rows; missing data is allowed.
        max_market_age_days: Expire cross-market observations older than this.
        daily_macro_delay_days: Conservative release delay for daily FRED series.
        max_daily_macro_age_days: Expire old daily-series observations after this.
        cpi_delay_days: Conservative delay for monthly CPI observation labels.
        max_cpi_age_days: Expire old CPI observations after this.
        cot_release_delay_days: Fallback report-date delay when release dates are absent.
        max_cot_age_days: Expire COT observations older than this.

    Returns:
        A chronologically sorted DataFrame with ``trade_date``, candidate
        features, and audit metadata.  It deliberately creates no labels,
        fills no missing feature values, and does not forward-fill stale data.
    """
    if market_prices.empty:
        raise ValueError("market_prices contains no rows")
    macro_indicators = (
        macro_indicators if macro_indicators is not None else pd.DataFrame()
    )
    cot_positioning = cot_positioning if cot_positioning is not None else pd.DataFrame()

    gold = _clean_market_rows(market_prices, _SYMBOLS["gold"])
    if gold.empty:
        raise ValueError("market_prices contains no usable XAUUSD observations")
    base = pd.DataFrame({"trade_date": gold["trade_date"]})
    close = gold["close"].astype(float).reset_index(drop=True)
    log_close = np.log(close)
    returns = log_close.diff()
    base["gold_price_status"] = "observed"
    base["gold_close"] = close

    ohlc_columns = ("open", "high", "low", "close")
    ohlc_present = all(column in gold.columns for column in ohlc_columns)
    if ohlc_present:
        for column in ohlc_columns:
            gold[column] = pd.to_numeric(gold[column], errors="coerce")
        coherent = (
            gold["open"].gt(0)
            & gold["high"].gt(0)
            & gold["low"].gt(0)
            & gold["close"].gt(0)
            & gold["low"].le(gold[["open", "close"]].min(axis=1))
            & gold["high"].ge(gold[["open", "close"]].max(axis=1))
            & gold["high"].ge(gold["low"])
        )
        if "ohlc_valid" in gold.columns:
            raw_valid = gold["ohlc_valid"]
            if pd.api.types.is_bool_dtype(raw_valid):
                declared_valid = raw_valid.fillna(False)
            else:
                declared_valid = (
                    raw_valid.astype(str).str.lower().isin({"true", "1", "t", "yes"})
                )
            coherent &= declared_valid
        ohlc_valid = coherent.reset_index(drop=True)
    else:
        ohlc_valid = pd.Series(False, index=base.index)
    base["gold_ohlc_valid"] = ohlc_valid.to_numpy()

    # Gold price direction, trend shape, and bar structure.
    base["gold_log_return_1"] = returns
    for periods in (5, 20, 60):
        base[f"gold_momentum_{periods}"] = log_close.diff(periods)
    base["gold_momentum_accel_5v20"] = base["gold_momentum_5"] - base[
        "gold_momentum_20"
    ] * (5.0 / 20.0)
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    base["gold_ema20_distance"] = close / ema20 - 1.0
    base["gold_directional_balance_20"] = returns.rolling(
        20, min_periods=15
    ).sum() / returns.abs().rolling(20, min_periods=15).sum().replace(0, np.nan)
    base["gold_path_efficiency_20"] = base[
        "gold_momentum_20"
    ].abs() / returns.abs().rolling(20, min_periods=15).sum().replace(0, np.nan)
    gains = returns.clip(lower=0).rolling(14, min_periods=10).mean()
    losses = (-returns.clip(upper=0)).rolling(14, min_periods=10).mean()
    relative_strength = gains / losses.replace(0, np.nan)
    base["gold_rsi_14"] = 100.0 - (100.0 / (1.0 + relative_strength))
    base.loc[losses.eq(0) & gains.gt(0), "gold_rsi_14"] = 100.0
    roll_peak = close.rolling(60, min_periods=30).max()
    base["gold_drawdown_60"] = close / roll_peak - 1.0
    base["gold_sessions_since_rolling_peak_60"] = close.rolling(
        60, min_periods=30
    ).apply(lambda values: float(len(values) - 1 - np.argmax(values)), raw=True)
    if ohlc_present:
        prior_high20 = gold["high"].shift(1).rolling(20, min_periods=15).max()
        base["gold_failed_high_breakout_20"] = (
            (gold["high"].gt(prior_high20) & gold["close"].le(prior_high20))
            .astype(float)
            .where(prior_high20.notna() & ohlc_valid)
        )
        previous_close = close.shift(1)
        true_range = pd.concat(
            [
                (gold["high"] - gold["low"]).abs(),
                (gold["high"] - previous_close).abs(),
                (gold["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr14 = true_range.rolling(14, min_periods=10).mean()
        base["gold_atr14_pct"] = (atr14 / close).where(ohlc_valid)
        bar_range = (gold["high"] - gold["low"]).replace(0, np.nan)
        base["gold_ohlc_gap_return"] = np.log(gold["open"] / previous_close).where(
            ohlc_valid
        )
        base["gold_ohlc_log_range"] = np.log(gold["high"] / gold["low"]).where(
            ohlc_valid
        )
        base["gold_ohlc_close_location"] = (
            (2 * gold["close"] - gold["high"] - gold["low"]) / bar_range
        ).where(ohlc_valid)
        base["gold_ohlc_upper_wick_fraction"] = (
            (gold["high"] - gold[["open", "close"]].max(axis=1)) / bar_range
        ).where(ohlc_valid)
        base["gold_ohlc_lower_wick_fraction"] = (
            (gold[["open", "close"]].min(axis=1) - gold["low"]) / bar_range
        ).where(ohlc_valid)

    # Return and volatility risk. Tail cutoffs use only earlier observations.
    for window, min_periods in ((5, 5), (20, 15), (60, 45)):
        base[f"gold_realized_volatility_{window}"] = returns.rolling(
            window, min_periods=min_periods
        ).std(ddof=0) * np.sqrt(252)
    base["gold_volatility_ratio_5_60"] = base["gold_realized_volatility_5"] / base[
        "gold_realized_volatility_60"
    ].replace(0, np.nan)
    downside_sq = returns.clip(upper=0).pow(2)
    total_sq = returns.pow(2)
    base["gold_downside_variance_share_20"] = downside_sq.rolling(
        20, min_periods=15
    ).sum() / total_sq.rolling(20, min_periods=15).sum().replace(0, np.nan)
    prior_vol = returns.rolling(60, min_periods=40).std(ddof=0).shift(1)
    base["gold_downside_shock_z"] = (returns / prior_vol.replace(0, np.nan)).clip(
        upper=0
    )
    q05 = returns.shift(1).rolling(252, min_periods=126).quantile(0.05)
    q95 = returns.shift(1).rolling(252, min_periods=126).quantile(0.95)
    base["gold_return_past_q05"] = q05
    base["gold_return_past_q95"] = q95
    base["gold_is_downside_tail_252"] = returns.le(q05).astype(float).where(q05.notna())
    base["gold_is_upside_tail_252"] = returns.ge(q95).astype(float).where(q95.notna())
    # Cross-market features are from the previous available source date.  The
    # one-day delay avoids treating an observation-date label as a bar-close.
    market_specs = (
        ("silver", "silver", GOLD_CROSS_ASSET_FEATURES[:7], max_market_age_days),
        ("dxy", "dxy", GOLD_CROSS_ASSET_FEATURES[7:10], max_market_age_days),
        ("sp500", "sp500", GOLD_CROSS_ASSET_FEATURES[10:13], max_market_age_days),
        ("vix", "vix", GOLD_CROSS_ASSET_FEATURES[13:16], max_market_age_days),
    )
    for prefix, symbol_key, feature_names, max_age in market_specs:
        panel = _lagged_market_panel(market_prices, _SYMBOLS[symbol_key], prefix)
        panel_feature_names = [name for name in feature_names if name in panel.columns]
        base = _asof_attach(
            base,
            panel,
            feature_columns=panel_feature_names,
            source_date_column="source_obs_date",
            available_date_column="available_date",
            metadata_prefix=prefix,
            max_age_days=max_age,
        )
        if prefix == "silver" and "silver_close_lagged" in panel.columns:
            # Keep the lagged close internal to compute relative price value;
            # it is not copied as a raw scale-dependent model input.
            silver_aux = panel[
                ["source_obs_date", "available_date", "silver_close_lagged"]
            ]
            base = _asof_attach(
                base,
                silver_aux,
                feature_columns=["silver_close_lagged"],
                source_date_column="source_obs_date",
                available_date_column="available_date",
                metadata_prefix="silver_close_aux",
                max_age_days=max_market_age_days,
            )
            ratio = close / base["silver_close_lagged"].replace(0, np.nan)
            ratio_log = np.log(ratio)
            ratio_mean = ratio_log.rolling(252, min_periods=126).mean().shift(1)
            ratio_std = ratio_log.rolling(252, min_periods=126).std(ddof=0).shift(1)
            base["gold_silver_ratio_z252_lagged"] = (
                ratio_log - ratio_mean
            ) / ratio_std.replace(0, np.nan)
            base.drop(columns=["silver_close_lagged"], inplace=True)

    silver_return = base["gold_silver_return_1_lagged"]
    silver_obs_date = pd.to_datetime(base["silver_source_obs_date"], errors="coerce")
    # An as-of join can reuse one Friday reading on several gold-session rows.
    # Count a source return once in rolling pair statistics to avoid inflating
    # the sample with repeated values on weekends or source-market holidays.
    new_silver_observation = silver_obs_date.notna() & silver_obs_date.ne(
        silver_obs_date.shift(1)
    )
    paired = pd.concat([returns.rename("gold"), silver_return.rename("silver")], axis=1)
    paired["silver"] = paired["silver"].where(new_silver_observation)
    base["gold_silver_return_correlation_60_lagged"] = (
        paired["gold"].rolling(60, min_periods=45).corr(paired["silver"])
    )
    covariance = paired["gold"].rolling(120, min_periods=90).cov(paired["silver"])
    silver_variance = paired["silver"].rolling(120, min_periods=90).var(ddof=1)
    base["gold_silver_return_beta_120_lagged"] = covariance / silver_variance.replace(
        0, np.nan
    )
    base["gold_silver_relative_momentum_20_lagged"] = (
        base["gold_momentum_20"] - base["gold_silver_momentum_20_lagged"]
    )
    base["gold_gold_minus_sp500_momentum20_lagged"] = (
        base["gold_momentum_20"] - base["gold_sp500_momentum_20_lagged"]
    )

    # Daily macro series have an extra calendar-day delay; CPI stays monthly.
    macro_specs = (
        (
            "DFII10",
            "real_yield",
            (
                "gold_real_yield_10y_pct",
                "gold_real_yield_change_1obs_bps",
                "gold_real_yield_change_5obs_bps",
                "gold_real_yield_change_20obs_bps",
            ),
        ),
        (
            "DFF",
            "fed_funds",
            (
                "gold_fed_funds_rate_pct",
                "gold_fed_funds_change_1obs_bps",
                "gold_fed_funds_change_20obs_bps",
            ),
        ),
    )
    for series_id, prefix, names in macro_specs:
        periods = (0, 1, 5, 20) if series_id == "DFII10" else (0, 1, 20)
        rows = _macro_rows(macro_indicators, series_id)
        if rows.empty:
            panel = pd.DataFrame()
        else:
            panel = pd.DataFrame(
                {
                    "source_obs_date": rows["obs_date"],
                    "available_date": rows["obs_date"]
                    + pd.Timedelta(days=daily_macro_delay_days),
                }
            )
            values = rows["value"].astype(float)
            for name, period in zip(names, periods):
                panel[name] = (
                    values.to_numpy()
                    if period == 0
                    else (values.diff(period) * 100.0).to_numpy()
                )
        base = _asof_attach(
            base,
            panel,
            feature_columns=names,
            source_date_column="source_obs_date",
            available_date_column="available_date",
            metadata_prefix=prefix,
            max_age_days=max_daily_macro_age_days,
        )

    cpi = _cpi_panel(macro_indicators, cpi_delay_days)
    cpi_names = [
        "gold_cpi_level",
        "gold_cpi_mom_pct",
        "gold_cpi_yoy_pct",
        "gold_cpi_yoy_change_3m_pp",
    ]
    base = _asof_attach(
        base,
        cpi,
        feature_columns=cpi_names,
        source_date_column="source_obs_date",
        available_date_column="available_date",
        metadata_prefix="cpi",
        max_age_days=max_cpi_age_days,
    )
    base["gold_approx_real_policy_rate_pp"] = (
        base["gold_fed_funds_rate_pct"] - base["gold_cpi_yoy_pct"]
    )
    base["cpi_vintage_status"] = "latest_vintage_not_first_release"

    # COT positioning is weekly; the report-date proxy is deliberately delayed
    # until the likely weekly publication window has passed.
    cot = _cot_panel(
        cot_positioning,
        pd.DataFrame(
            {
                "trade_date": base["trade_date"],
                "gold_momentum_20": base["gold_momentum_20"],
            }
        ),
        release_delay_days=cot_release_delay_days,
    )
    base = _asof_attach(
        base,
        cot,
        feature_columns=GOLD_COT_FEATURES,
        source_date_column="gold_cot_report_date",
        available_date_column="available_date",
        metadata_prefix="gold_cot",
        max_age_days=max_cot_age_days,
    )
    if not cot.empty:
        cot_audit = cot[
            ["available_date", "gold_cot_available_date", "gold_cot_timing_method"]
        ].copy()
        left = base[["trade_date"]].copy()
        left["__row_order"] = np.arange(len(left))
        audit = pd.merge_asof(
            left.sort_values("trade_date"),
            cot_audit.sort_values("available_date"),
            left_on="trade_date",
            right_on="available_date",
            direction="backward",
        ).sort_values("__row_order")
        base["gold_cot_available_date"] = audit["gold_cot_available_date"].to_numpy()
        base["gold_cot_timing_method"] = audit["gold_cot_timing_method"].to_numpy()
    else:
        base["gold_cot_available_date"] = pd.NaT
        base["gold_cot_timing_method"] = "unavailable"
    base["feature_timing_assumption"] = (
        "gold_features_after_session; cross_market_and_macro_delayed; "
        "cot_release_date_proxied_when_missing"
    )

    # A plain copy defragments the wide frame after staged source joins and
    # avoids repeated-column-insert overhead during conditional features.
    base = base.copy()

    # Conditional states are intentionally explicit candidate inputs: they let
    # a model distinguish joint conditions from a fixed one-factor rule.
    dxy20 = base["gold_dxy_momentum_20_lagged"]
    real_yield20 = base["gold_real_yield_change_20obs_bps"]
    joint_known = dxy20.notna() & real_yield20.notna()
    headwind = dxy20.gt(0) & real_yield20.gt(0)
    tailwind = dxy20.lt(0) & real_yield20.lt(0)
    base["gold_usd_real_yield_joint_headwind"] = headwind.astype(float).where(
        joint_known
    )
    base["gold_usd_real_yield_joint_tailwind"] = tailwind.astype(float).where(
        joint_known
    )
    base["gold_resilience_during_joint_headwind"] = (
        (headwind & base["gold_momentum_20"].gt(0))
        .astype(float)
        .where(joint_known & base["gold_momentum_20"].notna())
    )
    risk_known = (
        base["gold_sp500_momentum_5_lagged"].notna()
        & base["gold_vix_change_5_lagged"].notna()
    )
    base["gold_sp500_down_vix_up_risk_state"] = (
        (
            base["gold_sp500_momentum_5_lagged"].lt(0)
            & base["gold_vix_change_5_lagged"].gt(0)
        )
        .astype(float)
        .where(risk_known)
    )
    cot_percentile = base["gold_cot_net_spec_share_percentile_156"]
    base["gold_cot_crowded_long_yield_rise"] = (
        (cot_percentile.ge(0.90) & real_yield20.gt(0))
        .astype(float)
        .where(cot_percentile.notna() & real_yield20.notna())
    )
    base["gold_cot_crowded_short_yield_fall"] = (
        (cot_percentile.le(0.10) & real_yield20.lt(0))
        .astype(float)
        .where(cot_percentile.notna() & real_yield20.notna())
    )

    # Always return a stable schema so training code can use the same column
    # list even when a source series is absent or its history is too short.
    for column in GOLD_FEATURE_COLUMNS:
        if column not in base.columns:
            base[column] = np.nan
    for column in GOLD_METADATA_COLUMNS:
        if column not in base.columns:
            base[column] = pd.NaT if column.endswith("date") else np.nan
    return (
        base[list(GOLD_METADATA_COLUMNS) + list(GOLD_FEATURE_COLUMNS)]
        .sort_values("trade_date")
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Gold model feature candidates from the warehouse."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/gold_features.csv"),
        help="CSV path to write (default: data/processed/gold_features.csv)",
    )
    parser.add_argument(
        "--start-date",
        help="Keep output rows on/after this date; history is still loaded for warm-up.",
    )
    parser.add_argument("--end-date", help="Keep output rows on/before this date.")
    args = parser.parse_args()

    # Import only for CLI use so the pure DataFrame builder has no database
    # connection side effects and can be used inside a pipeline or notebook.
    from quant.data.warehouse import (
        load_cot_positioning,
        load_macro_indicators,
        load_market_prices,
    )

    print("Loading cleaned market, macro, and GOLD COT source tables...")
    prices = load_market_prices()
    macro = load_macro_indicators()
    cot = load_cot_positioning()
    features = build_gold_features(prices, macro, cot)
    if args.start_date:
        features = features.loc[features["trade_date"] >= pd.Timestamp(args.start_date)]
    if args.end_date:
        features = features.loc[features["trade_date"] <= pd.Timestamp(args.end_date)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    print(
        f"Wrote {len(features):,} rows, {len(GOLD_FEATURE_COLUMNS)} candidate features "
        f"to {args.output}"
    )
    print(
        "Use GOLD_CORE_FEATURES and GOLD_EXPERIMENTAL_FEATURES to select groups; metadata is not model input."
    )


if __name__ == "__main__":
    main()
