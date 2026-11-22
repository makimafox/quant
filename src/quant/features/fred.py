"""Pure feature engineering for conservative FRED macro observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

DAILY_SERIES = ("DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL")


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    rolling = series.rolling(window, min_periods=window)
    return (series - rolling.mean()) / rolling.std().replace(0, np.nan)


def _days_since_last_true(values: pd.Series) -> pd.Series:
    positions = pd.Series(np.arange(len(values)), index=values.index, dtype=float)
    return positions - positions.where(values).ffill()


def _asof_daily(
    observations: pd.DataFrame,
    dates: pd.Series,
    *,
    symbol: str,
    lag_days: int,
) -> pd.DataFrame:
    source = observations.loc[
        observations["series_id"].eq(symbol) & observations["value"].notna(),
        ["obs_date", "value"],
    ].copy()
    source["obs_date"] = pd.to_datetime(source["obs_date"])
    source = source.sort_values("obs_date")
    target = pd.DataFrame({"trade_date": pd.to_datetime(dates).sort_values().unique()})
    target["eligibility_date"] = target["trade_date"] - pd.Timedelta(days=lag_days)
    joined = pd.merge_asof(
        target.sort_values("eligibility_date"),
        source.rename(columns={"obs_date": "source_obs_date", "value": symbol}),
        left_on="eligibility_date",
        right_on="source_obs_date",
        direction="backward",
        allow_exact_matches=True,
    )
    joined[f"{symbol}_source_obs_date"] = joined.pop("source_obs_date")
    joined[f"{symbol}_availability_status"] = "PIT_CONSERVATIVE"
    joined[f"{symbol}_age_days"] = (
        joined["trade_date"] - joined[f"{symbol}_source_obs_date"]
    ).dt.days
    return joined.drop(columns="eligibility_date")


def _asof_monthly(
    observations: pd.DataFrame,
    dates: pd.Series,
    *,
    symbol: str,
    lag_months: int,
) -> pd.DataFrame:
    source = observations.loc[
        observations["series_id"].eq(symbol) & observations["value"].notna(),
        ["obs_date", "value"],
    ].copy()
    source["obs_date"] = pd.to_datetime(source["obs_date"])
    source = source.sort_values("obs_date")
    target = pd.DataFrame({"trade_date": pd.to_datetime(dates).sort_values().unique()})
    target["eligibility_date"] = (
        target["trade_date"].dt.to_period("M") - lag_months
    ).dt.to_timestamp()
    joined = pd.merge_asof(
        target.sort_values("eligibility_date"),
        source.rename(columns={"obs_date": "source_obs_date", "value": symbol}),
        left_on="eligibility_date",
        right_on="source_obs_date",
        direction="backward",
        allow_exact_matches=True,
    )
    joined[f"{symbol}_source_obs_date"] = joined.pop("source_obs_date")
    joined[f"{symbol}_availability_status"] = "PIT_CONSERVATIVE"
    joined[f"{symbol}_age_months"] = (
        joined["trade_date"].dt.to_period("M")
        - joined[f"{symbol}_source_obs_date"].dt.to_period("M")
    ).apply(lambda value: value.n if pd.notna(value) else np.nan)
    return joined.drop(columns="eligibility_date")


def build_fred_macro_features(
    enrichment: pd.DataFrame, dates: pd.Series
) -> pd.DataFrame:
    """Build conservative FRED features for the supplied trading dates."""
    frame = pd.DataFrame({"trade_date": pd.to_datetime(dates).sort_values().unique()})
    for symbol in DAILY_SERIES:
        aligned = _asof_daily(
            enrichment, frame["trade_date"], symbol=symbol, lag_days=1
        )
        frame = frame.merge(aligned, on="trade_date", how="left", validate="one_to_one")
    cpi = _asof_monthly(
        enrichment, frame["trade_date"], symbol="CPIAUCSL", lag_months=2
    )
    frame = frame.merge(cpi, on="trade_date", how="left", validate="one_to_one")

    cpi_history = (
        enrichment.loc[
            enrichment["series_id"].eq("CPIAUCSL") & enrichment["value"].notna(),
            ["obs_date", "value"],
        ]
        .drop_duplicates("obs_date")
        .sort_values("obs_date")
        .rename(columns={"obs_date": "CPIAUCSL_source_obs_date", "value": "CPIAUCSL"})
    )
    cpi_history["CPIAUCSL_source_obs_date"] = pd.to_datetime(
        cpi_history["CPIAUCSL_source_obs_date"]
    )
    cpi_history["cpi_yoy"] = cpi_history["CPIAUCSL"].pct_change(12)
    cpi_history["cpi_mom"] = cpi_history["CPIAUCSL"].pct_change(1)
    frame = frame.drop(columns=["CPIAUCSL"]).merge(
        cpi_history[["CPIAUCSL_source_obs_date", "CPIAUCSL", "cpi_yoy", "cpi_mom"]],
        on="CPIAUCSL_source_obs_date",
        how="left",
        validate="many_to_one",
    )
    frame["yield_curve_breakeven_10y"] = frame["DGS10"] - frame["DFII10"]
    frame["term_policy_spread"] = frame["DGS10"] - frame["DFF"]
    frame["fed_target_mid"] = (frame["DFEDTARU"] + frame["DFEDTARL"]) / 2
    frame["fed_target_width"] = frame["DFEDTARU"] - frame["DFEDTARL"]
    frame["fed_target_gap"] = frame["DFF"] - frame["fed_target_mid"]
    frame["real_policy_rate_ex_post"] = frame["DFF"] - frame["cpi_yoy"] * 100
    frame["real_yield_zscore_720"] = (
        frame["DFII10"] - frame["DFII10"].rolling(720, min_periods=720).mean()
    ) / frame["DFII10"].rolling(720, min_periods=720).std()
    # Macro candidates introduced by PR #8, computed only from present and past data.
    fed_change = frame["DFF"].diff()
    real_change = frame["DFII10"].diff()
    nominal_change = frame["DGS10"].diff()
    breakeven = frame["DGS10"] - frame["DFII10"]
    cpi_yoy_pct = frame["cpi_yoy"] * 100
    frame["fed_rate_acceleration_1"] = fed_change.diff()
    frame["fed_rate_acceleration_5"] = fed_change - fed_change.shift(5)
    frame["fed_rate_percentile_60"] = (
        frame["DFF"]
        .rolling(60, min_periods=60)
        .apply(lambda values: float((values <= values[-1]).mean()), raw=True)
    )
    frame["days_since_rate_change"] = _days_since_last_true(fed_change.ne(0))
    frame["policy_reversal_flag"] = (
        np.sign(fed_change)
        .ne(np.sign(fed_change.shift(1)))
        .astype("float64")
        .where(fed_change.notna() & fed_change.shift(1).notna())
    )
    frame["real_yield_zscore_20"] = _rolling_zscore(frame["DFII10"], 20)
    frame["real_yield_rolling_std_5"] = real_change.rolling(5, min_periods=5).std()
    shock_cutoff = real_change.abs().shift(1).rolling(60, min_periods=20).quantile(0.95)
    frame["real_yield_shock_1"] = (
        (real_change.abs() > shock_cutoff).astype("float64").where(shock_cutoff.notna())
    )
    frame["us10y_change_1"] = nominal_change
    frame["us10y_zscore_20"] = _rolling_zscore(frame["DGS10"], 20)
    frame["us10y_rolling_std_5"] = nominal_change.rolling(5, min_periods=5).std()
    frame["us10y_change_5"] = frame["DGS10"].diff(5)
    frame["us10y_return_5"] = frame["DGS10"].div(frame["DGS10"].shift(5)).sub(1)
    frame["real_yield_zscore_60"] = _rolling_zscore(frame["DFII10"], 60)
    frame["us10y_rolling_std_20"] = nominal_change.rolling(20, min_periods=20).std()
    frame["yield_policy_ratio"] = frame["DGS10"].div(frame["DFF"].replace(0, np.nan))
    frame["term_policy_spread_change_5"] = (frame["DGS10"] - frame["DFF"]).diff(5)
    frame["policy_curve_inversion"] = (
        (frame["DGS10"] < frame["DFF"])
        .astype("float64")
        .where(frame["DGS10"].notna() & frame["DFF"].notna())
    )
    frame["breakeven_10y_change_5"] = breakeven.diff(5)
    frame["cpi_yoy_change"] = frame["cpi_yoy"].diff()
    frame["real_yield_x_cpi"] = frame["DFII10"] * frame["cpi_yoy"]
    frame["fed_policy_regime"] = np.sign(fed_change)
    frame["real_policy_rate"] = frame["DFF"] - cpi_yoy_pct
    frame["real_policy_rate_change_20"] = frame["real_policy_rate"].diff(20)
    frame["us10y_level"] = frame["DGS10"]
    frame["us10y_change_20"] = frame["DGS10"].diff(20)
    real_direction = np.sign(real_change)
    frame["real_yield_duration_20"] = (
        real_direction.groupby(real_direction.ne(real_direction.shift()).cumsum())
        .cumcount()
        .add(1)
        .clip(upper=20)
        .where(real_change.notna())
    )
    frame["real_yield_drawdown"] = (
        frame["DFII10"].div(frame["DFII10"].rolling(20, min_periods=20).max()).sub(1)
    )
    frame["real_yield_regime"] = real_direction
    frame["breakeven_10y"] = breakeven
    frame["breakeven_10y_change_20"] = breakeven.diff(20)
    frame["cpi_mom_annualized"] = 1200 * np.log1p(frame["cpi_mom"])
    frame["cpi_3m_annualized"] = 400 * np.log(
        frame["CPIAUCSL"].div(frame["CPIAUCSL"].shift(3))
    )
    frame["cpi_6m_annualized"] = 200 * np.log(
        frame["CPIAUCSL"].div(frame["CPIAUCSL"].shift(6))
    )
    frame["cpi_trend_slope_6"] = (
        frame["cpi_yoy"]
        .rolling(6, min_periods=6)
        .apply(lambda values: float(np.polyfit(np.arange(6), values, 1)[0]), raw=True)
    )
    frame["cpi_acceleration"] = frame["cpi_yoy"].diff().diff()
    frame["cpi_mom_acceleration"] = frame["cpi_mom"].diff()
    frame["cpi_direction"] = np.sign(frame["cpi_yoy"].diff())
    frame["fed_cpi_gap"] = frame["DFF"] - cpi_yoy_pct
    frame["fed_minus_cpi_change"] = fed_change - cpi_yoy_pct.diff()
    frame["real_policy_rate_zscore"] = _rolling_zscore(frame["real_policy_rate"], 60)
    frame["real_policy_rate_regime"] = np.sign(frame["real_policy_rate"])
    frame["fed_vs_bond_divergence"] = fed_change - nominal_change
    frame["nominal_real_yield_decomposition"] = nominal_change - real_change
    frame["real_share_of_yield_move"] = real_change.div(
        nominal_change.replace(0, np.nan)
    )
    frame["macro_regime_state"] = (
        np.sign(fed_change) * 9
        + np.sign(frame["cpi_yoy"].diff()) * 3
        + np.sign(real_change)
    )
    frame["cpi_observation_age_bucket"] = pd.cut(
        frame["CPIAUCSL_age_months"],
        bins=[-np.inf, 2, 4, 6, np.inf],
        labels=False,
        right=True,
    ).astype("float64")
    for horizon in (1, 5, 20):
        frame[f"nominal_yield_change_{horizon}"] = frame["DGS10"].diff(horizon)
        frame[f"real_yield_change_{horizon}"] = frame["DFII10"].diff(horizon)
        frame[f"policy_rate_change_{horizon}"] = frame["DFF"].diff(horizon)
        frame[f"cpi_momentum_{horizon}"] = frame["cpi_mom"].diff(horizon)
        frame[f"yield_curve_breakeven_change_{horizon}"] = frame[
            "yield_curve_breakeven_10y"
        ].diff(horizon)
    derived_columns = [
        "yield_curve_breakeven_10y",
        "term_policy_spread",
        "fed_target_mid",
        "fed_target_width",
        "fed_target_gap",
        "real_policy_rate_ex_post",
        "real_yield_zscore_720",
        "fed_rate_acceleration_1",
        "fed_rate_acceleration_5",
        "fed_rate_percentile_60",
        "days_since_rate_change",
        "policy_reversal_flag",
        "real_yield_zscore_20",
        "real_yield_rolling_std_5",
        "real_yield_shock_1",
        "us10y_change_1",
        "us10y_zscore_20",
        "us10y_rolling_std_5",
        "us10y_change_5",
        "us10y_return_5",
        "real_yield_zscore_60",
        "us10y_rolling_std_20",
        "yield_policy_ratio",
        "term_policy_spread_change_5",
        "policy_curve_inversion",
        "breakeven_10y_change_5",
        "cpi_yoy_change",
        "real_yield_x_cpi",
        "fed_policy_regime",
        "real_policy_rate",
        "real_policy_rate_change_20",
        "us10y_level",
        "us10y_change_20",
        "real_yield_duration_20",
        "real_yield_drawdown",
        "real_yield_regime",
        "breakeven_10y",
        "breakeven_10y_change_20",
        "cpi_mom_annualized",
        "cpi_3m_annualized",
        "cpi_6m_annualized",
        "cpi_trend_slope_6",
        "cpi_acceleration",
        "cpi_mom_acceleration",
        "cpi_direction",
        "fed_cpi_gap",
        "fed_minus_cpi_change",
        "real_policy_rate_zscore",
        "real_policy_rate_regime",
        "fed_vs_bond_divergence",
        "nominal_real_yield_decomposition",
        "real_share_of_yield_move",
        "macro_regime_state",
        "cpi_observation_age_bucket",
        *[
            f"{prefix}_{horizon}"
            for horizon in (1, 5, 20)
            for prefix in (
                "nominal_yield_change",
                "real_yield_change",
                "policy_rate_change",
                "cpi_momentum",
                "yield_curve_breakeven_change",
            )
        ],
    ]
    source_columns = ["DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL", "CPIAUCSL"]
    frame["warmup_features"] = (
        frame[derived_columns]
        .isna()
        .apply(lambda row: ";".join(row.index[row].tolist()), axis=1)
    )
    frame["warmup_feature_count"] = (
        frame["warmup_features"]
        .str.count(";")
        .add(frame["warmup_features"].str.len().gt(0).astype(int))
    )
    frame["source_missing_feature_count"] = frame[source_columns].isna().sum(axis=1)
    frame["row_status"] = np.select(
        [
            frame["source_missing_feature_count"].gt(0),
            frame["warmup_feature_count"].gt(0),
        ],
        ["SOURCE_MISSING", "WARMUP"],
        default="READY",
    )
    frame.insert(1, "availability_status", "PIT_CONSERVATIVE")
    return frame
