"""Silver feature engineering from the cleaned market-price warehouse.

The output is a descriptive feature matrix indexed by the Silver native trading
dates.  It contains no future-return target and makes no predictive claim.
Cross-market daily context uses backward-as-of alignment, carrying the last
observation for at most three calendar days. No future values are used. The
warehouse does not prove historical bar-completion or first-availability
times, so the matrix is not point-in-time validated.

Run from the repository root with::

    PYTHONPATH=src python -m quant.features.silver

The command reads a repeatable-read, read-only warehouse snapshot and writes a
CSV feature matrix to ``reports/figures/silver_features_latest.csv``.  Use
``--output`` to choose another destination, or ``--no-write`` to inspect the
row and feature counts without saving a file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.features.alignment import bounded_backward_asof


SILVER_SYMBOL = "XAGUSD"
GOLD_SYMBOL = "XAUUSD"
CONTEXT_SYMBOLS = ("^GSPC", "^VIX", "DX-Y.NYB")


def _rolling_mad(values: np.ndarray) -> float:
    """Return the median absolute deviation for one finite window."""
    clean = values[np.isfinite(values)]
    if not len(clean):
        return float("nan")
    center = np.median(clean)
    return float(np.median(np.abs(clean - center)))


def _robust_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    """Compare today's value with a median/MAD calculated only from the past."""
    past = series.shift(1)
    center = past.rolling(window, min_periods=max(30, window // 2)).median()
    mad = past.rolling(window, min_periods=max(30, window // 2)).apply(
        _rolling_mad, raw=True
    )
    scale = 1.4826 * mad
    return (series - center) / scale.where(scale > 0)


def _rolling_realized_volatility(returns: pd.Series, window: int) -> pd.Series:
    """Square root of summed squared native-row log returns."""
    return np.sqrt(returns.pow(2).rolling(window, min_periods=window).sum())


def _rolling_beta(
    response: pd.Series,
    factor: pd.Series,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    min_periods = min_periods or max(15, int(window * 0.75))
    covariance = response.rolling(window, min_periods=min_periods).cov(factor)
    variance = factor.rolling(window, min_periods=min_periods).var()
    return covariance / variance.where(variance > 0)


def _conditional_rolling_correlation(
    silver_returns: pd.Series,
    gold_returns: pd.Series,
    condition: pd.Series,
    window: int = 60,
    min_observations: int = 12,
) -> pd.Series:
    """Correlation inside one market regime over the trailing XAG row window."""
    values = np.full(len(silver_returns), np.nan, dtype=float)
    for end in range(len(silver_returns)):
        start = max(0, end - window + 1)
        x = silver_returns.iloc[start : end + 1]
        y = gold_returns.iloc[start : end + 1]
        mask = condition.iloc[start : end + 1].fillna(False).astype(bool)
        pair = pd.concat([x, y, mask.rename("condition")], axis=1).dropna(
            subset=[x.name, y.name]
        )
        pair = pair[pair["condition"]]
        if len(pair) >= min_observations:
            corr = pair[x.name].corr(pair[y.name])
            if pd.notna(corr):
                values[end] = float(corr)
    return pd.Series(values, index=silver_returns.index)


def _prepare_prices(
    market_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    required = {"trade_date", "symbol", "close"}
    missing = required.difference(market_prices.columns)
    if missing:
        raise ValueError(
            f"market_prices is missing required columns: {sorted(missing)}"
        )

    data = market_prices.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    data = data.dropna(subset=["trade_date", "symbol", "close"])
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["close"])
    data = data[data["close"] > 0]
    if "price_status" in data.columns:
        data = data[data["price_status"].astype(str).str.lower().eq("observed")]
    if "ohlc_valid" in data.columns:
        data = data[data["ohlc_valid"].fillna(False).astype(bool)]

    symbols_needed = {SILVER_SYMBOL, GOLD_SYMBOL, *CONTEXT_SYMBOLS}
    data = data[data["symbol"].isin(symbols_needed)].copy()
    if data.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("market_prices contains duplicate symbol/trade_date rows")
    data = data.sort_values(["symbol", "trade_date"])

    panels: dict[str, pd.DataFrame] = {}
    returns: dict[str, pd.Series] = {}
    for symbol, group in data.groupby("symbol", sort=False):
        group = group.set_index("trade_date").sort_index()
        panels[symbol] = group
        returns[symbol] = np.log(group["close"] / group["close"].shift(1)).rename(
            symbol
        )

    if SILVER_SYMBOL not in panels:
        raise ValueError("No observed XAGUSD rows are available")
    return panels[SILVER_SYMBOL], returns


def _consecutive_true(mask: pd.Series) -> pd.Series:
    """Count consecutive true observations, resetting after gaps or false values."""
    counts = np.zeros(len(mask), dtype=float)
    current = 0
    for i, value in enumerate(mask.to_numpy()):
        if pd.isna(value):
            current = 0
            continue
        if bool(value):
            current += 1
        else:
            current = 0
        counts[i] = current
    return pd.Series(counts, index=mask.index)


def build_silver_features(
    market_prices: pd.DataFrame, *, max_age_days: int = 3
) -> pd.DataFrame:
    """Build Silver features from cleaned OHLC rows.

    ``market_prices`` should contain XAGUSD plus any available XAUUSD, S&P 500,
    VIX, and DXY rows. Cross-instrument features use a backward-as-of source
    observation within ``max_age_days`` and remain null when the
    pair/window is insufficient. No target or forward-looking value is created.

    Args:
        market_prices: Long-form cleaned rows from ``market_prices``.

        Returns:
        A frame with ``trade_date`` and 38 Silver feature columns.
    """
    silver, returns_by_symbol = _prepare_prices(market_prices)
    dates = silver.index
    xag_close = silver["close"].astype(float)
    xag_returns = returns_by_symbol[SILVER_SYMBOL].reindex(dates)
    features = pd.DataFrame(index=dates)

    # Basic own-series movement is retained as a baseline for richer features.
    features["silver_log_return_1d"] = xag_returns
    for window in (5, 20, 60):
        features[f"silver_momentum_{window}d"] = np.log(
            xag_close / xag_close.shift(window)
        )

    gold_returns = bounded_backward_asof(
        returns_by_symbol.get(GOLD_SYMBOL, pd.Series(dtype=float)),
        dates,
        max_age_days=max_age_days,
    )
    gold_panel = None
    # The cleaned panel contains validated rows; stale prior closes expire.
    gold_rows = market_prices.loc[market_prices["symbol"].eq(GOLD_SYMBOL)].copy()
    if not gold_rows.empty:
        gold_rows["trade_date"] = pd.to_datetime(
            gold_rows["trade_date"], errors="coerce"
        )
        if "price_status" in gold_rows:
            gold_rows = gold_rows[
                gold_rows["price_status"].astype(str).str.lower().eq("observed")
            ]
        if "ohlc_valid" in gold_rows:
            gold_rows = gold_rows[gold_rows["ohlc_valid"].fillna(False).astype(bool)]
        gold_rows["close"] = pd.to_numeric(gold_rows["close"], errors="coerce")
        gold_rows = gold_rows.dropna(subset=["close"])
        gold_rows = gold_rows[gold_rows["close"] > 0]
        gold_panel = gold_rows.set_index("trade_date").sort_index()
    gold_close = (
        bounded_backward_asof(
            gold_panel["close"].astype(float), dates, max_age_days=max_age_days
        )
        if gold_panel is not None
        else pd.Series(np.nan, index=dates, dtype=float)
    )
    paired = pd.concat(
        [xag_returns.rename("silver"), gold_returns.rename("gold")], axis=1
    )

    # Relative strength and ratio regime: silver's move compared with gold.
    ratio_log = np.log(xag_close / gold_close.where(gold_close > 0))
    for window in (5, 20):
        silver_sum = paired["silver"].rolling(window, min_periods=window).sum()
        gold_sum = paired["gold"].rolling(window, min_periods=window).sum()
        features[f"silver_relative_strength_vs_gold_{window}d"] = silver_sum - gold_sum
    ratio_mean = ratio_log.rolling(252, min_periods=126).mean()
    ratio_std = ratio_log.rolling(252, min_periods=126).std()
    features["silver_gold_ratio_zscore_252d"] = (
        ratio_log - ratio_mean
    ) / ratio_std.where(ratio_std > 0)

    # Rolling co-movement and exposure; these describe a changing relationship.
    for window in (20, 60, 120):
        min_periods = max(15, int(window * 0.75))
        features[f"silver_gold_correlation_{window}d"] = (
            paired["silver"]
            .rolling(window, min_periods=min_periods)
            .corr(paired["gold"])
        )
        features[f"silver_gold_beta_{window}d"] = _rolling_beta(
            paired["silver"], paired["gold"], window, min_periods
        )
    features["silver_gold_beta_fast_slow_gap_20d_60d"] = (
        features["silver_gold_beta_20d"] - features["silver_gold_beta_60d"]
    )

    # Residual return asks how Silver moved after accounting for its prior Gold
    # sensitivity.  The beta is shifted so today's Gold return cannot set it.
    prior_beta = features["silver_gold_beta_60d"].shift(1)
    gold_neutral = paired["silver"] - prior_beta * paired["gold"]
    features["silver_gold_neutral_return_1d"] = gold_neutral
    features["silver_gold_neutral_shock_robust_z_60d"] = _robust_zscore(
        gold_neutral, 60
    )

    # Frequency and persistence of Silver/Gold direction disagreement.
    valid_pair = paired["silver"].notna() & paired["gold"].notna()
    divergence = valid_pair & (np.sign(paired["silver"]) != np.sign(paired["gold"]))
    divergence = divergence.where(valid_pair)
    features["silver_gold_divergence_share_20d"] = (
        divergence.astype(float).rolling(20, min_periods=15).mean()
    )
    features["silver_gold_divergence_streak_days"] = _consecutive_true(divergence)

    # Silver risk is asymmetric and often larger than Gold's; keep both pieces.
    rv20 = _rolling_realized_volatility(xag_returns, 20)
    rv60 = _rolling_realized_volatility(xag_returns, 60)
    features["silver_realized_volatility_20d"] = rv20
    features["silver_realized_volatility_60d"] = rv60
    features["silver_volatility_state_20d_60d"] = rv20 / rv60.where(rv60 > 0)
    gold_rv20 = _rolling_realized_volatility(paired["gold"], 20)
    features["silver_to_gold_relative_volatility_20d"] = rv20 / gold_rv20.where(
        gold_rv20 > 0
    )

    def downside_upside_ratio(window: np.ndarray) -> float:
        down = window[window < 0]
        up = window[window > 0]
        if len(down) < 5 or len(up) < 5:
            return float("nan")
        up_var = float(np.sum(up * up))
        return (
            float(np.sqrt(np.sum(down * down) / up_var)) if up_var > 0 else float("nan")
        )

    features["silver_downside_to_upside_risk_60d"] = xag_returns.rolling(
        60, min_periods=45
    ).apply(downside_upside_ratio, raw=True)
    features["silver_return_shock_robust_z_60d"] = _robust_zscore(xag_returns, 60)

    # Daily candle and range context.  These are close-of-row descriptors.
    if {"open", "high", "low"}.issubset(silver.columns):
        open_price = pd.to_numeric(silver["open"], errors="coerce").astype(float)
        high = pd.to_numeric(silver["high"], errors="coerce").astype(float)
        low = pd.to_numeric(silver["low"], errors="coerce").astype(float)
        prev_close = xag_close.shift(1)
        gap = np.log(open_price / prev_close.where(prev_close > 0))
        intraday_body = np.log(xag_close / open_price.where(open_price > 0))
        range_log = np.log(high / low.where(low > 0))
        candle_span = (high - low).where((high - low) > 0)
        features["silver_open_gap_1d"] = gap
        features["silver_close_location_value_1d"] = (
            2 * xag_close - high - low
        ) / candle_span
        features["silver_gap_reversal_strength_1d"] = -np.sign(gap) * intraday_body
        prior_range_median = range_log.shift(1).rolling(60, min_periods=30).median()
        features["silver_intraday_range_shock_vs_60d"] = (
            range_log / prior_range_median.where(prior_range_median > 0)
        )
    else:
        for name in (
            "silver_open_gap_1d",
            "silver_close_location_value_1d",
            "silver_gap_reversal_strength_1d",
            "silver_intraday_range_shock_vs_60d",
        ):
            features[name] = np.nan

    # Daily context uses bounded backward-as-of; macro/COT alignment is separate.
    context_returns: dict[str, pd.Series] = {}
    for symbol, label in (("^GSPC", "sp500"), ("^VIX", "vix"), ("DX-Y.NYB", "dxy")):
        factor = bounded_backward_asof(
            returns_by_symbol.get(symbol, pd.Series(dtype=float)),
            dates,
            max_age_days=max_age_days,
        )
        context_returns[label] = factor
        features[f"silver_{label}_correlation_60d"] = xag_returns.rolling(
            60, min_periods=45
        ).corr(factor)
        features[f"silver_{label}_beta_60d"] = _rolling_beta(
            xag_returns, factor, 60, min_periods=45
        )

    # Conditional correlations expose whether Silver/Gold linkage changes in
    # the same-day risk regimes observed in the cleaned daily market series.
    for label, condition in (
        ("sp500_down", context_returns["sp500"] < 0),
        ("sp500_up", context_returns["sp500"] > 0),
        ("dxy_up", context_returns["dxy"] > 0),
        ("vix_up", context_returns["vix"] > 0),
    ):
        features[f"silver_gold_correlation_when_{label}_60d"] = (
            _conditional_rolling_correlation(
                paired["silver"], paired["gold"], condition, window=60
            )
        )

    out = features.replace([np.inf, -np.inf], np.nan).copy()
    out.insert(0, "trade_date", out.index.date)
    return out.reset_index(drop=True)


def load_warehouse_market_prices() -> tuple[pd.DataFrame, str]:
    """Load source bars from a read-only repeatable-read warehouse snapshot."""
    from sqlalchemy import text

    from quant.data.warehouse import get_engine

    symbols = (SILVER_SYMBOL, GOLD_SYMBOL, *CONTEXT_SYMBOLS)
    symbol_sql = ", ".join("'" + symbol.replace("'", "''") + "'" for symbol in symbols)
    query = text(
        "SELECT trade_date, symbol, open, high, low, close, price_status, "
        "ohlc_valid, volume, volume_status, source "
        f"FROM market_prices WHERE symbol IN ({symbol_sql}) "
        "ORDER BY symbol, trade_date"
    )
    engine = get_engine()
    with engine.connect() as base_connection:
        connection = base_connection.execution_options(
            isolation_level="REPEATABLE READ"
        )
        transaction = connection.begin()
        try:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            snapshot_id = str(
                connection.execute(
                    text("SELECT txid_current_snapshot()::text")
                ).scalar()
            )
            rows = connection.execute(query).mappings().all()
            transaction.commit()
        except Exception:
            transaction.rollback()
            raise
    return pd.DataFrame(rows), snapshot_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "reports" / "figures" / "silver_features_latest.csv",
        help="CSV path for the generated Silver feature matrix.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Build the matrix and print counts without saving the CSV.",
    )
    args = parser.parse_args(argv)

    market_prices, snapshot_id = load_warehouse_market_prices()
    features = build_silver_features(market_prices)
    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(args.output, index=False)
    result: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "silver_rows": int(len(features)),
        "feature_count": int(features.shape[1] - 1),
        "first_trade_date": str(features["trade_date"].min()),
        "last_trade_date": str(features["trade_date"].max()),
        "output": None if args.no_write else str(args.output),
    }
    print(pd.Series(result).to_json(force_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
