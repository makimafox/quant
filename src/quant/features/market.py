"""Financial-market-condition features (S&P 500, VIX, DXY) for the gold model.

The output is indexed by Gold (XAUUSD) dates. Each context series is computed
on its own native rows first, then backward-as-of aligned with a three-calendar-
day age limit. This carries the last available close-derived feature over
weekends and short market holidays without using a future observation. The
source data does not prove historical bar-completion or first-availability
times, so the matrix is not point-in-time validated.

Selected for a 1-day gold-return model (EDA 2008-2026, Spearman IC vs next-day
gold log return; not walk-forward validated):

- ``dxy_return_1d``            IC +0.038, same sign in all three sub-periods.
- ``gold_dxy_return_spread``   IC -0.039, same sign in all three sub-periods.
- ``vix_zscore_252d``          predicts next-day |return| (size), not direction.
- ``vix_ratio_20d``            IC +0.020, weak but sign-stable.

Gold bars are labeled by the provider's session date while other markets use
their own daily labels. A one-Gold-observation feature lag is applied later in
the modeling matrix; source timestamps still do not establish exact PIT.

Run from the repository root with::

    PYTHONPATH=src python -m quant.features.market

The command reads a read-only warehouse snapshot and writes a CSV feature
matrix to ``reports/figures/market_features_latest.csv``.  Use ``--input`` to
read ``cleaned_market_prices.csv`` instead of the warehouse, ``--output`` to
choose another destination, or ``--no-write`` to print counts only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.features.alignment import bounded_backward_asof


GOLD_SYMBOL = "XAUUSD"
CONTEXT_SYMBOLS = ("^GSPC", "^VIX", "DX-Y.NYB")


def _native_closes(market_prices: pd.DataFrame) -> dict[str, pd.Series]:
    """Observed, valid, positive closes per symbol on that symbol's own dates."""
    required = {"trade_date", "symbol", "close"}
    missing = required.difference(market_prices.columns)
    if missing:
        raise ValueError(
            f"market_prices is missing required columns: {sorted(missing)}"
        )

    data = market_prices.copy()
    data["trade_date"] = pd.to_datetime(data["trade_date"], errors="coerce")
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["trade_date", "symbol", "close"])
    data = data[data["close"] > 0]
    if "price_status" in data.columns:
        data = data[data["price_status"].astype(str).str.lower().eq("observed")]
    if "ohlc_valid" in data.columns:
        data = data[data["ohlc_valid"].astype(str).str.lower().isin(["true", "1"])]
    data = data[data["symbol"].isin({GOLD_SYMBOL, *CONTEXT_SYMBOLS})]
    if data.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("market_prices contains duplicate symbol/trade_date rows")

    closes = {
        symbol: group.set_index("trade_date")["close"].astype(float).sort_index()
        for symbol, group in data.groupby("symbol")
    }
    if GOLD_SYMBOL not in closes:
        raise ValueError("No observed XAUUSD rows are available")
    return closes


def build_market_features(
    market_prices: pd.DataFrame, *, max_age_days: int = 3
) -> pd.DataFrame:
    """Build market-condition features on Gold native dates.

    Args:
        market_prices: Long-form cleaned rows from ``market_prices`` with
            XAUUSD plus ``DX-Y.NYB`` and ``^VIX``.

    Returns:
        A frame with ``trade_date`` and 4 feature columns.  Every value uses
        data up to and including that row's date only.
    """
    closes = _native_closes(market_prices)
    empty = pd.Series(dtype=float)
    gold = closes[GOLD_SYMBOL]
    dxy = closes.get("DX-Y.NYB", empty)
    vix = closes.get("^VIX", empty)
    dates = gold.index

    # Native-row returns: a weekend or holiday gap is one observation, not days.
    gold_return = np.log(gold / gold.shift(1))
    dxy_return = np.log(dxy / dxy.shift(1))

    vix_mean_252 = vix.rolling(252, min_periods=252).mean()
    vix_std_252 = vix.rolling(252, min_periods=252).std()
    vix_mean_20 = vix.rolling(20, min_periods=20).mean()

    features = pd.DataFrame(index=dates)
    features["dxy_return_1d"] = bounded_backward_asof(
        dxy_return, dates, max_age_days=max_age_days
    )
    features["gold_dxy_return_spread"] = gold_return - features["dxy_return_1d"]
    features["vix_zscore_252d"] = (
        bounded_backward_asof(
            (vix - vix_mean_252) / vix_std_252.where(vix_std_252 > 0),
            dates,
            max_age_days=max_age_days,
        )
    )
    features["vix_ratio_20d"] = bounded_backward_asof(
        vix / vix_mean_20.where(vix_mean_20 > 0),
        dates,
        max_age_days=max_age_days,
    )

    out = features.replace([np.inf, -np.inf], np.nan)
    out.insert(0, "trade_date", out.index.date)
    return out.reset_index(drop=True)


def load_warehouse_market_prices() -> tuple[pd.DataFrame, str]:
    """Load source bars from a read-only repeatable-read warehouse snapshot."""
    from sqlalchemy import text

    from quant.data.warehouse import get_engine

    symbols = (GOLD_SYMBOL, *CONTEXT_SYMBOLS)
    symbol_sql = ", ".join("'" + symbol.replace("'", "''") + "'" for symbol in symbols)
    query = text(
        "SELECT trade_date, symbol, close, price_status, ohlc_valid "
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
        "--input",
        type=Path,
        help="Read cleaned_market_prices.csv instead of the warehouse.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "reports" / "figures" / "market_features_latest.csv",
        help="CSV path for the generated market feature matrix.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Build the matrix and print counts without saving the CSV.",
    )
    args = parser.parse_args(argv)

    if args.input:
        market_prices, snapshot_id = pd.read_csv(args.input), f"csv:{args.input.name}"
    else:
        market_prices, snapshot_id = load_warehouse_market_prices()
    features = build_market_features(market_prices)
    if not args.no_write:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(args.output, index=False)
    result: dict[str, Any] = {
        "snapshot_id": snapshot_id,
        "gold_rows": int(len(features)),
        "feature_count": int(features.shape[1] - 1),
        "non_null": {c: int(features[c].notna().sum()) for c in features.columns[1:]},
        "first_trade_date": str(features["trade_date"].min()),
        "last_trade_date": str(features["trade_date"].max()),
        "output": None if args.no_write else str(args.output),
    }
    print(pd.Series(result).to_json(force_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
