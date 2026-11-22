"""Read-only descriptive capability audit for the Phase 20 research reset.

Loads aggregate warehouse inventories and the frozen development XAUUSD window
inside a PostgreSQL REPEATABLE READ, READ ONLY transaction. Only aggregate JSON
and figures are written; market rows and per-origin targets remain in memory.
No model fitting or feature selection occurs here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.phase15_1_synthetic import _sha256
from quant.eda.target_research import build_targets
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF

CUTOFF = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
START = pd.Timestamp("2016-11-06", tz="UTC")
XAU_COLUMNS = [
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "ohlc_valid",
    "source",
    "provider_symbol",
    "source_interval",
]


def _summary(values: Any) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n_finite": 0, "n_nonfinite": int(np.asarray(values).size)}
    q = np.quantile(x, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
    order = np.sort(np.abs(x))
    top5_n = max(1, int(np.ceil(len(x) * 0.05)))
    total_abs = float(order.sum())
    return {
        "n_finite": int(len(x)),
        "n_nonfinite": int(np.asarray(values).size - len(x)),
        "mean": float(x.mean()),
        "std_ddof1": float(x.std(ddof=1)) if len(x) > 1 else None,
        "skew": float(pd.Series(x).skew()) if len(x) > 2 else None,
        "excess_kurtosis": float(pd.Series(x).kurt()) if len(x) > 3 else None,
        "quantiles": {
            k: float(v)
            for k, v in zip(
                ("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"), q
            )
        },
        "positive_fraction": float(np.mean(x > 0)),
        "zero_count": int(np.sum(x == 0)),
        "absolute_top_5pct_share": float(order[-top5_n:].sum() / total_abs)
        if total_abs
        else 0.0,
    }


def _market_query(conn) -> tuple[list[dict], list[dict]]:
    rows = (
        conn.execute(
            text("""
        SELECT symbol, source, COALESCE(source_interval, 'not_supplied') AS source_interval,
               COUNT(*) AS n, MIN(trade_date) AS date_start, MAX(trade_date) AS date_end,
               COUNT(DISTINCT trade_date) AS distinct_dates,
               COUNT(*) FILTER (WHERE open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL) AS null_ohlc,
               COUNT(*) FILTER (WHERE ohlc_valid IS DISTINCT FROM TRUE) AS invalid_flag,
               COUNT(*) FILTER (WHERE open <= 0 OR high <= 0 OR low <= 0 OR close <= 0) AS nonpositive,
               COUNT(*) FILTER (WHERE low > LEAST(open, close) OR high < GREATEST(open, close)) AS incoherent
        FROM market_prices GROUP BY symbol, source, COALESCE(source_interval, 'not_supplied')
        ORDER BY symbol, source, source_interval
    """)
        )
        .mappings()
        .all()
    )
    lineage = [dict(r) for r in rows]
    yearly_rows = (
        conn.execute(
            text("""
        SELECT symbol, source, EXTRACT(YEAR FROM trade_date)::int AS year, COUNT(*) AS n
        FROM market_prices GROUP BY symbol, source, EXTRACT(YEAR FROM trade_date)
        ORDER BY symbol, source, year
    """)
        )
        .mappings()
        .all()
    )
    yearly = [dict(r) for r in yearly_rows]
    return lineage, yearly


def _macro_query(conn) -> list[dict]:
    rows = (
        conn.execute(
            text("""
        SELECT series_id, source, COUNT(*) AS n, MIN(obs_date) AS date_start,
               MAX(obs_date) AS date_end,
               COUNT(*) FILTER (WHERE value IS NULL) AS null_values
        FROM macro_indicators GROUP BY series_id, source ORDER BY series_id, source
    """)
        )
        .mappings()
        .all()
    )
    return [dict(r) for r in rows]


def _cot_query(conn) -> list[dict]:
    rows = (
        conn.execute(
            text("""
        SELECT commodity, source, COUNT(*) AS n, MIN(report_date) AS date_start,
               MAX(report_date) AS date_end,
               COUNT(*) FILTER (WHERE open_interest IS NULL OR net_speculative_position IS NULL) AS null_core
        FROM cot_positioning GROUP BY commodity, source ORDER BY commodity, source
    """)
        )
        .mappings()
        .all()
    )
    return [dict(r) for r in rows]


def _features_query(conn) -> list[dict]:
    rows = (
        conn.execute(
            text("""
        SELECT COUNT(*) AS n, MIN(trade_date) AS date_start, MAX(trade_date) AS date_end,
               COUNT(*) FILTER (WHERE gold_close IS NULL) AS null_gold_close,
               COUNT(*) FILTER (WHERE gold_ohlc_valid IS DISTINCT FROM TRUE) AS invalid_gold_ohlc
        FROM quant_daily_features
    """)
        )
        .mappings()
        .all()
    )
    return [dict(r) for r in rows]


def _intersection_query(conn) -> list[dict]:
    """Calendar-date overlap counts only; these do not establish availability."""
    rows = (
        conn.execute(
            text("""
        WITH xau_dates AS (
            SELECT DISTINCT trade_date FROM market_prices
            WHERE symbol='XAUUSD' AND trade_date >= :start AND trade_date < :cutoff
        ), observations AS (
            SELECT 'market:' || symbol AS series_key, trade_date AS obs_date
            FROM market_prices WHERE symbol <> 'XAUUSD' AND trade_date >= :start AND trade_date < :cutoff
            UNION ALL
            SELECT 'macro:' || series_id AS series_key, obs_date FROM macro_indicators
            WHERE obs_date >= :start AND obs_date < :cutoff
            UNION ALL
            SELECT 'cot:' || commodity AS series_key, report_date AS obs_date FROM cot_positioning
            WHERE report_date >= :start AND report_date < :cutoff
        )
        SELECT series_key, COUNT(*) AS n_observations,
               COUNT(*) FILTER (WHERE obs_date IN (SELECT trade_date FROM xau_dates)) AS same_calendar_date_as_xau
        FROM observations GROUP BY series_key ORDER BY series_key
    """),
            {"start": START.date(), "cutoff": CUTOFF.date()},
        )
        .mappings()
        .all()
    )
    return [dict(r) for r in rows]


def _calendar_gap_histogram(dates: pd.DatetimeIndex) -> dict[str, int]:
    day_gaps = dates.to_series().diff().dt.days.dropna().astype(int)
    return {
        str(int(k)): int(v) for k, v in day_gaps.value_counts().sort_index().items()
    }


def _load_xau(conn) -> tuple[pd.DataFrame, str]:
    frame = pd.read_sql(
        text("""
        SELECT trade_date, symbol, open, high, low, close, ohlc_valid,
               source, provider_symbol, source_interval
        FROM market_prices
        WHERE symbol = 'XAUUSD' AND trade_date >= :start AND trade_date < :cutoff
        ORDER BY trade_date ASC
    """),
        conn,
        params={"start": START.date(), "cutoff": CUTOFF.date()},
    )
    if frame.empty or frame.symbol.astype(str).ne("XAUUSD").any():
        raise ValueError(
            "frozen XAUUSD study window is empty or contains another symbol"
        )
    frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise", utc=True)
    if (
        frame.trade_date.duplicated().any()
        or not frame.trade_date.is_monotonic_increasing
    ):
        raise ValueError("duplicate or nonchronological XAUUSD dates")
    if set(frame.source.dropna().astype(str).str.lower()) != {"tradingview"}:
        raise ValueError("XAUUSD source labels changed")
    if set(frame.provider_symbol.dropna().astype(str)) != {"OANDA:XAUUSD"}:
        raise ValueError("XAUUSD provider symbol changed")
    if set(frame.source_interval.dropna().astype(str)) != {"1d"}:
        raise ValueError("XAUUSD source interval changed")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    x = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    coherent = (frame.low.to_numpy() <= np.minimum(frame.open, frame.close)) & (
        frame.high.to_numpy() >= np.maximum(frame.open, frame.close)
    )
    if (
        not np.isfinite(x).all()
        or (x <= 0).any()
        or not coherent.all()
        or not frame.ohlc_valid.fillna(False).all()
    ):
        raise ValueError("invalid OHLC in frozen XAUUSD window")
    canonical = frame[XAU_COLUMNS].copy()
    canonical["trade_date"] = canonical.trade_date.dt.strftime("%Y-%m-%d")
    digest = _sha256(
        canonical.to_csv(
            index=False, lineterminator="\n", float_format="%.17g"
        ).encode()
    )
    return frame, digest


def _targets(frame: pd.DataFrame, expected_snapshot_hash: str) -> dict[str, Any]:
    dates = pd.DatetimeIndex(frame.trade_date)
    close = pd.Series(frame.close.to_numpy(dtype=float), index=dates)
    target_frame = build_targets(close, (1, 5, 20))
    returns = np.r_[np.nan, np.diff(np.log(close.to_numpy()))]
    result: dict[str, Any] = {
        "snapshot_sha256": expected_snapshot_hash,
        "source_rows": int(len(frame)),
        "date_start": dates.min().date().isoformat(),
        "date_end": dates.max().date().isoformat(),
        "adaptive_reuse": True,
        "holdout_status": "NO_SEALED_PROTECTED_HOLDOUT_DOCUMENTED; all analyzed history is adaptive development",
        "target_definition": "sum of squared close-to-close log returns from t+1 through t+h; no annualization",
        "forecast_origin_assumption": "after the labeled daily close; source completion/availability is unauthenticated",
        "daily_log_return_descriptives": _summary(returns),
        "daily_return_squared_lag1_autocorrelation": float(
            pd.Series(np.square(returns)).autocorr(lag=1)
        ),
        "horizons": {},
    }
    for h in (1, 5, 20):
        rv = np.square(
            target_frame[f"forward_realized_volatility_h{h}"].to_numpy(dtype=float)
        )
        ends = pd.to_datetime(target_frame[f"label_end_h{h}"], utc=True)
        origins = dates
        eligible = (origins < CUTOFF) & (ends < CUTOFF) & np.isfinite(rv)
        vals = rv[eligible]
        # Nonoverlapping count is a conservative geometry descriptor, not an ESS estimate.
        n = int(eligible.sum())
        result["horizons"][str(h)] = {
            "horizon_observations": h,
            "available_labels_with_end_before_cutoff": n,
            "minimum_nonoverlap_origin_count_floor_n_over_h": n // h,
            "effective_sample_size": "not estimated; labels overlap and remain serially dependent",
            "label_end_rule": "label_end < 2024-11-20 exclusive cutoff",
            "positivity": bool(np.all(vals > 0)) if n else None,
            "zero_labels": int(np.sum(vals == 0)),
            "distribution": _summary(vals),
            "fraction_of_target_sum_in_largest_1pct": float(
                np.sort(vals)[-max(1, int(np.ceil(n * 0.01))) :].sum() / vals.sum()
            )
            if n and vals.sum()
            else None,
        }
    # Calendar-year summaries only; no unregistered break tests or subgroup claims.
    years = []
    ret_frame = pd.DataFrame({"year": dates.year, "return": returns})
    for year, group in ret_frame.groupby("year", sort=True):
        vals = group["return"].dropna().to_numpy()
        years.append(
            {
                "year": int(year),
                "n_returns": int(len(vals)),
                "return_std_ddof1": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                "absolute_return_p95": float(np.quantile(np.abs(vals), 0.95))
                if len(vals)
                else None,
            }
        )
    result["calendar_year_descriptives"] = years
    result["structural_shift_status"] = (
        "DESCRIPTIVE_YEAR_GROUPS_ONLY; no formal breakpoint estimation"
    )
    result["tail_influence_status"] = (
        "descriptive concentration only; not a model comparison or test"
    )
    return result


def run_audit(output_dir: Path, *, expected_snapshot_hash: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"))
        tables = (
            conn.execute(
                text("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema='public' AND table_type='BASE TABLE' ORDER BY table_name
        """)
            )
            .scalars()
            .all()
        )
        market, market_yearly = _market_query(conn)
        macro, cot, features = (
            _macro_query(conn),
            _cot_query(conn),
            _features_query(conn),
        )
        intersections = _intersection_query(conn)
        xau, snapshot_hash = _load_xau(conn)
        if snapshot_hash != expected_snapshot_hash:
            raise ValueError(f"canonical snapshot mismatch: {snapshot_hash}")
        capability = {
            "source": "PostgreSQL warehouse; read-only REPEATABLE READ",
            "public_base_tables": list(tables),
            "market_lineage_aggregate": market,
            "market_counts_by_year": market_yearly,
            "macro_aggregate": macro,
            "cot_aggregate": cot,
            "quant_daily_features_aggregate": features,
            "same_calendar_date_intersections_with_xau": intersections,
            "frozen_xau_study_window": {
                "rows": int(len(xau)),
                "distinct_dates": int(xau.trade_date.nunique()),
                "date_start": xau.trade_date.min().date().isoformat(),
                "date_end": xau.trade_date.max().date().isoformat(),
                "duplicate_date_count": int(xau.trade_date.duplicated().sum()),
                "null_ohlc_rows": int(
                    xau[["open", "high", "low", "close"]].isna().any(axis=1).sum()
                ),
                "invalid_ohlc_flag_rows": int((~xau.ohlc_valid.fillna(False)).sum()),
                "nonpositive_ohlc_rows": int(
                    (xau[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
                ),
                "snapshot_sha256": snapshot_hash,
                "source_labels": sorted(
                    xau.source.dropna().astype(str).unique().tolist()
                ),
                "provider_symbols": sorted(
                    xau.provider_symbol.dropna().astype(str).unique().tolist()
                ),
                "source_intervals": sorted(
                    xau.source_interval.dropna().astype(str).unique().tolist()
                ),
                "calendar_gap_days_histogram": _calendar_gap_histogram(
                    pd.DatetimeIndex(xau.trade_date)
                ),
                "calendar_gap_interpretation": "date spacing only; no missing-session inference without an authenticated schedule",
            },
            "timing_limitations": [
                "date grain does not prove completed-bar or availability clock",
                "macro/COT observation dates do not prove public release time or vintage",
                "cross-asset daily labels do not prove synchronized session cutoff",
            ],
        }
        target_summary = _targets(xau, snapshot_hash)
    (output_dir / "warehouse_capability.json").write_text(
        json.dumps(capability, indent=2, sort_keys=True, default=str) + "\n"
    )
    (output_dir / "target_feasibility.json").write_text(
        json.dumps(target_summary, indent=2, sort_keys=True, default=str) + "\n"
    )
    _plot_availability(market_yearly, output_dir / "warehouse_availability.png")
    _plot_targets(target_summary, output_dir / "target_descriptives.png")
    return {"warehouse_capability": capability, "target_feasibility": target_summary}


def _plot_availability(yearly: list[dict], path: Path) -> None:
    df = pd.DataFrame(yearly)
    assets = df[df.symbol.isin(["XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB"])]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for symbol, group in assets.groupby("symbol", sort=True):
        ax.plot(group.year, group.n, marker=".", label=symbol)
    ax.set(
        title="Warehouse market rows by calendar year (counts only)",
        xlabel="Calendar year",
        ylabel="Rows",
    )
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": "Phase20 descriptive audit"})
    plt.close(fig)


def _plot_targets(summary: dict, path: Path) -> None:
    hs = summary["horizons"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for h in ("1", "5", "20"):
        q = hs[h]["distribution"]["quantiles"]
        x = ["median", "p75", "p95", "p99", "max"]
        ax.plot(x, [q[k] for k in x], marker="o", label=f"h={h}")
    ax.set_yscale("log")
    ax.set(
        title="Forward variance target quantiles (development window)",
        ylabel="Cumulative squared return",
        xlabel="Quantile",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": "Phase20 descriptive audit"})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-snapshot-sha256", required=True)
    args = parser.parse_args()
    run_audit(args.output_dir, expected_snapshot_hash=args.expected_snapshot_sha256)
    print(str(args.output_dir))


if __name__ == "__main__":
    main()
