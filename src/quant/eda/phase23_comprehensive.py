"""Bounded Phase 23 descriptive EDA over one read-only PostgreSQL snapshot.

Rows are read into memory for aggregate calculations and are never written to
the artifact directory. This module performs no model fitting or selection.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
from statsmodels.tsa.stattools import adfuller, kpss

from quant.data.warehouse import get_engine
from quant.eda.multisource_alignment import build_market_lag_scenarios


PROTOCOL = Path(
    "reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/protocol.json"
)
PHASE21_LEDGER = Path(
    "reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite"
)
MARKET_SQL = "SELECT * FROM market_prices ORDER BY symbol, trade_date"
MACRO_SQL = "SELECT * FROM macro_indicators ORDER BY series_id, obs_date"
COT_SQL = "SELECT * FROM cot_positioning ORDER BY commodity, report_date"
FEATURE_SQL = "SELECT * FROM quant_daily_features ORDER BY trade_date"
RELATIONS_SQL = "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema='public' ORDER BY table_type, table_name"
SCHEMA_SQL = "SELECT table_name, ordinal_position, column_name, data_type, is_nullable FROM information_schema.columns WHERE table_schema='public' ORDER BY table_name, ordinal_position"
CONSTRAINT_SQL = "SELECT r.relname table_name,k.conname constraint_name,k.contype constraint_type,pg_get_constraintdef(k.oid) definition FROM pg_constraint k JOIN pg_class r ON r.oid=k.conrelid JOIN pg_namespace n ON n.oid=r.relnamespace WHERE n.nspname='public' ORDER BY r.relname,k.conname"
VIEW_SQL = "SELECT viewname,definition FROM pg_views WHERE schemaname='public' ORDER BY viewname"
MARKET_SYMBOLS = ("XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB")
HORIZONS = (1, 5, 20)


class Phase23Error(ValueError):
    """Invalid Phase23 protocol, source snapshot, or artifact state."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            payload,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def create_run_directory(
    output_root: str | Path, *, now: datetime | None = None
) -> Path:
    stamp = (now or datetime.now(ZoneInfo("Asia/Bangkok"))).astimezone(
        ZoneInfo("Asia/Bangkok")
    )
    stem = stamp.strftime("%Y-%m-%d_%H-%M-%S_phase23_comprehensive_multiasset_eda")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / stem
    suffix = 1
    while candidate.exists():
        candidate = root / f"{stem}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def read_snapshot(engine: Engine | None = None) -> dict[str, Any]:
    """Read the four PostgreSQL base tables under one verified read-only snapshot."""
    source = engine or get_engine()
    with source.connect() as conn:
        tx = conn.begin()
        try:
            conn.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            )
            before = (
                conn.execute(
                    text(
                        "SELECT current_database() db, current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id, transaction_timestamp() started_at"
                    )
                )
                .mappings()
                .one()
            )
            if before["isolation"] != "repeatable read" or before["read_only"] != "on":
                raise Phase23Error(
                    "PostgreSQL did not establish repeatable-read read-only mode"
                )
            relations = pd.read_sql(text(RELATIONS_SQL), conn)
            schema = pd.read_sql(text(SCHEMA_SQL), conn)
            constraints = pd.read_sql(text(CONSTRAINT_SQL), conn)
            views = pd.read_sql(text(VIEW_SQL), conn)
            market = pd.read_sql(text(MARKET_SQL), conn)
            macro = pd.read_sql(text(MACRO_SQL), conn)
            cot = pd.read_sql(text(COT_SQL), conn)
            features = pd.read_sql(text(FEATURE_SQL), conn)
            after = (
                conn.execute(
                    text(
                        "SELECT current_setting('transaction_isolation') isolation, current_setting('transaction_read_only') read_only, txid_current_snapshot()::text snapshot_id"
                    )
                )
                .mappings()
                .one()
            )
            if (
                after["isolation"] != "repeatable read"
                or after["read_only"] != "on"
                or after["snapshot_id"] != before["snapshot_id"]
            ):
                raise Phase23Error(
                    "PostgreSQL snapshot/read-only state changed during diagnostic"
                )
            tx.commit()
        except Exception:
            tx.rollback()
            raise
    proof = {
        "isolation_before": before["isolation"],
        "read_only_before": before["read_only"],
        "snapshot_id_before": before["snapshot_id"],
        "isolation_after": after["isolation"],
        "read_only_after": after["read_only"],
        "snapshot_id_after": after["snapshot_id"],
        "stable_snapshot": before["snapshot_id"] == after["snapshot_id"],
        "read_only_verified": before["read_only"] == after["read_only"] == "on",
    }
    return {
        "metadata": dict(before),
        "relations": relations,
        "schema": schema,
        "constraints": constraints,
        "views": views,
        "market": market,
        "macro": macro,
        "cot": cot,
        "features": features,
        "metadata_end": dict(after),
        "read_only_proof": proof,
    }


def _fingerprint(frame: pd.DataFrame, keys: list[str]) -> str:
    ordered = frame.sort_values(keys, kind="mergesort").reset_index(drop=True)
    # Canonical in-memory serialization is hashed only; it is never written.
    encoded = ordered.to_csv(
        index=False, lineterminator="\n", na_rep="<NULL>", float_format="%.17g"
    ).encode("utf-8")
    return _sha(encoded)


def _date_text(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce").dt.strftime("%Y-%m-%d")


def _market_returns(group: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    rows = group.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
    close = pd.to_numeric(rows["close"], errors="coerce")
    valid = np.isfinite(close.to_numpy(dtype=float)) & (close.to_numpy(dtype=float) > 0)
    logret = pd.Series(np.nan, index=rows.index, dtype=float)
    simpleret = pd.Series(np.nan, index=rows.index, dtype=float)
    pair_valid = valid[1:] & valid[:-1]
    raw = np.log(
        close.to_numpy(dtype=float)[1:][pair_valid]
        / close.to_numpy(dtype=float)[:-1][pair_valid]
    )
    idx = np.flatnonzero(pair_valid) + 1
    logret.iloc[idx] = raw
    simpleret.iloc[idx] = np.expm1(raw)
    dates = pd.to_datetime(rows["trade_date"], errors="coerce")
    logret.index = dates
    simpleret.index = dates
    return logret, simpleret


def _distribution(values: Any) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    median = float(np.median(x))
    centered = x - float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    m2 = float(np.mean(centered**2))
    skew = float(np.mean(centered**3) / m2**1.5) if m2 > 0 else None
    kurt = float(np.mean(centered**4) / m2**2 - 3.0) if m2 > 0 else None
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": median,
        "sd_sample": sd,
        "mad": float(np.median(np.abs(x - median))),
        "min": float(x.min()),
        "max": float(x.max()),
        "p01": float(q[0]),
        "p05": float(q[1]),
        "p25": float(q[2]),
        "p50": float(q[3]),
        "p75": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "skew_moment": skew,
        "excess_kurtosis_moment": kurt,
    }


def inventory(snapshot: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    market, macro, cot, feat = (
        snapshot[k] for k in ("market", "macro", "cot", "features")
    )
    groups = []
    for symbol, g in market.groupby("symbol", sort=True):
        cols = [c for c in ("open", "high", "low", "close") if c in g]
        numeric = g[cols].apply(pd.to_numeric, errors="coerce")
        finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
        nonpositive = (numeric.to_numpy(dtype=float) <= 0).any(axis=1)
        incoherent = (
            (numeric["high"] < numeric[["open", "close"]].max(axis=1))
            | (numeric["low"] > numeric[["open", "close"]].min(axis=1))
            | (numeric["high"] < numeric["low"])
        ).to_numpy()
        dates = pd.to_datetime(g["trade_date"], errors="coerce")
        closes = pd.to_numeric(g.close, errors="coerce").to_numpy(dtype=float)
        positive = closes[np.isfinite(closes) & (closes > 0)]
        close_returns = (
            np.diff(np.log(positive))
            if len(positive) > 1
            else np.array([], dtype=float)
        )
        groups.append(
            {
                "symbol": str(symbol),
                "n": int(len(g)),
                "unique_dates": int(dates.nunique()),
                "date_start": dates.min().date().isoformat() if len(g) else None,
                "date_end": dates.max().date().isoformat() if len(g) else None,
                "duplicate_key_count": int(
                    g.duplicated(["symbol", "trade_date"]).sum()
                ),
                "null_ohlc_rows": int(numeric.isna().any(axis=1).sum()),
                "nonfinite_ohlc_rows": int((~finite).sum()),
                "nonpositive_ohlc_rows": int(nonpositive.sum()),
                "incoherent_ohlc_rows": int(incoherent.sum()),
                "consecutive_identical_close_count": int(
                    np.sum(closes[1:] == closes[:-1])
                )
                if len(closes) > 1
                else 0,
                "extreme_close_log_change_min": float(np.min(close_returns))
                if len(close_returns)
                else None,
                "extreme_close_log_change_max": float(np.max(close_returns))
                if len(close_returns)
                else None,
                "sources": sorted(g.source.dropna().astype(str).unique().tolist())
                if "source" in g
                else [],
                "provider_symbols": sorted(
                    g.provider_symbol.dropna().astype(str).unique().tolist()
                )
                if "provider_symbol" in g
                else [],
                "intervals": sorted(
                    g.source_interval.dropna().astype(str).unique().tolist()
                )
                if "source_interval" in g
                else [],
            }
        )
    macro_summary = []
    for series, g in macro.groupby("series_id", sort=True):
        dates = pd.to_datetime(g.obs_date, errors="coerce")
        macro_summary.append(
            {
                "series_id": str(series),
                "n": int(len(g)),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "null_values": int(g.value.isna().sum()),
                "sources": sorted(g.source.dropna().astype(str).unique().tolist())
                if "source" in g
                else [],
            }
        )
    cot_summary = []
    for series, g in cot.groupby("commodity", sort=True):
        dates = pd.to_datetime(g.report_date, errors="coerce")
        cot_summary.append(
            {
                "commodity": str(series),
                "n": int(len(g)),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "null_cells": int(g.isna().sum().sum()),
                "sources": sorted(g.source.dropna().astype(str).unique().tolist())
                if "source" in g
                else [],
            }
        )
    doc = {
        "source": "PostgreSQL",
        "transaction": "REPEATABLE READ, READ ONLY",
        "database": snapshot["metadata"]["db"],
        "snapshot_id": snapshot["metadata"]["snapshot_id"],
        "transaction_started_at_utc": snapshot["metadata"]["started_at"],
        "public_relations": snapshot["relations"].to_dict("records"),
        "schema": snapshot["schema"].to_dict("records"),
        "constraints": snapshot["constraints"].to_dict("records"),
        "views": snapshot["views"].to_dict("records"),
        "read_only_proof": snapshot["read_only_proof"],
        "market_prices": groups,
        "macro_indicators": macro_summary,
        "cot_positioning": cot_summary,
        "quant_daily_features": {
            "n": int(len(feat)),
            "columns": int(len(feat.columns)),
            "null_cells": int(feat.isna().sum().sum()),
            "date_start": pd.to_datetime(feat.trade_date).min().date().isoformat(),
            "date_end": pd.to_datetime(feat.trade_date).max().date().isoformat(),
            "source_role": "derived; not independent observations",
        },
        "view_gold_eda_daily": {
            "source_role": "derived view, not independent evidence"
        },
        "availability_fields_absent": [
            "available_at",
            "published_at",
            "completed_at",
            "bar_start_time",
            "is_complete",
            "session_id",
            "vintage_id",
            "revised_at",
            "source_access_log",
        ],
        "ingested_at_semantics": "text/infrastructure ingestion; not authenticated historical availability",
        "raw_rows_persisted": False,
        "query_sha256": {
            "market_prices": _sha(MARKET_SQL.encode()),
            "macro_indicators": _sha(MACRO_SQL.encode()),
            "cot_positioning": _sha(COT_SQL.encode()),
            "quant_daily_features": _sha(FEATURE_SQL.encode()),
            "relations": _sha(RELATIONS_SQL.encode()),
            "schema": _sha(SCHEMA_SQL.encode()),
            "constraints": _sha(CONSTRAINT_SQL.encode()),
            "views": _sha(VIEW_SQL.encode()),
        },
        "snapshot_fingerprints": {
            "market_prices": _fingerprint(market, ["symbol", "trade_date"]),
            "macro_indicators": _fingerprint(macro, ["series_id", "obs_date"]),
            "cot_positioning": _fingerprint(cot, ["commodity", "report_date"]),
            "quant_daily_features": _fingerprint(feat, ["trade_date"]),
        },
    }
    return doc, groups


def _stationarity(values: np.ndarray, *, regression: str) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30 or np.std(x) == 0:
        return {"status": "NOT_COMPUTED_INSUFFICIENT_OR_CONSTANT", "n": int(len(x))}
    out = {
        "n": int(len(x)),
        "adf_regression": regression,
        "kpss_regression": regression,
    }
    try:
        result = adfuller(x, regression=regression, autolag="AIC")
        out["adf"] = {
            "statistic": float(result[0]),
            "pvalue": float(result[1]),
            "used_lag": int(result[2]),
            "nobs": int(result[3]),
        }
    except Exception as exc:
        out["adf"] = {"status": "FAILED", "error_type": type(exc).__name__}
    try:
        result = kpss(x, regression=regression, nlags="auto")
        out["kpss"] = {
            "statistic": float(result[0]),
            "pvalue": float(result[1]),
            "used_lag": int(result[2]),
        }
    except Exception as exc:
        out["kpss"] = {"status": "FAILED", "error_type": type(exc).__name__}
    out["interpretation_limit"] = (
        "Diagnostic only; structural breaks, heavy tails and data construction can invalidate conventional interpretation."
    )
    return out


def _nw_mean_interval(
    values: np.ndarray, lag: int = 5
) -> tuple[float | None, float | None]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lag + 3:
        return None, None
    centered = x - x.mean()
    gamma0 = float(np.dot(centered, centered) / n)
    var = gamma0
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        var += 2 * (1 - k / (lag + 1)) * gamma
    se = math.sqrt(max(var, 0) / n)
    return float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)


def asset_eda(
    market: pd.DataFrame,
) -> tuple[
    list[dict[str, Any]],
    pd.DataFrame,
    dict[str, pd.Series],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    summaries, return_map, subperiod_rows, seasonality_rows = [], {}, [], []
    for symbol, g0 in market.groupby("symbol", sort=True):
        g = g0.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        lr, sr = _market_returns(g)
        logvals = lr.dropna().to_numpy()
        absvals = np.abs(logvals)
        sqvals = logvals**2
        price = pd.to_numeric(g.close, errors="coerce").to_numpy(dtype=float)
        validp = price[np.isfinite(price) & (price > 0)]
        acf = {}
        for name, vals in (
            ("return", logvals),
            ("absolute_return", absvals),
            ("squared_return", sqvals),
        ):
            acf[name] = {}
            for lag in (1, 5, 20):
                acf[name][str(lag)] = (
                    float(np.corrcoef(vals[lag:], vals[:-lag])[0, 1])
                    if len(vals) > lag
                    and np.std(vals[lag:]) > 0
                    and np.std(vals[:-lag]) > 0
                    else None
                )
        dates = pd.to_datetime(g.trade_date, errors="coerce")
        record = {
            "symbol": str(symbol),
            "n_prices": len(g),
            "n_log_returns": len(logvals),
            "date_start": dates.min().date().isoformat(),
            "date_end": dates.max().date().isoformat(),
            "frequency": "native observation order; source interval labels retained in inventory",
            "units": "source price units unverified; return unit=log ratio (dimensionless)",
            "classification": "DESCRIPTIVE_ONLY",
            "missing_treatment": "no fill; invalid/nonpositive closes excluded only from return calculation and counted separately",
            "price_distribution": _distribution(validp),
            "log_return_distribution": _distribution(logvals),
            "simple_return_distribution": _distribution(sr.dropna().to_numpy()),
            "acf": acf,
            "nonpositive_or_missing_close_rows": int(
                (~np.isfinite(price) | (price <= 0)).sum()
            ),
            "rolling_sd_20_distribution": _distribution(
                pd.Series(logvals).rolling(20).std().dropna()
            ),
            "rolling_sd_60_distribution": _distribution(
                pd.Series(logvals).rolling(60).std().dropna()
            ),
            "maximum_drawdown_log_close": float(
                np.min(np.log(validp) - np.maximum.accumulate(np.log(validp)))
            )
            if len(validp)
            else None,
            "maximum_drawup_log_close": float(
                np.max(np.log(validp) - np.minimum.accumulate(np.log(validp)))
            )
            if len(validp)
            else None,
            "stationarity_log_price": _stationarity(np.log(validp), regression="ct"),
            "stationarity_log_return": _stationarity(logvals, regression="c"),
        }
        summaries.append(record)
        return_map[str(symbol)] = lr
        dates = pd.to_datetime(g.trade_date, errors="coerce")
        periods = [
            ("2016-01-01", "2019-12-31"),
            ("2020-01-01", "2022-12-31"),
            ("2023-01-01", "2026-12-31"),
        ]
        for start, end in periods:
            mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
            vals = lr.to_numpy()[mask.to_numpy()]
            vals = vals[np.isfinite(vals)]
            subperiod_rows.append(
                {
                    "symbol": str(symbol),
                    "period": f"{start[:4]}-{end[:4]}",
                    "n_returns": int(len(vals)),
                    "mean": float(vals.mean()) if len(vals) else None,
                    "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                    "abs_return_p95": float(np.quantile(np.abs(vals), 0.95))
                    if len(vals)
                    else None,
                    "classification": "DESCRIPTIVE_ONLY",
                }
            )
        log_frame = pd.DataFrame({"date": dates, "return": lr.to_numpy()}).dropna()
        log_frame["weekday"] = log_frame.date.dt.day_name()
        log_frame["month"] = log_frame.date.dt.month
        for group_key, group in (
            ("weekday", log_frame.groupby("weekday", sort=True)),
            ("month", log_frame.groupby("month", sort=True)),
        ):
            for key, part in group:
                lo, hi = _nw_mean_interval(part["return"].to_numpy(), lag=5)
                seasonality_rows.append(
                    {
                        "symbol": str(symbol),
                        "calendar_group": group_key,
                        "group_value": str(key),
                        "n_returns": int(len(part)),
                        "mean_log_return": float(part["return"].mean()),
                        "sd_log_return": float(part["return"].std(ddof=1))
                        if len(part) > 1
                        else None,
                        "nw_lag5_95_low": lo,
                        "nw_lag5_95_high": hi,
                        "classification": "DESCRIPTIVE_ONLY_NO_MULTIPLICITY_ADJUSTMENT",
                    }
                )
    pairs = []
    symbols = sorted(return_map)
    for i, a in enumerate(symbols):
        for b in symbols[i + 1 :]:
            x, y = (
                return_map[a].rename("a").to_frame(),
                return_map[b].rename("b").to_frame(),
            )
            joined = x.join(y, how="outer")
            common = joined.dropna()
            pairs.append(
                {
                    "asset_a": a,
                    "asset_b": b,
                    "n_a": int(x.a.notna().sum()),
                    "n_b": int(y.b.notna().sum()),
                    "common_return_dates": int(len(common)),
                    "unmatched_a_dates": int(
                        (joined.a.notna() & joined.b.isna()).sum()
                    ),
                    "unmatched_b_dates": int(
                        (joined.b.notna() & joined.a.isna()).sum()
                    ),
                    "same_date_pearson": float(common.a.corr(common.b))
                    if len(common) > 1
                    else None,
                    "classification": "DESCRIPTIVE_ONLY; date labels do not synchronize sessions",
                }
            )
    return summaries, pd.DataFrame(pairs), return_map, subperiod_rows, seasonality_rows


def target_feasibility(market: pd.DataFrame) -> list[dict[str, Any]]:
    output = []
    for symbol, g0 in market.groupby("symbol", sort=True):
        g = g0.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        close = pd.to_numeric(g.close, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(close) & (close > 0)
        rets = np.full(len(close), np.nan)
        good = valid[1:] & valid[:-1]
        rets[np.flatnonzero(good) + 1] = np.log(close[1:][good] / close[:-1][good])
        for h in HORIZONS:
            ys, yv = [], []
            for i in range(max(0, len(close) - h)):
                future = rets[i + 1 : i + h + 1]
                if len(future) == h and np.isfinite(future).all():
                    ys.append(float(np.sum(future)))
                    yv.append(float(np.sum(future**2)))
            arr = np.asarray(yv)
            ret_arr = np.asarray(ys)
            output.append(
                {
                    "asset": str(symbol),
                    "horizon_native_rows": h,
                    "target_return_formula": "sum(log(C[t+j]/C[t+j-1]), j=1..h)",
                    "target_variance_formula": "sum(log(C[t+j]/C[t+j-1])^2, j=1..h)",
                    "available_origins": int(len(arr)),
                    "missing_or_invalid_origins": int(
                        max(0, len(close) - h - len(arr))
                    ),
                    "direction_positive": int(np.sum(ret_arr > 0)),
                    "direction_negative": int(np.sum(ret_arr < 0)),
                    "direction_zero": int(np.sum(ret_arr == 0)),
                    "zero_variance_targets": int(np.sum(arr == 0)),
                    "nonpositive_variance_targets": int(np.sum(arr < 0)),
                    "overlap_geometry_floor_n_over_h": int(len(arr) // h),
                    "maximum_label_overlap": h,
                    "effective_sample_size": "not estimated; serial dependence and overlapping labels",
                    "fold_feasibility": "three chronological evaluation blocks are geometrically possible by row count; no fold labels, fitting, or power claim",
                    "risk_event_target": "not constructed; threshold must be train-fold-specific under a separately frozen model protocol",
                    "classification": "DESCRIPTIVE_ONLY; date labels do not prove origin availability",
                    "asset_semantics": "^VIX is a volatility-index level; target describes its own log-level variation, not gold variance"
                    if str(symbol) == "^VIX"
                    else "close-level log changes",
                }
            )
    return output


def macro_cot_capability(snapshot: dict[str, Any]) -> dict[str, Any]:
    macro, cot = snapshot["macro"], snapshot["cot"]
    result = {
        "classification": "DESCRIPTIVE_ONLY",
        "predictive_join_eligibility": "ASSUMPTION_ONLY_OR_EXCLUDED; no verified release/vintage clock",
        "macro": [],
        "cot": [],
        "missing_availability_fields": [
            "published_at",
            "available_at",
            "vintage_id",
            "revised_at",
        ],
        "policy": "No date-equality causal claim and no carried-forward values. Observation/report date is not release availability.",
    }
    for series, g in macro.groupby("series_id", sort=True):
        dates = pd.to_datetime(g.obs_date, errors="coerce").sort_values()
        steps = dates.diff().dt.days.dropna()
        values = pd.to_numeric(g.value, errors="coerce").dropna().to_numpy()
        result["macro"].append(
            {
                "series_id": str(series),
                "rows": len(g),
                "valid_values": len(values),
                "null_values": int(g.value.isna().sum()),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "median_observation_spacing_days": float(steps.median())
                if len(steps)
                else None,
                "value_descriptives": _distribution(values),
                "source_labels": sorted(g.source.dropna().astype(str).unique().tolist())
                if "source" in g
                else [],
                "availability": "unknown; publication/revision timestamps unavailable",
            }
        )
    for series, g in cot.groupby("commodity", sort=True):
        dates = pd.to_datetime(g.report_date, errors="coerce").sort_values()
        steps = dates.diff().dt.days.dropna()
        numeric = [c for c in g.select_dtypes(include=["number"]).columns]
        desc = {
            c: _distribution(pd.to_numeric(g[c], errors="coerce").dropna().to_numpy())
            for c in numeric
        }
        result["cot"].append(
            {
                "commodity": str(series),
                "rows": len(g),
                "null_cells": int(g.isna().sum().sum()),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "report_date_spacing_days": {
                    "median": float(steps.median()) if len(steps) else None,
                    "counts": {
                        str(int(k)): int(v)
                        for k, v in steps.value_counts().sort_index().items()
                    },
                },
                "numeric_field_descriptives": desc,
                "availability": "report date is reference period; release/vintage time unknown",
            }
        )
    return result


def macro_cot_descriptives(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Aggregate native macro/COT levels and adjacent-record changes only."""

    def stats(values: Any) -> dict[str, Any]:
        x = np.asarray(values, dtype=float)
        x = x[np.isfinite(x)]
        if not len(x):
            return {"n": 0, "n_null_or_nonfinite": 0}
        q = np.quantile(x, [0.05, 0.95])
        return {
            "n": int(len(x)),
            "n_null_or_nonfinite": 0,
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "sample_sd": float(x.std(ddof=1)) if len(x) > 1 else None,
            "min": float(x.min()),
            "max": float(x.max()),
            "p05": float(q[0]),
            "p95": float(q[1]),
        }

    macro_out = []
    for series, g0 in snapshot["macro"].groupby("series_id", sort=True):
        g = g0.assign(_date=pd.to_datetime(g0.obs_date, errors="coerce"))
        g = g.sort_values("_date", kind="mergesort").reset_index(drop=True)
        vals = pd.to_numeric(g.value, errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(vals)
        changes = []
        skipped = 0
        for i in range(1, len(g)):
            if not (finite[i] and finite[i - 1]):
                skipped += 1
                continue
            if str(series) == "CPIAUCSL":
                periods = g._date.dt.to_period("M")
                if periods.iloc[i].ordinal - periods.iloc[i - 1].ordinal != 1:
                    skipped += 1
                    continue
                changes.append(
                    (vals[i] / vals[i - 1] - 1.0, math.log(vals[i] / vals[i - 1]))
                )
            else:
                changes.append((vals[i] - vals[i - 1],))
        macro_out.append(
            {
                "series_id": str(series),
                "rows": len(g),
                "date_start": g._date.min().date().isoformat(),
                "date_end": g._date.max().date().isoformat(),
                "null_or_nonfinite_levels": int((~finite).sum()),
                "level_summary": stats(vals),
                "consecutive_native_row_change": stats([x[0] for x in changes]),
                "change_definition": "adjacent observed monthly percent change; no bridging missing months"
                if str(series) == "CPIAUCSL"
                else "adjacent native-row percentage-point change",
                "CPI_log_percent_change_summary": stats([x[1] for x in changes])
                if str(series) == "CPIAUCSL"
                else None,
                "adjacent_pairs_skipped": skipped,
                "availability": "descriptive only; release/vintage clocks unknown",
            }
        )
    cot_out = []
    for commodity, g0 in snapshot["cot"].groupby("commodity", sort=True):
        g = g0.sort_values("report_date", kind="mergesort").reset_index(drop=True)
        fields = []
        for col in g.select_dtypes(include=["number"]).columns:
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(vals)
            diffs = []
            skipped = 0
            for i in range(1, len(vals)):
                if finite[i] and finite[i - 1]:
                    diffs.append(abs(vals[i] - vals[i - 1]))
                else:
                    skipped += 1
            fields.append(
                {
                    "field": str(col),
                    "level_summary": stats(vals),
                    "consecutive_report_row_absolute_difference": stats(diffs),
                    "missing_adjacent_pairs_skipped": skipped,
                    "difference_definition": "absolute difference between adjacent native report rows; no fixed weekly spacing assumed",
                }
            )
        dates = pd.to_datetime(g.report_date, errors="coerce")
        cot_out.append(
            {
                "commodity": str(commodity),
                "rows": len(g),
                "date_start": dates.min().date().isoformat(),
                "date_end": dates.max().date().isoformat(),
                "fields": fields,
                "availability": "descriptive only; report date is not authenticated release/vintage time",
            }
        )
    return {
        "classification": "DESCRIPTIVE_ONLY",
        "postgres_snapshot_id": snapshot["metadata"]["snapshot_id"],
        "macro": macro_out,
        "cot": cot_out,
        "raw_observations_persisted": False,
        "policy": "No join, fill, inference, target use, or release/vintage availability claim.",
    }


def outlier_audit(market: pd.DataFrame) -> dict[str, Any]:
    silver = (
        market.loc[market.symbol.eq("XAGUSD")]
        .sort_values("trade_date", kind="mergesort")
        .reset_index(drop=True)
    )
    gold = market.loc[market.symbol.eq("XAUUSD"), ["trade_date", "close"]].copy()
    close = pd.to_numeric(silver.close, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(close) & (close > 0)
    r = np.full(len(close), np.nan)
    good = valid[1:] & valid[:-1]
    r[np.flatnonzero(good) + 1] = np.log(close[1:][good] / close[:-1][good])
    finite = np.isfinite(r)
    if not finite.any():
        raise Phase23Error("XAGUSD has no finite adjacent close returns")
    idx = int(np.flatnonzero(finite)[np.argmin(r[finite])])
    if idx == 0 or idx + 1 >= len(silver):
        raise Phase23Error("minimum return lacks adjacent OHLC rows")
    prev, row, nxt = silver.iloc[idx - 1], silver.iloc[idx], silver.iloc[idx + 1]
    verified = float(np.log(float(row.close) / float(prev.close)))
    if not math.isclose(verified, float(r[idx]), rel_tol=0, abs_tol=1e-14):
        raise Phase23Error("independent XAG return formula check failed")
    log_full = r[finite]
    included = _distribution(log_full)
    omitted = _distribution(
        np.delete(log_full, int(np.flatnonzero(finite).tolist().index(idx)))
    )

    def gap(a, b):
        return float(float(a) / float(b) - 1.0)

    # Ratio is summarized as percentage change, not raw market price levels.
    joined = silver[["trade_date", "close"]].merge(
        gold, on="trade_date", how="inner", suffixes=("_silver", "_gold")
    )
    ratio = pd.to_numeric(joined.close_gold, errors="coerce") / pd.to_numeric(
        joined.close_silver, errors="coerce"
    )
    dts = pd.to_datetime(joined.trade_date)
    target_date = pd.Timestamp(row.trade_date)
    pos = int(np.flatnonzero(dts.eq(target_date).to_numpy())[0])
    ratio_change = float(ratio.iloc[pos] / ratio.iloc[pos - 1] - 1) if pos > 0 else None

    def ohlc_ok(bar: pd.Series) -> bool:
        vals = np.array([bar.open, bar.high, bar.low, bar.close], dtype=float)
        return bool(
            np.isfinite(vals).all()
            and (vals > 0).all()
            and vals[2] <= min(vals[0], vals[3])
            and vals[1] >= max(vals[0], vals[3])
            and vals[1] >= vals[2]
        )

    def ewma(vals: np.ndarray, decay: float = 0.94) -> float | None:
        z = np.asarray(vals, dtype=float)
        z = z[np.isfinite(z)] ** 2
        if not len(z):
            return None
        state = float(z[0])
        for v in z[1:]:
            state = decay * state + (1 - decay) * float(v)
        return state

    xau = market.loc[market.symbol.eq("XAUUSD")].sort_values("trade_date").copy()
    xau_r = np.log(
        pd.to_numeric(xau.close, errors="coerce")
        / pd.to_numeric(xau.close, errors="coerce").shift(1)
    )
    xau_r.index = pd.to_datetime(xau.trade_date)
    xag_r = pd.Series(r, index=pd.to_datetime(silver.trade_date))
    paired = pd.concat([xau_r.rename("xau"), xag_r.rename("xag")], axis=1).dropna()
    corr_in = float(paired.xau.corr(paired.xag)) if len(paired) > 1 else None
    event_timestamp = pd.Timestamp(row.trade_date)
    paired_without = paired.drop(index=event_timestamp, errors="ignore")
    corr_out = (
        float(paired_without.xau.corr(paired_without.xag))
        if len(paired_without) > 1
        else None
    )
    event_rank = int(np.flatnonzero(finite).tolist().index(idx))
    returns_without = np.delete(log_full, event_rank)

    def symbol_ohlc_quality(symbol: str, date: Any) -> bool | None:
        match = market.loc[
            market.symbol.eq(symbol)
            & pd.to_datetime(market.trade_date).eq(pd.Timestamp(date))
        ]
        return ohlc_ok(match.iloc[0]) if len(match) == 1 else None

    return {
        "classification": "DESCRIPTIVE_EXPLORATORY_UNRESOLVED_SOURCE_OUTLIER",
        "asset": "XAGUSD",
        "event_date": pd.Timestamp(row.trade_date).date().isoformat(),
        "previous_date": pd.Timestamp(prev.trade_date).date().isoformat(),
        "next_date": pd.Timestamp(nxt.trade_date).date().isoformat(),
        "finite_returns_n": int(finite.sum()),
        "event_log_return": verified,
        "event_simple_return": float(math.expm1(verified)),
        "previous_close_to_open_gap_pct": 100 * gap(row.open, prev.close),
        "intrabar_high_low_pct": 100 * gap(row.high, row.low),
        "following_bar_log_return": float(np.log(float(nxt.close) / float(row.close))),
        "event_ohlc_coherent": ohlc_ok(row),
        "neighbor_ohlc_coherent": {"previous": ohlc_ok(prev), "next": ohlc_ok(nxt)},
        "gold_same_date_ohlc_coherent": symbol_ohlc_quality("XAUUSD", row.trade_date),
        "gold_silver_ratio_change_pct_on_event_date": None
        if ratio_change is None
        else 100 * ratio_change,
        "distribution_with_event": included,
        "distribution_excluding_only_event_return": omitted,
        "ewma_094_squared_return_state_with_event": ewma(log_full),
        "ewma_094_squared_return_state_excluding_only_event_return": ewma(
            returns_without
        ),
        "xau_xag_same_date_corr_with_event": {
            "n": int(len(paired)),
            "pearson": corr_in,
        },
        "xau_xag_same_date_corr_without_event_pair": {
            "n": int(len(paired_without)),
            "pearson": corr_out,
        },
        "source_row_changed": False,
        "cause": "not established; no external data/source evidence used",
        "raw_prices_persisted": False,
    }


def ledger_contract_dry_run(ledger_path: str | Path = PHASE21_LEDGER) -> dict[str, Any]:
    """Verify Phase21 chain through SQLite read-only mode; never initialize/write it."""
    path = Path(ledger_path)
    if not path.is_file():
        raise Phase23Error(f"Phase21 ledger is missing: {path}")
    uri = f"file:{path.resolve()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
        rows = db.execute(
            "SELECT sequence,record_type,record_id,payload_json,previous_sha256,record_sha256 FROM ledger_records ORDER BY sequence"
        ).fetchall()
        forecasts = db.execute(
            "SELECT forecast_id,payload_json FROM forecasts ORDER BY forecast_id"
        ).fetchall()
        events = db.execute(
            "SELECT forecast_id,status,payload_json,record_sequence FROM evaluation_events ORDER BY record_sequence"
        ).fetchall()
    previous = "0" * 64
    chain_ok = True
    for row in rows:
        if row["previous_sha256"] != previous:
            chain_ok = False
        material = {
            "record_type": row["record_type"],
            "record_id": row["record_id"],
            "payload_json": row["payload_json"],
            "previous_sha256": row["previous_sha256"],
        }
        if hashlib.sha256(_canonical(material)).hexdigest() != row["record_sha256"]:
            chain_ok = False
        previous = row["record_sha256"]
    statuses = {}
    events_by_forecast = {}
    event_times = []
    for row in events:
        try:
            event = json.loads(row["payload_json"])
            status = event.get("status", row["status"])
            occurred = event.get("occurred_at_utc")
            if occurred:
                event_times.append(str(occurred))
        except Exception:
            status = row["status"]
            occurred = None
        statuses[status] = statuses.get(status, 0) + 1
        events_by_forecast[row["forecast_id"]] = (status, occurred)
    payloads = [json.loads(row["payload_json"]) for row in forecasts]
    origins = sorted(
        {str(item.get("origin")) for item in payloads if item.get("origin") is not None}
    )
    created = sorted(
        str(item.get("created_at_utc"))
        for item in payloads
        if item.get("created_at_utc")
    )
    horizons = {}
    for forecast_row, item in zip(forecasts, payloads):
        horizon = str(item.get("horizon", "unknown"))
        state = events_by_forecast.get(forecast_row["forecast_id"], ("NO_EVENT", None))[
            0
        ]
        bucket = horizons.setdefault(horizon, {})
        bucket[state] = bucket.get(state, 0) + 1
    expected_head = "289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63"
    expected_origin = "2026-11-05"
    return {
        "classification": "READ_ONLY_LEDGER_AUDIT",
        "path": path.as_posix(),
        "sqlite_integrity_check": integrity,
        "hash_chain_valid": chain_ok,
        "record_count": len(rows),
        "forecast_count": len(forecasts),
        "event_count": len(events),
        "event_status_counts": statuses,
        "chain_head_sha256": previous,
        "expected_phase21_chain_head_sha256": expected_head,
        "expected_phase21_chain_head_matches": previous == expected_head,
        "forecast_origin_summary": {
            "distinct_origin_count": len(origins),
            "date_min": origins[0] if origins else None,
            "date_max": origins[-1] if origins else None,
        },
        "expected_phase21_origin": "2026-11-05",
        "phase21_origin_matches_expected": origins == [expected_origin],
        "application_clock_summary": {
            "created_at_utc_min": created[0] if created else None,
            "created_at_utc_max": created[-1] if created else None,
            "event_occurred_at_utc_min": min(event_times) if event_times else None,
            "event_occurred_at_utc_max": max(event_times) if event_times else None,
            "trust": "application claims, not trusted commit/provider clocks",
        },
        "horizon_status_counts": horizons,
        "forecast_values_persisted_in_audit": False,
        "ledger_mutated": False,
        "multi_asset_contract": forecast_identity_contract(),
    }


IDENTITY_FIELDS = (
    "source",
    "canonical_symbol",
    "provider_stream",
    "instrument_type",
    "frequency",
    "calendar_session",
    "currency_return_convention",
    "protocol_id",
    "protocol_version",
    "protocol_sha256",
    "information_cutoff_utc",
    "origin_key",
    "horizon",
    "target_definition",
    "target_units",
    "model_id",
    "model_version",
    "model_code_sha256",
    "model_config_sha256",
    "model_state_sha256",
    "input_snapshot_sha256",
)


def forecast_identity_key(record: dict[str, Any]) -> str:
    """Stable draft v2 identity; commit/read clocks are recorded separately, not keyed."""
    missing = [
        field
        for field in IDENTITY_FIELDS
        if field not in record or record[field] is None
    ]
    if missing:
        raise Phase23Error(f"forecast identity missing fields: {missing}")
    return _sha(_canonical({field: record[field] for field in IDENTITY_FIELDS}))


def forecast_identity_contract() -> dict[str, Any]:
    base = {
        "source": "postgresql",
        "canonical_symbol": "XAUUSD",
        "provider_stream": "fixture-provider",
        "instrument_type": "spot_metal",
        "frequency": "1d",
        "calendar_session": "native_daily",
        "currency_return_convention": "USD/log_close_return",
        "protocol_id": "p23-contract-fixture",
        "protocol_version": "2.0.0",
        "protocol_sha256": "a" * 64,
        "information_cutoff_utc": "2026-01-01T00:00:00Z",
        "origin_key": "2026-01-01",
        "horizon": 1,
        "target_definition": "sum forward squared returns",
        "target_units": "squared_log_return",
        "model_id": "ewma",
        "model_version": "v1",
        "model_code_sha256": "b" * 64,
        "model_config_sha256": "c" * 64,
        "model_state_sha256": "d" * 64,
        "input_snapshot_sha256": "e" * 64,
    }
    base_key = forecast_identity_key(base)
    variants = []
    for field in IDENTITY_FIELDS:
        item = dict(base)
        old = item[field]
        if isinstance(old, int):
            item[field] = old + 1
        elif field.endswith("_sha256"):
            item[field] = "f" * 64
        elif field == "information_cutoff_utc":
            item[field] = "2026-01-02T00:00:00Z"
        else:
            item[field] = str(old) + "_variant"
        variants.append(
            {"field": field, "key_differs": forecast_identity_key(item) != base_key}
        )
    return {
        "status": "DESIGN_ONLY_NOT_IMPLEMENTED",
        "schema_version": "2.0.0-draft",
        "identity_fields": list(IDENTITY_FIELDS),
        "recorded_clock_fields": [
            "observed_read_at_utc",
            "created_at_utc",
            "committed_at_utc",
        ],
        "clock_trust": "explicit UTC required; database ledger commit time unavailable; application read/create/commit clocks are untrusted claims",
        "retry_collision_policy": "same complete identity yields the same key; changes to source, asset/provider, instrument type, frequency/session, currency/convention, protocol/cutoff/origin, horizon/target units, model version/hash, or input snapshot must produce a distinct key; conflicting payload under same key fails closed",
        "phase21_immutable": True,
        "dry_run_uses_synthetic_fixture": True,
        "synthetic_contract_proof": {
            "same_identity_retry_stable": forecast_identity_key(base)
            == forecast_identity_key(dict(base)),
            "variants_tested": variants,
            "all_variants_distinct": all(x["key_differs"] for x in variants),
        },
        "phase21_database_mutated": False,
    }


def _plot_assets(market: pd.DataFrame, output: Path) -> None:
    symbols = sorted(market.symbol.astype(str).unique())
    fig, axes = plt.subplots(
        len(symbols), 2, figsize=(12, 2.5 * len(symbols)), squeeze=False
    )
    for i, symbol in enumerate(symbols):
        g = market.loc[market.symbol.eq(symbol)].sort_values("trade_date")
        d = pd.to_datetime(g.trade_date)
        c = pd.to_numeric(g.close, errors="coerce")
        r = np.log(c / c.shift(1))
        axes[i, 0].plot(d, c, lw=0.75)
        start = d.min().date().isoformat()
        end = d.max().date().isoformat()
        axes[i, 0].set_title(
            f"{symbol} source level | {start}..{end} | n={int(c.notna().sum())} | units unverified"
        )
        axes[i, 1].hist(r.dropna(), bins=60, color="#507caa")
        axes[i, 1].set_title(
            f"{symbol} log changes | n={int(r.notna().sum())} | no fill | descriptive"
        )
        axes[i, 0].set_ylabel("source level")
        axes[i, 1].set_xlabel("log ratio (dimensionless)")
    fig.suptitle(
        "Phase23 descriptive only | PostgreSQL native rows | per-source daily labels; sessions unsynchronized",
        y=1.002,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=140, metadata={"Software": "quant-phase23-eda"})
    plt.close(fig)


def _plot_rolling_and_drawdowns(market: pd.DataFrame, output: Path) -> None:
    symbols = sorted(market.symbol.astype(str).unique())
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for symbol in symbols:
        g = market.loc[market.symbol.eq(symbol)].sort_values("trade_date")
        dates = pd.to_datetime(g.trade_date, errors="coerce")
        close = pd.to_numeric(g.close, errors="coerce")
        ret = np.log(close / close.shift(1))
        vol20 = ret.rolling(20, min_periods=20).std()
        vol60 = ret.rolling(60, min_periods=60).std()
        axes[0].plot(dates, vol20, label=f"{symbol} 20obs", lw=0.8)
        axes[0].plot(dates, vol60, label=f"{symbol} 60obs", lw=0.8, alpha=0.75)
        logp = np.log(close.where(close > 0))
        dd = logp - logp.cummax()
        axes[1].plot(dates, dd, label=symbol, lw=0.8)
    axes[0].set_title(
        "20/60-native-observation rolling log-return SD | units=log-return SD | descriptive"
    )
    axes[1].set_title(
        "Close-log-price drawdown from running maximum | units=log ratio | descriptive"
    )
    for ax in axes:
        ax.set_xlabel("source date label; session synchronization unknown")
        ax.legend(ncol=3, fontsize=8)
    fig.suptitle(
        "Universe: all five market symbols; no forward fill; missing observations remain gaps",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=140, metadata={"Software": "quant-phase23-eda"})
    plt.close(fig)


def _plot_pairwise(pairs: pd.DataFrame, output: Path) -> None:
    symbols = sorted(set(pairs.asset_a) | set(pairs.asset_b))
    matrix = pd.DataFrame(np.eye(len(symbols)), index=symbols, columns=symbols)
    for row in pairs.itertuples(index=False):
        matrix.loc[row.asset_a, row.asset_b] = row.same_date_pearson
        matrix.loc[row.asset_b, row.asset_a] = row.same_date_pearson
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix.to_numpy(dtype=float), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(symbols)), symbols, rotation=40, ha="right")
    ax.set_yticks(range(len(symbols)), symbols)
    ax.set_title(
        "Pairwise common-date close-log-change Pearson correlation\nDESCRIPTIVE; no filling; date labels do not synchronize sessions"
    )
    for i in range(len(symbols)):
        for j in range(len(symbols)):
            value = matrix.iloc[i, j]
            ax.text(
                j,
                i,
                "NA" if pd.isna(value) else f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="dimensionless Pearson r")
    fig.text(
        0.5,
        0.01,
        "Universe: five PostgreSQL market symbols; pairwise complete source-date returns; n available in pairwise_alignment_matrix.csv",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output, dpi=140, metadata={"Software": "quant-phase23-eda"})
    plt.close(fig)


def _plot_seasonality(seasonality: list[dict[str, Any]], output: Path) -> None:
    frame = pd.DataFrame(seasonality)
    weekdays = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    frame = frame.loc[frame.calendar_group.eq("weekday")].copy()
    fig, ax = plt.subplots(figsize=(11, 5))
    for symbol, g in frame.groupby("symbol", sort=True):
        g = g.set_index("group_value").reindex(weekdays)
        ax.plot(weekdays, g.mean_log_return, marker="o", label=symbol)
    ax.axhline(0, color="black", lw=0.6)
    ax.set(
        title="Weekday mean close-log change — descriptive only; no multiple-testing adjustment",
        xlabel="calendar weekday of source date label",
        ylabel="mean log ratio per native observation",
    )
    ax.legend(ncol=3)
    fig.text(
        0.5,
        0.01,
        "Universe: five PostgreSQL market symbols; counts and Newey–West lag-5 intervals in weekday_month_summary.csv; date sessions unverified",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output, dpi=140, metadata={"Software": "quant-phase23-eda"})
    plt.close(fig)


def cross_asset_lag_summary(
    market: pd.DataFrame, return_map: dict[str, pd.Series]
) -> pd.DataFrame:
    rows = []
    for target in sorted(return_map):
        target_returns = return_map[target].dropna()
        for source in sorted(return_map):
            if target == source:
                continue
            g = market.loc[market.symbol.eq(source)].sort_values("trade_date")
            scenarios = build_market_lag_scenarios(
                target_returns.index,
                pd.to_datetime(g.trade_date).dt.strftime("%Y-%m-%d"),
                pd.to_numeric(g.close, errors="coerce"),
                source_id=source,
                lags=(1, 2, 3),
                max_age_days=4,
            )
            for lag, frame in scenarios.items():
                x = target_returns.reindex(
                    pd.to_datetime(frame.decision_date)
                ).to_numpy(dtype=float)
                y = pd.to_numeric(frame.source_log_return, errors="coerce").to_numpy(
                    dtype=float
                )
                valid = np.isfinite(x) & np.isfinite(y)
                corr = (
                    float(np.corrcoef(x[valid], y[valid])[0, 1])
                    if valid.sum() > 1 and np.std(x[valid]) > 0 and np.std(y[valid]) > 0
                    else None
                )
                rows.append(
                    {
                        "target_asset": target,
                        "source_asset": source,
                        "lag_prior_source_observations": int(lag),
                        "max_date_label_age_days": 4,
                        "n_pairs": int(valid.sum()),
                        "pearson_correlation": corr,
                        "availability_status": "ASSUMED_AVAILABILITY",
                        "actual_known_at": "UNKNOWN",
                        "classification": "EXPLORATORY_DESCRIPTIVE_LAG_SENSITIVITY_NOT_PREDICTIVE",
                    }
                )
    return pd.DataFrame(rows)


def rolling_pairwise_summary(
    return_map: dict[str, pd.Series], window: int = 126
) -> pd.DataFrame:
    rows = []
    symbols = sorted(return_map)
    for i, a in enumerate(symbols):
        for b in symbols[i + 1 :]:
            pair = pd.concat(
                [return_map[a].rename("a"), return_map[b].rename("b")], axis=1
            ).dropna()
            rolling = (
                pair.a.rolling(window, min_periods=window)
                .corr(pair.b)
                .dropna()
                .to_numpy(dtype=float)
            )
            rows.append(
                {
                    "asset_a": a,
                    "asset_b": b,
                    "window_paired_observations": window,
                    "n_rolling_estimates": int(len(rolling)),
                    "rolling_corr_median": float(np.median(rolling))
                    if len(rolling)
                    else None,
                    "rolling_corr_p05": float(np.quantile(rolling, 0.05))
                    if len(rolling)
                    else None,
                    "rolling_corr_p95": float(np.quantile(rolling, 0.95))
                    if len(rolling)
                    else None,
                    "classification": "DESCRIPTIVE_ONLY; overlapping rolling windows, no inference",
                }
            )
    return pd.DataFrame(rows)


def calendar_coverage(market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    months = []
    gaps = []
    for symbol, g0 in market.groupby("symbol", sort=True):
        dates = pd.to_datetime(g0.sort_values("trade_date").trade_date, errors="coerce")
        counts = dates.dt.to_period("M").value_counts().sort_index()
        for period, n in counts.items():
            months.append(
                {
                    "symbol": str(symbol),
                    "year_month": str(period),
                    "observations": int(n),
                    "classification": "DATE-LABEL COVERAGE; not session completeness",
                }
            )
        steps = dates.diff().dt.days.dropna().value_counts().sort_index()
        for day, n in steps.items():
            gaps.append(
                {
                    "symbol": str(symbol),
                    "date_step_days": int(day),
                    "transition_count": int(n),
                    "interpretation": "calendar-date spacing only; not a missing-session count",
                }
            )
    return pd.DataFrame(months), pd.DataFrame(gaps)


def _manifest(run_dir: Path) -> dict[str, Any]:
    files = sorted(
        p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
    )
    artifacts = [
        {
            "path": p.relative_to(run_dir).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": _sha(p.read_bytes()),
        }
        for p in files
    ]
    result = {
        "schema_version": "1.0.0",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    _write_json(run_dir / "manifest.json", result)
    return result


def _source_digest(protocol_path: Path) -> dict[str, Any]:
    paths = [
        Path(__file__),
        Path(__file__).with_name("phase23_cli.py"),
        Path("src/quant/eda/source_alignment.py"),
        Path("src/quant/eda/multisource_alignment.py"),
        Path("src/quant/eda/datasets/pit_joins.py"),
        Path(
            "reports/figures/2026-11-08_16-46-29_xauusd_phase20_research_reset/research_history_index.json"
        ),
        protocol_path,
    ]
    records = []
    for path in paths:
        if path.is_file():
            records.append(
                {
                    "path": path.as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha(path.read_bytes()),
                }
            )
    return {"classification": "CODE_AND_PROTOCOL_FINGERPRINT_ONLY", "files": records}


def infrastructure_capability(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root)
    evidence = {
        "training": "src/quant/models/offline_volatility_training.py",
        "walk_forward": "src/quant/models/evaluation.py",
        "training_orchestration": "src/quant/models/baseline.py",
        "feature_registry": "src/quant/eda/features/registry.py",
        "forward_reader": "src/quant/eda/forward_warehouse.py",
        "forward_workflow": "src/quant/eda/forward_workflow.py",
        "append_only_forecast_ledger": "src/quant/eda/forecast_ledger.py",
        "sealed_bar_collection": "src/quant/eda/acquisition/sealed_collector.py",
        "bar_ledger": "src/quant/eda/acquisition/ledger.py",
    }
    exists = {name: (root / path).is_file() for name, path in evidence.items()}
    return {
        "classification": "CODE_PRESENCE_AUDIT_NOT_DEPLOYMENT_PROOF",
        "training": "bounded offline primitives implemented; not run by Phase23",
        "tuning": "offline fold-local tuning helpers exist; caller supplies data/splits",
        "walk_forward": "chronological/purged validation helpers exist; research workflow, not service",
        "inference": "artifact/scaffold only; no deployed endpoint found in cited code paths",
        "model_registry": "no persistent model registry found; feature registry is not a model registry",
        "prospective_logging": "Phase21 orchestration is XAUUSD-specific; generic append-only base exists",
        "acquisition": "sealed bar collection scaffold exists; provider/session identity not authenticated/configured here",
        "evidence_files": {
            name: {"path": path, "exists": exists[name]}
            for name, path in evidence.items()
        },
        "limitations": [
            "file presence does not prove running service",
            "PIT/source availability not verified",
            "no Phase23 model fit or forecast commitment",
        ],
    }


def run_phase23(
    *,
    mode: str = "eda-all",
    output_root: str | Path = "reports/figures",
    protocol_path: str | Path = PROTOCOL,
    engine: Engine | None = None,
    ledger_path: str | Path = PHASE21_LEDGER,
) -> dict[str, Any]:
    if mode not in {
        "inventory-only",
        "outlier-audit",
        "eda-all",
        "ledger-contract-dry-run",
    }:
        raise Phase23Error(f"unsupported mode: {mode}")
    protocol_file = Path(protocol_path)
    if not protocol_file.is_file():
        raise Phase23Error(f"Phase23 protocol missing: {protocol_file}")
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    run = create_run_directory(output_root)
    if mode == "ledger-contract-dry-run":
        ledger = ledger_contract_dry_run(ledger_path)
        _write_json(run / "phase21_ledger_integrity.json", ledger)
        _write_json(
            run / "forecast_identity_contract.json", ledger["multi_asset_contract"]
        )
        result = {"status": "DRY_RUN_COMPLETE", "mode": mode, "ledger_mutated": False}
    else:
        snapshot = read_snapshot(engine)
        inv, groups = inventory(snapshot)
        _write_json(run / "warehouse_inventory.json", inv)
        _write_json(run / "protocol.json", protocol)
        result_snapshot = {
            "database_snapshot_id": snapshot["metadata"]["snapshot_id"],
            "read_only_proof": snapshot["read_only_proof"],
            "source_fingerprints": inv["snapshot_fingerprints"],
        }
        if mode == "outlier-audit":
            event = outlier_audit(snapshot["market"])
            _write_json(run / "xagusd_extreme_event.json", event)
            pd.DataFrame(
                [
                    {"summary": "with_event", **event["distribution_with_event"]},
                    {
                        "summary": "exclude_only_event_return",
                        **event["distribution_excluding_only_event_return"],
                    },
                ]
            ).to_csv(run / "outlier_sensitivity.csv", index=False)
            result = {
                "status": "OUTLIER_AUDIT_COMPLETE",
                "mode": mode,
                "raw_rows_persisted": False,
            }
        elif mode == "inventory-only":
            result = {
                "status": "INVENTORY_COMPLETE",
                "mode": mode,
                "raw_rows_persisted": False,
            }
        else:
            summaries, pairs, return_map, subperiods, seasonality = asset_eda(
                snapshot["market"]
            )
            targets = target_feasibility(snapshot["market"])
            _write_json(run / "asset_eda_summary.json", summaries)
            pd.DataFrame(summaries).to_csv(run / "asset_eda_summary.csv", index=False)
            pairs.to_csv(run / "pairwise_alignment_matrix.csv", index=False)
            pairs.to_csv(run / "cross_asset_descriptive.csv", index=False)
            cross_asset_lag_summary(snapshot["market"], return_map).to_csv(
                run / "lag_sensitivity_assumption_only.csv", index=False
            )
            rolling_pairwise_summary(return_map, 126).to_csv(
                run / "rolling_pairwise_correlation_summary.csv", index=False
            )
            months, gaps = calendar_coverage(snapshot["market"])
            months.to_csv(run / "calendar_coverage.csv", index=False)
            gaps.to_csv(run / "calendar_gap_summary.csv", index=False)
            pd.DataFrame(subperiods).to_csv(
                run / "calendar_subperiod_summary.csv", index=False
            )
            pd.DataFrame(seasonality).to_csv(
                run / "weekday_month_summary.csv", index=False
            )
            _write_json(run / "target_feasibility.json", targets)
            _write_json(
                run / "macro_cot_capability.json", macro_cot_capability(snapshot)
            )
            event = outlier_audit(snapshot["market"])
            _write_json(run / "xagusd_extreme_event.json", event)
            pd.DataFrame(
                [
                    {
                        "summary": "with_event",
                        "n": event["distribution_with_event"]["n"],
                        "sd": event["distribution_with_event"]["sd_sample"],
                        "skew": event["distribution_with_event"]["skew_moment"],
                        "excess_kurtosis": event["distribution_with_event"][
                            "excess_kurtosis_moment"
                        ],
                        "ewma_094": event["ewma_094_squared_return_state_with_event"],
                        "xau_xag_same_date_n": event[
                            "xau_xag_same_date_corr_with_event"
                        ]["n"],
                        "xau_xag_same_date_corr": event[
                            "xau_xag_same_date_corr_with_event"
                        ]["pearson"],
                    },
                    {
                        "summary": "exclude_only_event_return",
                        "n": event["distribution_excluding_only_event_return"]["n"],
                        "sd": event["distribution_excluding_only_event_return"][
                            "sd_sample"
                        ],
                        "skew": event["distribution_excluding_only_event_return"][
                            "skew_moment"
                        ],
                        "excess_kurtosis": event[
                            "distribution_excluding_only_event_return"
                        ]["excess_kurtosis_moment"],
                        "ewma_094": event[
                            "ewma_094_squared_return_state_excluding_only_event_return"
                        ],
                        "xau_xag_same_date_n": event[
                            "xau_xag_same_date_corr_without_event_pair"
                        ]["n"],
                        "xau_xag_same_date_corr": event[
                            "xau_xag_same_date_corr_without_event_pair"
                        ]["pearson"],
                    },
                ]
            ).to_csv(run / "outlier_sensitivity.csv", index=False)
            _write_json(
                run / "source_lineage.json",
                {
                    "snapshot_id": snapshot["metadata"]["snapshot_id"],
                    "source_fingerprints": inv["snapshot_fingerprints"],
                    "relation_roles": inv["public_relations"],
                    "constraints": inv["constraints"],
                    "view_definitions": inv["views"],
                    "same_date_availability_verified": False,
                    "raw_rows_persisted": False,
                },
            )
            pd.DataFrame([x for x in groups]).to_csv(
                run / "data_quality_by_asset.csv", index=False
            )
            _plot_assets(snapshot["market"], run / "asset_levels_and_changes.png")
            _write_json(
                run / "phase21_ledger_integrity.json",
                ledger_contract_dry_run(ledger_path),
            )
            _write_json(
                run / "forecast_identity_contract.json", forecast_identity_contract()
            )
            # Reuse the already reviewed documentary dedup; do not rebuild or
            # reinterpret the historical experiment catalog in this CLI pass.
            dedup_source = Path(
                "reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/hypothesis_dedup.json"
            )
            if dedup_source.is_file():
                _write_json(
                    run / "hypothesis_dedup.json",
                    json.loads(dedup_source.read_text(encoding="utf-8")),
                )
            _write_json(
                run / "macro_cot_descriptive_summary.json",
                macro_cot_descriptives(snapshot),
            )
            _plot_rolling_and_drawdowns(
                snapshot["market"], run / "rolling_volatility_drawdowns.png"
            )
            _plot_pairwise(pairs, run / "pairwise_alignment.png")
            _plot_seasonality(seasonality, run / "weekday_seasonality.png")
            result = {
                "status": "EDA_COMPLETE",
                "mode": mode,
                "raw_rows_persisted": False,
                "model_fit_or_feature_search": False,
                "forecast_committed": False,
            }
    result.update(
        {
            "run_dir": run.as_posix(),
            "protocol_sha256": _sha(protocol_file.read_bytes()),
            "source_code_sha256": _sha(Path(__file__).read_bytes()),
            "raw_rows_persisted": False,
            "protected_holdout_labels_accessed": False,
            "source": "PostgreSQL only"
            if mode != "ledger-contract-dry-run"
            else "local Phase21 SQLite opened read-only",
        }
    )
    if mode != "ledger-contract-dry-run":
        result.update(result_snapshot)
    _write_json(run / "source_code_digest.json", _source_digest(protocol_file))
    _write_json(
        run / "experiment_ledger.json",
        {
            "runs": [
                {
                    "mode": mode,
                    "status": result["status"],
                    "outputs_deterministic_for_same_snapshot_and_protocol": True,
                    "model_fit_or_tune": False,
                    "feature_search": False,
                    "prospective_forecast_commit": False,
                    "protected_holdout_access": False,
                    "raw_rows_persisted": False,
                }
            ],
            "classification": "DESCRIPTIVE_ONLY_OR_READ_ONLY_ENGINEERING",
            "protocol_sha256": result["protocol_sha256"],
        },
    )
    if mode == "eda-all":
        answered = {
            "Q1_warehouse_identity": "warehouse_inventory.json and source_code_digest.json",
            "Q2_market_data_integrity": "inventory and asset_eda_summary.csv",
            "Q3_xagusd_extreme": "xagusd_extreme_event.json and outlier_sensitivity.csv",
            "Q4_per_asset_eda": "asset_eda_summary.csv, calendar summaries and plots",
            "Q5_cross_asset_alignment": "pairwise_alignment_matrix.csv, cross_asset_descriptive.csv and lag_sensitivity_assumption_only.csv",
            "Q6_macro_cot": "macro_cot_capability.json; release/vintage unknown",
            "Q7_targets": "target_feasibility.json; descriptive feasibility only",
            "Q8_prior_hypotheses": "documentary Phase20 research-history index; dedup file emitted",
            "Q9_ledger": "phase21_ledger_integrity.json; read-only audit",
            "Q10_infrastructure": "model_infrastructure_capability.json plus code-path evidence; not deployment proof",
        }
    elif mode == "inventory-only":
        answered = {"Q1": "warehouse_inventory.json", "others": "NOT_RUN_BY_MODE"}
    elif mode == "outlier-audit":
        answered = {"Q3": "xagusd_extreme_event.json", "others": "NOT_RUN_BY_MODE"}
    else:
        answered = {"Q9": "phase21_ledger_integrity.json", "others": "NOT_RUN_BY_MODE"}
    _write_json(
        run / "research_questions_answered.json",
        {
            "questions": answered,
            "unsupported_claims": "No PIT validation, independent prediction, or trading-readiness claim.",
        },
    )
    if mode in {"eda-all", "ledger-contract-dry-run"}:
        source_index = Path(
            "reports/figures/2026-11-08_16-46-29_xauusd_phase20_research_reset/research_history_index.json"
        )
        if source_index.is_file() and not (run / "hypothesis_dedup.json").is_file():
            history = json.loads(source_index.read_text(encoding="utf-8"))
            _write_json(
                run / "hypothesis_dedup.json",
                {
                    "classification": "DOCUMENTARY_DEDUP_ONLY_NO_NEW_SEARCH",
                    "phase9_20_experiments": history.get("experiments", []),
                    "feature_definition_index": history.get(
                        "feature_definition_index", {}
                    ),
                    "phase22_no_hypothesis_passed": True,
                    "phase23_policy": "Do not rename the previously inspected XAU transformations as new hypotheses.",
                },
            )
        _write_json(
            run / "model_infrastructure_capability.json", infrastructure_capability()
        )
    _write_json(run / "run_summary.json", result)
    manifest = _manifest(run)
    result["manifest_artifact_count"] = manifest["artifact_count"]
    return result
