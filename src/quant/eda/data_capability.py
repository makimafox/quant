"""Inventory local source capabilities without certifying source availability."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


CAPABILITY_VERSION = "1.0.0"
REQUIRED_MARKET_FIELDS = (
    "trade_date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "source",
)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_ohlc(frame: pd.DataFrame) -> dict[str, int]:
    """Count missing, invalid and internally inconsistent OHLC observations."""
    columns = ["open", "high", "low", "close"]
    if any(c not in frame for c in columns):
        raise ValueError("OHLC audit requires open, high, low and close")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    positive = (numeric > 0).all(axis=1).to_numpy()
    coherent = (
        (numeric.low <= numeric[["open", "close"]].min(axis=1))
        & (numeric.high >= numeric[["open", "close"]].max(axis=1))
        & (numeric.low <= numeric.high)
    ).to_numpy()
    return {
        "rows": int(len(frame)),
        "missing_or_nonfinite": int((~finite).sum()),
        "nonpositive": int((finite & ~positive).sum()),
        "ordering_violations": int((finite & ~coherent).sum()),
    }


def _read_source(
    path: Path, key: str, date: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"required source dataset not found: {path}")
    frame = pd.read_csv(path)
    if key not in frame or date not in frame:
        raise ValueError(f"{path}: missing required {key}/{date} fields")
    labels = frame[date].astype("string")
    if labels.isna().any() or not labels.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError(
            f"{path}: {date} must contain date-only labels; no clock is inferred"
        )
    parsed = pd.to_datetime(labels, format="%Y-%m-%d", errors="raise")
    if frame.duplicated([key, date]).any():
        raise ValueError(f"{path}: duplicate {key}/{date} keys")
    record = {
        "path": str(path),
        "sha256": _hash(path),
        "bytes": path.stat().st_size,
        "rows": int(len(frame)),
        "fields": list(frame.columns),
        "coverage": {"first_label": str(labels.min()), "last_label": str(labels.max())},
        "timezone_semantics": "date labels only; event/availability clocks not established",
        "bar_completion_semantics": "UNVERIFIED",
        "known_at_evidence": "UNAVAILABLE",
        "history_revision_evidence": "UNAVAILABLE",
        "license_status": "UNVERIFIED",
        "strict_pit_status": "PIT_BLOCKED",
        "duplicate_keys": 0,
        "observation_label_parsing": "date-only validation; no timezone localization",
    }
    if parsed.isna().any():
        raise ValueError(f"{path}: invalid observation label")
    return frame, record


def inspect_capabilities(repo_root: str | Path) -> dict[str, Any]:
    """Inspect known cleaned files; never infer PIT eligibility from row labels."""
    root = Path(repo_root).resolve()
    clean = root / "src/quant/data/cleaned"
    market, market_meta = _read_source(
        clean / "cleaned_market_prices.csv", "symbol", "trade_date"
    )
    missing = sorted(set(REQUIRED_MARKET_FIELDS) - set(market.columns))
    if missing:
        raise ValueError(f"market input missing required fields: {missing}")
    gold = market.loc[market.symbol.astype(str).eq("XAUUSD")].copy()
    if gold.empty:
        raise ValueError("market input contains no XAUUSD observations")
    gold = gold.sort_values("trade_date", kind="stable")
    records: list[dict[str, Any]] = []
    for symbol, group in market.groupby("symbol", sort=True):
        is_gold = str(symbol) == "XAUUSD"
        record = dict(market_meta)
        record.update(
            {
                "instrument": str(symbol),
                "rows": int(len(group)),
                "coverage": {
                    "first_label": str(group.trade_date.min()),
                    "last_label": str(group.trade_date.max()),
                },
                "frequency": "provider-labeled daily; session calendar unverified",
                "field_status": {
                    name: (
                        "OBSERVED"
                        if name
                        in {"trade_date", "open", "high", "low", "close", "volume"}
                        else "DERIVED"
                        if name in {"ohlc_valid", "volume_status", "price_status"}
                        else "UNVERIFIED"
                    )
                    for name in group.columns
                },
                "ohlc_audit": audit_ohlc(group),
                "allowable_usage": "unverified exploratory, causal prior-bar sensitivity only"
                if is_gold
                else "metadata/descriptive only; cross-market timing unknown",
                "blocking_reasons": [
                    "feed identity and instrument specification unauthenticated",
                    "bar completion and feature availability unknown",
                    "revision history and license not evidenced",
                ],
            }
        )
        if not is_gold:
            record["blocking_reasons"].append(
                "cross-market session/availability alignment not authenticated"
            )
        records.append(record)
    for filename, key, date, frequency in (
        (
            "cleaned_macro_indicators.csv",
            "series_id",
            "obs_date",
            "daily/monthly native observations",
        ),
        (
            "cleaned_cot_positioning.csv",
            "commodity",
            "report_date",
            "weekly report reference periods",
        ),
    ):
        path = clean / filename
        if not path.exists():
            records.append(
                {
                    "path": str(path),
                    "instrument": None,
                    "strict_pit_status": "PIT_BLOCKED",
                    "status": "UNAVAILABLE",
                    "allowable_usage": "none",
                    "blocking_reasons": ["source file absent"],
                }
            )
            continue
        data, meta = _read_source(path, key, date)
        for instrument, group in data.groupby(key, sort=True):
            record = dict(meta)
            native_frequency = {
                "CPIAUCSL": "monthly reference observations",
                "DFF": "daily reference observations",
                "DFII10": "weekday reference observations",
            }.get(str(instrument), frequency)
            record.update(
                {
                    "instrument": str(instrument),
                    "frequency": native_frequency,
                    "rows": int(len(group)),
                    "coverage": {
                        "first_label": str(group[date].min()),
                        "last_label": str(group[date].max()),
                    },
                    "field_status": {
                        column: (
                            "DERIVED"
                            if column in {"value_status", "net_speculative_position"}
                            else "UNVERIFIED"
                            if column in {"source", "ingested_at"}
                            else "OBSERVED"
                        )
                        for column in group.columns
                    },
                    "allowable_usage": "metadata/descriptive only",
                    "blocking_reasons": [
                        "historical release/availability and vintage clocks missing",
                        "license and revision policy unverified",
                    ],
                }
            )
            records.append(record)
    panel_path = clean / "quant_daily_features.csv"
    if panel_path.exists():
        panel, panel_meta = _read_source(panel_path, "trade_date", "trade_date")
        panel_meta.update(
            {
                "instrument": "date-aligned multi-source panel",
                "frequency": "derived daily panel",
                "field_status": {column: "DERIVED" for column in panel.columns},
                "allowable_usage": "metadata/descriptive only; aligned rows are not point-in-time evidence",
                "blocking_reasons": [
                    "source clocks and revisions unverified",
                    "panel carries mixed-frequency fields",
                ],
            }
        )
        records.append(panel_meta)
    raw_dir = root / "src/quant/data/raw"
    raw_sources = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": _hash(path),
            "fields": list(pd.read_csv(path, nrows=0).columns),
            "status": "OBSERVED",
            "availability_status": "UNVERIFIED",
        }
        for path in sorted(raw_dir.glob("*.csv"))
    ]
    return {
        "version": CAPABILITY_VERSION,
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": "NOT VALIDATED / NOT FOR TRADING",
        "strict_pit_status": "PIT_BLOCKED",
        "strict_pit_override_available": False,
        "gold_ohlc_audit": audit_ohlc(gold),
        "gold_equal_prior_close_rows": int(gold.close.eq(gold.close.shift()).sum()),
        "intraday_and_bid_ask": "UNAVAILABLE in audited raw and cleaned schemas",
        "raw_sources": raw_sources,
        "records": records,
    }
