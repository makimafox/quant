"""Build macro candidate transforms from the frozen Phase 72 descriptive matrix.

No warehouse access, target construction, or empirical model fitting occurs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "research/features/matrices/2026-11-13_snapshot_783/macro_indicators.csv"
OUT = Path(__file__).resolve().parent
WINDOWS = {"CPIAUCSL": 12, "DFF": 60, "DFII10": 60}


def build(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"dataset_id", "instrument_id", "observation_timestamp", "source_snapshot_id",
                "availability_status", "macro_native_change@1.0.0", "macro_change_acceleration@1.0.0"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing required matrix columns: {sorted(missing)}")
    if set(frame.source_snapshot_id) != {"783:783:"}:
        raise ValueError("unexpected or mixed source snapshot")
    if set(frame.availability_status) != {"HISTORICAL_DESCRIPTIVE_ONLY"}:
        raise ValueError("unexpected availability classification")
    frame = frame.copy()
    frame["observation_timestamp"] = pd.to_datetime(frame.observation_timestamp, errors="raise")
    frame["macro_native_change@1.0.0"] = pd.to_numeric(frame["macro_native_change@1.0.0"], errors="coerce")
    frame["macro_change_acceleration@1.0.0"] = pd.to_numeric(frame["macro_change_acceleration@1.0.0"], errors="coerce")
    if frame.duplicated(["instrument_id", "observation_timestamp"]).any():
        raise ValueError("duplicate series/date rows")
    outputs = []
    for series, g in frame.groupby("instrument_id", sort=True):
        if series not in WINDOWS:
            raise ValueError(f"unexpected series: {series}")
        g = g.sort_values("observation_timestamp").copy()
        change = g["macro_native_change@1.0.0"]
        accel = g["macro_change_acceleration@1.0.0"]
        w = WINDOWS[series]
        # Require an uninterrupted month sequence for monthly CPI windows.
        contiguous = pd.Series(True, index=g.index)
        if series == "CPIAUCSL":
            month_id = g.observation_timestamp.dt.year * 12 + g.observation_timestamp.dt.month
            contiguous = month_id.diff().eq(1)
            # Each rolling window is valid only if every adjacent month is present.
            window_ok = contiguous.rolling(w - 1, min_periods=w - 1).sum().eq(w - 1)
        else:
            window_ok = pd.Series(True, index=g.index)

        abs_change = change.abs()
        denom = abs_change.rolling(w, min_periods=w).median()
        shock = (change / denom).where(denom.gt(0))
        gross = abs_change.rolling(w, min_periods=w).sum()
        signed = change.rolling(w, min_periods=w).sum()
        imbalance = (signed / gross).where(gross.gt(0))
        # Normalize current acceleration against trailing change dispersion known
        # before the current observation; no same-row scale adaptation.
        past_scale = change.shift(1).rolling(w, min_periods=w).std(ddof=0)
        accel_shock = (accel / past_scale).where(past_scale.gt(0))
        if series == "CPIAUCSL":
            shock = shock.where(window_ok)
            imbalance = imbalance.where(window_ok)
            accel_shock = accel_shock.where(window_ok)
        outputs.append(pd.DataFrame({
            "dataset_id": "public.macro_indicators",
            "series_id": series,
            "observation_timestamp": g.observation_timestamp.dt.strftime("%Y-%m-%d"),
            "source_snapshot_id": g.source_snapshot_id,
            "availability_status": g.availability_status,
            "macro_change_shock_scale": shock.to_numpy(),
            "macro_change_magnitude_imbalance": imbalance.to_numpy(),
            "macro_acceleration_prior_scale": accel_shock.to_numpy(),
        }, index=g.index))
    return pd.concat(outputs).sort_index()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raw = SOURCE.read_bytes()
    matrix = pd.read_csv(SOURCE)
    result = build(matrix)
    dest = OUT / "macro_candidate_features_snapshot_783.csv"
    result.to_csv(dest, index=False, float_format="%.12g")
    print(f"source_sha256={hashlib.sha256(raw).hexdigest()}")
    print(f"output_sha256={sha256(dest)}")
    print(f"rows={len(result)}")
    for col in ("macro_change_shock_scale", "macro_change_magnitude_imbalance", "macro_acceleration_prior_scale"):
        print(f"{col}_nonmissing={int(result[col].notna().sum())}")
