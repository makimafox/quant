"""Ingest, clean, and conservatively align macro-specific training features.

The public FRED observation CSV contains observation dates, but not the exact
publication timestamp or historical first-release vintage.  This pipeline
therefore uses explicit conservative lags and labels its output
``PIT_CONSERVATIVE`` rather than claiming verified release-time provenance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data.sources.fred_fetch import FredSource


ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / "src" / "quant" / "data" / "raw" / "macro_enrichment"
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
SERIES = ("DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL", "CPIAUCSL")
DAILY_SERIES = ("DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL")


def _safe_name(symbol: str) -> str:
    return symbol.replace("=", "_").replace("^", "").replace("/", "_").replace(".", "_")


def _raw_path(symbol: str) -> Path:
    enrichment_path = RAW / f"{_safe_name(symbol)}_raw.csv"
    if enrichment_path.exists() and enrichment_path.stat().st_size > 0:
        return enrichment_path
    return ROOT / "src" / "quant" / "data" / "raw" / f"{_safe_name(symbol)}_raw.csv"


def ingest_missing_sources() -> list[Path]:
    """Fetch only missing FRED raw files through the public CSV endpoint."""
    RAW.mkdir(parents=True, exist_ok=True)
    source = FredSource()
    paths: list[Path] = []
    for symbol in SERIES:
        path = RAW / f"{_safe_name(symbol)}_raw.csv"
        if not path.exists() or path.stat().st_size == 0:
            result = source.fetch_raw(symbol)
            result.data.to_csv(path, index=False)
        paths.append(path)
    return paths


def clean_macro_sources() -> pd.DataFrame:
    """Preserve native FRED observations without interpolation or filling."""
    frames: list[pd.DataFrame] = []
    for symbol in SERIES:
        path = _raw_path(symbol)
        frame = pd.read_csv(path, dtype={"date": "string", "value": "string"})
        required = {"date", "value", "symbol", "source", "ingested_at"}
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        if not frame["symbol"].eq(symbol).all() or not frame["source"].eq("fred").all():
            raise ValueError(f"{path.name} has unexpected source metadata")
        frame["obs_date"] = pd.to_datetime(frame["date"], errors="coerce")
        if frame["obs_date"].isna().any():
            raise ValueError(f"{path.name} contains invalid observation dates")
        frame["value"] = pd.to_numeric(frame["value"].replace(".", pd.NA), errors="coerce")
        if frame["obs_date"].duplicated().any():
            raise ValueError(f"{path.name} contains duplicate observation dates")
        frame["series_id"] = symbol
        frame["value_status"] = np.where(frame["value"].isna(), "source_missing", "observed")
        frame["source_obs_date"] = frame["obs_date"]
        frame["availability_status"] = "observation_date_only"
        frames.append(
            frame[
                [
                    "obs_date",
                    "series_id",
                    "value",
                    "value_status",
                    "source",
                    "ingested_at",
                    "source_obs_date",
                    "availability_status",
                ]
            ]
        )
    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["series_id", "obs_date"], kind="stable")
        .reset_index(drop=True)
    )
    if not result["value"].isna().eq(result["value_status"].eq("source_missing")).all():
        raise ValueError("macro value/status columns are inconsistent")
    CLEANED.mkdir(parents=True, exist_ok=True)
    result.to_csv(CLEANED / "cleaned_macro_enrichment.csv", index=False)
    return result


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
    ].sort_values("obs_date")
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
    ].sort_values("obs_date")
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


def build_macro_specific_features() -> pd.DataFrame:
    """Build safe macro features aligned to gold sessions and all horizons."""
    enrichment = pd.read_csv(
        CLEANED / "cleaned_macro_enrichment.csv", parse_dates=["obs_date", "source_obs_date"]
    )
    daily = pd.read_csv(CLEANED / "quant_daily_features.csv", parse_dates=["trade_date"])
    frame = pd.DataFrame({"trade_date": daily["trade_date"].sort_values().unique()})
    for symbol in DAILY_SERIES:
        aligned = _asof_daily(enrichment, frame["trade_date"], symbol=symbol, lag_days=1)
        frame = frame.merge(aligned, on="trade_date", how="left", validate="one_to_one")
    cpi = _asof_monthly(enrichment, frame["trade_date"], symbol="CPIAUCSL", lag_months=2)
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
        (frame["DFII10"] - frame["DFII10"].rolling(720, min_periods=720).mean())
        / frame["DFII10"].rolling(720, min_periods=720).std()
    )
    for horizon in (1, 5, 20):
        frame[f"nominal_yield_change_{horizon}"] = frame["DGS10"].diff(horizon)
        frame[f"real_yield_change_{horizon}"] = frame["DFII10"].diff(horizon)
        frame[f"policy_rate_change_{horizon}"] = frame["DFF"].diff(horizon)
        frame[f"cpi_momentum_{horizon}"] = frame["cpi_mom"].diff(horizon)
        frame[f"yield_curve_breakeven_change_{horizon}"] = (
            frame["yield_curve_breakeven_10y"].diff(horizon)
        )
    derived_columns = [
        "yield_curve_breakeven_10y",
        "term_policy_spread",
        "fed_target_mid",
        "fed_target_width",
        "fed_target_gap",
        "real_policy_rate_ex_post",
        "real_yield_zscore_720",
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
    frame["warmup_features"] = frame[derived_columns].isna().apply(
        lambda row: ";".join(row.index[row].tolist()), axis=1
    )
    frame["warmup_feature_count"] = frame["warmup_features"].str.count(";").add(
        frame["warmup_features"].str.len().gt(0).astype(int)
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
    frame.to_csv(CLEANED / "macro_specific_features.csv", index=False)
    return frame


def build_modeling_handoff(features: pd.DataFrame) -> dict[str, object]:
    """Write a fail-closed handoff manifest for the modeling team."""
    metadata_columns = {
        column
        for column in features.columns
        if column == "trade_date"
        or column.endswith("_source_obs_date")
        or column.endswith("_availability_status")
        or column.endswith("_age_days")
        or column.endswith("_age_months")
        or column in {
            "availability_status",
            "warmup_features",
            "warmup_feature_count",
            "source_missing_feature_count",
            "row_status",
        }
    }
    feature_columns = [column for column in features.columns if column not in metadata_columns]
    warmup = {
        column: int(features[column].isna().sum())
        for column in feature_columns
        if features[column].isna().any()
    }
    non_finite = [
        column
        for column in feature_columns
        if not pd.to_numeric(features[column], errors="coerce").dropna().map(np.isfinite).all()
    ]
    manifest: dict[str, object] = {
        "schema_version": "1.0.0",
        "dataset": "macro_specific_features",
        "feature_file": "macro_specific_features.csv",
        "rows": int(len(features)),
        "feature_columns": feature_columns,
        "metadata_columns": sorted(metadata_columns),
        "availability_status": "PIT_CONSERVATIVE",
        "modeling_status": "READY_FOR_MODELING_CANDIDATE",
        "pit_verified_status": "BLOCKED",
        "pit_verified_blockers": [
            "FRED public observations do not provide authenticated publication timestamps",
            "historical first-release vintage evidence is not attached to every observation",
            "expectation and release-time sources are absent for surprise/event features",
        ],
        "warmup_missing_rows": warmup,
        "row_status_counts": features["row_status"].value_counts().to_dict(),
        "row_status_policy": {
            "READY": "all generated feature values are present",
            "WARMUP": "only trailing-window calculations are unavailable; not source missing",
            "SOURCE_MISSING": "one or more aligned source values are unavailable",
        },
        "non_finite_feature_columns": non_finite,
        "required_modeling_actions": [
            "drop only documented warm-up rows inside each training fold",
            "fit imputation/scaling/selection within chronological training folds",
            "keep PIT_CONSERVATIVE label in experiment metadata",
            "do not promote this artifact to VERIFIED_PIT_TRAINABLE",
        ],
        "blocked_feature_families": [
            "policy_surprise",
            "cpi_surprise",
            "FOMC_event",
            "CPI_release_event",
            "expectation_based_features",
        ],
    }
    path = CLEANED / "macro_modeling_handoff.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return manifest


def build_conservative_model_ready(features: pd.DataFrame) -> pd.DataFrame:
    """Export only complete rows; retain the conservative PIT classification."""
    ready = features.loc[features["row_status"].eq("READY")].copy()
    if ready.empty:
        raise ValueError("no complete rows are available for the conservative model-ready export")
    feature_columns = [
        column
        for column in features.columns
        if column not in {"row_status", "warmup_features", "warmup_feature_count",
                          "source_missing_feature_count"}
    ]
    output = ready[feature_columns].reset_index(drop=True)
    if output.isna().any().any():
        missing = output.columns[output.isna().any()].tolist()
        raise ValueError(f"model-ready export contains unexpected missing values: {missing}")
    path = CLEANED / "macro_model_ready_conservative.csv"
    output.to_csv(path, index=False)
    feature_columns = [
        column for column in features.columns
        if column in {
            "DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL", "CPIAUCSL",
            "cpi_yoy", "cpi_mom", "yield_curve_breakeven_10y",
            "term_policy_spread", "fed_target_mid", "fed_target_width",
            "fed_target_gap", "real_policy_rate_ex_post", "real_yield_zscore_720",
            *[
                f"{prefix}_{horizon}"
                for horizon in (1, 5, 20)
                for prefix in (
                    "nominal_yield_change", "real_yield_change",
                    "policy_rate_change", "cpi_momentum",
                    "yield_curve_breakeven_change",
                )
            ],
        }
    ]
    train_matrix = output[["trade_date", *feature_columns]]
    train_matrix.to_csv(CLEANED / "macro_model_ready_train.csv", index=False)
    return output


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    ingest_missing_sources()
    cleaned = clean_macro_sources()
    features = build_macro_specific_features()
    handoff = build_modeling_handoff(features)
    ready = build_conservative_model_ready(features)
    handoff["model_ready_file"] = "macro_model_ready_conservative.csv"
    handoff["model_ready_rows"] = int(len(ready))
    handoff["model_ready_status"] = "READY_FOR_MODELING_CONSERVATIVE_ONLY"
    (CLEANED / "macro_modeling_handoff.json").write_text(
        json.dumps(handoff, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return cleaned, features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ingest", action="store_true", help="Use existing raw files only")
    args = parser.parse_args()
    if not args.no_ingest:
        ingest_missing_sources()
    clean_macro_sources()
    output = build_macro_specific_features()
    handoff = build_modeling_handoff(output)
    ready = build_conservative_model_ready(output)
    handoff["model_ready_file"] = "macro_model_ready_conservative.csv"
    handoff["model_ready_rows"] = int(len(ready))
    handoff["model_ready_status"] = "READY_FOR_MODELING_CONSERVATIVE_ONLY"
    (CLEANED / "macro_modeling_handoff.json").write_text(
        json.dumps(handoff, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(f"cleaned_macro_enrichment.csv: {len(pd.read_csv(CLEANED / 'cleaned_macro_enrichment.csv')):,} rows")
    print(f"macro_specific_features.csv: {len(output):,} rows, {len(output.columns):,} columns")
    print(f"macro_model_ready_conservative.csv: {len(ready):,} rows")
    print(f"modeling_status: {handoff['modeling_status']}; pit_verified_status: {handoff['pit_verified_status']}")
