"""Gold, Silver, and market feature assembly plus frozen dataset creation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.eda.datasets import export_dataset, load_dataset
from quant.features.gold import GOLD_FEATURE_COLUMNS, build_gold_features
from quant.features.market import build_market_features
from quant.features.silver import build_silver_features


MODEL_FEATURE_LAG_OBSERVATIONS = 1
MODEL_FEATURE_GROUPS = (
    "all_gold_features",
    "all_silver_features",
    "all_market_features",
)
MODEL_CONFIG_VERSION = "gold_all_features_lagged_v2"


def build_model_feature_matrix(
    gold_features: pd.DataFrame,
    silver_features: pd.DataFrame,
    market_features: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """Align every feature builder output to Gold dates and lag one Gold row.

    The lag avoids using same-label-day Silver and market observations as Gold
    predictors. It is a conservative row-order rule, not proof of source-clock
    availability; that evidence is absent from the warehouse.
    """
    if "trade_date" not in gold_features:
        raise ValueError("gold_features is missing trade_date")
    required_gold = set(GOLD_FEATURE_COLUMNS)
    missing_gold = sorted(required_gold.difference(gold_features.columns))
    if missing_gold:
        raise ValueError(f"gold_features is missing candidate columns: {missing_gold}")
    dates = pd.to_datetime(gold_features["trade_date"], errors="coerce")
    if (
        dates.isna().any()
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("Gold trade_date must be valid, unique, and chronological")

    features = gold_features.loc[:, GOLD_FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    for label, external in (("silver", silver_features), ("market", market_features)):
        if "trade_date" not in external:
            raise ValueError(f"{label}_features is missing trade_date")
        panel = external.copy()
        panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="coerce")
        if (
            panel["trade_date"].isna().any()
            or panel["trade_date"].duplicated().any()
            or not panel["trade_date"].is_monotonic_increasing
        ):
            raise ValueError(
                f"{label}_features trade_date must be valid, unique, and chronological"
            )
        columns = [column for column in panel.columns if column != "trade_date"]
        panel = panel.set_index("trade_date").reindex(dates)
        panel.columns = [f"{label}_{column}" for column in columns]
        features = pd.concat(
            [features.reset_index(drop=True), panel.reset_index(drop=True)], axis=1
        )
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    return dates.reset_index(drop=True), features.shift(MODEL_FEATURE_LAG_OBSERVATIONS)


def chronological_fit_tuning_indices(
    train_indices: np.ndarray,
    *,
    horizon: int,
    tuning_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split development rows into past fit, purged boundary, and later tuning."""
    indices = np.asarray(train_indices, dtype=int)
    if (
        indices.ndim != 1
        or len(indices) < 4
        or np.any(np.diff(indices) <= 0)
        or isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
        or not np.isfinite(tuning_fraction)
        or not 0 < tuning_fraction < 1
    ):
        raise ValueError(
            "invalid chronological training rows, horizon, or tuning fraction"
        )
    tuning_count = max(1, int(np.ceil(len(indices) * tuning_fraction)))
    tuning_start = len(indices) - tuning_count
    fit_end = max(0, tuning_start - horizon)
    fit_indices = indices[:fit_end]
    purged_indices = indices[fit_end:tuning_start]
    tuning_indices = indices[tuning_start:]
    if len(fit_indices) < 2 or len(tuning_indices) == 0:
        raise ValueError("time-ordered AutoGluon fit/tuning split leaves too few rows")
    if fit_indices[-1] + horizon >= tuning_indices[0]:
        raise ValueError("fit target interval overlaps the tuning block")
    return fit_indices, tuning_indices, purged_indices


def build_gold_model_dataset(
    gold_features: pd.DataFrame,
    silver_features: pd.DataFrame,
    market_features: pd.DataFrame,
    dataset_dir: str | Path,
    *,
    horizon: int = 1,
    train_fraction: float = 0.8,
    source_sha256: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build a Gold price target from aligned Gold, Silver, and market features.

    ``gold_features`` is the Gold feature builder output with observed
    ``gold_close`` joined from the same market-price snapshot. All-null
    candidate columns are omitted; other missing values are retained for
    training-only imputation.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive number of observations")
    if len(source_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in source_sha256.lower()
    ):
        raise ValueError("source_sha256 must be a SHA-256 hex digest")
    required = {"trade_date", "gold_close", *GOLD_FEATURE_COLUMNS}
    missing = sorted(required.difference(gold_features.columns))
    if missing:
        raise ValueError(f"gold_features is missing required columns: {missing}")

    frame = gold_features.copy()
    frame = frame.reset_index(drop=True)
    dates, features = build_model_feature_matrix(
        frame, silver_features, market_features
    )
    close = pd.to_numeric(frame["gold_close"], errors="coerce")
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("gold_close must be finite and positive")

    features = features.loc[:, features.notna().any(axis=0)]
    target = np.log(close.shift(-horizon) / close).rename("forward_log_return")
    usable = target.notna() & np.isfinite(target) & features.notna().any(axis=1)
    features = features.loc[usable].reset_index(drop=True)
    target = target.loc[usable].reset_index(drop=True)
    observation_dates = dates.loc[usable].dt.strftime("%Y-%m-%d").reset_index(drop=True)
    canonical_indices = np.flatnonzero(usable.to_numpy()).astype(int)
    target_dates = (
        dates.shift(-horizon).loc[usable].dt.strftime("%Y-%m-%d").reset_index(drop=True)
    )
    feature_dates = (
        dates.shift(MODEL_FEATURE_LAG_OBSERVATIONS)
        .loc[usable]
        .dt.strftime("%Y-%m-%d")
        .reset_index(drop=True)
    )
    origin_prices = close.loc[usable].reset_index(drop=True)
    target_prices = close.shift(-horizon).loc[usable].reset_index(drop=True)
    row_run_id = run_id or Path(dataset_dir).name
    metadata = pd.DataFrame(
        {
            "instrument_id": "XAUUSD",
            "source_id": "warehouse_market_macro_cot",
            "canonical_timeline_index": canonical_indices,
            "observation_date": observation_dates,
            "feature_observation_date": feature_dates,
            "timing_status": "UNVERIFIED_OBSERVATION_LABEL",
            "feature_known_at_status": "ONE_GOLD_OBSERVATION_LAG_SOURCE_CLOCKS_UNVERIFIED",
            "origin_gold_close": origin_prices,
            "target_gold_close": target_prices,
            "target_end_observation_label": target_dates,
            "target_horizon_observations": horizon,
            "run_id": row_run_id,
            "config_version": MODEL_CONFIG_VERSION,
        }
    )
    contract = export_dataset(
        features,
        target,
        metadata,
        dataset_dir,
        mode="exploratory_unverified",
        provenance={
            "evidence": {
                "classification": "EXPLORATORY_UNVERIFIED_SOURCE_CLOCKS",
                "source_file_sha256": source_sha256,
                "source_label": "warehouse_market_macro_cot",
                "instrument_label": "XAUUSD",
            },
            "processing_config": {
                "feature_builders": [
                    "quant.features.gold.build_gold_features",
                    "quant.features.silver.build_silver_features",
                    "quant.features.market.build_market_features",
                ],
                "feature_groups": list(MODEL_FEATURE_GROUPS),
                "candidate_gold_feature_columns": list(GOLD_FEATURE_COLUMNS),
                "feature_columns": list(features.columns),
                "excluded_all_null_features": sorted(
                    (
                        set(GOLD_FEATURE_COLUMNS)
                        | {
                            f"silver_{column}"
                            for column in silver_features.columns
                            if column != "trade_date"
                        }
                        | {
                            f"market_{column}"
                            for column in market_features.columns
                            if column != "trade_date"
                        }
                    )
                    - set(features.columns)
                ),
                "feature_lag_gold_observations": MODEL_FEATURE_LAG_OBSERVATIONS,
                "feature_availability_policy": "combined feature rows lagged by one Gold observation; row labels are not authenticated source clocks",
                "target_formula": f"log(gold_close[t+{horizon}] / gold_close[t]); converted back to price for reporting",
                "target_horizon_observations": horizon,
                "timing_status": "observation labels only; source clocks unverified",
                "run_id": row_run_id,
            },
        },
        development_train_fraction=train_fraction,
        target_horizon_observations=horizon,
    )
    # Keep the complete observation timeline alongside the feature-filtered
    # modeling rows. This is needed for exact horizon purging and backtests
    # when early or sparse feature rows have been omitted from X/y/metadata.
    canonical_timeline = pd.DataFrame(
        {
            "canonical_timeline_index": np.arange(len(frame), dtype=int),
            "observation_date": dates.dt.strftime("%Y-%m-%d"),
            "gold_close": close.to_numpy(float),
        }
    )
    timeline_path = Path(dataset_dir) / "canonical_timeline.csv"
    canonical_timeline.to_csv(timeline_path, index=False, float_format="%.17g")
    timeline_digest = hashlib.sha256(timeline_path.read_bytes()).hexdigest()
    contract["canonical_timeline"] = {
        "path": timeline_path.name,
        "sha256": timeline_digest,
        "bytes": timeline_path.stat().st_size,
        "rows": len(canonical_timeline),
    }
    contract_path = Path(dataset_dir) / "contract.json"
    contract_path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_path = Path(dataset_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"][timeline_path.name] = {
        "sha256": timeline_digest,
        "bytes": timeline_path.stat().st_size,
    }
    manifest["artifacts"][contract_path.name] = {
        "sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "bytes": contract_path.stat().st_size,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return contract


def build_warehouse_feature_frames(
    market_prices: pd.DataFrame,
    macro_indicators: pd.DataFrame,
    cot_positioning: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the full Gold, Silver, and market candidate matrices from source rows."""
    gold = build_gold_features(market_prices, macro_indicators, cot_positioning)
    gold_closes = market_prices.loc[
        market_prices["symbol"].astype(str).eq("XAUUSD"),
        [
            "trade_date",
            "close",
            *(["price_status"] if "price_status" in market_prices else []),
        ],
    ].copy()
    gold_closes["trade_date"] = (
        pd.to_datetime(gold_closes["trade_date"], errors="coerce", utc=True)
        .dt.tz_convert(None)
        .dt.normalize()
    )
    gold_closes["close"] = pd.to_numeric(gold_closes["close"], errors="coerce")
    if "price_status" in gold_closes:
        gold_closes = gold_closes.loc[
            gold_closes["price_status"].astype(str).eq("observed")
        ]
    gold_closes = gold_closes.loc[
        gold_closes["trade_date"].notna() & gold_closes["close"].gt(0),
        ["trade_date", "close"],
    ]
    if gold_closes["trade_date"].duplicated().any():
        raise ValueError("market_prices contains duplicate observed XAUUSD dates")
    gold = gold.merge(
        gold_closes.rename(columns={"close": "gold_close"}),
        on="trade_date",
        how="left",
        validate="one_to_one",
    )
    silver = build_silver_features(market_prices)
    market = build_market_features(market_prices)
    return gold, silver, market


def _is_compatible_dataset(
    dataset_path: Path, horizon: int, train_fraction: float
) -> bool:
    """Only reuse a frozen dataset built with this feature and lag protocol."""
    contract = load_dataset(dataset_path, mode="exploratory_unverified")[3]
    config = (
        contract.get("provenance", {}).get("evidence", {}).get("processing_config", {})
    )
    if (
        config.get("feature_groups") != list(MODEL_FEATURE_GROUPS)
        or config.get("candidate_gold_feature_columns") != list(GOLD_FEATURE_COLUMNS)
        or config.get("feature_lag_gold_observations") != MODEL_FEATURE_LAG_OBSERVATIONS
    ):
        return False
    split_path = dataset_path / contract["development_split"]["path"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    return split.get("target_horizon_observations") == horizon and np.isclose(
        split.get("train_fraction_before_horizon_purge", float("nan")),
        train_fraction,
        rtol=0,
        atol=1e-12,
    )
