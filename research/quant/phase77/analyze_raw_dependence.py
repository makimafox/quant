"""Replay registered Phase 77 descriptive OHLC dependence analyses.

The command reads only the authorized warehouse table in a repeatable,
read-only transaction. It verifies the cohort fingerprint before calculating
any estimates, never writes extracted source rows, and writes only summary JSON
artifacts under research/quant/phase77/.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from quant.eda.features.dataset_catalog import build_multi_dataset_feature_registry
from quant.eda.features.price_structure import build_price_structure_features
from quant.eda.features.temporal_diagnostics import first_difference, lag_correlation
from quant.eda.features.volatility_dynamics import build_volatility_dynamics_features
from quant.eda.features.volatility_features import build_volatility_features


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase77"
LAGS = (1, 5, 20, 21, 40, 42)
BLOCKS = (20, 40, 80)
BOOTSTRAP_REPLICATES = 300
MIN_BOOTSTRAP_ROWS = 160
MIN_BOOTSTRAP_PAIRS = 80


def exact_lag_acf(values, lag: int) -> dict:
    """Pearson ACF at exact source-row distance; missing rows are not bridged."""
    estimate, pair_count = lag_correlation(np.asarray(values, dtype=float), lag)
    return {"estimate": finite_or_none(estimate), "pairwise_n": int(pair_count)}


def finite_or_none(value):
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def pairwise_correlation(left, right) -> dict:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    n = int(valid.sum())
    if n < 2 or np.ptp(a[valid]) == 0 or np.ptp(b[valid]) == 0:
        return {"estimate": None, "pairwise_n": n}
    return {"estimate": float(np.corrcoef(a[valid], b[valid])[0, 1]), "pairwise_n": n}


def raw_transforms(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Return exact-row raw transforms from quality-valid OHLC observations."""
    frame = bars.sort_values("trade_date", kind="stable").reset_index(drop=True).copy()
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    coherent = (
        frame["ohlc_valid"].astype(bool)
        & frame["price_status"].eq("observed")
        & np.isfinite(frame[["open", "high", "low", "close"]]).all(axis=1)
        & frame["low"].gt(0)
        & frame["close"].gt(0)
    )
    close = frame["close"].where(coherent)
    high, low = frame["high"].where(coherent), frame["low"].where(coherent)
    returns = np.log(close).diff().to_numpy(dtype=float)
    log_range = np.log(high / low).to_numpy(dtype=float)
    scaled_range = ((high - low) / close).to_numpy(dtype=float)
    return frame, {
        "log_return": returns,
        "absolute_log_return": np.abs(returns),
        "squared_log_return": np.square(returns),
        "log_high_low_range": log_range,
        "close_scaled_range": scaled_range,
    }


def quantile(values, probability: float):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return finite_or_none(np.quantile(finite, probability)) if len(finite) else None


def chronological_halves(values) -> list[dict]:
    values = np.asarray(values, dtype=float)
    midpoint = len(values) // 2
    return [
        {
            "segment": label,
            "source_rows": len(part),
            "observed": int(np.isfinite(part).sum()),
            "lag1": exact_lag_acf(part, 1),
        }
        for label, part in (
            ("first_half", values[:midpoint]),
            ("second_half", values[midpoint:]),
        )
    ]


def series_summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return {
        "source_rows": len(values),
        "observed": int(len(finite)),
        "missing": int(len(values) - len(finite)),
        "mean": finite_or_none(np.mean(finite)) if len(finite) else None,
        "std_ddof1": finite_or_none(np.std(finite, ddof=1)) if len(finite) > 1 else None,
        "quantiles_01_25_50_75_99": {
            str(p): quantile(finite, p) for p in (0.01, 0.25, 0.50, 0.75, 0.99)
        },
        "acf": {str(lag): exact_lag_acf(values, lag) for lag in LAGS},
        "chronological_halves": chronological_halves(values),
    }


def return_tail_sensitivity(values) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) < 11:
        return {"status": "NOT_ESTIMATED", "reason": "fewer than 11 finite values"}
    low, high = np.quantile(finite, (0.01, 0.99))
    clipped = values.copy()
    valid = np.isfinite(clipped)
    clipped[valid] = np.clip(clipped[valid], low, high)
    return {
        "unmodified_lag1": exact_lag_acf(values, 1),
        "winsorized_lag1": exact_lag_acf(clipped, 1),
        "cutoffs_01_99": [float(low), float(high)],
        "interpretation": "Sensitivity only; winsorization changes the estimand and is not a correction.",
    }


def moving_block_interval(values, block_length: int, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    size = len(values)
    rng = np.random.default_rng(seed)
    block_count = math.ceil(size / block_length)
    estimates = []
    offsets = np.arange(block_length)
    for _ in range(BOOTSTRAP_REPLICATES):
        starts = rng.integers(0, size, size=block_count)
        indices = np.concatenate([(start + offsets) % size for start in starts])[:size]
        left, right = values[indices[:-1]], values[indices[1:]]
        valid = np.isfinite(left) & np.isfinite(right)
        if valid.sum() < 2 or np.ptp(left[valid]) == 0 or np.ptp(right[valid]) == 0:
            continue
        estimates.append(float(np.corrcoef(left[valid], right[valid])[0, 1]))
    return {
        "replicates": BOOTSTRAP_REPLICATES,
        "valid_replicates": len(estimates),
        "block_length_source_rows": block_length,
        "lower_2_5": quantile(estimates, 0.025),
        "median": quantile(estimates, 0.5),
        "upper_97_5": quantile(estimates, 0.975),
        "interpretation": "Conditional circular moving-block percentile sensitivity interval; not guaranteed coverage under nonstationarity.",
    }


def build_nonoverlap(values, required_history: int) -> list[dict]:
    values = np.asarray(values, dtype=float)
    output = []
    for offset in range(required_history):
        indices = np.arange(required_history - 1 + offset, len(values), required_history)
        sampled = values[indices]
        output.append({
            "offset_source_rows": offset,
            "selected_endpoints": len(indices),
            "valid_outputs": int(np.isfinite(sampled).sum()),
            "adjacent_disjoint_window_acf": exact_lag_acf(sampled, 1),
            "elapsed_source_row_spacing": required_history,
        })
    return output


def verified_read() -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((OUT / "raw_cohort_manifest.json").read_text())
    registry = build_multi_dataset_feature_registry()
    required = sorted({
        column
        for definition in registry.values()
        if definition.dataset_id == "public.market_prices"
        for column in definition.source_columns
    })
    sql = "SELECT " + ", ".join(f'"{column}"' for column in required)
    sql += " FROM public.market_prices ORDER BY symbol, trade_date"
    with get_engine().connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        read_only = connection.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        snapshot_id = connection.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        started = connection.execute(text("SELECT transaction_timestamp()")).scalar_one()
        bars = pd.read_sql(text(sql), connection)
        fingerprint = _frame_digest(bars.loc[:, required])
        if (
            read_only != "on"
            or snapshot_id != manifest["snapshot_id"]
            or len(bars) != manifest["row_count"]
            or fingerprint != manifest["registered_source_fingerprint_sha256"]
        ):
            connection.rollback()
            raise RuntimeError(
                "Cohort mismatch; no empirical estimates produced: "
                f"read_only={read_only}, snapshot={snapshot_id}, rows={len(bars)}, "
                f"fingerprint={fingerprint}"
            )
        connection.rollback()
    return bars, {
        "transaction_read_only": True,
        "snapshot_id": snapshot_id,
        "snapshot_started_at_utc": pd.Timestamp(started).isoformat(),
        "row_count": len(bars),
        "fingerprint_sha256": fingerprint,
        "fingerprint_matches_cohort_manifest": True,
    }


def analyze(bars: pd.DataFrame, verified: dict) -> dict[str, dict]:
    raw_per_instrument: dict[str, dict] = {}
    relationship_per_instrument: dict[str, dict] = {}
    uncertainty_per_instrument: dict[str, dict] = {}
    sequence = 0
    for symbol, original in bars.groupby("symbol", sort=True):
        frame, raw = raw_transforms(original)
        raw_per_instrument[str(symbol)] = {key: series_summary(value) for key, value in raw.items()}
        raw_per_instrument[str(symbol)]["extreme_sensitivity_raw_log_return"] = return_tail_sensitivity(raw["log_return"])

        features = pd.concat((
            build_volatility_features(frame, 20),
            build_price_structure_features(frame, 20),
            build_volatility_dynamics_features(frame, 20),
        ), axis=1)
        summaries = {}
        for name in features:
            values = features[name].to_numpy(dtype=float)
            history = 20 if name in ("parkinson_volatility_20", "garman_klass_volatility_20") else 21
            changes = first_difference(values)
            summaries[name] = {
                "required_history_source_rows": history,
                "summary": series_summary(values),
                "nonoverlap_offsets": build_nonoverlap(values, history),
                "feature_change": {
                    "definition": "Adjacent-row difference only when both feature values are finite; original source positions are retained.",
                    "summary": series_summary(changes),
                },
            }

        mappings = (
            ("realized_volatility_20", "absolute_log_return", "20-return root sum of squares vs current absolute close return"),
            ("realized_volatility_20", "squared_log_return", "20-return root sum of squares vs current squared close return"),
            ("parkinson_volatility_20", "log_high_low_range", "20-row root mean squared log range, scaled vs current log range"),
            ("garman_klass_volatility_20", "log_high_low_range", "20-row OHLC variance estimator vs current log range"),
            ("garman_klass_volatility_20", "close_scaled_range", "20-row OHLC variance estimator vs current close-scaled range"),
            ("log_range_autocorrelation_1_20", "log_high_low_range", "rolling 20-pair lag-one log-range correlation vs current log range"),
            ("price_path_efficiency_20", "log_return", "20-return path efficiency vs current log return"),
            ("price_directional_balance_20", "log_return", "20-return mean sign vs current log return"),
        )
        same_endpoint = {
            f"{feature}__vs__{raw_name}": {
                "definition": definition,
                "same_endpoint_correlation": pairwise_correlation(features[feature], raw[raw_name]),
            }
            for feature, raw_name, definition in mappings
        }
        matched = {}
        for raw_name, feature in (
            ("log_return", "realized_volatility_20"),
            ("absolute_log_return", "realized_volatility_20"),
            ("squared_log_return", "realized_volatility_20"),
            ("log_high_low_range", "parkinson_volatility_20"),
            ("log_high_low_range", "garman_klass_volatility_20"),
        ):
            matched[f"{raw_name}__vs__{feature}"] = {
                str(lag): {
                    "raw_input": exact_lag_acf(raw[raw_name], lag),
                    "feature_level": exact_lag_acf(features[feature], lag),
                    "interpretation": "Same row lag; estimates concern different mathematical series.",
                }
                for lag in LAGS
            }
        relationship_per_instrument[str(symbol)] = {
            "feature_scope": "Recomputed from the same fingerprint-verified cohort rows; no cross-snapshot joins.",
            "raw_feature_same_endpoint_correlations": same_endpoint,
            "matched_row_lag_acf": matched,
            "features": summaries,
        }

        uncertainty_per_instrument[str(symbol)] = {}
        for name in (
            "log_return", "absolute_log_return", "squared_log_return", "log_high_low_range",
            "realized_volatility_20", "parkinson_volatility_20", "garman_klass_volatility_20",
        ):
            values = raw[name] if name in raw else features[name].to_numpy(dtype=float)
            if len(values) < MIN_BOOTSTRAP_ROWS or np.isfinite(values).sum() < MIN_BOOTSTRAP_PAIRS:
                uncertainty_per_instrument[str(symbol)][name] = {
                    "status": "NOT_ESTIMATED",
                    "source_rows": len(values),
                    "observed": int(np.isfinite(values).sum()),
                    "reason": "below registered minimum rows or valid lag-one pairs",
                }
            else:
                sequence += 1
                uncertainty_per_instrument[str(symbol)][name] = {
                    "observed_lag1": exact_lag_acf(values, 1),
                    "moving_block_bootstrap": {
                        str(block): moving_block_interval(values, block, 7701 + sequence * 100 + block)
                        for block in BLOCKS
                    },
                }
        for name in features:
            changes = first_difference(features[name].to_numpy(dtype=float))
            label = f"feature_change__{name}"
            if len(changes) < MIN_BOOTSTRAP_ROWS or np.isfinite(changes).sum() < MIN_BOOTSTRAP_PAIRS:
                uncertainty_per_instrument[str(symbol)][label] = {
                    "status": "NOT_ESTIMATED", "source_rows": len(changes),
                    "observed": int(np.isfinite(changes).sum()),
                    "reason": "below registered minimum rows or valid lag-one pairs",
                }
            else:
                sequence += 1
                uncertainty_per_instrument[str(symbol)][label] = {
                    "observed_lag1": exact_lag_acf(changes, 1),
                    "moving_block_bootstrap": {
                        str(block): moving_block_interval(changes, block, 7701 + sequence * 100 + block)
                        for block in BLOCKS
                    },
                }
    generated = datetime.now(timezone.utc).isoformat()
    base = {
        "phase": 77,
        "generated_at_utc": generated,
        "research_classification": "HISTORICAL_DESCRIPTIVE_ONLY",
        "verified_cohort": verified,
        "protocol_path": "research/quant/phase77/research_protocol.json",
        "protocol_sha256": hashlib.sha256((OUT / "research_protocol.json").read_bytes()).hexdigest(),
        "cohort_manifest_sha256": hashlib.sha256((OUT / "raw_cohort_manifest.json").read_bytes()).hexdigest(),
        "input_rows_persisted": False,
        "database_source_mutated": False,
        "predictive_targets_or_models_used": False,
    }
    raw_out = {
        "_metadata": {**base, "methods": {"transforms": ["close log return", "absolute return", "squared return", "log(high/low)", "(high-low)/close"], "lags_source_rows": LAGS, "segments": "chronological halves per series"}},
        "per_instrument": raw_per_instrument,
        "limitations": ["Observation dates do not establish source publication or historical availability.", "Lag counts source observations, not calendar time.", "Descriptive dependence does not imply predictive value or uniquely separate market and measurement effects."],
    }
    relationship_out = {
        "_metadata": {**base, "methods": {"features_recomputed_from_verified_same_snapshot": True, "lags_source_rows": LAGS, "required_history_nonoverlap_offsets": True}},
        "per_instrument": relationship_per_instrument,
        "limitations": ["Same-endpoint correlations concern different transforms and are descriptive.", "Nonoverlap does not imply independence.", "Historical PIT availability and predictive eligibility are not established."],
    }
    uncertainty_out = {
        "_metadata": {**base, "method": {"block_lengths_source_rows": BLOCKS, "replicates": BOOTSTRAP_REPLICATES, "minimum_source_rows": MIN_BOOTSTRAP_ROWS, "minimum_valid_pairs": MIN_BOOTSTRAP_PAIRS, "p_values": False, "pooling": False}},
        "per_instrument": uncertainty_per_instrument,
        "limitations": ["Intervals are conditional block-resampling sensitivity summaries, not coverage guarantees under nonstationarity.", "Chronological halves are descriptive.", "No significance tests or inferential decisions were used."],
    }
    return {
        "raw_dependence_analysis.json": raw_out,
        "raw_feature_relationships.json": relationship_out,
        "statistical_uncertainty.json": uncertainty_out,
    }


def main() -> None:
    bars, verified = verified_read()
    artifacts = analyze(bars, verified)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=True
    ).stdout.strip()
    for filename, artifact in artifacts.items():
        artifact["_metadata"]["code_revision"] = revision
        output = OUT / filename
        output.write_text(json.dumps(artifact, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{filename}: rows={verified['row_count']} snapshot={verified['snapshot_id']} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
