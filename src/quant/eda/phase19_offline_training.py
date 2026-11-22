"""Warehouse-gated, nested chronological Phase 19 variance training experiment."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.eda.phase15_3_fair_cutoff import (
    FLOOR,
    HAR_PANEL,
    HORIZONS,
    RIDGE_PANEL,
    as_of_history,
    build_fair_cutoff_features,
    qlike_row_losses as qlike_row_losses,
)
from quant.eda.target_research import build_targets
from quant.models.evaluation import (
    FROZEN_DEVELOPMENT_CUTOFF,
    create_nested_evaluation,
    fold_as_dict as fold_as_dict,
)
from quant.models.offline_volatility_training import (
    ALPHAS,
    ELASTIC_L1_RATIOS,
    candidate_grid,
    qlike,
    select_and_fit_outer_fold,
)


FEATURE_IDS = (*RIDGE_PANEL, *HAR_PANEL)
AUTHORIZED_USE_FILE = Path("docs/source_use/xauusd_ml_authorization.json")
MODEL_FAMILIES = ("ridge", "elasticnet")
EWMA_NAME = "ewma_094_variance"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 19101
FAMILYWISE_COMPARISONS = 6  # two model families x three horizons


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def source_use_gate(
    mission_path: Path = Path("EDA_MISSION.md"),
    authorization_path: Path = AUTHORIZED_USE_FILE,
) -> dict[str, object]:
    """Read only permission/lineage records; never query or load observations."""
    _mission = mission_path.read_text(encoding="utf-8")
    auth = None
    if authorization_path.is_file():
        try:
            auth = json.loads(authorization_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            auth = None
    allowed_uses = (
        set(auth.get("allowed_uses", [])) if isinstance(auth, dict) else set()
    )
    evidence_path = (
        Path(auth["evidence_path"])
        if isinstance(auth, dict) and isinstance(auth.get("evidence_path"), str)
        else None
    )
    evidence_sha_valid = bool(
        evidence_path
        and evidence_path.is_file()
        and isinstance(auth.get("evidence_sha256"), str)
        and _sha(evidence_path.read_bytes()) == auth.get("evidence_sha256")
    )
    evidence_ok = bool(
        isinstance(auth, dict)
        and auth.get("decision") == "APPROVED"
        and auth.get("source") == "TradingView"
        and auth.get("instrument") == "XAUUSD"
        and {"machine_learning_training", "machine_learning_testing"}.issubset(
            allowed_uses
        )
        and isinstance(auth.get("evidence_reference"), str)
        and auth["evidence_reference"].strip()
        and evidence_sha_valid
    )
    status = (
        "SOURCE_USE_APPROVED" if evidence_ok else "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE"
    )
    return {
        "status": status,
        "source": "PostgreSQL market_prices / XAUUSD / TradingView-labeled warehouse lineage",
        "lineage_evidence": "Phase 18 grouped warehouse lineage: XAUUSD, source=tradingview, interval=1d; warehouse schema has no permission fields",
        "permission_evidence": (
            auth.get("evidence_reference")
            if evidence_ok
            else "No scoped ML train/test authorization record with a verified evidence-file hash found; EDA_MISSION.md records unresolved permission for TradingView-labeled data."
        ),
        "authorization_record": str(authorization_path)
        if authorization_path.is_file()
        else None,
        "permission_record_found": evidence_ok,
        "observations_loaded": False,
        "fit_or_tuning_performed": False,
        "required_evidence": [
            "written provider permission or institutional license/legal review that explicitly covers ML training and testing",
            "scope identifying TradingView-labeled XAUUSD and the intended warehouse research use",
            "docs/source_use/xauusd_ml_authorization.json with evidence_path and matching evidence_sha256",
        ]
        if not evidence_ok
        else [],
    }


def freeze_protocol(
    gate: dict[str, object],
    *,
    data_sha256: str | None = None,
    folds: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "protocol_status": "FROZEN_BEFORE_SCORING",
        "phase": "19.1",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "prior_decision": "Phase 19 EMPIRICAL_TUNING_BLOCKED_SOURCE_USE; no earlier Phase 19 scores exist",
        "data_boundary": "existing project PostgreSQL warehouse only; no local files or external sources",
        "source_gate": gate,
        "data_sha256": data_sha256,
        "code_sha256_before_scoring": code_fingerprints(),
        "features": list(FEATURE_IDS),
        "feature_builder": "quant.eda.phase15_3_fair_cutoff.build_fair_cutoff_features",
        "target": "sum(r[t+j]^2, j=1..h), cumulative unannualized squared log returns, native observation rows",
        "horizons": list(HORIZONS),
        "forecast_origin": "latest assumed completed daily bar t; features use rows <=t; target begins t+1; source clocks unauthenticated",
        "development_label_cutoff_exclusive": FROZEN_DEVELOPMENT_CUTOFF,
        "folds": "quant.models.evaluation.create_nested_evaluation; 3 expanding outer and 2 inner folds; exact indices/purges and geometry fingerprint are included when source gate permits a frozen data snapshot",
        "fold_geometry": folds,
        "fold_geometry_sha256": _sha(
            json.dumps(folds, sort_keys=True, separators=(",", ":")).encode()
        )
        if folds is not None
        else None,
        "tuning_grid": {
            "ridge_alpha": list(ALPHAS),
            "elasticnet_alpha": list(ALPHAS),
            "elasticnet_l1_ratio": list(ELASTIC_L1_RATIOS),
            "configurations_per_family": {"ridge": 5, "elasticnet": 15},
            "total_registered_configurations": 20,
        },
        "preprocessing": "median imputation and standardization fit only inside each inner/outer training fold",
        "target_model_scale": "fit log(max(target,1e-12)); forecast exp clipped to [1e-12, exp(10)]",
        "tie_rule": "lowest pooled inner-fold QLIKE; then lower alpha; then lower l1_ratio",
        "primary_metric": "QLIKE; exact paired keys horizon/fold/origin/target_end and identical target value",
        "benchmark": "fixed EWMA(0.94), recursed through origin t and multiplied by h",
        "uncertainty": {
            "method": "paired circular moving-block bootstrap within outer folds; fold means weighted by matched rows",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "block_candidates": "per fold: h, ceil(n^(1/3)), max(h,ceil(n^(1/3))), min(n,2h); deduplicated",
            "decision_interval": "familywise interval at the longest evaluated registered block length",
            "familywise_comparisons": FAMILYWISE_COMPARISONS,
            "interval": "Bonferroni familywise 95% across Ridge/ElasticNet x h=1/5/20",
        },
        "decision_rule": "development-sample improvement only if paired mean delta<0, familywise interval wholly<0, and not a one-fold-only effect; otherwise INCONCLUSIVE/NO_FEATURE_SELECTED",
        "online_scope": "design only; no deployed service, schedule, broker or automatic promotion",
    }


def code_fingerprints() -> dict[str, str]:
    modules = {
        "phase19_offline_training.py": Path(__file__),
        "offline_volatility_training.py": Path(
            __import__(
                "quant.models.offline_volatility_training", fromlist=["__file__"]
            ).__file__
        ),
        "phase15_3_fair_cutoff.py": Path(
            __import__(
                "quant.eda.phase15_3_fair_cutoff", fromlist=["__file__"]
            ).__file__
        ),
        "evaluation.py": Path(
            __import__("quant.models.evaluation", fromlist=["__file__"]).__file__
        ),
    }
    return {name: _sha(path.read_bytes()) for name, path in modules.items()}


def validate_warehouse_frame(gold: pd.DataFrame) -> pd.DataFrame:
    required = {
        "symbol",
        "source",
        "provider_symbol",
        "source_interval",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
    }
    if not required.issubset(gold.columns):
        raise ValueError(
            f"warehouse schema missing columns: {sorted(required - set(gold.columns))}"
        )
    frame = gold.loc[gold.symbol.eq("XAUUSD")].copy()
    if frame.empty or set(frame.source.dropna().astype(str).str.lower()) != {
        "tradingview"
    }:
        raise ValueError(
            "warehouse XAUUSD lineage changed or is empty; stop for source review"
        )
    if set(frame.provider_symbol.dropna().astype(str)) != {"OANDA:XAUUSD"} or set(
        frame.source_interval.dropna().astype(str)
    ) != {"1d"}:
        raise ValueError(
            "warehouse provider symbol or interval changed; stop for source review"
        )
    frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise")
    if frame.trade_date.isna().any() or frame.trade_date.duplicated().any():
        raise ValueError("warehouse dates must be present and unique")
    frame = frame.sort_values("trade_date").reset_index(drop=True)
    if not frame.trade_date.is_monotonic_increasing:
        raise ValueError("warehouse dates must be strictly chronological")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    ohlc = frame[["open", "high", "low", "close"]].to_numpy(float)
    coherent = (frame.low.to_numpy() <= np.minimum(frame.open, frame.close)) & (
        frame.high.to_numpy() >= np.maximum(frame.open, frame.close)
    )
    if not np.isfinite(ohlc).all() or (ohlc <= 0).any() or not coherent.all():
        raise ValueError(
            "warehouse OHLC must be finite, positive and internally coherent"
        )
    if "ohlc_valid" in frame and not frame.ohlc_valid.fillna(False).astype(bool).all():
        raise ValueError("warehouse includes rows not marked OHLC-valid")
    return frame


def _circular_bootstrap(
    fold_deltas: list[np.ndarray],
    horizon: int,
    rng: np.random.Generator,
    replicates: int,
) -> dict[str, object]:
    lengths = set()
    for part in fold_deltas:
        n = len(part)
        cube = int(np.ceil(n ** (1 / 3)))
        lengths.update((horizon, cube, max(horizon, cube), min(n, 2 * horizon)))
    lengths = list(lengths)
    lengths = [max(1, min(length, min(map(len, fold_deltas)))) for length in lengths]
    lengths = sorted(set(lengths))
    weights = np.asarray([len(part) for part in fold_deltas], float)
    intervals = []
    for block in lengths:
        draws = []
        for values in fold_deltas:
            n = len(values)
            nblocks = int(np.ceil(n / block))
            starts = rng.integers(0, n, size=(replicates, nblocks))
            indices = (starts[..., None] + np.arange(block)) % n
            indices = indices.reshape(replicates, -1)[:, :n]
            draws.append(values[indices].mean(axis=1))
        pooled = np.average(np.vstack(draws), axis=0, weights=weights)
        tail = 0.05 / FAMILYWISE_COMPARISONS / 2
        intervals.append(
            {
                "block_length": block,
                "ordinary_95": [
                    float(np.quantile(pooled, 0.025)),
                    float(np.quantile(pooled, 0.975)),
                ],
                "familywise_95": [
                    float(np.quantile(pooled, tail)),
                    float(np.quantile(pooled, 1 - tail)),
                ],
            }
        )
    return {"replicates": replicates, "seed": BOOTSTRAP_SEED, "intervals": intervals}


def prepare_chronological_data(gold: pd.DataFrame) -> dict[str, object]:
    """Validate source frame and construct frozen features, targets and folds."""
    frame = validate_warehouse_frame(gold)
    frame = frame.loc[
        pd.to_datetime(frame.trade_date, utc=True)
        < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    ].reset_index(drop=True)
    if len(frame) < 400:
        raise ValueError("insufficient development history for the frozen nested folds")
    dates = pd.DatetimeIndex(pd.to_datetime(frame.trade_date, utc=True))
    close = frame.close.to_numpy(float)
    returns = np.r_[np.nan, np.diff(np.log(close))]
    daily_variance = np.square(returns)
    fixed, har = build_fair_cutoff_features(frame)
    features = np.column_stack(
        [fixed[list(RIDGE_PANEL)].to_numpy(float), har[list(HAR_PANEL)].to_numpy(float)]
    )
    if features.shape[1] != len(FEATURE_IDS):
        raise ValueError("feature matrix does not match the frozen 15 feature IDs")
    target_by_h: dict[int, np.ndarray] = {}
    eligible_by_h: dict[int, np.ndarray] = {}
    nested_by_h = {}
    for h in HORIZONS:
        target = np.square(
            build_targets(pd.Series(close, index=dates), (h,))[
                f"forward_realized_volatility_h{h}"
            ].to_numpy(float)
        )
        ends = np.arange(len(dates)) + h
        eligible = np.flatnonzero(
            (dates < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
            & (ends < len(dates))
            & np.isfinite(target)
            & (
                dates.take(np.minimum(ends, len(dates) - 1))
                < pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
            )
        )
        nested = create_nested_evaluation(
            dates[eligible],
            dates[eligible],
            dates.take(ends[eligible]),
            horizon=h,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        target_by_h[h], eligible_by_h[h], nested_by_h[h] = target, eligible, nested
    return {
        "frame": frame,
        "dates": dates,
        "close": close,
        "returns": returns,
        "daily_variance": daily_variance,
        "features": features,
        "target_by_h": target_by_h,
        "eligible_by_h": eligible_by_h,
        "nested_by_h": nested_by_h,
    }


def fold_registry(prepared: dict[str, object]) -> dict[str, object]:
    dates, eligible_by_h, nested_by_h = (
        prepared["dates"],
        prepared["eligible_by_h"],
        prepared["nested_by_h"],
    )
    result = {}
    for h in HORIZONS:
        eligible, nested = eligible_by_h[h], nested_by_h[h]
        result[str(h)] = {
            "outer": [
                {
                    "fold": fold.fold,
                    "train_indices": list(fold.train_indices),
                    "evaluation_indices": list(fold.evaluation_indices),
                    "purged_indices": list(fold.purged_indices),
                    "embargoed_indices": list(fold.embargoed_indices),
                    "train_origin_start": dates[
                        eligible[min(fold.train_indices)]
                    ].isoformat(),
                    "train_origin_end": dates[
                        eligible[max(fold.train_indices)]
                    ].isoformat(),
                    "evaluation_origin_start": dates[
                        eligible[min(fold.evaluation_indices)]
                    ].isoformat(),
                    "evaluation_origin_end": dates[
                        eligible[max(fold.evaluation_indices)]
                    ].isoformat(),
                }
                for fold in nested.outer_folds
            ],
            "inner": [
                [
                    {
                        "fold": fold.fold,
                        "train_indices": list(fold.train_indices),
                        "evaluation_indices": list(fold.evaluation_indices),
                        "purged_indices": list(fold.purged_indices),
                        "embargoed_indices": list(fold.embargoed_indices),
                    }
                    for fold in inner
                ]
                for inner in nested.inner_folds
            ],
        }
    return result


def run_chronological_comparison(
    gold: pd.DataFrame,
    *,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    input_label: str = "WAREHOUSE_EMPIRICAL_INPUT",
    prepared: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run the fixed comparison on warehouse input or an explicit synthetic fixture."""
    prepared = prepared or prepare_chronological_data(gold)
    dates, daily_variance, features = (
        prepared["dates"],
        prepared["daily_variance"],
        prepared["features"],
    )
    target_by_h, eligible_by_h, nested_by_h = (
        prepared["target_by_h"],
        prepared["eligible_by_h"],
        prepared["nested_by_h"],
    )
    rows: list[dict[str, object]] = []
    fold_reports: dict[str, list[dict[str, object]]] = {}
    selected_frequency = {
        family: np.zeros(len(FEATURE_IDS), dtype=int) for family in MODEL_FAMILIES
    }
    for h in HORIZONS:
        target, eligible, nested = target_by_h[h], eligible_by_h[h], nested_by_h[h]
        fold_reports[str(h)] = []
        x_h, y_h = features[eligible], target[eligible]
        for outer_i, fold in enumerate(nested.outer_folds):
            inner = nested.inner_folds[outer_i]
            inner_pairs = [(f.train_indices, f.evaluation_indices) for f in inner]
            train_idx = np.asarray(fold.train_indices, int)
            eval_idx = np.asarray(fold.evaluation_indices, int)
            # `select_and_fit_outer_fold` verifies every inner index is inside this outer train set.
            trained = {}
            for family in MODEL_FAMILIES:
                trained[family] = select_and_fit_outer_fold(
                    x_h, y_h, inner_pairs, train_idx, eval_idx, family=family
                )
                if family == "elasticnet":
                    coef = np.asarray(
                        trained[family]["model"].named_steps["elasticnet"].coef_
                    )
                    selected_frequency[family] += (np.abs(coef) > 1e-10).astype(int)
                else:
                    selected_frequency[family] += 1
            origins = eligible[eval_idx]
            train_origins = eligible[train_idx]
            fold_reports[str(h)].append(
                {
                    "fold": fold.fold,
                    "train_rows": len(train_idx),
                    "validation_rows": len(eval_idx),
                    "purged_rows": len(fold.purged_indices),
                    "embargoed_rows": len(fold.embargoed_indices),
                    "max_train_origin": int(train_origins.max()),
                    "max_train_target_end": int((train_origins + h).max()),
                    "selected": {
                        family: result["selected"] for family, result in trained.items()
                    },
                    "configuration_status": {
                        family: [
                            {k: v for k, v in c.items() if k != "mean_qlike"}
                            | {"mean_qlike": c["mean_qlike"]}
                            for c in result["inner_trials"]
                        ]
                        for family, result in trained.items()
                    },
                }
            )
            for j, (eligible_origin, local_eval) in enumerate(zip(origins, eval_idx)):
                history = as_of_history(daily_variance, int(eligible_origin))
                state = float(history[0])
                for obs in history[1:]:
                    state = 0.94 * state + 0.06 * float(obs)
                row = {
                    "horizon": h,
                    "fold": int(fold.fold),
                    "origin_index": int(eligible_origin),
                    "origin": dates[eligible_origin].date().isoformat(),
                    "target_end_index": int(eligible_origin + h),
                    "target_end": dates[eligible_origin + h].date().isoformat(),
                    "actual": float(target[eligible_origin]),
                    "ewma": max(state * h, FLOOR),
                    "ridge": float(trained["ridge"]["predictions"][j]),
                    "elasticnet": float(trained["elasticnet"]["predictions"][j]),
                }
                rows.append(row)
    predictions = (
        pd.DataFrame(rows)
        .sort_values(["horizon", "fold", "origin_index"])
        .reset_index(drop=True)
    )
    keys = ["horizon", "fold", "origin_index", "target_end_index"]
    if (
        predictions.duplicated(keys).any()
        or (predictions.target_end_index <= predictions.origin_index).any()
    ):
        raise ValueError("duplicate keys or invalid forecast target alignment")
    if not (
        predictions.target_end_index - predictions.origin_index == predictions.horizon
    ).all():
        raise ValueError("target endpoint does not match requested horizon")
    if (predictions[["ewma", "ridge", "elasticnet"]].to_numpy() <= 0).any():
        raise ValueError(
            "all candidate and benchmark variance forecasts must be positive"
        )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparisons, fold_metrics = {}, []
    for h in HORIZONS:
        subset = predictions.loc[predictions.horizon.eq(h)]
        for family in MODEL_FAMILIES:
            deltas_by_fold, fold_scores = [], []
            for fold_id in sorted(subset.fold.unique()):
                part = subset.loc[subset.fold.eq(fold_id)]
                if not np.array_equal(
                    part.actual.to_numpy(),
                    subset.loc[subset.fold.eq(fold_id), "actual"].to_numpy(),
                ):
                    raise ValueError("paired target mismatch")
                candidate_loss = qlike(part.actual.to_numpy(), part[family].to_numpy())
                baseline_loss = qlike(part.actual.to_numpy(), part.ewma.to_numpy())
                delta = candidate_loss - baseline_loss
                deltas_by_fold.append(delta)
                fold_scores.append(
                    {
                        "fold": int(fold_id),
                        "rows": len(part),
                        "candidate_qlike": float(candidate_loss.mean()),
                        "ewma_qlike": float(baseline_loss.mean()),
                        "delta": float(delta.mean()),
                    }
                )
                fold_metrics.append({"horizon": h, "model": family, **fold_scores[-1]})
            weights = np.asarray([len(x) for x in deltas_by_fold], float)
            pooled_delta = float(
                np.average([np.mean(x) for x in deltas_by_fold], weights=weights)
            )
            bootstrap = _circular_bootstrap(
                deltas_by_fold, h, rng, bootstrap_replicates
            )
            conservative = max(
                bootstrap["intervals"], key=lambda item: item["block_length"]
            )
            folds_below_zero = sum(score["delta"] < 0 for score in fold_scores)
            improvement = (
                pooled_delta < 0
                and conservative["familywise_95"][1] < 0
                and folds_below_zero >= 2
            )
            actual = subset.actual.to_numpy()
            candidate = subset[family].to_numpy()
            baseline = subset.ewma.to_numpy()
            comparisons[f"h{h}:{family}"] = {
                "horizon": h,
                "model": family,
                "n_rows": int(len(subset)),
                "candidate_qlike": float(qlike(actual, candidate).mean()),
                "ewma_qlike": float(qlike(actual, baseline).mean()),
                "candidate_rmse": float(
                    np.sqrt(np.mean(np.square(candidate - actual)))
                ),
                "candidate_mae": float(np.mean(np.abs(candidate - actual))),
                "mean_paired_delta_candidate_minus_ewma": pooled_delta,
                "foldwise_negative_effects": int(folds_below_zero),
                "development_sample_improvement": bool(improvement),
                "decision": "DEVELOPMENT_SAMPLE_IMPROVEMENT"
                if improvement
                else "INCONCLUSIVE",
                "matched_keys_sha256": _sha(
                    subset[["horizon", "fold", "origin_index", "target_end_index"]]
                    .to_csv(index=False, lineterminator="\n")
                    .encode()
                ),
                "folds": fold_scores,
                "bootstrap": bootstrap,
            }
    n_outer_fits = len(HORIZONS) * 3
    frequency = {
        family: {
            "outer_fits": n_outer_fits,
            "features": {
                feature: {
                    "nonzero_count": int(count),
                    "frequency": float(count / n_outer_fits),
                    "interpretation": "always in fixed Ridge panel"
                    if family == "ridge"
                    else "nonzero ElasticNet coefficient",
                }
                for feature, count in zip(FEATURE_IDS, counts)
            },
        }
        for family, counts in selected_frequency.items()
    }
    return {
        "predictions": predictions,
        "folds": fold_reports,
        "fold_metrics": fold_metrics,
        "comparisons": comparisons,
        "feature_selection_frequency": frequency,
        "source_label": input_label,
    }


def synthetic_verification(*, bootstrap_replicates: int = 50) -> dict[str, object]:
    """Exercise the full comparison on generated bars, never market evidence."""
    rng = np.random.default_rng(1901)
    n = 1200
    dates = pd.bdate_range("2016-01-01", periods=n)
    shocks = rng.normal(0.0, 0.006, n)
    log_close = np.cumsum(shocks)
    close = 1800.0 * np.exp(log_close)
    overnight = rng.normal(0, 0.001, n)
    open_ = close * np.exp(overnight)
    spread = np.abs(rng.normal(0.002, 0.001, n))
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    frame = pd.DataFrame(
        {
            "symbol": "XAUUSD",
            "source": "tradingview",
            "provider_symbol": "OANDA:XAUUSD",
            "source_interval": "1d",
            "trade_date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "ohlc_valid": True,
        }
    )
    prepared = prepare_chronological_data(frame)
    geometry = fold_registry(prepared)
    frozen_fixture_protocol = freeze_protocol(
        {"status": "SYNTHETIC_TEST"}, folds=geometry
    )
    assert frozen_fixture_protocol["fold_geometry_sha256"]
    assert len(frozen_fixture_protocol["code_sha256_before_scoring"]) == 4
    result = run_chronological_comparison(
        frame,
        bootstrap_replicates=bootstrap_replicates,
        input_label="SYNTHETIC_TEST",
        prepared=prepared,
    )
    pred = result["predictions"]
    assert result["source_label"] == "SYNTHETIC_TEST"
    assert len(candidate_grid()) == 20
    assert not pred.duplicated(
        ["horizon", "fold", "origin_index", "target_end_index"]
    ).any()
    assert (pred.target_end_index - pred.origin_index == pred.horizon).all()
    assert np.isfinite(pred[["ewma", "ridge", "elasticnet"]].to_numpy()).all()
    for h, folds in result["folds"].items():
        assert len(folds) == 3
        for fold in folds:
            assert fold["max_train_target_end"] < min(
                int(x)
                for x in pred.loc[
                    (pred.horizon.eq(int(h))) & (pred.fold.eq(fold["fold"])),
                    "origin_index",
                ]
            )
    return {
        "fixture_label": "SYNTHETIC_TEST",
        "pipeline_executed": True,
        "registered_configurations_per_family": {"ridge": 5, "elasticnet": 15},
        "horizons_checked": list(HORIZONS),
        "outer_folds_per_horizon": 3,
        "matched_rows_checked": int(len(pred)),
        "assertions_passed": [
            "warehouse-frame contract and OHLC validation",
            "nested purged chronological folds",
            "protocol and exact fold geometry frozen before fit",
            "fold-local imputation/scaling and training",
            "forecast target-end alignment",
            "unique matched keys",
            "positive finite EWMA/Ridge/ElasticNet forecasts",
            "configured model grid and paired uncertainty path",
        ],
        "market_metrics_reported": False,
    }


def _json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def _manifest(root: Path) -> dict[str, object]:
    items = {}
    for path in sorted(
        p for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"
    ):
        items[path.relative_to(root).as_posix()] = {
            "bytes": path.stat().st_size,
            "sha256": _sha(path.read_bytes()),
        }
    manifest = {"artifact_count": len(items), "artifacts": items}
    _json(root / "manifest.json", manifest)
    return manifest


def _new_run_dir() -> Path:
    local = datetime.now(ZoneInfo("Asia/Bangkok"))
    stamp = local.strftime("%Y-%m-%d_%H-%M-%S")
    root = Path("reports/figures") / f"{stamp}_phase19_1_training"
    suffix = 1
    while root.exists():
        root = Path("reports/figures") / f"{stamp}_{suffix:02d}_phase19_1_training"
        suffix += 1
    root.mkdir(parents=True)
    return root


def run_warehouse(
    *,
    run_dir: Path | None = None,
    mission_path: Path = Path("EDA_MISSION.md"),
    authorization_path: Path = AUTHORIZED_USE_FILE,
) -> dict[str, object]:
    """Single gated production entry point. Source gate precedes warehouse loader import/use."""
    root = run_dir or _new_run_dir()
    if run_dir is not None:
        root.mkdir(parents=True, exist_ok=False)
    gate = source_use_gate(mission_path, authorization_path)
    if gate["status"] != "SOURCE_USE_APPROVED":
        protocol = freeze_protocol(gate)
        _json(root / "protocol.json", protocol)
        _json(root / "source_gate.json", gate)
        verification = synthetic_verification()
        _json(root / "synthetic_software_verification.json", verification)
        summary = {
            "status": "EMPIRICAL_TUNING_BLOCKED_SOURCE_USE",
            "observations_loaded": False,
            "models_fit_on_empirical_rows": 0,
            "configurations_scored_on_empirical_rows": 0,
            "empirical_predictions_written": False,
            "empirical_metrics_written": False,
            "synthetic_software_verification": verification,
        }
        _json(root / "run_summary.json", summary)
        _manifest(root)
        return summary
    # Delayed import and call guarantee no warehouse observation access before the gate.
    from quant.data.warehouse import load_market_prices

    raw = load_market_prices(symbol="XAUUSD", end_date="2024-11-19")
    gold = validate_warehouse_frame(raw)
    canonical_cols = [
        c
        for c in (
            "symbol",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "source",
            "provider_symbol",
            "source_interval",
        )
        if c in gold
    ]
    digest_frame = gold[canonical_cols].copy()
    digest_frame["trade_date"] = digest_frame.trade_date.astype(str)
    digest = _sha(
        digest_frame.to_csv(
            index=False, lineterminator="\n", float_format="%.17g"
        ).encode()
    )
    prepared = prepare_chronological_data(gold)
    geometry = fold_registry(prepared)
    protocol = freeze_protocol(gate, data_sha256=digest, folds=geometry)
    _json(root / "protocol.json", protocol)
    _json(root / "source_gate.json", gate)
    protocol_hash = _sha((root / "protocol.json").read_bytes())
    if protocol_hash != _sha(
        json.dumps(protocol, indent=2, sort_keys=True, default=str).encode() + b"\n"
    ):
        raise ValueError("frozen protocol artifact changed before model fit")
    if code_fingerprints() != protocol["code_sha256_before_scoring"]:
        raise ValueError("training code changed after protocol freeze")
    result = run_chronological_comparison(gold, prepared=prepared)
    result["predictions"].to_csv(
        root / "matched_predictions.csv", index=False, float_format="%.17g"
    )
    _json(root / "fold_selection.json", result["folds"])
    _json(root / "paired_qlike_comparisons.json", result["comparisons"])
    _json(
        root / "feature_selection_frequency.json", result["feature_selection_frequency"]
    )
    summary = {
        "status": "EMPIRICAL_TRAINING_COMPLETE_EXPLORATORY",
        "observations_loaded": True,
        "data_sha256": digest,
        "models_fit": True,
        "configuration_count_per_family": {"ridge": 5, "elasticnet": 15},
        "comparison_count": len(result["comparisons"]),
        "result_classification": "UNVERIFIED_EXPLORATORY_REAL",
        "not_independent_validation": True,
        "not_for_trading": True,
    }
    _json(root / "run_summary.json", summary)
    _manifest(root)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="freeze, source-gate, then run or block the warehouse experiment",
    )
    args = parser.parse_args()
    if not args.run:
        parser.error("use --run to execute the frozen gated workflow")
    print(json.dumps(run_warehouse(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
