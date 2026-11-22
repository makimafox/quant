"""Bounded Phase 14.1 multi-source exploratory development runner.

Uses raw local XAUUSD and VIX date labels under strict-prior lag scenarios.
All clock assumptions remain exploratory; no PIT or trading claim is made.
The frozen protocol and checksum are written and verified before scoring.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.multisource_alignment import (
    MAX_ASOF_AGE_DAYS,
    SUPPORTED_LAGS,
    build_market_lag_scenarios,
)
from quant.eda.multisource_features import build_vix_gold_volatility_interactions
from quant.eda.multisource_inventory import build_project_data_inventory
from quant.eda.phase10_run import _folds
from quant.eda.phase11_run import _metrics, _ridge_pipeline, _select_alpha
from quant.eda.features.registry import build_candidate_features
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF

WARNING = "UNVERIFIED_EXPLORATORY_REAL — NOT VALIDATED / NOT FOR TRADING"
HORIZONS = (1, 5, 20)
TARGET_FAMILIES = ("forward_log_return", "forward_realized_volatility")
SOURCE_GROUPS = ("gold_only", "vix_only", "full")
RUN_SUFFIX = "_xauusd_phase14_1_multisource_exploratory"


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    ).encode()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _allocate_run_dir(output_root: Path, now: datetime | None = None) -> Path:
    stamp = (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d_%H-%M-%S")
    )
    base = output_root / f"{stamp}{RUN_SUFFIX}"
    candidate, suffix = base, 1
    while candidate.exists():
        candidate = output_root / f"{stamp}_{suffix:02d}{RUN_SUFFIX}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _discover_inputs(repo_root: Path, inventory: dict[str, Any]) -> tuple[Path, Path]:
    records = inventory["primary_source_datasets"]

    def choose(instrument: str) -> Path:
        candidates = []
        for record in records:
            p = Path(record["path"])
            if record.get("raw_cleaned_class") != "raw":
                continue
            observed = str(record.get("instrument_or_series", ""))
            if instrument in observed.split(";") or instrument in p.stem:
                candidates.append(repo_root / p)
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected one discovered raw {instrument} dataset, found {len(candidates)}"
            )
        return candidates[0]

    return choose("XAUUSD"), choose("^VIX")


def _load_market(path: Path, symbol: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    needed = {"date", "close", "symbol", "source"}
    if not needed <= set(frame.columns):
        raise ValueError(
            f"{path} missing required columns: {sorted(needed - set(frame.columns))}"
        )
    frame = frame.loc[frame["symbol"].astype(str).eq(symbol)].copy()
    if frame.empty:
        raise ValueError(f"no {symbol} rows in {path}")
    labels = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="coerce")
    if labels.isna().any() or labels.duplicated().any():
        raise ValueError(f"{symbol} date labels must be valid and unique")
    frame["date"] = labels.dt.strftime("%Y-%m-%d")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if (
        frame["close"].isna().any()
        or not np.isfinite(frame["close"].to_numpy(float)).all()
        or (frame["close"] <= 0).any()
    ):
        raise ValueError(f"{symbol} close values must be finite and positive")
    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    if frame["source"].isna().any():
        raise ValueError(f"{symbol} source labels must be present")
    return frame


def _build_targets(
    dates: pd.Series, close: pd.Series
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[int, pd.DatetimeIndex],
    dict[int, pd.DatetimeIndex],
    pd.DatetimeIndex,
]:
    labels = pd.DatetimeIndex(
        pd.to_datetime(dates, format="%Y-%m-%d", errors="raise")
    ).tz_localize("UTC")
    ret = np.log(close.astype(float) / close.astype(float).shift(1))
    ret_targets, vol_targets = {}, {}
    ends: dict[int, pd.DatetimeIndex] = {}
    for h in HORIZONS:
        ret_targets[f"h{h}"] = np.log(
            close.astype(float).shift(-h) / close.astype(float)
        )
        vol_vals = []
        arr = ret.to_numpy(float)
        for i in range(len(arr)):
            segment = arr[i + 1 : i + h + 1]
            vol_vals.append(
                float(np.sqrt(np.sum(segment**2)))
                if len(segment) == h and np.isfinite(segment).all()
                else np.nan
            )
        vol_targets[f"h{h}"] = pd.Series(vol_vals)
        end = pd.Series(labels).shift(-h)
        ends[h] = pd.DatetimeIndex(end)
    return (
        pd.DataFrame(ret_targets),
        pd.DataFrame(vol_targets),
        {h: labels for h in HORIZONS},
        ends,
        labels,
    )


def _protocol(seed: int, input_hashes: dict[str, str]) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "protocol_id": "phase14_1_multisource_v1",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": WARNING,
        "seed": int(seed),
        "inputs_sha256": input_hashes,
        "target": "XAUUSD",
        "source_inputs": ["raw local XAUUSD", "raw local ^VIX"],
        "source_clock_status": "UNKNOWN; observation date labels used for order only",
        "availability_scenarios": {
            "rule": "strict prior source observation date",
            "lags": list(SUPPORTED_LAGS),
            "maximum_source_age_days": MAX_ASOF_AGE_DAYS,
            "matched_status": "ASSUMED_AVAILABILITY",
            "no_fill_or_interpolation": True,
        },
        "design_grid": {
            "lags": list(SUPPORTED_LAGS),
            "target_families": list(TARGET_FAMILIES),
            "horizons": list(HORIZONS),
            "source_comparisons": list(SOURCE_GROUPS),
            "configuration_count": len(SUPPORTED_LAGS)
            * len(TARGET_FAMILIES)
            * len(HORIZONS),
        },
        "feature_definitions": {
            "gold_only_parent": {
                "features": [
                    "gold log return lag 1",
                    "gold log return lag 5",
                    "gold log return lag 20",
                    "trailing realized volatility 20",
                ],
                "rationale": "interpretable own-market momentum and trailing risk controls; all are computed from gold observations at or before the date-label origin and use no future rows",
            },
            "vix_only": ["strict-prior source-native VIX log return at lag k"],
            "full": [
                "gold_only + vix_only + (lagged VIX return × trailing gold realized volatility 20)"
            ],
            "maximum_new_feature_definitions": 3,
        },
        "models": {
            "primary": "Ridge",
            "alpha_grid": [0.1, 1.0, 10.0],
            "selection": "inner chronological folds only",
            "preprocessing": "median imputation and standardization fit within training fold",
            "baselines": [
                "zero",
                "training-fold historical mean",
                "return persistence: h × latest prior gold one-period log return",
                "forward realized-volatility persistence: trailing historical RV_h = sqrt(sum of the prior h squared gold log returns through origin t)",
            ],
        },
        "evaluation": {
            "cutoff_exclusive": FROZEN_DEVELOPMENT_CUTOFF,
            "folds": "phase10_run._folds / nested expanding chronological folds",
            "label_interval": "[decision label, forward endpoint label]; overlapping training intervals purged",
            "matched_rows": "all source-group models and baselines use intersection of gold, VIX, interaction, and target-ready rows per lag/horizon",
            "outer_evaluation": "development-only and adaptive; no protected/forward holdout read",
        },
        "uncertainty": {
            "method": "paired circular moving-block bootstrap within each outer fold; 1000 replicates; block length max(horizon, ceil(n^(1/3)))",
            "comparisons": [
                "Ridge vs zero",
                "Ridge vs training mean",
                "Ridge vs persistence",
                "VIX-only vs gold-only",
                "full vs gold-only",
                "full vs VIX-only",
            ],
            "multiplicity": "Holm step-down across all frozen lag × target × horizon × source/comparator paired tests; unavailable tests counted p=1",
        },
        "negative_control": {
            "method": "10 shuffled-training-label refits per outer fold using fixed Ridge alpha=1; score shuffled fits on untouched evaluation labels",
            "seed_rule": "run seed + lag*1000 + horizon*10 + fold",
        },
        "development_advantage_gate": {
            "full_vs_gold_only_parent": "at least 1% pooled RMSE improvement, paired bootstrap lower 95% bound > 0, Holm p <= 0.05, and positive RMSE improvement in at least 2 of 3 folds",
            "full_vs_vix_only": "same exact criteria; mandatory source-family gate",
            "full_vs_strongest_simple_baseline": "same exact criteria against best of zero, fold historical mean, and horizon-matched persistence, evaluated on matched rows",
            "interpretation": "development diagnostic only; passing does not select a feature or establish independent evidence",
        },
        "selection_stopping": "No feature selection or evolutionary expansion; report comparisons and gate status only. No winner designation.",
        "stop_rule": "After the frozen 18 configurations and all paired comparisons, review the local evidence once; if no predeclared development gate passes, record STOP_NO_EVIDENCE and do not mutate or extend the search.",
        "verified_pit": "NO-GO; actual event/bar/publication/availability times and revisions remain unknown",
    }


def _score_configuration(
    features: pd.DataFrame,
    target: np.ndarray,
    evaluation: Any,
    eligible_raw_ids: np.ndarray,
    *,
    horizon: int,
    lag: int,
    target_family: str,
    group: str,
    persistence: np.ndarray,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    x = features.to_numpy(float)
    y = np.asarray(target, dtype=float)[eligible_raw_ids]
    rows, baseline_rows = [], []
    prediction_rows = []
    negative_rows = []
    for fold_index, fold in enumerate(evaluation.outer_folds):
        train = np.asarray(fold.train_indices, dtype=int)
        valid = np.asarray(fold.evaluation_indices, dtype=int)
        alpha, alpha_scores = _select_alpha(x, y, evaluation.inner_folds[fold_index])
        estimator = _ridge_pipeline(alpha)
        estimator.fit(x[train], y[train])
        pred = estimator.predict(x[valid])
        actual = y[valid]
        predictions = {
            "ridge": pred,
            "zero": np.zeros(len(valid)),
            "historical_mean": np.full(len(valid), float(np.mean(y[train]))),
        }
        predictions["persistence"] = np.asarray(persistence, float)[valid]
        for model, estimate in predictions.items():
            metric = _metrics(actual, np.asarray(estimate, float))
            row = {
                "target_family": target_family,
                "horizon": horizon,
                "lag": lag,
                "source_group": group,
                "model": model,
                "fold": int(fold.fold),
                "train_rows": len(train),
                "evaluation_rows": len(valid),
                "first_eval_index": int(valid[0]),
                "last_eval_index": int(valid[-1]),
                "alpha": float(alpha) if model == "ridge" else None,
                "inner_rmse_by_alpha": json.dumps(alpha_scores)
                if model == "ridge"
                else None,
                **metric,
                "classification": "ADAPTIVE_EXPLORATORY_DEVELOPMENT_ONLY",
            }
            rows.append(row)
            baseline_rows.append(row.copy())
        prediction_rows.append(
            {
                "fold": int(fold.fold),
                "actual": actual.copy(),
                **{
                    key: np.asarray(value, float).copy()
                    for key, value in predictions.items()
                },
                "n_train": len(train),
                "n_eval": len(valid),
            }
        )
        # Negative control: shuffle only the outer training labels; each refit
        # has fold-local imputation/scaling and is assessed on original labels.
        if group == "full":
            rng = np.random.default_rng(
                seed + lag * 1000 + horizon * 10 + int(fold.fold)
            )
            shuffled_rmse = []
            for _ in range(10):
                shuffled = rng.permutation(y[train])
                control = _ridge_pipeline(1.0)
                control.fit(x[train], shuffled)
                shuffled_rmse.append(
                    float(np.sqrt(np.mean((actual - control.predict(x[valid])) ** 2)))
                )
            negative_rows.append(
                {
                    "target_family": target_family,
                    "horizon": horizon,
                    "lag": lag,
                    "source_group": group,
                    "fold": int(fold.fold),
                    "replicates": 10,
                    "real_ridge_rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
                    "shuffled_rmse_mean": float(np.mean(shuffled_rmse)),
                    "shuffled_rmse_q05": float(np.quantile(shuffled_rmse, 0.05)),
                    "shuffled_rmse_q95": float(np.quantile(shuffled_rmse, 0.95)),
                    "null_fraction_at_or_below_real": float(
                        np.mean(
                            np.asarray(shuffled_rmse)
                            <= np.sqrt(np.mean((actual - pred) ** 2))
                        )
                    ),
                }
            )
    return rows, baseline_rows, prediction_rows, negative_rows


def _paired_fold_bootstrap(
    candidate_folds: list[dict[str, Any]],
    reference_folds: list[dict[str, Any]],
    *,
    candidate_key: str,
    reference_key: str,
    horizon: int,
    seed: int,
    replicates: int = 1000,
) -> dict[str, Any]:
    """Paired RMSE bootstrap, resampling contiguous blocks separately within folds."""
    if len(candidate_folds) != len(reference_folds) or not candidate_folds:
        return {
            "n": 0,
            "lower_95": None,
            "upper_95": None,
            "p_value": 1.0,
            "replicates": 0,
        }
    rng = np.random.default_rng(seed)
    fold_draws = []
    fold_weights = []
    fold_improvements = []
    block_lengths = []
    for candidate_fold, reference_fold in zip(candidate_folds, reference_folds):
        actual = np.asarray(candidate_fold["actual"], float)
        candidate = np.asarray(candidate_fold[candidate_key], float)
        reference = np.asarray(reference_fold[reference_key], float)
        n = len(actual)
        if n != len(candidate) or n != len(reference) or n < 2:
            continue
        block = max(int(horizon), int(np.ceil(n ** (1 / 3))))
        blocks = int(np.ceil(n / block))
        starts = rng.integers(0, n, size=(replicates, blocks))
        offsets = np.arange(block)
        indices = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(
            replicates, -1
        )[:, :n]
        actual_draws = actual[indices]
        cand_mse = np.mean((actual_draws - candidate[indices]) ** 2, axis=1)
        ref_mse = np.mean((actual_draws - reference[indices]) ** 2, axis=1)
        fold_draws.append((cand_mse, ref_mse))
        fold_weights.append(n)
        fold_improvements.append(
            float(
                np.sqrt(np.mean((actual - reference) ** 2))
                - np.sqrt(np.mean((actual - candidate) ** 2))
            )
        )
        block_lengths.append(block)
    if not fold_draws:
        return {
            "n": 0,
            "lower_95": None,
            "upper_95": None,
            "p_value": 1.0,
            "replicates": 0,
        }
    total = float(sum(fold_weights))
    candidate_mse = (
        sum(weight * draws[0] for weight, draws in zip(fold_weights, fold_draws))
        / total
    )
    reference_mse = (
        sum(weight * draws[1] for weight, draws in zip(fold_weights, fold_draws))
        / total
    )
    cand_rmse, ref_rmse = np.sqrt(candidate_mse), np.sqrt(reference_mse)
    improvement = ref_rmse - cand_rmse
    lower, upper = np.quantile(improvement, [0.025, 0.975])
    p_value = min(
        1.0,
        2.0 * min(float(np.mean(improvement <= 0)), float(np.mean(improvement >= 0))),
    )
    return {
        "n": int(total),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "mean_rmse_improvement": float(np.mean(improvement)),
        "p_value": float(max(1 / (replicates + 1), p_value)),
        "replicates": int(replicates),
        "block_lengths_by_fold": block_lengths,
        "fold_rmse_improvements": fold_improvements,
        "positive_folds": int(sum(value > 0 for value in fold_improvements)),
        "definition": "pooled RMSE(reference) - RMSE(candidate); circular blocks sampled only inside each outer evaluation fold; positive favors candidate",
    }


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float), kind="stable")
    adjusted = np.ones(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def _plots(
    run_dir: Path,
    gold: pd.DataFrame,
    vix: pd.DataFrame,
    align: pd.DataFrame,
    coverage: pd.DataFrame,
    metrics: pd.DataFrame,
) -> list[str]:
    plots = run_dir / "plots"
    plots.mkdir()
    paths = []
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(pd.to_datetime(gold.date), np.ones(len(gold)), "|", label="XAUUSD")
    ax.plot(pd.to_datetime(vix.date), np.full(len(vix), 1.15), "|", label="VIX")
    ax.set_yticks([])
    ax.set_title("Local gold and VIX observation labels")
    ax.legend(loc="lower left")
    fig.suptitle("Exploratory only · unverified source clocks", fontsize=10)
    fig.tight_layout()
    p = plots / "source_coverage.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p.relative_to(run_dir)))
    fig, ax = plt.subplots(figsize=(12, 4))
    if not align.empty:
        counts = (
            align.loc[align.lag.eq(1), "availability_status"]
            .value_counts()
            .sort_index()
        )
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_ylabel("Decision labels")
    ax.set_title("Strict-prior VIX alignment status (lag 1)")
    fig.suptitle(
        "Exploratory only · date labels do not prove availability", fontsize=10
    )
    fig.tight_layout()
    p = plots / "alignment_missingness.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p.relative_to(run_dir)))
    fig, ax = plt.subplots(figsize=(15, 6))
    if not metrics.empty:
        subset = (
            metrics.loc[metrics.model.eq("ridge")]
            .groupby(["target_family", "horizon", "source_group"], as_index=False)
            .rmse.mean()
        )
        labels = [
            f"{r.target_family.replace('forward_', '')} h{r.horizon}\n{r.source_group}"
            for r in subset.itertuples()
        ]
        ax.bar(np.arange(len(subset)), subset.rmse)
        ax.set_xticks(np.arange(len(subset)), labels, rotation=25, ha="right")
    ax.set_title("Nested development-fold RMSE")
    fig.suptitle("Exploratory only · adaptive, unverified historical data", fontsize=10)
    fig.tight_layout()
    p = plots / "development_rmse.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths.append(str(p.relative_to(run_dir)))
    return paths


def run_phase14_multisource(
    repo_root: str | Path = ".",
    output_root: str | Path | None = None,
    *,
    seed: int = 2718,
    now: datetime | None = None,
) -> Path:
    root = Path(repo_root).resolve()
    outroot = (
        Path(output_root) if output_root is not None else root / "reports" / "figures"
    )
    if not outroot.is_absolute():
        outroot = root / outroot
    inventory = build_project_data_inventory(root)
    gold_path, vix_path = _discover_inputs(root, inventory)
    gold, vix = _load_market(gold_path, "XAUUSD"), _load_market(vix_path, "^VIX")
    cutoff_date = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF).strftime("%Y-%m-%d")
    gold = gold.loc[gold.date < cutoff_date].reset_index(drop=True)
    vix = vix.loc[vix.date < cutoff_date].reset_index(drop=True)
    if gold.empty or vix.empty:
        raise ValueError("raw XAUUSD and VIX must both have pre-cutoff observations")
    gold_dates, vix_dates = gold.date.tolist(), vix.date.tolist()
    scenarios = build_market_lag_scenarios(
        gold_dates,
        vix_dates,
        vix.close,
        source_id="^VIX",
        lags=SUPPORTED_LAGS,
        max_age_days=MAX_ASOF_AGE_DAYS,
    )
    source_hashes = {"gold": _sha256(gold_path), "vix": _sha256(vix_path)}
    gold_bars = pd.DataFrame({"close": gold.close.astype(float)})
    feature_result = build_vix_gold_volatility_interactions(
        gold_bars,
        scenarios,
        decision_dates=gold_dates,
        source_provenance={
            "gold": {
                "path": gold_path.relative_to(root).as_posix(),
                "sha256": source_hashes["gold"],
            },
            "vix": {
                "path": vix_path.relative_to(root).as_posix(),
                "sha256": source_hashes["vix"],
            },
        },
        seed=seed,
    )
    interaction_ids = {
        lag: spec.feature_id
        for lag, spec in zip(SUPPORTED_LAGS, feature_result.candidate_specs)
    }
    gold_return = np.log(gold.close.astype(float) / gold.close.astype(float).shift(1))
    gold_features = pd.DataFrame(
        {
            "gold_return_1": gold_return,
            "gold_return_5": np.log(
                gold.close.astype(float) / gold.close.astype(float).shift(5)
            ),
            "gold_return_20": np.log(
                gold.close.astype(float) / gold.close.astype(float).shift(20)
            ),
            "gold_volatility_20": build_candidate_features(gold_bars)[
                "realized_volatility_20"
            ],
        }
    )
    all_metrics: list[dict[str, Any]] = []
    baseline_metrics: list[dict[str, Any]] = []
    negative_control_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    predictions_by_config: dict[tuple[int, int, str, str], list[dict[str, Any]]] = {}
    fold_rows: list[dict[str, Any]] = []
    scoring_contexts: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    alignment_json = {
        "clock_status": "UNKNOWN",
        "assumption": "strict source-date prior; max age four calendar days; source labels are not clocks",
        "inputs": {
            "gold": {
                "path": gold_path.relative_to(root).as_posix(),
                "rows": len(gold),
                "date_min": gold_dates[0],
                "date_max": gold_dates[-1],
            },
            "vix": {
                "path": vix_path.relative_to(root).as_posix(),
                "rows": len(vix),
                "date_min": vix_dates[0],
                "date_max": vix_dates[-1],
            },
        },
        "lags": {},
    }
    ret_frame, vol_frame, starts, ends, labels = _build_targets(gold.date, gold.close)
    for lag, scenario in scenarios.items():
        alignment_json["lags"][str(lag)] = {
            "status_counts": scenario.availability_status.value_counts().to_dict(),
            "matched_rows": int(scenario.source_log_return.notna().sum()),
            "actual_known_at": "UNKNOWN",
            "max_asof_age_days": MAX_ASOF_AGE_DAYS,
        }
        lag_feature = feature_result.features[interaction_ids[lag]]
        source_return = scenario.source_log_return.reset_index(drop=True)
        feature_sets = {
            "gold_only": gold_features.copy(),
            "vix_only": pd.DataFrame({f"vix_log_return_lag_{lag}": source_return}),
            "full": pd.concat(
                [
                    gold_features,
                    pd.DataFrame(
                        {
                            f"vix_log_return_lag_{lag}": source_return,
                            interaction_ids[lag]: lag_feature.reset_index(drop=True),
                        }
                    ),
                ],
                axis=1,
            ),
        }
        for group, frame in feature_sets.items():
            coverage_rows.append(
                {
                    "lag": lag,
                    "source_group": group,
                    "feature_rows": len(frame),
                    "complete_feature_rows": int(frame.notna().all(axis=1).sum()),
                    "vix_available_rows": int(source_return.notna().sum())
                    if group != "gold_only"
                    else len(gold),
                }
            )
        target_frame = ret_frame
        eligible, evaluations = _folds(feature_sets["full"], target_frame, labels, ends)
        for horizon in HORIZONS:
            ids = eligible[horizon]
            for target_family, targets in (
                ("forward_log_return", ret_frame),
                ("forward_realized_volatility", vol_frame),
            ):
                y = targets[f"h{horizon}"].to_numpy(float)
                for group, frame in feature_sets.items():
                    selected = frame.iloc[ids].reset_index(drop=True)
                    evaluation = evaluations[horizon]
                    scoring_contexts.append(
                        {
                            "features": selected,
                            "target": y,
                            "evaluation": evaluation,
                            "eligible_ids": ids,
                            "horizon": horizon,
                            "lag": lag,
                            "target_family": target_family,
                            "group": group,
                            "persistence": (
                                horizon * gold_return.to_numpy(float)[ids]
                                if target_family == "forward_log_return"
                                else np.sqrt(
                                    pd.Series(np.square(gold_return.to_numpy(float)))
                                    .rolling(horizon)
                                    .sum()
                                    .to_numpy(float)
                                )[ids]
                            ),
                        }
                    )
                    if group == "full" and target_family == "forward_log_return":
                        for fold in evaluation.outer_folds:
                            fold_rows.append(
                                {
                                    "lag": lag,
                                    "horizon": horizon,
                                    "fold": fold.fold,
                                    "train_rows": len(fold.train_indices),
                                    "evaluation_rows": len(fold.evaluation_indices),
                                    "purged_rows": len(fold.purged_indices),
                                    "first_evaluation_label": gold.date.iloc[
                                        ids[fold.evaluation_indices[0]]
                                    ],
                                    "last_evaluation_label": gold.date.iloc[
                                        ids[fold.evaluation_indices[-1]]
                                    ],
                                }
                            )
    run_dir = _allocate_run_dir(outroot, now)
    try:
        # All discovery, alignment and catalog evidence is emitted before protocol freeze.
        _write_json(run_dir / "data_inventory.json", inventory)
        caps = [
            {
                "path": r["path"],
                "provider": r.get("provider"),
                "instrument_or_series": r.get("instrument_or_series"),
                "raw_cleaned_class": r.get("raw_cleaned_class"),
                "rows": r.get("rows"),
                "exploratory_eligibility": r.get("exploratory_eligibility"),
                "sha256": r.get("sha256"),
            }
            for r in inventory["primary_source_datasets"]
        ]
        _write_csv(run_dir / "data_capability_matrix.csv", pd.DataFrame(caps))
        coverage_frame = pd.DataFrame(coverage_rows)
        _write_csv(run_dir / "coverage_matrix.csv", coverage_frame)
        _write_json(run_dir / "alignment_audit.json", alignment_json)
        alignment_rows = []
        for lag, scenario in scenarios.items():
            alignment_rows.extend(scenario.to_dict(orient="records"))
        alignment_frame = pd.DataFrame(alignment_rows)
        _write_csv(run_dir / "alignment_audit.csv", alignment_frame)
        _write_json(
            run_dir / "feature_catalog.json",
            {"features": list(feature_result.catalog), "classification": WARNING},
        )
        _write_json(
            run_dir / "feature_lineage.json",
            {
                "feature_catalog": list(feature_result.catalog),
                "source_hashes": source_hashes,
                "clock_status": "UNKNOWN",
            },
        )
        _write_json(
            run_dir / "experiment_ledger.json",
            {
                "attempts": list(feature_result.attempt_ledger),
                "classification": "DEVELOPMENT_ONLY_EXPLORATORY",
            },
        )
        protocol = _protocol(seed, source_hashes)
        protocol_path = run_dir / "protocol.json"
        _write_json(protocol_path, protocol)
        protocol_hash = _sha256(protocol_path)
        (run_dir / "protocol.sha256").write_text(
            f"{protocol_hash}  protocol.json\n", encoding="utf-8"
        )
        protocol_path.chmod(0o444)
        if _sha256(protocol_path) != protocol_hash:
            raise RuntimeError("frozen protocol checksum mismatch")

        # Scoring begins only after protocol exists, is hashed, and is read-only.
        for context in scoring_contexts:
            metrics, baseline, pred_rows, neg_rows = _score_configuration(
                context["features"],
                context["target"],
                context["evaluation"],
                context["eligible_ids"],
                horizon=context["horizon"],
                lag=context["lag"],
                target_family=context["target_family"],
                group=context["group"],
                persistence=context["persistence"],
                seed=seed,
            )
            all_metrics.extend(metrics)
            baseline_metrics.extend(baseline)
            negative_control_rows.extend(neg_rows)
            predictions_by_config[
                (
                    context["lag"],
                    context["horizon"],
                    context["target_family"],
                    context["group"],
                )
            ] = pred_rows
        for lag, horizon, target_family in sorted(
            {(k[0], k[1], k[2]) for k in predictions_by_config}
        ):
            by_group = {
                group: predictions_by_config[(lag, horizon, target_family, group)]
                for group in SOURCE_GROUPS
            }
            for candidate_group, reference_group in (
                ("vix_only", "gold_only"),
                ("full", "gold_only"),
                ("full", "vix_only"),
            ):
                result = _paired_fold_bootstrap(
                    by_group[candidate_group],
                    by_group[reference_group],
                    candidate_key="ridge",
                    reference_key="ridge",
                    horizon=horizon,
                    seed=seed + lag * 10000 + horizon * 100 + len(candidate_group),
                )
                comparison_rows.append(
                    {
                        "comparison_family": "source_group",
                        "candidate": candidate_group,
                        "reference": reference_group,
                        "target_family": target_family,
                        "horizon": horizon,
                        "lag": lag,
                        **result,
                    }
                )
            for group in SOURCE_GROUPS:
                for comparator in ("zero", "historical_mean", "persistence"):
                    result = _paired_fold_bootstrap(
                        by_group[group],
                        by_group[group],
                        candidate_key="ridge",
                        reference_key=comparator,
                        horizon=horizon,
                        seed=seed + lag * 10000 + horizon * 100 + len(comparator),
                    )
                    comparison_rows.append(
                        {
                            "comparison_family": "baseline",
                            "candidate": "ridge",
                            "reference": comparator,
                            "source_group": group,
                            "target_family": target_family,
                            "horizon": horizon,
                            "lag": lag,
                            **result,
                        }
                    )
        adjusted = _holm_adjust([float(row["p_value"]) for row in comparison_rows])
        for row, p_adj in zip(comparison_rows, adjusted):
            row["holm_adjusted_p"] = p_adj
            row["family_size"] = len(comparison_rows)
            row["development_gate_pass"] = bool(
                row.get("lower_95") is not None
                and row["lower_95"] > 0
                and p_adj <= 0.05
            )
        metrics_frame = pd.DataFrame(all_metrics)
        _write_csv(run_dir / "fold_metrics.csv", metrics_frame)
        _write_csv(run_dir / "baseline_comparison.csv", pd.DataFrame(baseline_metrics))
        _write_csv(
            run_dir / "source_ablation.csv",
            metrics_frame.loc[metrics_frame.model.eq("ridge")],
        )
        _write_csv(
            run_dir / "lag_sensitivity.csv",
            metrics_frame.loc[metrics_frame.model.eq("ridge")],
        )
        comparison_frame = pd.DataFrame(comparison_rows)
        _write_csv(run_dir / "paired_comparisons.csv", comparison_frame)
        _write_csv(
            run_dir / "negative_control.csv", pd.DataFrame(negative_control_rows)
        )

        def _pooled_rmse(
            target_family: str, horizon: int, lag: int, group: str, model: str
        ) -> float:
            selected = metrics_frame.loc[
                (metrics_frame.target_family == target_family)
                & (metrics_frame.horizon == horizon)
                & (metrics_frame.lag == lag)
                & (metrics_frame.source_group == group)
                & (metrics_frame.model == model)
            ]
            if selected.empty:
                return float("inf")
            return float(
                np.sqrt(
                    np.average(
                        np.square(selected.rmse), weights=selected.evaluation_rows
                    )
                )
            )

        gates = []
        for lag, horizon, target_family in sorted(
            {(k[0], k[1], k[2]) for k in predictions_by_config}
        ):
            for reference in ("gold_only", "vix_only"):
                matching = comparison_frame.loc[
                    (comparison_frame.comparison_family == "source_group")
                    & (comparison_frame.candidate == "full")
                    & (comparison_frame.reference == reference)
                    & (comparison_frame.target_family == target_family)
                    & (comparison_frame.horizon == horizon)
                    & (comparison_frame.lag == lag)
                ]
                if matching.empty:
                    raise RuntimeError(
                        f"missing paired source comparison for {(target_family, horizon, lag, reference)}; observed {comparison_frame[['comparison_family', 'candidate', 'reference', 'target_family', 'horizon', 'lag']].head().to_dict(orient='records')}"
                    )
                test = matching.iloc[0]
                candidate_rmse = _pooled_rmse(
                    target_family, horizon, lag, "full", "ridge"
                )
                reference_rmse = _pooled_rmse(
                    target_family, horizon, lag, reference, "ridge"
                )
                improvement_pct = (
                    (reference_rmse - candidate_rmse) / reference_rmse
                    if reference_rmse > 0
                    else 0.0
                )
                gates.append(
                    {
                        "target_family": target_family,
                        "horizon": horizon,
                        "lag": lag,
                        "gate": f"full_vs_{reference}",
                        "reference_model": "Ridge",
                        "pooled_rmse_improvement_pct": improvement_pct,
                        "positive_folds": test.positive_folds,
                        "fold_count": 3,
                        "bootstrap_lower_95": test.lower_95,
                        "holm_adjusted_p": test.holm_adjusted_p,
                        "pass": bool(
                            improvement_pct >= 0.01
                            and test.lower_95 > 0
                            and test.holm_adjusted_p <= 0.05
                            and test.positive_folds >= 2
                        ),
                        "interpretation": "development-only gate; not selection or independent confirmation",
                    }
                )
            baseline_candidates = [
                (name, _pooled_rmse(target_family, horizon, lag, "full", name))
                for name in ("zero", "historical_mean", "persistence")
            ]
            best_baseline, best_rmse = min(
                baseline_candidates, key=lambda item: item[1]
            )
            test = comparison_frame.loc[
                (comparison_frame.comparison_family == "baseline")
                & (comparison_frame.source_group == "full")
                & (comparison_frame.reference == best_baseline)
                & (comparison_frame.target_family == target_family)
                & (comparison_frame.horizon == horizon)
                & (comparison_frame.lag == lag)
            ].iloc[0]
            candidate_rmse = _pooled_rmse(target_family, horizon, lag, "full", "ridge")
            improvement_pct = (
                (best_rmse - candidate_rmse) / best_rmse if best_rmse > 0 else 0.0
            )
            gates.append(
                {
                    "target_family": target_family,
                    "horizon": horizon,
                    "lag": lag,
                    "gate": "full_vs_strongest_simple_baseline",
                    "reference_model": best_baseline,
                    "pooled_rmse_improvement_pct": improvement_pct,
                    "positive_folds": test.positive_folds,
                    "fold_count": 3,
                    "bootstrap_lower_95": test.lower_95,
                    "holm_adjusted_p": test.holm_adjusted_p,
                    "pass": bool(
                        improvement_pct >= 0.01
                        and test.lower_95 > 0
                        and test.holm_adjusted_p <= 0.05
                        and test.positive_folds >= 2
                    ),
                    "interpretation": "development-only gate; not selection or independent confirmation",
                }
            )
        gate_frame = pd.DataFrame(gates)
        _write_csv(run_dir / "development_gates.csv", gate_frame)
        gate_pass_count = int(gate_frame["pass"].sum()) if not gate_frame.empty else 0
        decision = (
            "STOP_NO_EVIDENCE" if gate_pass_count == 0 else "COMPLETED_EXPLORATORY"
        )
        _write_json(
            run_dir / "knowledge_fallback.json",
            {
                "status": "REVIEWED_NO_NEW_PREREGISTRABLE_VARIANT"
                if gate_pass_count == 0
                else "NOT_REQUIRED",
                "reviewed_before_protocol_freeze": [
                    "Phase9 source-return and gold-relative-spread development experiments",
                    "Phase10-12 feature redundancy and no-feature decisions",
                    "docs/01_EDA_AND_STATISTICS.md W1-W3",
                    "output/pdf/Complete_EDA_Compendium.pdf pp.13-18, 21, 26-28",
                    "EDA/Final_Report/Forecasting_Handover.md §§5,10-11",
                ],
                "new_mechanism_scored": "lagged VIX log-return × trailing gold realized volatility 20",
                "gate_passes": gate_pass_count,
                "decision_rule": "No remaining source or mechanism justified a new bounded generation; stop after frozen comparison grid.",
                "classification": "ADAPTIVE_EXPLORATORY; no independent confirmation",
            },
        )
        _write_csv(run_dir / "folds.csv", pd.DataFrame(fold_rows))
        cards = run_dir / "model_cards"
        cards.mkdir()
        for family in TARGET_FAMILIES:
            for horizon in HORIZONS:
                subset = metrics_frame.loc[
                    (metrics_frame.target_family == family)
                    & (metrics_frame.horizon == horizon)
                ]
                card_metrics = (
                    subset.astype(object)
                    .where(pd.notna(subset), None)
                    .to_dict(orient="records")
                )
                _write_json(
                    cards / f"{family}_h{horizon}.json",
                    {
                        "classification": WARNING,
                        "target": family,
                        "horizon": horizon,
                        "model": "Ridge",
                        "feature_sets": list(SOURCE_GROUPS),
                        "fold_metrics": card_metrics,
                        "protocol_sha256": protocol_hash,
                        "source_clock_status": "UNKNOWN",
                        "limitations": [
                            "Adaptive development metrics only.",
                            "Observation date labels are not event or availability clocks.",
                            "No protected holdout read; no PIT or trading claims.",
                        ],
                    },
                )
        plots = _plots(
            run_dir, gold, vix, alignment_frame, coverage_frame, metrics_frame
        )
        summary = {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "classification": WARNING,
            "primary_target": "XAUUSD",
            "sources_used": [
                gold_path.relative_to(root).as_posix(),
                vix_path.relative_to(root).as_posix(),
            ],
            "sources_excluded": [
                "macro/COT and other markets: not part of this bounded runner"
            ],
            "source_assumptions": alignment_json["assumption"],
            "source_clock_status": "UNKNOWN",
            "protocol_sha256": protocol_hash,
            "scored_configurations": len(HORIZONS)
            * len(TARGET_FAMILIES)
            * len(SUPPORTED_LAGS),
            "full_vs_gold_gate_passes": int(
                gate_frame.loc[gate_frame.gate.eq("full_vs_gold_only"), "pass"].sum()
            )
            if not gate_frame.empty
            else 0,
            "full_vs_vix_gate_passes": int(
                gate_frame.loc[gate_frame.gate.eq("full_vs_vix_only"), "pass"].sum()
            )
            if not gate_frame.empty
            else 0,
            "development_cutoff_exclusive": FROZEN_DEVELOPMENT_CUTOFF,
            "decision": decision,
            "limitations": [
                "Previously inspected development data; metrics are adaptive.",
                "Verified PIT remains NO-GO.",
                "No protected/forward holdout was opened or scored.",
            ],
            "plots": plots,
        }
        _write_json(run_dir / "run_summary.json", summary)
        files = sorted(
            p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
        )
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "classification": WARNING,
            "protocol_sha256": protocol_hash,
            "inputs": source_hashes,
            "files": [
                {
                    "path": p.relative_to(run_dir).as_posix(),
                    "bytes": p.stat().st_size,
                    "sha256": _sha256(p),
                }
                for p in files
            ],
            "reproducibility": {
                "seed": int(seed),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "protocol_frozen_before_scoring": True,
            },
        }
        _write_json(run_dir / "manifest.json", manifest)
    except Exception:
        raise
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    path = run_phase14_multisource(args.repo_root, args.output_root, seed=args.seed)
    print(
        json.dumps(
            {
                "event": "phase14_multisource_run_complete",
                "output": str(path),
                "warning": WARNING,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
