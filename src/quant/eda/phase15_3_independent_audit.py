"""Independent reference audit for saved Phase 15.3 forecasts (no refitting)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.eda.phase15_1_real_baseline import _load_xau_from_warehouse


HORIZONS = (1, 5, 20)
MODELS = (
    "training_mean_variance",
    "last_daily_variance_persistence",
    "rolling20_variance",
    "ewma_094_variance",
    "garch11_gaussian",
    "fixed_panel_ridge",
    "har_daily_ridge",
)
KEYS = (
    "dataset_id",
    "horizon",
    "fold_id",
    "origin_index",
    "origin_date",
    "target_end_index",
    "target_end_date",
)
FLOOR = 1e-12


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _literal_qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Independent literal formula; positive finite saved forecasts are required."""
    y, f = np.asarray(actual, dtype=np.float64), np.asarray(forecast, dtype=np.float64)
    if (
        y.shape != f.shape
        or y.ndim != 1
        or not np.isfinite(y).all()
        or not np.isfinite(f).all()
    ):
        raise ValueError("invalid QLIKE inputs")
    if (y < 0).any() or (f <= 0).any():
        raise ValueError("negative target or nonpositive forecast")
    return np.log(f) + y / f


def _independent_bootstrap(
    by_fold: list[np.ndarray],
    block_lengths: list[int],
    rng: np.random.Generator,
    *,
    replicates: int,
    family_size: int,
) -> list[dict]:
    weights = np.asarray([len(a) for a in by_fold], dtype=float)
    output = []
    for block in block_lengths:
        samples = []
        for delta in by_fold:
            n = len(delta)
            nblocks = int(np.ceil(n / block))
            starts = rng.integers(0, n, size=(replicates, nblocks), dtype=np.int32)
            circular = (
                starts[:, :, None] + np.arange(block, dtype=np.int32)[None, None, :]
            ) % n
            selected = circular.reshape(replicates, -1)[:, :n]
            samples.append(np.mean(delta[selected], axis=1))
        pooled = np.average(np.vstack(samples), axis=0, weights=weights)
        alpha = 0.05 / family_size
        output.append(
            {
                "block_length": int(block),
                "ordinary_95_interval": [
                    float(np.quantile(pooled, 0.025)),
                    float(np.quantile(pooled, 0.975)),
                ],
                f"familywise_bonferroni_95_interval_{family_size}_comparisons": [
                    float(np.quantile(pooled, alpha / 2)),
                    float(np.quantile(pooled, 1 - alpha / 2)),
                ],
                "bootstrap_mean": float(pooled.mean()),
            }
        )
    return output


def run_independent_audit(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    protocol = _json(run_dir / "protocol.json")
    predictions = pd.read_csv(run_dir / "matched_predictions.csv")
    saved_losses = pd.read_csv(run_dir / "row_losses.csv")
    metrics = _json(run_dir / "model_metrics.json")
    paired_report = _json(run_dir / "paired_loss_intervals.json")
    _fold_metrics = _json(run_dir / "fold_metrics.json")
    gold, snapshot_sha, metadata = _load_xau_from_warehouse()
    if snapshot_sha != protocol["dataset"]["sha256"]:
        raise ValueError("independent audit found changed data snapshot")
    if set(predictions.dataset_id.astype(str)) != {snapshot_sha}:
        raise ValueError("prediction dataset IDs do not match frozen snapshot")
    if (
        predictions.duplicated(list(KEYS)).any()
        or saved_losses.duplicated(list(KEYS)).any()
    ):
        raise ValueError("duplicate prediction keys")
    if not predictions[list(KEYS)].equals(saved_losses[list(KEYS)]):
        raise ValueError("row-loss table keys differ from matched predictions")
    dates = pd.DatetimeIndex(pd.to_datetime(gold.trade_date, utc=True))
    closes = gold.close.to_numpy(dtype=np.float64)
    returns = np.full(len(closes), np.nan, dtype=np.float64)
    returns[1:] = np.log(closes[1:] / closes[:-1])
    target_abs_error, target_checks, row_loss_abs_error = 0.0, 0, 0.0
    pooled_metric_abs_error = 0.0
    valid_counts = {}
    audit_rows = []
    rng = np.random.default_rng(protocol["primary_inference"]["seed"])
    family_size = (len(MODELS) - 1) * len(HORIZONS)
    if (
        paired_report.get("comparison_count") != family_size
        or len(paired_report.get("comparisons", {})) != family_size
    ):
        raise ValueError(
            "paired interval artifact does not contain the full frozen comparison family"
        )
    paired_check_count = 0
    paired_max_abs_error = 0.0
    for h in HORIZONS:
        sub = (
            predictions.loc[predictions.horizon.eq(h)]
            .sort_values(["fold_id", "origin_index"])
            .reset_index(drop=True)
        )
        saved_sub = (
            saved_losses.loc[saved_losses.horizon.eq(h)]
            .sort_values(["fold_id", "origin_index"])
            .reset_index(drop=True)
        )
        expected_rows = sum(f["validation_rows"] for f in protocol["folds"][str(h)])
        if len(sub) != expected_rows or len(sub) != len(saved_sub):
            raise ValueError(f"row coverage mismatch at h={h}")
        if not np.array_equal(
            sub.target_end_index.to_numpy(), sub.origin_index.to_numpy() + h
        ):
            raise ValueError(f"endpoint index mismatch at h={h}")
        if (
            sub.target_source_start_index.to_numpy() <= sub.origin_index.to_numpy()
        ).any():
            raise ValueError(f"target source does not begin after origin at h={h}")
        expected_origin_dates = dates.take(
            sub.origin_index.to_numpy(dtype=int)
        ).strftime("%Y-%m-%d")
        expected_end_dates = dates.take(
            sub.target_end_index.to_numpy(dtype=int)
        ).strftime("%Y-%m-%d")
        if not np.array_equal(
            sub.origin_date.astype(str).to_numpy(), np.asarray(expected_origin_dates)
        ):
            raise ValueError(f"origin date mismatch at h={h}")
        if not np.array_equal(
            sub.target_end_date.astype(str).to_numpy(), np.asarray(expected_end_dates)
        ):
            raise ValueError(f"target endpoint date mismatch at h={h}")
        expected_y = np.asarray(
            [
                np.sum(
                    np.square(returns[int(t) + 1 : int(t) + h + 1]), dtype=np.float64
                )
                for t in sub.origin_index
            ]
        )
        actual_y = sub.actual_variance.to_numpy(dtype=np.float64)
        err = np.abs(expected_y - actual_y)
        target_abs_error = max(target_abs_error, float(err.max(initial=0)))
        target_checks += len(err)
        if not np.allclose(expected_y, actual_y, rtol=0, atol=1e-15):
            raise ValueError(
                f"target calculation mismatch at h={h}; max diff={err.max():.17g}"
            )
        if (
            (sub.max_feature_source_index > sub.origin_index).any()
            or (sub.max_observed_forecast_return_index > sub.origin_index).any()
            or (sub.garch_fit_return_end_index > sub.origin_index).any()
            or (
                sub.training_target_max_end_index
                >= sub.groupby("fold_id").origin_index.transform("min")
            ).any()
        ):
            raise ValueError(f"information cutoff / train-label leakage at h={h}")
        for model in MODELS:
            if (sub[f"max_source_index_{model}"] > sub.origin_index).any():
                raise ValueError(
                    f"{model} source index exceeds forecast origin at h={h}"
                )
        common = sub.common_all_model_subset.astype(bool).to_numpy()
        for model in MODELS:
            values = sub[model].to_numpy(dtype=np.float64)
            if (
                np.isfinite(values).sum() != expected_rows
                or not np.isfinite(values).all()
                or (values <= 0).any()
            ):
                raise ValueError(f"invalid or missing {model} forecast at h={h}")
            valid_counts[f"h{h}:{model}"] = int(np.isfinite(values).sum())
            own_losses = _literal_qlike(actual_y, values)
            saved_col = saved_sub[f"qlike_loss_{model}"].to_numpy(dtype=np.float64)
            rowerr = np.max(np.abs(own_losses - saved_col))
            row_loss_abs_error = max(row_loss_abs_error, float(rowerr))
            if not np.allclose(own_losses, saved_col, rtol=1e-12, atol=1e-10):
                raise ValueError(
                    f"row QLIKE mismatch for {model} h={h}; max diff={rowerr:.17g}"
                )
            reported = metrics[f"h{h}"]["model_metrics_common_subset"][model]
            for key, actual_value in (
                ("qlike", own_losses.mean()),
                ("rmse", np.sqrt(np.mean((values - actual_y) ** 2))),
                ("mae", np.mean(np.abs(values - actual_y))),
            ):
                diff = abs(float(actual_value) - float(reported[key]))
                pooled_metric_abs_error = max(pooled_metric_abs_error, diff)
                if not np.isclose(actual_value, reported[key], rtol=1e-12, atol=1e-10):
                    raise ValueError(
                        f"pooled metric mismatch {model} h={h} {key}: {diff:.17g}"
                    )
        if not common.all():
            raise ValueError(f"expected full model common intersection at h={h}")
        for name in MODELS:
            floor_hits = int((sub[name].to_numpy(float) <= FLOOR).sum())
            ceiling_hits = int((sub[name].to_numpy(float) >= np.exp(10)).sum())
            audit_rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "rows": len(sub),
                    "floor_hits_at_1e-12": floor_hits,
                    "ceiling_hits_at_exp10": ceiling_hits,
                }
            )
        for candidate in MODELS:
            if candidate == "ewma_094_variance":
                continue
            d = _literal_qlike(
                actual_y, sub[candidate].to_numpy(float)
            ) - _literal_qlike(actual_y, sub.ewma_094_variance.to_numpy(float))
            saved_pair = metrics.get("paired_comparisons", {}).get(f"h{h}:{candidate}")
            if saved_pair is None:
                raise ValueError(
                    f"paired comparison artifact missing: h={h} {candidate}"
                )
            paired_json_item = paired_report["comparisons"].get(f"h{h}:{candidate}")
            if paired_json_item != saved_pair:
                raise ValueError(
                    f"paired interval JSON differs from frozen model metrics h={h} {candidate}"
                )
            paired_check_count += 1
            paired_max_abs_error = max(
                paired_max_abs_error, abs(float(d.mean()) - saved_pair["mean_delta"])
            )
            if not np.isclose(
                d.mean(), saved_pair["mean_delta"], rtol=1e-12, atol=1e-10
            ):
                raise ValueError(f"paired mean mismatch h={h} {candidate}")
            by_fold = [
                d[sub.fold_id.to_numpy() == fold_id]
                for fold_id in sorted(sub.fold_id.unique())
            ]
            independent_intervals = _independent_bootstrap(
                by_fold,
                protocol["primary_inference"]["block_lengths_by_horizon"][str(h)],
                rng,
                replicates=protocol["primary_inference"]["bootstrap_replicates"],
                family_size=family_size,
            )
            saved_intervals = saved_pair["bootstrap"]["intervals"]
            if len(independent_intervals) != len(saved_intervals):
                raise ValueError("paired bootstrap block-length table mismatch")
            for expected_interval, saved_interval in zip(
                independent_intervals, saved_intervals
            ):
                family_key = (
                    f"familywise_bonferroni_95_interval_{family_size}_comparisons"
                )
                for interval_key in ("ordinary_95_interval", family_key):
                    diffs = np.abs(
                        np.asarray(expected_interval[interval_key])
                        - np.asarray(saved_interval[interval_key])
                    )
                    paired_max_abs_error = max(paired_max_abs_error, float(diffs.max()))
                    if not np.allclose(
                        expected_interval[interval_key],
                        saved_interval[interval_key],
                        rtol=1e-12,
                        atol=1e-10,
                    ):
                        raise ValueError(
                            f"independent bootstrap interval mismatch h={h} {candidate} {interval_key}"
                        )
    report = {
        "status": "PASS",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "dataset_sha256": snapshot_sha,
        "input_rows": metadata["row_count"],
        "matched_prediction_rows": len(predictions),
        "target_rows_independently_recomputed": target_checks,
        "maximum_target_absolute_error": target_abs_error,
        "maximum_independent_row_qlike_absolute_error": row_loss_abs_error,
        "maximum_pooled_metric_absolute_error": pooled_metric_abs_error,
        "paired_comparisons_independently_checked": paired_check_count,
        "maximum_paired_mean_or_interval_absolute_error": paired_max_abs_error,
        "forecast_availability": valid_counts,
        "forecast_bounds": audit_rows,
        "all_model_keys_common": True,
        "qlike_convention": "literal log(f)+y/f with finite f>0",
        "interpretation_limit": "arithmetic/fold/cutoff checks do not authenticate historical source availability or independent validation",
    }
    (run_dir / "independent_audit.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    return report
