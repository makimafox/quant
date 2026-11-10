"""Single-run Phase 28.2 model/evaluation implementation; consumes verified in-memory arrays only."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ALPHAS = (0.1, 1.0, 10.0)
HORIZONS = (1, 5, 20)
LAMBDA = 0.94
FLOOR = 1e-12
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2701
FAMILY_ALPHA = 0.05 / 3


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    y, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if y.ndim != 1 or y.shape != f.shape or not len(y):
        raise ValueError("actual/forecast must be nonempty aligned vectors")
    if not np.isfinite(y).all() or (y < 0).any() or not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("QLIKE requires finite nonnegative actuals and positive forecasts")
    safe = np.maximum(f, FLOOR)
    return np.log(safe) + y / safe


def _fit_predict(x_train, y_train, x_eval, alpha):
    if not np.isfinite(x_train).all() or not np.isfinite(x_eval).all():
        raise ValueError("no imputation permitted; feature rows must be complete")
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xev = scaler.transform(x_eval)
    model = Ridge(alpha=float(alpha))
    model.fit(xtr, np.log(np.maximum(y_train, FLOOR)))
    raw_log = model.predict(xev)
    pred = np.exp(np.clip(raw_log, math.log(FLOOR), 10.0))
    return pred, int(np.count_nonzero(raw_log < math.log(FLOOR))), int(np.count_nonzero(raw_log > 10.0))


def _bootstrap_upper(deltas_by_fold, rng, h):
    sizes = np.asarray([len(d) for d in deltas_by_fold], dtype=float)
    if (sizes <= 0).any():
        raise ValueError("every outer fold must contain paired rows")
    fold_draws = []
    block_lengths = []
    for deltas in deltas_by_fold:
        n = len(deltas)
        block = min(n, max(h, int(math.ceil(n ** (1.0 / 3.0)))))
        block_lengths.append(block)
        nblocks = int(math.ceil(n / block))
        starts = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, nblocks), dtype=np.int32)
        indices = (starts[:, :, None] + np.arange(block, dtype=np.int32)[None, None, :]) % n
        indices = indices.reshape(BOOTSTRAP_REPLICATES, -1)[:, :n]
        fold_draws.append(deltas[indices].mean(axis=1))
    pooled = np.average(np.vstack(fold_draws), axis=0, weights=sizes)
    return {
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "block_lengths_by_fold": block_lengths,
        "fold_weights": sizes.astype(int).tolist(),
        "one_sided_bonferroni_98_333333_percent_upper": float(np.quantile(pooled, 1.0 - FAMILY_ALPHA)),
        "bootstrap_mean": float(pooled.mean()),
    }


def run_study(*, X_by_h, X_all, target_by_h, dates_by_h, endpoint_by_h,
              source_rows, source_dates_all, squared_returns, output_dir,
              source_digest, date_digest, protocol_digest, dataset_audit_path):
    """Run the frozen Ridge/EWMA comparison once; persist paired forecasts and aggregate diagnostics."""
    started = time.perf_counter()
    outdir = Path(output_dir)
    gate_c = json.loads(Path(dataset_audit_path).read_text())
    if gate_c.get("gate_status") != "GATE_C_PASS":
        raise ValueError("independent Gate C approval required")
    if gate_c.get("independent_review", {}).get("verdict") != "GATE_C_PASS":
        raise ValueError("independent Gate C verdict missing")
    if gate_c.get("source_sha256") != source_digest or gate_c.get("protocol_sha256") != protocol_digest:
        raise ValueError("source/protocol digest mismatch")
    # Bind every in-memory input to the independently approved Gate C digests
    # before the first fit or QLIKE call.
    close_hasher, key_hasher = hashlib.sha256(), hashlib.sha256()
    observed_dates = []
    for symbol, trade_date, close in source_rows:
        if isinstance(trade_date, datetime):
            trade_date = trade_date.date()
        day = trade_date.isoformat()
        if symbol != "^GSPC" or not np.isfinite(float(close)) or float(close) <= 0:
            raise ValueError("in-memory source row invalid before fit")
        observed_dates.append(day)
        close_hasher.update((symbol+"\t"+day+"\t"+float(close).hex()+"\n").encode("utf-8"))
        key_hasher.update((day+"\n").encode("utf-8"))
    if close_hasher.hexdigest() != source_digest or key_hasher.hexdigest() != date_digest:
        raise ValueError("in-memory PostgreSQL source no longer matches Gate B")
    if observed_dates != list(source_dates_all) or len(observed_dates) != gate_c.get("row_count"):
        raise ValueError("source row keys do not match the Gate C date sequence")
    close_values = np.asarray([float(row[2]) for row in source_rows], dtype=np.float64)
    verified_returns = np.full(len(close_values), np.nan, dtype=np.float64)
    verified_returns[1:] = np.log(close_values[1:] / close_values[:-1])
    verified_squared_returns = verified_returns ** 2
    if not np.array_equal(np.asarray(squared_returns, dtype=np.float64), verified_squared_returns, equal_nan=True):
        raise ValueError("EWMA input vector does not match the Gate B source closes")
    expected_feature_hash = hashlib.sha256(np.asarray(X_all[20:], dtype="<f8").tobytes(order="C")).hexdigest()
    if expected_feature_hash != gate_c.get("feature_matrix_sha256"):
        raise ValueError("in-memory feature matrix checksum does not match Gate C")
    for h in HORIZONS:
        n_h = len(source_rows) - 20 - h
        expected_dates = list(source_dates_all[20:20+n_h])
        expected_endpoints = list(source_dates_all[20+h:20+h+n_h])
        if len(target_by_h[h]) != n_h or list(dates_by_h[h]) != expected_dates or list(endpoint_by_h[h]) != expected_endpoints:
            raise ValueError(f"h={h} origin/endpoint keys do not match Gate C")
        if not np.array_equal(np.asarray(X_by_h[h]), np.asarray(X_all[20:20+n_h])):
            raise ValueError(f"h={h} feature matrix slice does not match Gate C")
        hasher = hashlib.sha256()
        for day, actual in zip(expected_dates, np.asarray(target_by_h[h], dtype=float)):
            hasher.update(day.encode()+b"\t"+float(actual).hex().encode()+b"\n")
        if hasher.hexdigest() != gate_c.get("target_checksums_by_horizon", {}).get(str(h)):
            raise ValueError(f"h={h} target checksum does not match Gate C")
    ewma = np.full(len(verified_squared_returns), np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(verified_squared_returns))
    if not len(finite):
        raise ValueError("no finite squared returns for EWMA initialization")
    first = int(finite[0])
    ewma[first] = float(verified_squared_returns[first])
    for i in range(first + 1, len(ewma)):
        if not np.isfinite(verified_squared_returns[i]):
            raise ValueError("nonfinite return after EWMA initialization")
        ewma[i] = LAMBDA * ewma[i-1] + (1.0-LAMBDA) * verified_squared_returns[i]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fold_output, pooled_output, paired_rows = [], {}, []
    fit_count, warnings_seen, candidates_clipped_low, candidates_clipped_high = 0, [], 0, 0
    for h in HORIZONS:
        x, y = np.asarray(X_by_h[h], float), np.asarray(target_by_h[h], float)
        dates, endpoints = dates_by_h[h], endpoint_by_h[h]
        if x.shape != (len(y), 4) or len(dates) != len(y) or len(endpoints) != len(y):
            raise ValueError("features, targets, dates, endpoint mismatch")
        if not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("nonfinite input/target or negative variance")
        n = len(y)
        cuts = [int(math.floor(.50*n)), int(math.floor(.67*n)), int(math.floor(.84*n)), n]
        hfolds, alpha_rows, delta_folds, outer_rows = [], [], [], []
        for j in range(3):
            start, end = cuts[j], cuts[j+1]
            train = np.arange(0, start-h, dtype=int)
            val = np.arange(start, end, dtype=int)
            M = start-h
            c1, c2 = int(math.floor(.60*M)), int(math.floor(.80*M))
            inner = ((np.arange(0, c1-h, dtype=int), np.arange(c1, c2, dtype=int)),
                     (np.arange(0, c2-h, dtype=int), np.arange(c2, M, dtype=int)))
            alpha_losses = {a: [] for a in ALPHAS}
            for alpha in ALPHAS:
                for it, iv in inner:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        inner_pred, _, _ = _fit_predict(x[it], y[it], x[iv], alpha)
                        fit_count += 1
                    warnings_seen.extend({"category": w.category.__name__, "message": str(w.message)} for w in caught)
                    alpha_losses[alpha].extend(qlike(y[iv], inner_pred).tolist())
            alpha_scores = {str(a): float(np.mean(alpha_losses[a])) for a in ALPHAS}
            chosen = min(ALPHAS, key=lambda a: (alpha_scores[str(a)], a))
            alpha_rows.append({"horizon": h, "outer_fold": j+1, "chosen_alpha": chosen,
                               "inner_pooled_qlike_by_alpha": alpha_scores,
                               "inner_validation_rows_by_fold": [len(iv) for _, iv in inner]})
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ridge_pred, clip_low, clip_high = _fit_predict(x[train], y[train], x[val], chosen)
                fit_count += 1
            warnings_seen.extend({"category": w.category.__name__, "message": str(w.message)} for w in caught)
            candidates_clipped_low += clip_low
            candidates_clipped_high += clip_high
            actual = y[val]
            # Origin dates map to source close rows 20+relative position.
            origin_rows = val + 20
            ewma_pred = np.maximum(h * ewma[origin_rows], FLOOR)
            ridge_loss, ewma_loss = qlike(actual, ridge_pred), qlike(actual, ewma_pred)
            delta = ridge_loss - ewma_loss
            if len(val) < 100:
                raise ValueError("frozen minimum of 100 validation origins violated")
            row = {
                "horizon": h, "outer_fold": j+1, "train_origins": len(train),
                "validation_origins": len(val), "chosen_alpha": chosen,
                "ridge_qlike": float(ridge_loss.mean()), "ewma_qlike": float(ewma_loss.mean()),
                "mean_paired_delta_ridge_minus_ewma": float(delta.mean()),
                "ridge_forecast_min": float(np.min(ridge_pred)), "ridge_forecast_max": float(np.max(ridge_pred)),
                "ridge_clip_low_count": clip_low, "ridge_clip_high_count": clip_high,
            }
            hfolds.append(row)
            delta_folds.append(delta)
            for k, local in enumerate(val):
                outer_rows.append({
                    "horizon": h, "outer_fold": j+1, "origin_date": dates[int(local)],
                    "target_end_date": endpoints[int(local)], "actual_rv": float(actual[k]),
                    "ridge_forecast": float(ridge_pred[k]), "ewma_forecast": float(ewma_pred[k]),
                    "ridge_qlike": float(ridge_loss[k]), "ewma_qlike": float(ewma_loss[k]),
                    "delta_ridge_minus_ewma": float(delta[k]),
                })
        all_delta = np.concatenate(delta_folds)
        all_ridge = np.asarray([r["ridge_qlike"] for r in outer_rows if r["horizon"] == h])
        all_ewma = np.asarray([r["ewma_qlike"] for r in outer_rows if r["horizon"] == h])
        boot = _bootstrap_upper(delta_folds, rng, h)
        mean_delta = float(all_delta.mean())
        horizon_summary = {
            "horizon": h, "matched_oof_origins": int(len(all_delta)),
            "folds": hfolds, "pooled_ridge_qlike": float(all_ridge.mean()),
            "inner_alpha_selection": alpha_rows,
            "pooled_ewma_qlike": float(all_ewma.mean()), "mean_paired_delta": mean_delta,
            "median_paired_delta": float(np.median(all_delta)),
            "sd_paired_delta": float(np.std(all_delta, ddof=1)),
            "paired_delta_definition": "Ridge QLIKE - EWMA QLIKE; negative favors Ridge",
            "bootstrap": boot,
        }
        if h == 1:
            drows = [r for r in outer_rows if r["horizon"] == 1]
            d = np.asarray([r["delta_ridge_minus_ewma"] for r in drows])
            order = np.argsort(d)[::-1]
            pos_sum = float(d[d > 0].sum())
            top1 = float(max(d[order[0]], 0.0))
            top5 = float(np.clip(d[order[:5]], 0, None).sum())
            horizon_summary["tail_diagnostics_h1_descriptive"] = {
                "mean_delta": mean_delta, "median_delta": float(np.median(d)),
                "largest_positive_gap": float(d[order[0]]), "largest_gap_origin": drows[int(order[0])]["origin_date"],
                "top1_share_of_positive_gaps": top1/pos_sum if pos_sum else 0.0,
                "top5_rows_share_of_positive_gaps": top5/pos_sum if pos_sum else 0.0,
                "mean_delta_without_largest_gap": float(np.delete(d, order[0]).mean()),
                "positive_gap_total": pos_sum,
            }
        pooled_output[str(h)] = horizon_summary
        fold_output.extend(hfolds)
        paired_rows.extend(outer_rows)

    if fit_count != 63:
        raise ValueError(f"unexpected fit count {fit_count}; frozen expectation is 63")
    # Classification is the direct reading of the frozen decision taxonomy:
    # any nonnegative horizon mean fails the point-improvement criterion (NEGATIVE);
    # all means negative but any adjusted UCB not below zero is INCONCLUSIVE.
    improvements = all(
        pooled_output[str(h)]["mean_paired_delta"] < 0 and
        pooled_output[str(h)]["bootstrap"]["one_sided_bonferroni_98_333333_percent_upper"] < 0
        for h in HORIZONS
    )
    point_means_improve = all(pooled_output[str(h)]["mean_paired_delta"] < 0 for h in HORIZONS)
    if improvements:
        decision = "BOUNDED_OFFLINE_DEVELOPMENT_IMPROVEMENT"
    elif not point_means_improve:
        decision = "BOUNDED_OFFLINE_NEGATIVE_RESULT"
    else:
        decision = "BOUNDED_OFFLINE_INCONCLUSIVE"

    table = pd.DataFrame(paired_rows).sort_values(["horizon", "outer_fold", "origin_date"], kind="stable")
    table.to_csv(outdir/"paired_forecasts.csv", index=False, lineterminator="\n", float_format="%.17g")
    fold_table = pd.DataFrame(fold_output)
    fold_table.to_csv(outdir/"fold_metrics.csv", index=False, lineterminator="\n", float_format="%.17g")
    paired_hashes = {}
    for h in HORIZONS:
        selected = table.loc[table.horizon.eq(h)].reset_index(drop=True)
        key_cols = ["horizon", "outer_fold", "origin_date", "target_end_date"]
        value_cols = ["actual_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike", "ewma_qlike", "delta_ridge_minus_ewma"]
        key_payload = selected[key_cols].to_csv(index=False, lineterminator="\n").encode("utf-8")
        value_payload = np.asarray(selected[value_cols], dtype="<f8").tobytes(order="C")
        paired_hashes[str(h)] = {
            "rows": int(len(selected)),
            "keys_sha256": hashlib.sha256(key_payload).hexdigest(),
            "paired_values_and_losses_sha256": hashlib.sha256(value_payload).hexdigest(),
        }
    result = {
        "gate_status": "GATE_D_EVALUATED",
        "decision": decision,
        "protocol_id": "phase28_gspc_variance_offline_v2",
        "protocol_sha256": protocol_digest,
        "source_close_sha256": source_digest,
        "dataset_fold_audit_sha256": hashlib.sha256(Path(dataset_audit_path).read_bytes()).hexdigest(),
        "models": {
            "candidate": {"family": "Ridge", "alphas": list(ALPHAS),
                          "selection": "per-horizon pooled inner-fold QLIKE; smaller alpha exact tie",
                          "preprocessing": "StandardScaler fitted on training partition only; no imputation/winsorization",
                          "target": "log(max(RV,1e-12))", "prediction": "exp(clip(log_prediction,log(1e-12),10))"},
            "baseline": {"family": "EWMA", "lambda": LAMBDA,
                         "initialization": "first finite squared return", "forecast": "max(h*state_t,1e-12)"},
        },
        "horizons": pooled_output,
        "paired_oof_hashes_by_horizon": paired_hashes,
        "paired_forecasts_csv_sha256": hashlib.sha256((outdir/"paired_forecasts.csv").read_bytes()).hexdigest(),
        "fold_metrics_csv_sha256": hashlib.sha256((outdir/"fold_metrics.csv").read_bytes()).hexdigest(),
        "fit_calls": fit_count,
        "fit_call_expectation": 63,
        "warnings": warnings_seen,
        "ridge_forecast_clip_counts": {"lower": candidates_clipped_low, "upper": candidates_clipped_high},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                      "one_sided_family_alpha": FAMILY_ALPHA,
                      "percentile": 1.0-FAMILY_ALPHA,
                      "block_rule": "min(n,max(h,ceil(n^(1/3)))) within each outer fold; folds resampled independently; pooled by matched row count"},
        "row_level_forecast_artifact": "paired_forecasts.csv",
        "raw_market_prices_persisted": False,
        "target_values_persisted_only_as_derived_paired_evaluation_rows": True,
        "protected_holdout_accessed": False,
        "phase21_or_phase24_ledger_accessed_or_modified": False,
        "elapsed_seconds": time.perf_counter()-started,
    }
    (outdir/"model_results.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    return result
