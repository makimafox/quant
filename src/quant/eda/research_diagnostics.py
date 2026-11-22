"""Post-G1, training-only Phase 12 diagnostic review; never scores a holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew

from quant.eda.feature_evolution import FeatureEvolution, materialize_candidates
from quant.eda.phase10_run import HORIZONS, _folds, _prepare
from quant.eda.phase12_run import (
    INPUT_SHA256,
    WARNING,
    _append,
    _sha,
    _write,
    verify_manifest,
)
from quant.eda.target_research import build_targets


def _rank_ic(x: np.ndarray, y: np.ndarray) -> float | None:
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return value if np.isfinite(value) else None


def training_diagnostics(
    feature: np.ndarray, target: np.ndarray, regime: np.ndarray, *, horizon: int
) -> dict:
    """Describe exactly the supplied training rows, including rolling and state IC."""
    f, y, v = (np.asarray(values, dtype=float) for values in (feature, target, regime))
    if not len(y) or len(f) != len(y) or len(v) != len(y) or not np.isfinite(y).all():
        raise ValueError("nonempty aligned finite training target is required")
    finite_v = v[np.isfinite(v)]
    threshold = float(np.quantile(finite_v, 0.75)) if len(finite_v) else None
    high = (
        np.isfinite(v) & (v >= threshold)
        if threshold is not None
        else np.zeros(len(v), dtype=bool)
    )
    other = (
        np.isfinite(v) & (v < threshold)
        if threshold is not None
        else np.zeros(len(v), dtype=bool)
    )
    width = 60
    rolling = [
        _rank_ic(f[end - width : end], y[end - width : end])
        for end in range(width, len(y) + 1, width)
    ]
    rolling = [value for value in rolling if value is not None]
    std = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    midpoint = len(y) // 2
    feature_values = f[np.isfinite(f)]
    sign_changes = (
        float(np.mean(np.sign(feature_values[1:]) != np.sign(feature_values[:-1])))
        if len(feature_values) > 1
        else None
    )
    acf1 = (
        float(np.corrcoef(y[1:], y[:-1])[0, 1])
        if len(y) > 2 and np.ptp(y[1:]) > 0 and np.ptp(y[:-1]) > 0
        else None
    )
    return {
        "training_rows": len(y),
        "nominal_nonoverlap_count": len(y) // horizon,
        "overlap_shared_increments": horizon - 1,
        "target": {
            "mean": float(np.mean(y)),
            "std": std,
            "signal_to_noise_proxy_abs_mean_over_std": abs(float(np.mean(y))) / std
            if std > 0
            else None,
            "skew": float(skew(y, bias=False)) if len(y) > 2 and std > 0 else None,
            "q01": float(np.quantile(y, 0.01)),
            "q99": float(np.quantile(y, 0.99)),
            "acf1": acf1,
            "first_half_std": float(np.std(y[:midpoint], ddof=1))
            if midpoint > 1
            else None,
            "second_half_std": float(np.std(y[midpoint:], ddof=1))
            if len(y) - midpoint > 1
            else None,
            "drift_interpretation": "half-window scale comparison is descriptive, not a formal break test",
        },
        "feature_missing_rows": int((~np.isfinite(f)).sum()),
        "rank_ic": _rank_ic(f, y),
        "rolling_rank_ic_60_nonoverlapping": {
            "windows": len(rolling),
            "min": min(rolling) if rolling else None,
            "median": float(np.median(rolling)) if rolling else None,
            "max": max(rolling) if rolling else None,
        },
        "training_only_regime": {
            "feature": "volatility_regime_ratio_20_60",
            "q75_threshold": threshold,
            "high_rows": int(high.sum()),
            "other_rows": int(other.sum()),
            "high_rank_ic": _rank_ic(f[high], y[high]),
            "other_rank_ic": _rank_ic(f[other], y[other]),
        },
        "feature_sign_change_rate": sign_changes,
        "sign_change_interpretation": "feature-state change diagnostic only; no trading policy or turnover is inferred",
        "interaction_stability": "NOT_EVALUATED: no interaction feature was preregistered in G1",
    }


def run_fallback(repo_root: str | Path, run_dir: str | Path) -> Path:
    root, run = Path(repo_root).resolve(), Path(run_dir).resolve()
    verify_manifest(run)
    summary = json.loads((run / "run_summary.json").read_text())
    if summary.get("next_action") != "STOP_NO_EVIDENCE":
        raise ValueError("fallback stop review requires a G1 no-evidence result")
    output = run / "fallback_review.json"
    if output.exists():
        raise FileExistsError(
            "fallback review already exists; preserve the recorded review"
        )
    source = root / "src/quant/data/cleaned/cleaned_market_prices.csv"
    if (
        not source.is_file()
        or _sha(source) != INPUT_SHA256
        or summary.get("input_sha256") != INPUT_SHA256
    ):
        raise ValueError("source hash does not match the preregistered run")
    _raw, frame, labels, closes, base, old_targets, _starts, ends = _prepare(source)
    ids_by_h, evaluations = _folds(base, old_targets, labels, ends)
    targets = build_targets(closes)
    engine = FeatureEvolution(seed=2718, max_candidates=18, max_generations=3)
    attempts = [
        engine.propose(
            generation=1,
            operation="lagged_ohlc_body",
            parent_ids=(),
            parameters={"lag": 1},
        ),
        engine.propose(
            generation=1,
            operation="lagged_parkinson_volatility",
            parent_ids=(),
            parameters={"lag": 1, "window": 20},
        ),
    ]
    specs = [engine.archive[item.feature_id] for item in attempts]
    protocol = json.loads((run / "frozen_protocol.json").read_text())
    if [spec.feature_id for spec in specs] != [
        entry["feature_id"] for entry in protocol["candidates"]
    ]:
        raise ValueError("candidate IDs differ from frozen protocol")
    features = materialize_candidates(
        frame[["open", "high", "low", "close"]].reset_index(drop=True), specs
    )
    review = []
    for horizon in HORIZONS:
        ids = ids_by_h[horizon]
        for spec in specs:
            target = spec.target_applicability[0]
            feature = features[spec.feature_id].iloc[ids].to_numpy(float)
            y = targets[f"{target}_h{horizon}"].iloc[ids].to_numpy(float)
            regime = base["volatility_regime_ratio_20_60"].iloc[ids].to_numpy(float)
            for fold in evaluations[horizon].outer_folds:
                train = np.asarray(fold.train_indices, dtype=int)
                review.append(
                    {
                        "feature_id": spec.feature_id,
                        "target": target,
                        "horizon": horizon,
                        "outer_fold": int(fold.fold),
                        "diagnostics": training_diagnostics(
                            feature[train], y[train], regime[train], horizon=horizon
                        ),
                    }
                )
    dates = pd.to_datetime(frame.trade_date, format="%Y-%m-%d", errors="raise")
    allowed = labels < pd.Timestamp("2024-11-20T00:00:00Z")
    elapsed = dates[allowed].diff().dt.days.dropna()
    result = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": WARNING,
        "status": "TRAINING_ONLY_DESCRIPTIVE_FALLBACK",
        "decision": "STOP_NO_EVIDENCE",
        "input_sha256": INPUT_SHA256,
        "protocol_sha256": summary["protocol_sha256"],
        "training_fold_diagnostics": review,
        "data_alignment": {
            "date_label_duplicates": int(dates[allowed].duplicated().sum()),
            "label_gap_days_counts": {
                str(int(k)): int(v)
                for k, v in elapsed.value_counts().sort_index().items()
            },
            "interpretation": "calendar-label gaps are not authenticated missing sessions",
        },
        "knowledge_review": [
            "Compendium pp. 9–18 describes heavy tails and varying return scale; not source-clock evidence.",
            "Forecasting_Handover sections 4–6 flags timing and cross-source alignment uncertainty.",
            "Phase11 close-derived evolution had no selected feature; no materially new follow-up family emerged.",
        ],
        "limitations": [
            "date labels do not establish completed-bar/availability clocks",
            "rolling and regime IC are descriptive and adaptive",
            "no executable policy, transaction costs, or holdout performance has been evaluated",
        ],
        "next_action": "Stop generation search; authenticate the exact feed and availability before a new independent research question.",
    }
    parent_manifest_hash = _sha(run / "manifest.json")
    _write(output, result)
    _append(
        run / "experiment_ledger.jsonl",
        {
            "event": "training_only_fallback_review",
            "decision": "STOP_NO_EVIDENCE",
            "artifact": output.name,
            "sha256": _sha(output),
        },
    )
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path in (output, run / "experiment_ledger.jsonl"):
        manifest["artifacts"][str(path.relative_to(run))] = {
            "bytes": path.stat().st_size,
            "sha256": _sha(path),
        }
    manifest["post_run_review"] = {
        "parent_manifest_sha256": parent_manifest_hash,
        "artifact": output.name,
        "review_code_sha256": _sha(Path(__file__).resolve()),
    }
    _write(manifest_path, manifest)
    verify_manifest(run)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    path = run_fallback(root, args.run_dir)
    print(
        json.dumps(
            {
                "event": "phase12_fallback_complete",
                "artifact": str(path),
                "decision": "STOP_NO_EVIDENCE",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
