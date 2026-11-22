"""Training-only coefficient stability review for completed Phase 12 trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quant.eda.feature_evolution import FeatureEvolution, materialize_candidates
from quant.eda.phase10_run import HORIZONS as HORIZONS, _folds, _prepare
from quant.eda.phase11_run import _ridge_pipeline
from quant.eda.phase12_run import (
    INPUT_SHA256,
    WARNING,
    _append,
    _sha,
    _write,
    verify_manifest,
)
from quant.eda.target_research import build_targets


def summarize_coefficients(rows: list[dict]) -> dict:
    if not rows:
        return {"status": "NOT_EVALUATED", "reason": "candidate pruned before fitting"}
    values = np.asarray(
        [row["candidate_standardized_coefficient"] for row in rows], dtype=float
    )
    signs = np.sign(values).astype(int).tolist()
    return {
        "status": "TRAINING_ONLY_DESCRIPTIVE",
        "folds": rows,
        "coefficient_signs": signs,
        "same_nonzero_sign_in_all_folds": bool(
            all(sign == signs[0] and sign != 0 for sign in signs)
        ),
        "coefficient_range": [float(values.min()), float(values.max())],
        "limitation": "Standardized coefficients are conditional on the full correlated feature matrix and are not causal importance.",
    }


def review_importance(repo_root: str | Path, run_dir: str | Path) -> Path:
    root, run = Path(repo_root).resolve(), Path(run_dir).resolve()
    verify_manifest(run)
    output = run / "model_importance_review.json"
    if output.exists():
        raise FileExistsError("model importance review already exists")
    summary = json.loads((run / "run_summary.json").read_text())
    source = root / "src/quant/data/cleaned/cleaned_market_prices.csv"
    if (
        summary.get("input_sha256") != INPUT_SHA256
        or not source.is_file()
        or _sha(source) != INPUT_SHA256
    ):
        raise ValueError("source hash differs from frozen experiment")
    trials = json.loads((run / "model_metrics.json").read_text())["trials"]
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
    generated = materialize_candidates(
        frame[["open", "high", "low", "close"]].reset_index(drop=True), specs
    )
    output_rows = []
    for trial in trials:
        h, feature_id, target = trial["horizon"], trial["feature_id"], trial["target"]
        records = []
        if trial["result"]["status"] == "SCORED":
            ids = ids_by_h[h]
            x = base.iloc[ids].reset_index(drop=True)
            matrix = np.column_stack(
                [x.to_numpy(float), generated[feature_id].iloc[ids].to_numpy(float)]
            )
            y = targets[f"{target}_h{h}"].iloc[ids].to_numpy(float)
            saved = {row["fold"]: row for row in trial["result"]["fold_metrics"]}
            for fold in evaluations[h].outer_folds:
                train = np.asarray(fold.train_indices, dtype=int)
                alpha = saved[fold.fold]["candidate_alpha"]
                estimator = _ridge_pipeline(alpha).fit(matrix[train], y[train])
                coefficients = estimator.named_steps["ridge"].coef_
                candidate_coefficient = float(coefficients[-1])
                rank = int(
                    1 + np.sum(np.abs(coefficients[:-1]) > abs(candidate_coefficient))
                )
                records.append(
                    {
                        "fold": int(fold.fold),
                        "training_rows": len(train),
                        "alpha": alpha,
                        "candidate_standardized_coefficient": candidate_coefficient,
                        "absolute_rank_among_15_features": rank,
                    }
                )
        output_rows.append(
            {
                "feature_id": feature_id,
                "target": target,
                "horizon": h,
                "importance": summarize_coefficients(records),
            }
        )
    report = {
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "warning": WARNING,
        "status": "TRAINING_ONLY_DESCRIPTIVE",
        "protocol_sha256": summary["protocol_sha256"],
        "input_sha256": INPUT_SHA256,
        "trials": output_rows,
        "note": "Refit only the already selected fold alpha on the original training rows; no validation scores or selection are recomputed.",
    }
    parent_manifest = _sha(run / "manifest.json")
    _write(output, report)
    _append(
        run / "experiment_ledger.jsonl",
        {
            "event": "training_only_importance_review",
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
    manifest["model_importance_review"] = {
        "parent_manifest_sha256": parent_manifest,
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
    path = review_importance(Path(__file__).resolve().parents[3], args.run_dir)
    print(
        json.dumps(
            {"event": "phase12_importance_review_complete", "artifact": str(path)}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
