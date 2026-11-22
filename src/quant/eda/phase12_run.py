"""Run preregistered Phase 12 OHLC and target research on development rows."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm
import sklearn

from quant.eda.data_capability import inspect_capabilities
from quant.eda.feature_evolution import FeatureEvolution, materialize_candidates
from quant.eda.features.registry import FEATURE_REGISTRY_VERSION
from quant.eda.phase10_run import HORIZONS, _folds, _prepare
from quant.eda.phase11_run import (
    _bootstrap_improvement,
    _correlation_prune,
    _holm,
    _ic_diagnostic,
    _metrics,
    _ridge_pipeline,
    _select_alpha,
)
from quant.eda.target_research import (
    TARGET_CONTRACT_VERSION,
    build_targets,
    target_contracts,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, fold_as_dict

WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
INPUT_SHA256 = "7d3963a521a8013ed2bce788638087fd6fa2a1d48042362ca84781963556695e"
BOOTSTRAP_REPLICATES = 1000
CONTROL_REPLICATES = 10


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    )


def _append(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(obj, sort_keys=True, allow_nan=False, default=str) + "\n"
        )


def verify_manifest(directory: Path) -> None:
    """Fail before scoring if the required prior artifact inventory is damaged."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prior manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    inventory = manifest.get("artifacts")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("prior manifest has no artifact inventory")
    for name, item in inventory.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise ValueError(f"prior manifest has missing or unsafe artifact: {name}")
        if path.stat().st_size != item.get("bytes") or _sha(path) != item.get("sha256"):
            raise ValueError(f"prior manifest checksum/size mismatch: {name}")


def _run_dir(root: Path, now: datetime | None = None) -> Path:
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo("Asia/Bangkok"))
    prefix = local.strftime("%Y-%m-%d_%H-%M-%S")
    candidate = root / f"{prefix}_xauusd_phase12_exploratory"
    suffix = 1
    while candidate.exists():
        candidate = root / f"{prefix}_{suffix:02d}_xauusd_phase12_exploratory"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _hac_pvalue(loss_by_fold: list[np.ndarray], horizon: int) -> dict[str, Any]:
    """Two-sided Newey–West diagnostic on paired squared-error improvement."""
    values = np.concatenate(loss_by_fold)
    n = len(values)
    lag = min(n - 1, max(horizon - 1, int(math.ceil(n ** (1 / 3)))))
    centered = [
        np.asarray(part, dtype=float) - float(np.mean(values)) for part in loss_by_fold
    ]
    longrun = sum(float(np.dot(part, part)) for part in centered) / n
    for k in range(1, lag + 1):
        covariance = (
            sum(
                float(np.dot(part[k:], part[:-k])) for part in centered if len(part) > k
            )
            / n
        )
        longrun += 2 * (1 - k / (lag + 1)) * covariance
    se = math.sqrt(max(longrun, 0.0) / n)
    mean = float(np.mean(values))
    p = float(2 * norm.sf(abs(mean / se))) if se > 0 and np.isfinite(se) else 1.0
    return {
        "mean_squared_error_improvement": mean,
        "standard_error": se,
        "raw_p_value": p,
        "hac_lag": lag,
        "interpretation": "exploratory HAC approximation; adaptive development data and overlap limit inference",
    }


def _next_action(trials: list[dict[str, Any]]) -> str:
    """Do not open another generation when no candidate passes all gates."""
    return (
        "REPLICATE_ON_FUTURE_PROTECTED_DATA"
        if any(row.get("decision") == "PROMISING_EXPLORATORY" for row in trials)
        else "STOP_NO_EVIDENCE"
    )


def _evaluate(
    base: pd.DataFrame,
    feature: pd.Series,
    y: np.ndarray,
    historical_vol: np.ndarray,
    evaluation: Any,
    *,
    target: str,
    horizon: int,
    seed: int,
) -> dict[str, Any]:
    x = base.to_numpy(dtype=float)
    f = feature.to_numpy(dtype=float)
    if not np.isfinite(f).all() or not np.isfinite(y).all():
        return {
            "status": "REJECTED",
            "reason": "nonfinite_feature_or_target",
            "raw_p_value": 1.0,
        }
    redundant = [
        _correlation_prune(feature, base, np.asarray(fold.train_indices, dtype=int))
        for fold in evaluation.outer_folds
    ]
    pruned = any(item["redundant"] for item in redundant)
    augmented = np.column_stack((x, f))
    folds = []
    control = []
    rng = np.random.default_rng(seed + 10000)
    for i, fold in enumerate(evaluation.outer_folds):
        train = np.asarray(fold.train_indices, dtype=int)
        valid = np.asarray(fold.evaluation_indices, dtype=int)
        parent_alpha, parent_inner = _select_alpha(x, y, evaluation.inner_folds[i])
        parent = _ridge_pipeline(parent_alpha).fit(x[train], y[train]).predict(x[valid])
        predictions = {
            "parent_ridge": parent,
            "training_mean": np.full(len(valid), float(y[train].mean())),
        }
        candidate_alpha, candidate_inner = None, []
        if not pruned:
            candidate_alpha, candidate_inner = _select_alpha(
                augmented, y, evaluation.inner_folds[i]
            )
            predictions["candidate_ridge"] = (
                _ridge_pipeline(candidate_alpha)
                .fit(augmented[train], y[train])
                .predict(augmented[valid])
            )
        if target == "forward_log_return":
            predictions["zero_return"] = np.zeros(len(valid))
            predictions["persistence"] = (
                horizon * base["log_return_1"].to_numpy(float)[valid]
            )
        elif target == "forward_realized_volatility":
            predictions["historical_volatility"] = historical_vol[valid]
        else:
            raise ValueError(f"unsupported target: {target}")
        if any(not np.isfinite(value).all() for value in predictions.values()):
            return {
                "status": "REJECTED",
                "reason": "baseline_nonfinite",
                "raw_p_value": 1.0,
            }
        reference = predictions["training_mean"]
        shuffled_improvements = []
        for _ in range(CONTROL_REPLICATES):
            shuffled = (
                _ridge_pipeline(1.0)
                .fit(x[train], rng.permutation(y[train]))
                .predict(x[valid])
            )
            shuffled_improvements.append(
                float(
                    _metrics(y[valid], reference)["rmse"]
                    - _metrics(y[valid], shuffled)["rmse"]
                )
            )
        control.append(
            {
                "fold": int(fold.fold),
                "replicates": CONTROL_REPLICATES,
                "improved_over_training_mean": sum(
                    value > 0 for value in shuffled_improvements
                ),
                "rmse_improvements": shuffled_improvements,
                "interpretation": "training-label shuffle sanity check, not proof of no leakage",
            }
        )
        folds.append(
            {
                "fold": int(fold.fold),
                "actual": y[valid],
                "predictions": predictions,
                "parent_alpha": parent_alpha,
                "candidate_alpha": candidate_alpha,
                "parent_inner_rmse": parent_inner,
                "candidate_inner_rmse": candidate_inner,
                "feature_ic": _ic_diagnostic(f[valid], y[valid]),
                "train_rows": len(train),
                "eval_rows": len(valid),
            }
        )
    actual = np.concatenate([fold["actual"] for fold in folds])
    model_names = list(folds[0]["predictions"])
    pooled_predictions = {
        name: np.concatenate([fold["predictions"][name] for fold in folds])
        for name in model_names
    }
    pooled_metrics = {
        name: _metrics(actual, predicted)
        for name, predicted in pooled_predictions.items()
    }
    if pruned:
        return {
            "status": "REJECTED",
            "reason": "training_fold_redundancy",
            "raw_p_value": 1.0,
            "redundancy_by_fold": redundant,
            "pooled_metrics": pooled_metrics,
            "fold_metrics": [
                {
                    "fold": fold["fold"],
                    "training_rows": fold["train_rows"],
                    "evaluation_rows": fold["eval_rows"],
                    "models": {
                        name: _metrics(fold["actual"], prediction)
                        for name, prediction in fold["predictions"].items()
                    },
                    "feature_ic": fold["feature_ic"],
                }
                for fold in folds
            ],
            "negative_control": control,
            "sample_warning": "Adjacent h-row labels overlap; row counts exceed independent sample information.",
        }
    simple = [
        name for name in model_names if name not in {"parent_ridge", "candidate_ridge"}
    ]
    strongest = min(simple, key=lambda name: pooled_metrics[name]["rmse"])
    lengths = [len(fold["actual"]) for fold in folds]
    offsets = np.cumsum([0, *lengths])
    segments = [
        np.arange(offsets[i], offsets[i + 1], dtype=int) for i in range(len(lengths))
    ]
    block = max(horizon, int(math.ceil(len(actual) ** (1 / 3))))
    comparisons = {
        name: _bootstrap_improvement(
            actual,
            pooled_predictions["candidate_ridge"],
            pooled_predictions[name],
            segments,
            block_length=block,
            seed=seed + 500 + i,
            replicates=BOOTSTRAP_REPLICATES,
        )
        for i, name in enumerate(("parent_ridge", strongest))
    }
    losses = [
        (fold["actual"] - fold["predictions"]["parent_ridge"]) ** 2
        - (fold["actual"] - fold["predictions"]["candidate_ridge"]) ** 2
        for fold in folds
    ]
    hac = _hac_pvalue(losses, horizon)
    fold_metrics = [
        {
            "fold": fold["fold"],
            "training_rows": fold["train_rows"],
            "evaluation_rows": fold["eval_rows"],
            "models": {
                name: _metrics(fold["actual"], prediction)
                for name, prediction in fold["predictions"].items()
            },
            "parent_alpha": fold["parent_alpha"],
            "candidate_alpha": fold["candidate_alpha"],
            "parent_inner_rmse": fold["parent_inner_rmse"],
            "candidate_inner_rmse": fold["candidate_inner_rmse"],
            "feature_ic": fold["feature_ic"],
        }
        for fold in folds
    ]
    positive_folds = sum(float(np.mean(loss)) > 0 for loss in losses)
    parent_rmse = pooled_metrics["parent_ridge"]["rmse"]
    candidate_rmse = pooled_metrics["candidate_ridge"]["rmse"]
    simple_rmse = pooled_metrics[strongest]["rmse"]
    gates = {
        "one_percent_vs_parent": parent_rmse > 0
        and candidate_rmse <= 0.99 * parent_rmse,
        "one_percent_vs_best_simple_baseline": simple_rmse > 0
        and candidate_rmse <= 0.99 * simple_rmse,
        "positive_loss_in_two_folds": positive_folds >= 2,
        "interval_positive_vs_parent_and_simple": all(
            comparisons[name]["lower_95"] is not None
            and comparisons[name]["lower_95"] > 0
            for name in ("parent_ridge", strongest)
        ),
    }
    return {
        "status": "SCORED",
        "raw_p_value": hac["raw_p_value"],
        "hac": hac,
        "pooled_metrics": pooled_metrics,
        "strongest_simple_baseline": strongest,
        "bootstrap_comparisons": comparisons,
        "fold_metrics": fold_metrics,
        "redundancy_by_fold": redundant,
        "gates": gates,
        "negative_control": control,
        "sample_warning": "Adjacent h-row labels overlap; row counts exceed independent sample information.",
    }


def _plots(directory: Path, diagnostics: dict, trials: list[dict]) -> list[str]:
    folder = directory / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for target, offset in (
        ("forward_log_return", -0.18),
        ("forward_realized_volatility", 0.18),
    ):
        counts = [
            diagnostics[f"{target}_h{h}"]["valid_development_rows"] for h in HORIZONS
        ]
        ax.bar(np.arange(3) + offset, counts, width=0.36, label=target)
    ax.set_xticks(range(3), [f"h={h}" for h in HORIZONS])
    ax.set_ylabel("Eligible development rows")
    ax.set_title("Target alignment and coverage; labels are row-order proxies")
    ax.legend(fontsize=8)
    path = folder / "target_coverage.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(str(path.relative_to(directory)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    scored = [row for row in trials if row["result"]["status"] == "SCORED"]
    for ax, target in zip(axes, ("forward_log_return", "forward_realized_volatility")):
        subset = [row for row in scored if row["target"] == target]
        labels = [f"h={row['horizon']}" for row in subset]
        delta = [
            row["result"]["pooled_metrics"]["candidate_ridge"]["rmse"]
            - row["result"]["pooled_metrics"][
                row["result"]["strongest_simple_baseline"]
            ]["rmse"]
            for row in subset
        ]
        ax.axhline(0, color="black", linewidth=0.8)
        ax.bar(range(len(labels)), delta)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("Candidate − matched baseline RMSE")
        ax.set_title(target.replace("_", " "))
        if not subset:
            ax.text(
                0.5, 0.5, "All candidates pruned", ha="center", transform=ax.transAxes
            )
    path = folder / "baseline_deltas.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(str(path.relative_to(directory)))
    fig, ax = plt.subplots(figsize=(6, 3), constrained_layout=True)
    categories = ("REJECTED", "INCONCLUSIVE", "PROMISING_EXPLORATORY")
    ax.bar(
        categories,
        [sum(row["decision"] == category for row in trials) for category in categories],
    )
    ax.set_ylabel("Candidate × horizon trials")
    ax.set_title("G1 evolution decisions")
    path = folder / "evolution_trace.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(str(path.relative_to(directory)))
    return paths


def run_phase12(
    repo_root: str | Path,
    input_path: str | Path,
    output_root: str | Path,
    *,
    seed: int = 2718,
) -> Path:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != 2718:
        raise ValueError("Phase 12 scoring requires the preregistered seed 2718")
    root = Path(repo_root).resolve()
    source = Path(input_path).resolve()
    required = [
        source,
        root / "output/pdf/Complete_EDA_Compendium.pdf",
        root / "docs/01_EDA_AND_STATISTICS.md",
        root / "docs/02_MODELS_AND_TRADING.md",
        root / "EDA_MISSION.md",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"required input or knowledge source missing: {path}"
            )
    if (
        source != (root / "src/quant/data/cleaned/cleaned_market_prices.csv").resolve()
        or _sha(source) != INPUT_SHA256
    ):
        raise ValueError(
            "input path/hash differs from the frozen real-data protocol; no status upgrade is available"
        )
    prior = root / "reports/figures/2026-11-06_19-20-54_xauusd_phase11_exploratory"
    verify_manifest(prior)
    prior_runs = []
    for previous in sorted(Path(output_root).glob("*_xauusd_phase12_exploratory")):
        manifest_path = previous / "manifest.json"
        if not manifest_path.is_file():
            prior_runs.append(
                {
                    "run_id": previous.name,
                    "status": "INCOMPLETE",
                    "ledger_present": (previous / "experiment_ledger.jsonl").is_file(),
                }
            )
            continue
        verify_manifest(previous)
        earlier = json.loads(manifest_path.read_text())
        if (
            earlier.get("input", {}).get("sha256") == INPUT_SHA256
            and earlier.get("seed") == seed
        ):
            prior_runs.append(
                {
                    "run_id": previous.name,
                    "status": "COMPLETED",
                    "manifest_sha256": _sha(manifest_path),
                    "interpretation": "repeated hypothesis set; not independent evidence",
                }
            )
            prior_code = earlier.get("code_sha256", {})
            if prior_code and all(
                (root / name).is_file() and _sha(root / name) == digest
                for name, digest in prior_code.items()
            ):
                raise ValueError(
                    "an identical Phase12 experiment already exists; reuse it instead of rescoring"
                )
    capability = inspect_capabilities(root)
    audit = capability["gold_ohlc_audit"]
    if any(
        audit[key]
        for key in ("missing_or_nonfinite", "nonpositive", "ordering_violations")
    ):
        raise ValueError(
            "XAUUSD OHLC is incomplete or incoherent; OHLC hypotheses blocked"
        )
    _raw, frame, labels, closes, base_features, old_targets, _starts, ends = _prepare(
        source
    )
    eligible, evaluations = _folds(base_features, old_targets, labels, ends)
    engine = FeatureEvolution(seed=seed, max_candidates=18, max_generations=3)
    attempts = [
        engine.propose(
            generation=1,
            operation="lagged_ohlc_body",
            parent_ids=(),
            parameters={"lag": 1},
            rationale="Prior completed bar body may reflect directional pressure; local EDA guide W1 and timing caveat.",
        ),
        engine.propose(
            generation=1,
            operation="lagged_parkinson_volatility",
            parent_ids=(),
            parameters={"lag": 1, "window": 20},
            rationale="Range may describe risk variation; Compendium pp. 14–18, exploratory unverified bar availability.",
        ),
    ]
    if any(attempt.status != "PROPOSED" for attempt in attempts):
        raise ValueError(
            "predeclared feature definitions were rejected before evaluation"
        )
    specs = [engine.archive[attempt.feature_id] for attempt in attempts]
    run = _run_dir(Path(output_root))
    try:
        ledger = run / "experiment_ledger.jsonl"
        _write(run / "data_capability.json", capability)
        protocol = {
            "version": "1.0.0",
            "status": "FROZEN_BEFORE_SCORING",
            "classification": "UNVERIFIED_EXPLORATORY_REAL",
            "warning": WARNING,
            "seed": seed,
            "input_sha256": INPUT_SHA256,
            "observation_time": "date labels used for order only; known_at and completion unverified",
            "exclusive_development_anchor": FROZEN_DEVELOPMENT_CUTOFF,
            "targets": [contract.to_dict() for contract in target_contracts()],
            "candidates": [spec.to_dict() for spec in specs],
            "max_generations": 3,
            "max_candidate_definitions": 18,
            "g1_evaluated_feature_definitions": 2,
            "hypothesis_family": "2 feature-target pairs x 3 horizons; Holm across six, unavailable p=1",
            "folds": "Phase10: 3 expanding outer / 2 inner chronological; closed interval label purge; no post-evaluation training rows",
            "baselines": {
                "forward_log_return": [
                    "zero_return",
                    "training_mean",
                    "persistence",
                    "parent_ridge",
                ],
                "forward_realized_volatility": [
                    "training_mean",
                    "historical_volatility",
                    "parent_ridge",
                ],
            },
            "model": "Ridge, alpha 0.1/1/10 selected in inner folds, fold-local imputation and scaling",
            "prune": "reject |training-fold Pearson correlation| >= 0.95 or invalid OHLC/lineage/coverage",
            "decision": "at least 1% gain vs parent and strongest simple baseline, positive paired loss in 2/3 folds, Holm p<.05 and paired block intervals >0; otherwise inconclusive/rejected",
            "inference": "HAC paired squared-error p against parent, Holm six; 1000 fold-bounded block bootstrap intervals; adaptive exploratory only",
            "prior_search": "Phase 9–11 used this history; Phase11 close-only G1 was null. Prior adaptive searches are not covered by this six-test correction; no independent confirmation is claimed.",
            "prior_phase12_runs": prior_runs,
            "negative_control": "10 training-label shuffles per outer fold/target/horizon; fixed Ridge alpha 1; sanity only",
            "protected_holdout": "no reads/unseal/scoring",
        }
        protocol_path = run / "frozen_protocol.json"
        _write(protocol_path, protocol)
        protocol_path.chmod(0o444)
        protocol_hash = _sha(protocol_path)
        _append(ledger, {"event": "protocol_frozen", "protocol_sha256": protocol_hash})
        _append(
            ledger,
            {
                "event": "prior_phase12_run_history",
                "runs": prior_runs,
                "multiplicity_note": "repeated identical candidate hypotheses are not independent evidence",
            },
        )
        for attempt in engine.ledger():
            _append(ledger, {"event": "feature_attempt", **attempt})
        bars = frame.loc[:, ["open", "high", "low", "close"]].reset_index(drop=True)
        generated = materialize_candidates(bars, specs)
        targets = build_targets(closes)
        diagnostics: dict[str, Any] = {}
        trials: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            ids = eligible[horizon]
            base = base_features.iloc[ids].reset_index(drop=True)
            evaluation = evaluations[horizon]
            for spec in specs:
                target = spec.target_applicability[0]
                y = targets[f"{target}_h{horizon}"].iloc[ids].to_numpy(float)
                hist = (
                    targets[f"historical_realized_volatility_h{horizon}"]
                    .iloc[ids]
                    .to_numpy(float)
                )
                values = generated[spec.feature_id].iloc[ids].reset_index(drop=True)
                diagnostics[f"{target}_h{horizon}"] = {
                    "valid_development_rows": int(np.isfinite(y).sum()),
                    "mean": float(np.mean(y)),
                    "median": float(np.median(y)),
                    "std": float(np.std(y, ddof=1)),
                    "q01": float(np.quantile(y, 0.01)),
                    "q99": float(np.quantile(y, 0.99)),
                    "label_overlap_shared_increments": horizon - 1,
                    "nominal_nonoverlap_count": int(len(y) // horizon),
                    "warning": "nominal nonoverlap count is not a formal effective sample size; labels and source clocks are unverified",
                }
                result = _evaluate(
                    base,
                    values,
                    y,
                    hist,
                    evaluation,
                    target=target,
                    horizon=horizon,
                    seed=seed
                    + horizon * 100
                    + (0 if target == "forward_log_return" else 10000),
                )
                trial = {
                    "feature_id": spec.feature_id,
                    "hypothesis_id": spec.hypothesis_id,
                    "target": target,
                    "horizon": horizon,
                    "result": result,
                }
                trials.append(trial)
                _append(ledger, {"event": "candidate_horizon_trial", **trial})
        adjusted = _holm(
            [float(row["result"].get("raw_p_value", 1.0)) for row in trials]
        )
        for row, p in zip(trials, adjusted):
            result = row["result"]
            result["holm_adjusted_p"] = p
            if result["status"] == "REJECTED":
                row["decision"] = "REJECTED"
            else:
                result["gates"]["holm_below_0_05"] = p < 0.05
                row["decision"] = (
                    "PROMISING_EXPLORATORY"
                    if all(result["gates"].values())
                    else "INCONCLUSIVE"
                )
            _append(
                ledger,
                {
                    "event": "decision",
                    "feature_id": row["feature_id"],
                    "target": row["target"],
                    "horizon": row["horizon"],
                    "decision": row["decision"],
                    "holm_adjusted_p": p,
                },
            )
        promising = [
            row for row in trials if row["decision"] == "PROMISING_EXPLORATORY"
        ]
        next_action = _next_action(trials)
        fallback = {
            "triggered": not bool(promising),
            "decision": next_action,
            "diagnosis": "Review target scale, overlap, OHLC timing and train-fold redundancy; neither provider labels nor date order authenticate availability.",
            "observed_trials": [
                {
                    "target": row["target"],
                    "horizon": row["horizon"],
                    "decision": row["decision"],
                    "reason": row["result"].get("reason"),
                    "max_training_correlation": max(
                        (fold["max_abs_correlation"] or 0)
                        for fold in row["result"].get("redundancy_by_fold", [{}])
                    )
                    if row["result"].get("redundancy_by_fold")
                    else None,
                    "pooled_metrics": row["result"].get("pooled_metrics"),
                    "fold_feature_ic": [
                        fold.get("feature_ic")
                        for fold in row["result"].get("fold_metrics", [])
                    ],
                }
                for row in trials
            ],
            "target_distribution_and_overlap": diagnostics,
            "source_audit": {
                "gold_ohlc": capability["gold_ohlc_audit"],
                "gold_equal_prior_close_rows": capability[
                    "gold_equal_prior_close_rows"
                ],
                "strict_pit_status": capability["strict_pit_status"],
            },
            "knowledge_sources": [
                "docs/01_EDA_AND_STATISTICS.md W1–W3",
                "output/pdf/Complete_EDA_Compendium.pdf pp. 9–18",
                "EDA/Final_Report/Forecasting_Handover.md sections 4–6",
            ],
            "next_action": "Stop additional generations; obtain authentic same-feed timing and a new independent research question."
            if not promising
            else "Preserve protocol; require independently governed future same-feed evaluation.",
            "limitations": [
                "source clocks, completion, license and revision history unverified",
                "all folds were previously inspected development",
                "overlap reduces effective sample size",
            ],
        }
        _append(ledger, {"event": "fallback_review", **fallback})
        plots = _plots(run, diagnostics, trials)
        _write(
            run / "feature_catalog.json",
            {
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "seeds": [spec.to_dict() for spec in engine.seeds.values()],
                "candidates": [spec.to_dict() for spec in specs],
                "attempts": engine.ledger(),
            },
        )
        _write(
            run / "target_diagnostics.json",
            {
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "contracts": [c.to_dict() for c in target_contracts()],
                "diagnostics": diagnostics,
            },
        )
        _write(
            run / "model_metrics.json",
            {
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "trials": trials,
            },
        )
        _write(
            run / "research_decisions.json",
            {
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "holm_family_size": len(trials),
                "fallback": fallback,
                "decisions": [
                    {
                        k: row[k]
                        for k in (
                            "feature_id",
                            "hypothesis_id",
                            "target",
                            "horizon",
                            "decision",
                        )
                    }
                    for row in trials
                ],
            },
        )
        _write(
            run / "folds.json",
            {
                str(h): {
                    "outer": [fold_as_dict(f) for f in evaluations[h].outer_folds],
                    "inner": [
                        [fold_as_dict(f) for f in group]
                        for group in evaluations[h].inner_folds
                    ],
                }
                for h in HORIZONS
            },
        )
        for row in trials:
            _write(
                run / f"models/{row['hypothesis_id']}_h{row['horizon']}.json",
                {
                    "classification": "UNVERIFIED_EXPLORATORY_REAL",
                    "warning": WARNING,
                    "protocol_sha256": protocol_hash,
                    "input_sha256": INPUT_SHA256,
                    "model": "Ridge"
                    if row["result"]["status"] == "SCORED"
                    else "parent Ridge; candidate pruned",
                    "target": row["target"],
                    "horizon": row["horizon"],
                    "feature_id": row["feature_id"],
                    "decision": row["decision"],
                    "result": row["result"],
                    "limitations": fallback["limitations"],
                },
            )
        _write(
            run / "run_summary.json",
            {
                "run_id": run.name,
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "input_sha256": INPUT_SHA256,
                "protocol_sha256": protocol_hash,
                "feature_definitions": len(attempts),
                "candidate_horizon_trials": len(trials),
                "decisions": {
                    status: sum(row["decision"] == status for row in trials)
                    for status in ("REJECTED", "INCONCLUSIVE", "PROMISING_EXPLORATORY")
                },
                "next_action": next_action,
                "selected_features": [],
                "verified_training": False,
                "trading_ready": False,
                "plots": plots,
            },
        )
        code_paths = [
            Path(__file__),
            root / "src/quant/eda/data_capability.py",
            root / "src/quant/eda/target_research.py",
            root / "src/quant/eda/feature_evolution.py",
            root / "src/quant/eda/phase10_run.py",
            root / "src/quant/eda/phase11_run.py",
            root / "src/quant/models/evaluation.py",
        ]
        try:
            git_revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            git_revision = None
        inventory = {
            str(path.relative_to(run)): {
                "bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
            for path in sorted(run.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        }
        _write(
            run / "manifest.json",
            {
                "run_id": run.name,
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "timezone": "Asia/Bangkok",
                "input": {
                    "path": str(source),
                    "sha256": INPUT_SHA256,
                    "bytes": source.stat().st_size,
                },
                "protocol_sha256": protocol_hash,
                "seed": seed,
                "git_revision": git_revision,
                "feature_registry_version": FEATURE_REGISTRY_VERSION,
                "target_contract_version": TARGET_CONTRACT_VERSION,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "code_sha256": {
                    str(path.relative_to(root)): _sha(path) for path in code_paths
                },
                "artifacts": inventory,
            },
        )
        return run
    except Exception as exc:
        _append(
            run / "experiment_ledger.jsonl",
            {
                "event": "run_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-root", default="reports/figures")
    parser.add_argument("--seed", type=int, default=2718)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]
    result = run_phase12(root, args.input, args.output_root, seed=args.seed)
    print(
        json.dumps(
            {
                "event": "phase12_run_complete",
                "run_dir": str(result),
                "classification": "UNVERIFIED_EXPLORATORY_REAL",
                "warning": WARNING,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
