"""Run Phase 10 exploratory, development-only target and model diagnostics.

Observation-date labels are used strictly as chronology proxies, never as
verified event, decision, bar-completion, or availability clocks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant.eda.feature_diagnostics import PERMITTED_FEATURES, diagnose_features
from quant.eda.features import (
    FEATURE_REGISTRY as FEATURE_REGISTRY,
    FEATURE_REGISTRY_VERSION,
    build_candidate_features,
)
from quant.eda.target_diagnostics import diagnose_targets
from quant.models.benchmark import benchmark_nested
from quant.models.evaluation import (
    FROZEN_DEVELOPMENT_CUTOFF,
    HORIZON_MINIMUMS as HORIZON_MINIMUMS,
    PROTOCOL_VERSION,
    create_nested_evaluation,
    fold_as_dict,
    protocol_preregistration,
)

WARNING = "UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING"
HORIZONS = (1, 5, 20)
RUN_SUFFIX = "_xauusd_phase10_exploratory"
FEATURE_GROUPS = {
    "returns_momentum": ["log_return_1", "log_return_5", "momentum_20"],
    "trend_reversion": ["sma_gap_20", "drawdown_20", "return_zscore_20"],
    "volatility_risk": [
        "realized_volatility_20",
        "downside_semivolatility_20",
        "absolute_return_q95_60",
        "volatility_regime_ratio_20_60",
    ],
    "distribution_dependence": [
        "return_skew_60",
        "return_excess_kurtosis_60",
        "return_autocorrelation_1_60",
        "variance_ratio_5_60",
    ],
}


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=str) + "\n"
    ).encode()


def _write_json(path: Path, value: object) -> None:
    path.write_bytes(_json_bytes(value))


def _fingerprint_code() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__),
        root / "eda" / "target_diagnostics.py",
        root / "eda" / "feature_diagnostics.py",
        root / "models" / "evaluation.py",
        root / "models" / "benchmark.py",
        root / "eda" / "features" / "registry.py",
    ]
    return {str(p.relative_to(root.parent)): _sha256(p) for p in paths if p.is_file()}


def _allocate_run_dir(output_root: Path, now: datetime | None = None) -> Path:
    stamp = (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d_%H-%M-%S")
    )
    base = output_root / f"{stamp}{RUN_SUFFIX}"
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = output_root / f"{stamp}_{suffix:02d}{RUN_SUFFIX}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _to_utc_label(values: pd.Series) -> pd.DatetimeIndex:
    # Date labels have no clock semantics. UTC-midnight normalization only
    # supplies a sortable representation to the timestamp-based split API.
    parsed = pd.to_datetime(values, errors="raise")
    if getattr(parsed.dt, "tz", None) is not None:
        return pd.DatetimeIndex(parsed.dt.tz_convert("UTC"))
    return pd.DatetimeIndex(parsed.dt.tz_localize("UTC"))


def _prepare(input_path: Path):
    raw = pd.read_csv(input_path)
    required = {"trade_date", "symbol", "close", "source"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"market input missing required columns: {missing}")
    frame = raw.loc[raw.symbol.astype(str).eq("XAUUSD")].copy()
    if frame.empty:
        raise ValueError("input contains no XAUUSD rows")
    frame["_label"] = pd.to_datetime(frame.trade_date, errors="coerce")
    frame["close"] = pd.to_numeric(frame.close, errors="coerce")
    frame = frame.sort_values("_label", kind="stable").reset_index(drop=True)
    if frame._label.isna().any() or frame._label.duplicated().any():
        raise ValueError("trade_date observation labels must be valid and unique")
    if (
        frame.close.isna().any()
        or not np.isfinite(frame.close.to_numpy()).all()
        or (frame.close <= 0).any()
    ):
        raise ValueError("XAUUSD close must be finite and positive")
    if frame.source.isna().any() or frame.source.nunique() != 1:
        raise ValueError("XAUUSD rows must have one explicit source label")
    labels_utc = _to_utc_label(frame.trade_date)
    closes = frame.close.astype(float).reset_index(drop=True)
    features = build_candidate_features(
        pd.DataFrame({"close": closes}, index=pd.RangeIndex(len(frame)))
    )
    features = features.loc[:, list(PERMITTED_FEATURES)]
    target_frame = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    start_labels, end_labels = {}, {}
    for h in HORIZONS:
        target_frame[f"h{h}"] = np.log(closes.shift(-h) / closes)
        end = pd.Series(labels_utc, index=pd.RangeIndex(len(frame))).shift(-h)
        start_labels[h] = labels_utc
        end_labels[h] = pd.DatetimeIndex(end)
    return (
        raw,
        frame,
        labels_utc,
        closes,
        features.reset_index(drop=True),
        target_frame,
        start_labels,
        end_labels,
    )


def _input_classification(source: Path) -> tuple[str, str]:
    # Only the repository's reviewed Phase 9 cleaned export is classified as
    # real exploratory data. Arbitrary files and generated fixtures remain a
    # research sandbox unless a future evidence contract says otherwise.
    approved = (
        Path(__file__).resolve().parents[3]
        / "src/quant/data/cleaned/cleaned_market_prices.csv"
    )
    if source.resolve() == approved.resolve():
        return "UNVERIFIED_EXPLORATORY_REAL", WARNING
    return "RESEARCH_SANDBOX", "RESEARCH_SANDBOX / NOT VALIDATED / NOT FOR TRADING"


def _folds(
    features: pd.DataFrame,
    target_frame: pd.DataFrame,
    labels: pd.DatetimeIndex,
    ends: dict[int, pd.DatetimeIndex],
    warmup: int = 64,
):
    anchor = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    eligible_by_h = {}
    evaluations = {}
    features_ready = features.notna().all(axis=1)
    # Only after the catalog's established maximum 64-row warmup; this keeps
    # the benchmark's development window aligned to the Phase 9 usable set.
    for h in HORIZONS:
        end = ends[h]
        eligible = (
            (labels < anchor)
            & (end < anchor)
            & features_ready.to_numpy()
            & target_frame[f"h{h}"].notna().to_numpy()
        )
        ids = np.flatnonzero(eligible)
        if not len(ids):
            raise ValueError(f"no eligible development observations for horizon {h}")
        eligible_by_h[h] = ids
        evaluation = create_nested_evaluation(
            labels[ids],
            labels[ids],
            end[ids],
            horizon=h,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        evaluations[h] = evaluation
    return eligible_by_h, evaluations


def _feature_report(diags: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for h, diagnostic in diags.items():
        for feature in diagnostic["features"]:
            for fold_name, fold in feature["folds"].items():
                stats = fold["targets"][str(h)]
                rows.append(
                    {
                        "feature_id": feature["feature_id"],
                        "formula": feature["formula"],
                        "horizon": int(h),
                        "lag": feature["lag"],
                        "observable_at_assumption": feature["observable_at_assumption"],
                        "availability_status": feature["availability_status"],
                        "availability_evidence": feature["availability_evidence"],
                        "fold": fold_name,
                        "n": stats["n"],
                        "missing": fold["missing"],
                        "pearson_ic": stats["pearson_ic"],
                        "rank_ic": stats["rank_ic"],
                        "pearson_ci95": json.dumps(
                            (stats.get("pearson_uncertainty") or {}).get("ci95")
                        ),
                        "rank_ci95": json.dumps(
                            (stats.get("rank_uncertainty") or {}).get("ci95")
                        ),
                        "pearson_holm_p": (
                            stats.get("holm_adjusted_p_values") or {}
                        ).get("pearson_ic"),
                        "rank_holm_p": (stats.get("holm_adjusted_p_values") or {}).get(
                            "rank_ic"
                        ),
                        "sign_persistence": (
                            feature.get("stability", {})
                            .get(str(h), {})
                            .get("nonzero_sign_persistence")
                        ),
                        "classification": "EXPLORATORY",
                    }
                )
    return pd.DataFrame(rows)


def _holm_adjust(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda pair: (pair[1], pair[0]))
    adjusted = [1.0] * len(values)
    running = 0.0
    for rank, (index, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (len(values) - rank) * float(p_value)))
        adjusted[index] = running
    return adjusted


def _apply_global_feature_holm(feature_diags: dict[str, dict]) -> None:
    hypotheses = []
    for horizon, diagnostic in feature_diags.items():
        for feature in diagnostic["features"]:
            for fold_name, fold in feature["folds"].items():
                stats = fold["targets"][str(horizon)]
                for metric in ("pearson_ic", "rank_ic"):
                    hypotheses.append(
                        (
                            stats,
                            metric,
                            float((stats.get("p_values") or {}).get(metric, 1.0)),
                        )
                    )
    adjusted = _holm_adjust([item[2] for item in hypotheses])
    for (stats, metric, _), value in zip(hypotheses, adjusted):
        stats.setdefault("holm_adjusted_p_values", {})[metric] = value
    family = {
        "definition": "All permitted feature x outer fold x horizon x Pearson/rank IC hypotheses across h=1/5/20; frozen before estimability checks.",
        "family_size": len(hypotheses),
        "unavailable_hypotheses_counted_as_p_one": sum(
            (stats.get("inference_status") or {}).get(metric)
            == "UNESTIMABLE_P_EQUALS_1"
            for stats, metric, _ in hypotheses
        ),
        "correction": "Holm step-down across all horizons and folds",
    }
    for diagnostic in feature_diags.values():
        diagnostic["multiple_testing_family"] = family
        diagnostic["uncertainty_method"]["multiple_comparison"] = (
            family["definition"]
            + "; unestimable tests receive p=1; approximate p-values inherit HAC normal-approximation limitations."
        )


def _apply_global_model_holm(benchmarks: dict[str, dict]) -> None:
    comparisons = []
    for horizon, benchmark in benchmarks.items():
        for model in (
            "ridge",
            "elastic_net",
            "random_forest",
            "hist_gradient_boosting",
        ):
            for baseline in ("zero_return", "historical_mean", "persistence"):
                result = (
                    benchmark["comparisons_vs_baselines"].get(model, {}).get(baseline)
                )
                if result is None:
                    result = {
                        "status": "UNAVAILABLE_COUNTED_AS_P_ONE",
                        "raw_diagnostic_iid_squared_error_p": 1.0,
                    }
                    benchmark["comparisons_vs_baselines"].setdefault(model, {})[
                        baseline
                    ] = result
                comparisons.append(
                    (
                        horizon,
                        model,
                        baseline,
                        result,
                        float(result.get("raw_diagnostic_iid_squared_error_p", 1.0)),
                    )
                )
    adjusted = _holm_adjust([item[4] for item in comparisons])
    for (_, _, _, result, _), value in zip(comparisons, adjusted):
        result["holm_adjusted_diagnostic_iid_p"] = value
    for horizon, model, result in [
        (h, model, comparison)
        for h, benchmark in benchmarks.items()
        for model, comparison in benchmark["comparisons_vs_zero"].items()
    ]:
        result["holm_adjusted_diagnostic_iid_p"] = (
            benchmarks[horizon]["comparisons_vs_baselines"]
            .get(model, {})
            .get("zero_return", {})
            .get("holm_adjusted_diagnostic_iid_p", 1.0)
        )
    family = [
        f"h{horizon}:{model}:{baseline}"
        for horizon, model, baseline, _, _ in comparisons
    ]
    family_record = {
        "method": "Holm step-down across every predeclared candidate x baseline x horizon comparison",
        "family": family,
        "family_size": len(comparisons),
        "unavailable_hypotheses_counted_as_p_one": sum(
            item[3].get("status") == "UNAVAILABLE_COUNTED_AS_P_ONE"
            for item in comparisons
        ),
        "scope": "raw iid p-values are diagnostic only; serial dependence and nested selection invalidate formal inference",
    }
    for benchmark in benchmarks.values():
        benchmark["multiplicity"] = family_record


def _write_model_cards(
    run_dir: Path,
    benchmarks: dict[str, dict],
    *,
    input_hash: str,
    protocol_sha: str,
    classification: str,
    warning: str,
    seed: int,
    run_config_sha: str,
    code_hashes: dict[str, str],
) -> None:
    cards_dir = run_dir / "model_cards"
    cards_dir.mkdir()
    for horizon, benchmark in benchmarks.items():
        for name, fold_metrics in benchmark["models"].items():
            trial_rows = [
                trial for trial in benchmark["trial_ledger"] if trial["model"] == name
            ]
            _write_json(
                cards_dir / f"h{horizon}_{name}.json",
                {
                    "schema_version": "1.0.0",
                    "run_id": run_dir.name,
                    "model": name,
                    "horizon": int(horizon),
                    "target_definition": f"log(close[t+{horizon}] / close[t])",
                    "label_protocol_version": "forward-log-return-row-order-v1.0.0",
                    "split_protocol_version": PROTOCOL_VERSION,
                    "status": "ADAPTIVE_EXPLORATORY",
                    "classification": classification,
                    "warning": warning,
                    "dataset_sha256": input_hash,
                    "protocol_sha256": protocol_sha,
                    "run_config_sha256": run_config_sha,
                    "code_sha256": code_hashes,
                    "feature_registry_version": FEATURE_REGISTRY_VERSION,
                    "feature_names": benchmark["feature_names"],
                    "seed": int(seed),
                    "fit_settings": {
                        "fold_parameters": [
                            row.get("parameters") for row in (fold_metrics or [])
                        ],
                        "tuning_trials": sum(len(row["trials"]) for row in trial_rows),
                        "ablation_trials": sum(
                            len(row["trials"])
                            for row in benchmark["trial_ledger"]
                            if row["model"] == "ridge_ablation"
                        )
                        if name == "ridge"
                        else 0,
                        "selection": "inner chronological folds only; outer evaluation used once for scoring",
                        "baseline_definition": {
                            "zero_return": "constant zero forecast",
                            "historical_mean": "target mean fitted on each outer training fold",
                            "persistence": f"{horizon} times the latest causally available one-period log return",
                        }.get(name),
                    },
                    "fold_metrics": fold_metrics,
                    "pooled_comparisons_vs_baselines": benchmark[
                        "comparisons_vs_baselines"
                    ].get(name),
                    "leakage_checks": [
                        "all outcomes ending at or after the frozen development anchor were excluded",
                        "training/evaluation label intervals were purged on overlap",
                        "imputer and scaler were fit within each training fold only",
                        "no arbitrary model pickle was serialized",
                    ],
                    "negative_control": benchmark["negative_control"],
                    "skip_reason": benchmark["skipped_models"].get(name),
                    "ridge_ablations": benchmark["ablations"]
                    if name == "ridge"
                    else None,
                    "limitations": benchmark["limitations"],
                },
            )


def _plots(
    run_dir: Path,
    labels: pd.DatetimeIndex,
    targets: pd.DataFrame,
    eligible: dict,
    evaluations: dict,
    feature_diags: dict,
    metrics: dict,
) -> list[str]:
    plot_dir = run_dir / "plots"
    plot_dir.mkdir()
    outputs = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, h in zip(axes, HORIZONS):
        values = targets[f"h{h}"].dropna()
        ax.hist(values, bins=50, color="#4778a8", alpha=0.85)
        ax.set(title=f"h={h} observations", xlabel="Forward log return", ylabel="Count")
    fig.suptitle("Exploratory target distributions — observation-order proxies")
    fig.tight_layout()
    path = plot_dir / "target_distribution.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, h in zip(axes, HORIZONS):
        values = targets[f"h{h}"].dropna()
        acf = [values.autocorr(lag=i) for i in range(1, 21)]
        ax.bar(np.arange(1, 21), acf, color="#539e79")
        ax.set(
            title=f"h={h} target ACF",
            xlabel="Observation lag",
            ylabel="Autocorrelation",
        )
    fig.suptitle("Target autocorrelation (descriptive)")
    fig.tight_layout()
    path = plot_dir / "target_acf.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, ax = plt.subplots(figsize=(10, 4))
    for h in HORIZONS:
        scale = targets[f"h{h}"].rolling(60, min_periods=20).std()
        ax.plot(labels, scale, label=f"h={h}", linewidth=0.8)
    ax.axvline(
        pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF),
        color="black",
        linestyle="--",
        label="comparison-only anchor",
    )
    ax.set(
        title="Rolling target scale",
        xlabel="Observation label (date proxy)",
        ylabel="60-row rolling SD",
    )
    ax.legend()
    fig.tight_layout()
    path = plot_dir / "rolling_target_scale.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        ids = eligible[h]
        ax.scatter(
            labels[ids], np.full(len(ids), h), s=3, label="eligible development rows"
        )
        for f in evaluations[h].outer_folds:
            eval_source_ids = eligible[h][np.asarray(f.evaluation_indices, dtype=int)]
            ax.scatter(
                labels[eval_source_ids],
                np.full(len(eval_source_ids), h),
                s=8,
                label=f"outer evaluation fold {f.fold}",
            )
        ax.set_yticks([h])
        ax.set_ylabel(f"h={h}")
    axes[-1].axvline(
        pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF),
        color="black",
        linestyle="--",
        label="comparison-only anchor",
    )
    axes[-1].set_xlabel("Observation label (date proxy)")
    handles, legend_labels = [], []
    for ax in axes:
        hnd, lbl = ax.get_legend_handles_labels()
        handles.extend(hnd)
        legend_labels.extend(lbl)
    unique = dict(zip(legend_labels, handles))
    fig.suptitle("Fold coverage — development only")
    fig.legend(
        unique.values(),
        unique.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=5,
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path = plot_dir / "fold_coverage.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, ax = plt.subplots(figsize=(10, 5))
    sample = feature_diags["1"]["features"]
    names = [f["feature_id"] for f in sample]
    # Mean fold IC from each horizon's outer folds.
    for h in HORIZONS:
        d = feature_diags[str(h)]
        vals = []
        for feat in d["features"]:
            vals.append(
                np.nanmean(
                    [
                        fold["targets"][str(h)]["pearson_ic"]
                        for fold in feat["folds"].values()
                        if fold["targets"][str(h)]["pearson_ic"] is not None
                    ]
                )
            )
        ax.plot(
            vals, np.arange(len(names)), marker="o", linestyle="none", label=f"h={h}"
        )
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Mean fold Pearson IC")
    ax.set_title("Fold-conditional IC (exploratory)")
    ax.legend()
    fig.tight_layout()
    path = plot_dir / "ic_by_horizon.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, ax = plt.subplots(figsize=(9, 8))
    redundancy = sample[0]["redundancy_by_fold"]
    fold_name = next(iter(redundancy)) if redundancy else None
    matrix = np.eye(len(names))
    if fold_name:
        for i, name in enumerate(names):
            for j, other in enumerate(names):
                value = sample[i]["redundancy_by_fold"].get(fold_name, {}).get(other)
                if value is not None:
                    matrix[i, j] = value
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_title(f"Feature redundancy, {fold_name or 'fold unavailable'}")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path = plot_dir / "feature_redundancy.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, h in zip(axes, HORIZONS):
        m = metrics[str(h)]["models"]
        for name, records in m.items():
            if records:
                ax.plot(
                    [r["fold"] for r in records],
                    [r["rmse"] for r in records],
                    marker="o",
                    label=name,
                )
        ax.set(title=f"h={h}", xlabel="Outer fold", ylabel="RMSE")
    axes[-1].legend(fontsize=6)
    fig.suptitle("Outer-fold performance — lower RMSE is better")
    fig.tight_layout()
    path = plot_dir / "fold_performance.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, h in zip(axes, HORIZONS):
        comparisons = metrics[str(h)]["comparisons_vs_zero"]
        names = list(comparisons)
        deltas = [comparisons[name]["rmse_delta_vs_zero"] for name in names]
        ax.bar(
            np.arange(len(names)),
            deltas,
            color=["#a55" if value > 0 else "#4a8" for value in deltas],
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7)
        ax.set_title(f"h={h}")
        ax.set_ylabel("Pooled RMSE delta vs zero return")
    fig.suptitle(
        "Outer-fold model deltas by horizon (negative favors model; scales differ by panel)"
    )
    fig.tight_layout()
    path = plot_dir / "baseline_deltas.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    outputs.append(path.name)
    return outputs


def run_phase10(
    input_path: str | Path,
    output_root: str | Path,
    *,
    seed: int = 2718,
    include_trees: bool = True,
    bootstrap_replicates: int = 1000,
    now: datetime | None = None,
) -> Path:
    source = Path(input_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    raw, frame, labels, closes, features, targets, starts, ends = _prepare(source)
    classification, warning = _input_classification(source)
    eligible, evaluations = _folds(features, targets, labels, ends)
    outroot = Path(output_root)
    outroot.mkdir(parents=True, exist_ok=True)
    run_dir = _allocate_run_dir(outroot, now)
    try:
        input_hash = _sha256(source)
        protocol = {
            "schema_version": "1.0.0",
            "protocols": {
                str(h): protocol_preregistration(h, seed=seed) for h in HORIZONS
            },
            "observation_label_semantics": "trade_date labels are chronology/order proxies only; UTC-midnight conversion is a comparison representation, not an asserted real clock",
            "comparison_only_anchor": FROZEN_DEVELOPMENT_CUTOFF,
            "ridge_ablation_feature_groups": FEATURE_GROUPS,
            "uncertainty_settings": {
                "primary_interval": "paired circular moving-block bootstrap RMSE delta intervals",
                "replicates": int(bootstrap_replicates),
                "block_length_rule": "max(forecast horizon, ceil(number of pooled outer-evaluation rows ** (1/3)))",
                "multiple_testing": "Holm across all feature x outer fold x horizon x Pearson/rank IC hypotheses; and all candidate x baseline x horizon model comparisons, with unavailable hypotheses counted as p=1",
            },
            "negative_control_settings": {
                "method": "shuffle labels within each outer training window; score against original outer evaluation labels",
                "estimator": "fixed Ridge alpha=1 with fold-local imputation/scaling",
                "replicates_per_outer_fold": 50,
                "seed_rule": "run_seed + 9000",
                "reproducible_improvement_flag_threshold": 0.8,
                "interpretation": "sanity check only; never a validation claim",
            },
            "eligibility_rule": "exclude any row whose origin observation label or h-step target-end observation label is greater than or equal to the comparison-only anchor; require causal feature warmup and finite target",
            "development_cutoff_exclusion": "All outer/inner training and evaluation rows have origin and label end strictly before 2024-11-20T00:00:00Z. The anchor is inherited from the previously inspected Phase 9 boundary; date labels remain unverified observation-order proxies.",
            "seed": int(seed),
            "input_sha256": input_hash,
            "classification": classification,
            "warning": warning,
        }
        protocol_path = run_dir / "evaluation_protocol.json"
        _write_json(protocol_path, protocol)
        protocol_sha = _sha256(protocol_path)
        # File is made read-only before the first benchmark invocation.
        protocol_path.chmod(0o444)
        if _sha256(protocol_path) != protocol_sha:
            raise RuntimeError("evaluation protocol changed after freeze")
        code_hashes = _fingerprint_code()
        run_config_sha = _sha256_bytes(
            _json_bytes(
                {
                    "input_sha256": input_hash,
                    "protocol_sha256": protocol_sha,
                    "code_sha256": code_hashes,
                }
            )
        )

        target_diag = diagnose_targets(closes, frame.trade_date, horizons=HORIZONS)
        target_diag["classification"] = classification
        target_diag["warning"] = warning
        target_diag["comparison_only_anchor"] = FROZEN_DEVELOPMENT_CUTOFF
        target_diag["observation_label_warning"] = (
            "Date labels are chronology proxies only, not real clocks."
        )
        for horizon in HORIZONS:
            block = target_diag["horizons"][f"h{horizon}"]
            valid = targets[f"h{horizon}"].notna().to_numpy()
            periods = pd.to_datetime(frame.trade_date).dt.year.astype(str)
            block["observation_counts_by_year"] = {
                str(year): {
                    "all_history_valid_targets": int(
                        (valid & periods.eq(str(year)).to_numpy()).sum()
                    ),
                    "development_eligible_rows": int(
                        sum(periods.iloc[row] == str(year) for row in eligible[horizon])
                    ),
                }
                for year in sorted(periods.unique())
            }
            block["outer_fold_coverage"] = [
                {
                    "fold": fold.fold,
                    "train_rows": len(fold.train_indices),
                    "evaluation_rows": len(fold.evaluation_indices),
                    "evaluation_first_observation_label": str(
                        frame.trade_date.iloc[
                            eligible[horizon][fold.evaluation_indices[0]]
                        ]
                    ),
                    "evaluation_last_observation_label": str(
                        frame.trade_date.iloc[
                            eligible[horizon][fold.evaluation_indices[-1]]
                        ]
                    ),
                    "classification": "ADAPTIVE_EXPLORATORY_DEVELOPMENT_ONLY",
                }
                for fold in evaluations[horizon].outer_folds
            ]
        _write_json(run_dir / "target_diagnostics.json", target_diag)

        y_by_h = {}
        feature_diags = {}
        folds_export = {
            "schema_version": "1.0.0",
            "protocol_sha256": protocol_sha,
            "horizons": {},
        }
        benchmarks = {}
        group_map = {
            name: [feature for feature in group if feature in features.columns]
            for name, group in FEATURE_GROUPS.items()
        }
        group_map = {name: group for name, group in group_map.items() if group}
        for h in HORIZONS:
            ids = eligible[h]
            x = features.iloc[ids].reset_index(drop=True)
            y = targets[f"h{h}"].iloc[ids].reset_index(drop=True).to_numpy(float)
            y_by_h[h] = y
            evaluation = evaluations[h]
            folds_export["horizons"][str(h)] = {
                "eligible_observations": len(ids),
                "first_label": str(frame.trade_date.iloc[ids[0]]),
                "last_label": str(frame.trade_date.iloc[ids[-1]]),
                "outer_folds": [fold_as_dict(f) for f in evaluation.outer_folds],
                "inner_folds": [
                    [fold_as_dict(f) for f in group] for group in evaluation.inner_folds
                ],
                "excluded_at_or_after_anchor": int(
                    (
                        (labels >= pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
                        | (ends[h] >= pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF))
                    ).sum()
                ),
            }
            # Use integer position labels matching benchmark/evaluation indices.
            diag_data = x.copy()
            diag_data[f"target_h{h}"] = y
            outer_map = {
                f"outer_{fold.fold}": list(fold.evaluation_indices)
                for fold in evaluation.outer_folds
            }
            feature_diags[str(h)] = diagnose_features(
                diag_data,
                folds=outer_map,
                targets={h: f"target_h{h}"},
                feature_columns=list(x.columns),
            )
            benchmark = benchmark_nested(
                x,
                y,
                evaluation,
                feature_groups=group_map,
                seed=seed,
                include_trees=include_trees,
                bootstrap_replicates=bootstrap_replicates,
            )
            benchmark["protocol_sha256"] = protocol_sha
            benchmark["classification"] = classification
            benchmark["warning"] = warning
            benchmarks[str(h)] = benchmark
        _apply_global_feature_holm(feature_diags)
        _apply_global_model_holm(benchmarks)
        _write_model_cards(
            run_dir,
            benchmarks,
            input_hash=input_hash,
            protocol_sha=protocol_sha,
            classification=classification,
            warning=warning,
            seed=seed,
            run_config_sha=run_config_sha,
            code_hashes=code_hashes,
        )
        _write_json(
            run_dir / "feature_diagnostics.json",
            {
                "classification": classification,
                "warning": warning,
                "by_horizon": feature_diags,
            },
        )
        _feature_report(feature_diags).to_csv(
            run_dir / "feature_report.csv", index=False
        )
        _write_json(run_dir / "folds.json", folds_export)
        _write_json(
            run_dir / "model_metrics.json",
            {
                "schema_version": "1.0.0",
                "protocol_sha256": protocol_sha,
                "by_horizon": benchmarks,
            },
        )
        _write_json(
            run_dir / "experiment_ledger.json",
            {
                "classification": classification,
                "status": "ADAPTIVE_EXPLORATORY",
                "warning": warning,
                "protocol_sha256": protocol_sha,
                "trials": [
                    {"horizon": int(h), **trial}
                    for h, result in benchmarks.items()
                    for trial in result["trial_ledger"]
                ],
            },
        )
        plot_files = _plots(
            run_dir, labels, targets, eligible, evaluations, feature_diags, benchmarks
        )
        summary = {
            "schema_version": "1.0.0",
            "status": "ADAPTIVE_EXPLORATORY",
            "classification": classification,
            "warning": warning,
            "run_id": run_dir.name,
            "input": str(source),
            "input_sha256": input_hash,
            "asset": "XAUUSD",
            "source_label": str(frame.source.iloc[0]),
            "input_rows": int(len(frame)),
            "observation_label_range": [
                str(frame.trade_date.iloc[0]),
                str(frame.trade_date.iloc[-1]),
            ],
            "observation_label_semantics": "date labels used as observation-order proxies only, not authenticated clocks",
            "comparison_only_anchor": FROZEN_DEVELOPMENT_CUTOFF,
            "eligible_development_rows_by_horizon": {
                str(h): int(len(eligible[h])) for h in HORIZONS
            },
            "skipped_models_by_horizon": {
                h: result["skipped_models"] for h, result in benchmarks.items()
            },
            "protocol_sha256": protocol_sha,
            "seed": int(seed),
            "plot_files": plot_files,
            "run_config_sha256": run_config_sha,
            "selected_features": [],
            "verified_training": False,
            "trading_ready": False,
        }
        _write_json(run_dir / "run_summary.json", summary)
        # inventory includes every file except the manifest itself.
        artifacts = {}
        for path in sorted(
            p for p in run_dir.rglob("*") if p.is_file() and p.name != "manifest.json"
        ):
            rel = str(path.relative_to(run_dir))
            artifacts[rel] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_dir.name,
            "classification": classification,
            "status": "ADAPTIVE_EXPLORATORY",
            "warning": warning,
            "input": {
                "path": str(source),
                "sha256": input_hash,
                "bytes": source.stat().st_size,
            },
            "evaluation_protocol_sha256": protocol_sha,
            "code_sha256": code_hashes,
            "run_config_sha256": run_config_sha,
            "feature_registry_version": FEATURE_REGISTRY_VERSION,
            "seed": int(seed),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "artifacts": artifacts,
        }
        _write_json(run_dir / "manifest.json", manifest)
        return run_dir
    except Exception:
        # Keep failed run directories collision-safe and identifiable.
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("reports/figures"))
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument(
        "--no-trees",
        action="store_true",
        help="omit optional tree estimators for a faster diagnostic run",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args(argv)
    run_dir = run_phase10(
        args.input,
        args.output_root,
        seed=args.seed,
        include_trees=not args.no_trees,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "event": "phase10_run_complete",
                "run_id": run_dir.name,
                "output": str(run_dir),
                "warning": manifest["warning"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
