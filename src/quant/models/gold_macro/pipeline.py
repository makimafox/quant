"""Run snapshot-based macro feature construction, selection, models, and report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.data.warehouse_snapshot import ModelingSnapshot, load_modeling_snapshot
from quant.features.timeframe import build_timeframe_features
from quant.features.fred import build_fred_macro_features
from quant.features.gold_registry import build_registered_gold_features
from quant.models.gold_macro.training import run as run_models
from quant.models.gold_macro.training import MAX_TRAIN_MISSING_FRACTION
from quant.models.gold_macro.report import run as build_report


def _source_first_dates(snapshot) -> dict[str, str]:
    """Return first usable observation for each source family consumed by features."""
    starts: dict[str, str] = {}
    market = snapshot.market_prices.copy()
    market["trade_date"] = pd.to_datetime(market["trade_date"], errors="coerce")
    if "price_status" in market:
        market = market.loc[market["price_status"].astype(str).eq("observed")]
    if "ohlc_valid" in market:
        market = market.loc[market["ohlc_valid"].fillna(False).astype(bool)]
    for symbol, group in market.groupby("symbol"):
        dates = group["trade_date"].dropna()
        if not dates.empty:
            starts[f"market:{symbol}"] = dates.min().strftime("%Y-%m-%d")

    macro = snapshot.macro_indicators.copy()
    macro["obs_date"] = pd.to_datetime(macro["obs_date"], errors="coerce")
    macro["value"] = pd.to_numeric(macro["value"], errors="coerce")
    for series_id, group in macro.loc[macro["value"].notna()].groupby("series_id"):
        dates = group["obs_date"].dropna()
        if not dates.empty:
            starts[f"macro:{series_id}"] = dates.min().strftime("%Y-%m-%d")

    cot = snapshot.cot_positioning.copy()
    cot["report_date"] = pd.to_datetime(cot["report_date"], errors="coerce")
    if "commodity" in cot:
        cot = cot.loc[cot["commodity"].astype(str).str.upper().eq("GOLD")]
    cot_dates = cot["report_date"].dropna()
    if not cot_dates.empty:
        starts["cot:GOLD"] = cot_dates.min().strftime("%Y-%m-%d")

    feature_dates = pd.to_datetime(
        snapshot.daily_features["trade_date"], errors="coerce"
    ).dropna()
    if not feature_dates.empty:
        starts["quant_daily_features"] = feature_dates.min().strftime("%Y-%m-%d")
    required = {
        *(f"market:{symbol}" for symbol in ("XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB")),
        *(f"macro:{series}" for series in ("DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL", "CPIAUCSL")),
        "cot:GOLD",
        "quant_daily_features",
    }
    missing = sorted(required.difference(starts))
    if missing:
        raise ValueError(f"warehouse snapshot lacks valid source start dates: {missing}")
    return starts


def _load_saved_snapshot(directory: Path) -> ModelingSnapshot:
    directory = directory.expanduser().resolve()
    tables = {
        "market_prices": ("cleaned_market_prices.csv", ["trade_date"]),
        "macro_indicators": ("cleaned_macro_indicators.csv", ["obs_date"]),
        "cot_positioning": ("cleaned_cot_positioning.csv", ["report_date"]),
        "daily_features": ("quant_daily_features.csv", ["trade_date"]),
    }
    paths = {name: directory / filename for name, (filename, _) in tables.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"saved snapshot is missing source tables: {missing}")
    frames = {
        name: pd.read_csv(paths[name], parse_dates=date_columns)
        for name, (_, date_columns) in tables.items()
    }
    manifest_path = directory.parent / "pipeline_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        snapshot_id = str(manifest.get("warehouse_snapshot_id", ""))
        saved_hashes = manifest.get("warehouse_source_sha256", {})
        for filename in (
            "cleaned_market_prices.csv",
            "cleaned_macro_indicators.csv",
            "cleaned_cot_positioning.csv",
            "quant_daily_features.csv",
        ):
            expected = saved_hashes.get(filename)
            if expected and hashlib.sha256((directory / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"saved warehouse snapshot hash mismatch: {filename}")
    else:
        snapshot_id = "sha256:" + hashlib.sha256(
            "".join(
                hashlib.sha256(paths[name].read_bytes()).hexdigest()
                for name in sorted(paths)
            ).encode()
        ).hexdigest()
    if not snapshot_id:
        raise ValueError(f"saved snapshot manifest has no snapshot id: {manifest_path}")
    return ModelingSnapshot(**frames, snapshot_id=snapshot_id)


def run_pipeline(
    output: Path,
    *,
    epochs: int = 50,
    patience: int = 5,
    device: str = "cpu",
    selection_method: str = "stable-block",
    no_ingest: bool = False,
    train_fraction: float = 0.64,
    validation_fraction: float = 0.16,
    window_years: int = 10,
    market_asof_max_age_days: int = 3,
    source_start_policy: str = "common",
    warmup_policy: str = "train-filter",
    max_train_missing_fraction: float = MAX_TRAIN_MISSING_FRACTION,
    snapshot_dir: Path | None = None,
    online_update_policy: str = "none",
    online_learning_rate: float = 0.1,
    online_rmse_window_observations: int = 20,
    online_rmse_degradation_pct: float = 0.10,
    online_rmse_check_every_observations: int = 5,
    online_rmse_confirm_checks: int = 2,
    online_max_correction_rmse_multiple: float = 1.0,
    skip_attention_delta: bool = False,
) -> dict[str, Path]:
    """Execute all stages into a new, self-contained run directory.

    Features, XAUUSD targets, and chronological splits derive from one
    repeatable-read warehouse snapshot. Training artifacts and figures stay
    under ``output``.
    """
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError(
            f"output already exists; provide a new run directory: {output}"
        )
    if market_asof_max_age_days < 0:
        raise ValueError("market_asof_max_age_days must be nonnegative")
    if source_start_policy not in {"common", "gold"}:
        raise ValueError("source_start_policy must be common or gold")
    if warmup_policy not in {"train-filter", "impute-only"}:
        raise ValueError("warmup_policy must be train-filter or impute-only")
    if not 0 <= max_train_missing_fraction < 1:
        raise ValueError("max_train_missing_fraction must be in [0, 1)")
    if online_update_policy not in {"none", "every-matured", "rmse-trigger"}:
        raise ValueError(
            "online_update_policy must be none, every-matured, or rmse-trigger"
        )

    input_dir = output / "warehouse_snapshot"
    training_dir = output / "training"
    report_dir = output / "report"

    if snapshot_dir is None:
        print("[1/5] Reading a consistent PostgreSQL warehouse snapshot", flush=True)
        snapshot = load_modeling_snapshot()
    else:
        print(f"[1/5] Reusing saved warehouse snapshot: {snapshot_dir}", flush=True)
        snapshot = _load_saved_snapshot(snapshot_dir)
    required_series = {"DFF", "DFII10", "DGS10", "DFEDTARU", "DFEDTARL", "CPIAUCSL"}
    available_series = set(snapshot.macro_indicators["series_id"].dropna())
    missing_series = sorted(required_series.difference(available_series))
    if missing_series:
        raise ValueError(
            "warehouse macro_indicators is missing required FRED series: "
            f"{missing_series}; load these series into PostgreSQL before running "
            "the current macro feature definitions"
        )
    source_starts = _source_first_dates(snapshot)
    common_source_start = max(pd.Timestamp(value) for value in source_starts.values())
    gold_source = snapshot.market_prices.loc[
        snapshot.market_prices["symbol"].astype(str).eq("XAUUSD")
    ].copy()
    if "price_status" in gold_source:
        gold_source = gold_source.loc[
            gold_source["price_status"].astype(str).eq("observed")
        ]
    if "ohlc_valid" in gold_source:
        gold_source = gold_source.loc[gold_source["ohlc_valid"].fillna(False).astype(bool)]
    xau_dates = pd.to_datetime(gold_source["trade_date"], errors="coerce").dropna()
    window_start = xau_dates.max().normalize() - pd.DateOffset(years=window_years)
    selected_source_start = (
        common_source_start
        if source_start_policy == "common"
        else pd.Timestamp(source_starts["market:XAUUSD"])
    )
    modeling_source_start = max(window_start, selected_source_start)
    output.mkdir(parents=True)
    input_dir.mkdir()

    source_frames = {
        "cleaned_market_prices.csv": snapshot.market_prices,
        "cleaned_macro_indicators.csv": snapshot.macro_indicators,
        "cleaned_cot_positioning.csv": snapshot.cot_positioning,
        "quant_daily_features.csv": snapshot.daily_features,
    }
    input_hashes = {}
    for filename, frame in source_frames.items():
        source_path = input_dir / filename
        frame.to_csv(source_path, index=False, float_format="%.17g")
        input_hashes[filename] = hashlib.sha256(source_path.read_bytes()).hexdigest()

    print("[2/5] Building FRED and horizon feature tables", flush=True)
    macro_features = build_fred_macro_features(
        snapshot.macro_indicators, snapshot.daily_features["trade_date"]
    )
    macro_path = input_dir / "macro_specific_features.csv"
    macro_features.to_csv(macro_path, index=False, float_format="%.17g")
    input_hashes[macro_path.name] = hashlib.sha256(macro_path.read_bytes()).hexdigest()
    build_timeframe_features(input_dir)

    print(
        "[3/5] Rebuilding all 117 registered source features from the snapshot",
        flush=True,
    )
    base_features = build_registered_gold_features(
        cleaned_dir=input_dir, max_market_age_days=market_asof_max_age_days
    )

    print("[4/5] Selecting features and fitting all models", flush=True)
    results = run_models(
        training_dir,
        epochs=epochs,
        patience=patience,
        device=device,
        selection_method=selection_method,
        base_features=base_features,
        macro_feature_dir=input_dir,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        window_years=window_years,
        common_source_start=modeling_source_start.strftime("%Y-%m-%d"),
        warmup_policy=warmup_policy,
        max_train_missing_fraction=max_train_missing_fraction,
        market_asof_max_age_days=market_asof_max_age_days,
        source_start_policy=source_start_policy,
        online_update_policy=online_update_policy,
        online_learning_rate=online_learning_rate,
        online_rmse_window_observations=online_rmse_window_observations,
        online_rmse_degradation_pct=online_rmse_degradation_pct,
        online_rmse_check_every_observations=online_rmse_check_every_observations,
        online_rmse_confirm_checks=online_rmse_confirm_checks,
        online_max_correction_rmse_multiple=online_max_correction_rmse_multiple,
        skip_attention_delta=skip_attention_delta,
    )

    print("[5/5] Building evaluation figures and report", flush=True)
    build_report(training_dir, report_dir)

    training_settings = json.loads((training_dir / "settings.json").read_text())
    summary = {
        "training_dir": str(training_dir),
        "report_dir": str(report_dir),
        "completed_model_fits": int(results.status.eq("complete").sum()),
        "failed_model_fits": int(results.status.eq("failed").sum()),
        "warehouse_snapshot_id": snapshot.snapshot_id,
        "split": training_settings["split"],
        "warmup_policy": training_settings["warmup_policy"],
        "source_first_dates": source_starts,
        "common_source_start": common_source_start.strftime("%Y-%m-%d"),
        "source_start_policy": source_start_policy,
        "modeling_source_start": modeling_source_start.strftime("%Y-%m-%d"),
        "market_asof_max_age_days": market_asof_max_age_days,
        "online_update": training_settings["online_update"],
        "skip_optional_delta_models": training_settings[
            "skip_optional_delta_models"
        ],
        "models": training_settings["models"],
        "skipped_optional_models": training_settings["skipped_optional_models"],
        "warehouse_source_sha256": input_hashes,
        "feature_source": "PostgreSQL repeatable-read, read-only snapshot",
        "target_and_split_source": "same repeatable-read warehouse snapshot as features",
        "external_fetch_performed": False,
    }
    (output / "pipeline_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return {"output": output, "training": training_dir, "report": report_dir}


def run_ab_suite(output: Path, **pipeline_options) -> dict[str, Path]:
    """Run the normal full-model baseline and one-factor variants on one snapshot."""
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"A/B suite output already exists: {output}")
    output.mkdir(parents=True)

    def suite_path(path: Path) -> str:
        resolved = Path(path).expanduser().resolve()
        try:
            return resolved.relative_to(output).as_posix()
        except ValueError:
            return str(resolved)

    baseline = dict(pipeline_options)
    requested_snapshot = baseline.pop("snapshot_dir", None)
    skip_delta_models = bool(baseline.get("skip_attention_delta", False))
    baseline_dir = output / "runs" / "baseline"
    baseline_result = run_pipeline(
        baseline_dir, snapshot_dir=requested_snapshot, **baseline
    )
    shared_snapshot = (
        Path(requested_snapshot).expanduser().resolve()
        if requested_snapshot is not None
        else baseline_result["output"] / "warehouse_snapshot"
    )

    baseline_selection = baseline.get("selection_method", "stable-block")
    baseline_warmup = baseline.get("warmup_policy", "train-filter")
    baseline_source_start = baseline.get("source_start_policy", "common")
    baseline_market_age = baseline.get("market_asof_max_age_days", 3)
    baseline_online_policy = baseline.get("online_update_policy", "none")
    variants: list[tuple[str, dict]] = [
        (
            "selection-alternative",
            {
                "selection_method": (
                    "legacy"
                    if baseline_selection == "stable-block"
                    else "stable-block"
                )
            },
        ),
        (
            "warmup-alternative",
            {
                "warmup_policy": (
                    "impute-only"
                    if baseline_warmup == "train-filter"
                    else "train-filter"
                )
            },
        ),
        (
            "source-start-alternative",
            {
                "source_start_policy": (
                    "gold" if baseline_source_start == "common" else "common"
                )
            },
        ),
        (
            "market-asof-alternative",
            {"market_asof_max_age_days": 3 if baseline_market_age == 1 else 1},
        ),
    ]
    if not skip_delta_models:
        variants.insert(
            1,
            ("skip-optional-delta-models", {"skip_attention_delta": True}),
        )
    online_alternatives = [
        policy
        for policy in ("none", "every-matured", "rmse-trigger")
        if policy != baseline_online_policy
    ]
    variants.extend(
        (f"online-{policy}", {"online_update_policy": policy})
        for policy in online_alternatives
    )

    baseline_fits = pd.read_csv(baseline_result["training"] / "results.csv")
    baseline_failures = baseline_fits.loc[
        baseline_fits.status.ne("complete"), ["model", "horizon", "status"]
    ].to_dict("records")
    run_records = [
        {
            "case": "baseline",
            "output": suite_path(baseline_result["output"]),
            "status": "complete" if not baseline_failures else "partial",
            "completed_model_fits": int(baseline_fits.status.eq("complete").sum()),
            "failed_model_fits": baseline_failures,
        }
    ]
    manifest_path = output / "ab_matrix.json"

    def write_manifest():
        manifest_path.write_text(
            json.dumps(
                {
                    "protocol": "one-factor-at-a-time-ab-suite-v1",
                    "shared_snapshot": suite_path(shared_snapshot),
                    "baseline_models": (
                        "registered tournament excluding optional Delta-family models"
                        if skip_delta_models
                        else "full registered tournament"
                    ),
                    "comparison_policy": (
                        "one factor changed per variant; other options match baseline"
                    ),
                    "runs": run_records,
                    "comparison_results": (
                        "ab_results.csv"
                        if (output / "ab_results.csv").is_file()
                        else None
                    ),
                    "comparison_figures": sorted(
                        path.relative_to(output).as_posix()
                        for path in (output / "ab_figures").glob("*_ab.png")
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    write_manifest()
    for case, changes in variants:
        options = {**baseline, **changes}
        run_dir = output / "runs" / case
        try:
            result = run_pipeline(run_dir, snapshot_dir=shared_snapshot, **options)
            fit_results = pd.read_csv(result["training"] / "results.csv")
            failures = fit_results.loc[
                fit_results.status.ne("complete"), ["model", "horizon", "status"]
            ].to_dict("records")
            run_records.append(
                {
                    "case": case,
                    "output": suite_path(result["output"]),
                    "status": "complete" if not failures else "partial",
                    "completed_model_fits": int(fit_results.status.eq("complete").sum()),
                    "failed_model_fits": failures,
                    "changes": changes,
                }
            )
        except Exception as exc:
            run_records.append(
                {
                    "case": case,
                    "output": suite_path(run_dir),
                    "status": "failed",
                    "changes": changes,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        write_manifest()
    metric_frames = []
    for record in run_records:
        if record["status"] not in {"complete", "partial"}:
            continue
        run_output = Path(record["output"])
        if not run_output.is_absolute():
            run_output = output / run_output
        metrics_path = (
            run_output
            / "report"
            / "test_and_backtest_metrics.csv"
        )
        if metrics_path.is_file():
            frame = pd.read_csv(metrics_path)
            frame.insert(0, "case", record["case"])
            metric_frames.append(frame)
    if metric_frames:
        comparison_path = output / "ab_results.csv"
        comparison_metrics = pd.concat(metric_frames, ignore_index=True)
        comparison_metrics.to_csv(
            comparison_path, index=False, float_format="%.12g"
        )
        _write_ab_figures(output, comparison_metrics)
        write_manifest()
    print(f"A/B suite manifest: {manifest_path}", flush=True)
    return {"output": output, "manifest": manifest_path}


def _write_ab_figures(output: Path, metrics: pd.DataFrame) -> list[Path]:
    """Plot paired median forecast/backtest metrics for each suite factor."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    groups = {
        "feature_selection": ["baseline", "selection-alternative"],
        "delta_model_roster": ["baseline", "skip-optional-delta-models"],
        "missing_warmup": ["baseline", "warmup-alternative"],
        "source_start": ["baseline", "source-start-alternative"],
        "market_asof": ["baseline", "market-asof-alternative"],
        "online_update": [
            "baseline",
            "online-none",
            "online-every-matured",
            "online-rmse-trigger",
        ],
    }
    output_dir = output / "ab_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    written = []
    available_cases = set(metrics["case"].dropna().unique())

    for category, proposed_cases in groups.items():
        cases = [case for case in proposed_cases if case in available_cases]
        if "baseline" not in cases or len(cases) < 2:
            continue
        cost_metrics = metrics.loc[metrics.cost_bps_per_side.eq(5)].copy()
        summaries = []
        for horizon in sorted(cost_metrics.horizon.unique()):
            horizon_data = cost_metrics.loc[cost_metrics.horizon.eq(horizon)]
            model_sets = [
                set(horizon_data.loc[horizon_data.case.eq(case), "model"])
                for case in cases
            ]
            matched_models = set.intersection(*model_sets) if model_sets else set()
            if not matched_models:
                continue
            for case in cases:
                rows = horizon_data.loc[
                    horizon_data.case.eq(case)
                    & horizon_data.model.isin(matched_models)
                ]
                if rows.empty:
                    continue
                summary = {
                    "category": category,
                    "case": case,
                    "horizon": int(horizon),
                    "matched_model_count": int(rows.model.nunique()),
                    "total_model_count": int(
                        horizon_data.loc[horizon_data.case.eq(case), "model"].nunique()
                    ),
                    "median_test_rmse": float(rows.return_rmse.median()),
                    "median_net_cumulative_return": float(
                        rows.net_cumulative_return.median()
                    ),
                }
                summaries.append(summary)
                summary_rows.append(summary)
        summary_frame = pd.DataFrame(summaries)
        if summary_frame.empty:
            continue

        fig, axes = plt.subplots(
            nrows=3,
            ncols=2,
            figsize=(15, 11),
            squeeze=False,
            constrained_layout=True,
        )
        palette = ["#334155", "#2563eb", "#059669", "#d97706"]
        for row_index, horizon in enumerate((1, 5, 20)):
            horizon_summary = summary_frame.loc[
                summary_frame.horizon.eq(horizon)
            ].set_index("case").reindex(cases)
            for column, (metric, title, formatter) in enumerate(
                (
                    ("median_test_rmse", "Median test RMSE (lower is better)", None),
                    (
                        "median_net_cumulative_return",
                        "Median net cumulative return · 5 bps/side",
                        "percent",
                    ),
                )
            ):
                ax = axes[row_index, column]
                values = horizon_summary[metric]
                bars = ax.bar(
                    np.arange(len(cases)),
                    values.to_numpy(float),
                    color=palette[: len(cases)],
                )
                ax.set_xticks(np.arange(len(cases)), cases, rotation=20, ha="right")
                ax.set_title(f"H{horizon}: {title}")
                ax.grid(axis="y", alpha=0.25)
                if formatter == "percent":
                    ax.yaxis.set_major_formatter(
                        FuncFormatter(lambda value, _: f"{value:.0%}")
                    )
                for bar, case in zip(bars, cases):
                    count = horizon_summary.loc[case, "matched_model_count"]
                    if pd.notna(bar.get_height()):
                        total_count = horizon_summary.loc[
                            case, "total_model_count"
                        ]
                        annotation = (
                            f"paired={int(count)}/{int(total_count)}"
                            if category == "delta_model_roster"
                            else f"n={int(count)}"
                        )
                        ax.annotate(
                            annotation,
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )
        fig.suptitle(
            f"A/B comparison: {category.replace('_', ' ')}\n"
            "Median over models matched across cases; evaluation set held constant",
            fontsize=14,
        )
        path = output_dir / f"{category}_ab.png"
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            output_dir / "ab_figure_summary.csv",
            index=False,
            float_format="%.12g",
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New run directory; training artifacts and figures are created inside it",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, such as cpu or cuda:0"
    )
    parser.add_argument(
        "--selection-method", choices=("legacy", "stable-block"), default="stable-block"
    )
    parser.add_argument(
        "--skip-optional-delta-models",
        "--skip-attention-delta",
        action="store_true",
        dest="skip_attention_delta",
        help="Skip optional attention, kernel and linear Delta-family models",
    )
    parser.add_argument(
        "--run-ab-suite",
        action="store_true",
        help="Run the full-model baseline plus one-factor A/B variants on a shared snapshot",
    )
    parser.add_argument(
        "--no-ingest",
        action="store_true",
        help="Deprecated compatibility flag; this pipeline reads macro data from PostgreSQL and never fetches external sources",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.64,
        help="Fraction of the warehouse timeline used for model fitting (default: 0.64)",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.16,
        help="Fraction used for validation; evaluation uses the remainder (default: 0.16)",
    )
    parser.add_argument(
        "--window-years",
        type=int,
        default=10,
        help="Gold modeling window measured back from latest XAUUSD date (default: 10)",
    )
    parser.add_argument(
        "--market-asof-max-age-days",
        type=int,
        default=3,
        help="Maximum calendar-day age for prior market context values (0 means same-date only)",
    )
    parser.add_argument(
        "--source-start-policy",
        choices=("common", "gold"),
        default="common",
        help="Start at the latest required source start or at the first Gold observation",
    )
    parser.add_argument(
        "--warmup-policy",
        choices=("train-filter", "impute-only"),
        default="train-filter",
        help="Filter high-missing candidates and trim initial warm-up rows, or impute only",
    )
    parser.add_argument(
        "--max-train-missing-fraction",
        type=float,
        default=MAX_TRAIN_MISSING_FRACTION,
        help="Maximum train missing fraction for candidate eligibility under train-filter",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Reuse the warehouse_snapshot directory from a prior pipeline run for paired comparisons",
    )
    parser.add_argument(
        "--online-update-policy",
        choices=("none", "every-matured", "rmse-trigger"),
        default="none",
        help="Residual update policy layered on frozen base forecasts",
    )
    parser.add_argument(
        "--online-learning-rate",
        type=float,
        default=0.1,
        help="Normalized LMS residual learner step size",
    )
    parser.add_argument(
        "--online-max-correction-rmse-multiple",
        type=float,
        default=1.0,
        help="Maximum online residual correction as a multiple of validation RMSE",
    )
    parser.add_argument(
        "--online-rmse-window-observations",
        type=int,
        default=20,
        help="Matured Gold observations accumulated for the RMSE trigger",
    )
    parser.add_argument(
        "--online-rmse-degradation-pct",
        type=float,
        default=0.10,
        help="Trigger threshold as a fraction above validation RMSE (0.10 means 10%%)",
    )
    parser.add_argument(
        "--online-rmse-check-every-observations",
        type=int,
        default=5,
        help="Check RMSE after each additional number of matured Gold observations",
    )
    parser.add_argument(
        "--online-rmse-confirm-checks",
        type=int,
        default=2,
        help="Consecutive above-threshold checks required before updating",
    )
    args = parser.parse_args(argv)
    pipeline_options = dict(
        epochs=args.epochs,
        patience=args.patience,
        device=args.device,
        selection_method=args.selection_method,
        no_ingest=args.no_ingest,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        window_years=args.window_years,
        market_asof_max_age_days=args.market_asof_max_age_days,
        source_start_policy=args.source_start_policy,
        warmup_policy=args.warmup_policy,
        max_train_missing_fraction=args.max_train_missing_fraction,
        snapshot_dir=args.snapshot_dir,
        online_update_policy=args.online_update_policy,
        online_learning_rate=args.online_learning_rate,
        online_max_correction_rmse_multiple=args.online_max_correction_rmse_multiple,
        online_rmse_window_observations=args.online_rmse_window_observations,
        online_rmse_degradation_pct=args.online_rmse_degradation_pct,
        online_rmse_check_every_observations=args.online_rmse_check_every_observations,
        online_rmse_confirm_checks=args.online_rmse_confirm_checks,
        skip_attention_delta=args.skip_attention_delta,
    )
    if args.run_ab_suite:
        run_ab_suite(args.output, **pipeline_options)
    else:
        run_pipeline(args.output, **pipeline_options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
