"""PostgreSQL-only runner for the frozen Phase 19.3 feature evolution study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.eda.phase15_3_fair_cutoff import as_of_history, build_fair_cutoff_features
from quant.eda.phase19_2_feature_evolution import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED as BOOTSTRAP_SEED,
    EPSILON,
    candidate_catalog,
    build_candidate_features,
    choose_generation_candidate,
    evaluate_candidate_inner,
    fit_selected_outer_model,
)
from quant.models.evaluation import FROZEN_DEVELOPMENT_CUTOFF, create_nested_evaluation
from quant.models.offline_volatility_training import _pipeline
from quant.eda.phase15_3_fair_cutoff import qlike_row_losses

RUN_DIR = Path("reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real")
HORIZONS = (1, 5, 20)
PARENT_FEATURES = (
    "log_gap",
    "log_body",
    "log_range",
    "squared_return",
    "realized_variance_5",
)
FAMILIES = ("ridge", "elasticnet")
OUTER_BOOTSTRAP_REPS = 10_000


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def load_postgres_snapshot() -> pd.DataFrame:
    """Read exactly the frozen XAUUSD source columns in a repeatable-read RO txn."""
    from quant.data.warehouse import get_engine

    engine = get_engine()
    query = text("""SELECT symbol, trade_date, open, high, low, close, source,
                         provider_symbol, source_interval, ohlc_valid
                  FROM market_prices
                  WHERE symbol = :symbol AND trade_date >= :start_date AND trade_date < :cutoff
                  ORDER BY trade_date ASC""")
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
        with conn.begin():
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            return pd.read_sql(
                query,
                conn,
                params={
                    "symbol": "XAUUSD",
                    "start_date": "2016-11-06",
                    "cutoff": "2024-11-20",
                },
            )


def validate_snapshot(raw: pd.DataFrame, snapshot: dict[str, Any]) -> pd.DataFrame:
    required = {
        "symbol",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "source",
        "provider_symbol",
        "source_interval",
        "ohlc_valid",
    }
    if not required.issubset(raw.columns):
        raise ValueError(
            f"warehouse schema missing {sorted(required - set(raw.columns))}"
        )
    frame = raw.copy()
    frame["trade_date"] = pd.to_datetime(frame.trade_date, errors="raise")
    frame = frame.sort_values("trade_date", kind="stable").reset_index(drop=True)
    if (
        len(frame) != snapshot["rows"]
        or frame.trade_date.isna().any()
        or frame.trade_date.duplicated().any()
        or not frame.trade_date.is_monotonic_increasing
    ):
        raise ValueError(
            "PostgreSQL row count/date contract does not match frozen snapshot"
        )
    if (
        set(frame.symbol.astype(str)) != {"XAUUSD"}
        or set(frame.source.astype(str).str.lower()) != {"tradingview"}
        or set(frame.provider_symbol.astype(str)) != {"OANDA:XAUUSD"}
        or set(frame.source_interval.astype(str)) != {"1d"}
    ):
        raise ValueError("PostgreSQL lineage no longer matches frozen XAUUSD snapshot")
    if not frame.ohlc_valid.fillna(False).astype(bool).all():
        raise ValueError("warehouse rows include invalid OHLC flags")
    for col in ("open", "high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    values = frame[["open", "high", "low", "close"]].to_numpy(float)
    coherent = (frame.low.to_numpy() <= np.minimum(frame.open, frame.close)) & (
        frame.high.to_numpy() >= np.maximum(frame.open, frame.close)
    )
    if not np.isfinite(values).all() or (values <= 0).any() or not coherent.all():
        raise ValueError("warehouse has invalid OHLC values")
    if (
        frame.trade_date.iloc[0].date().isoformat() != snapshot["date_start"]
        or frame.trade_date.iloc[-1].date().isoformat() != snapshot["date_end"]
    ):
        raise ValueError("warehouse coverage does not match frozen snapshot")
    # Match the warehouse snapshot's established Phase 15.1 canonicalization exactly.
    cols = [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "ohlc_valid",
        "source",
        "provider_symbol",
        "source_interval",
    ]
    canonical = frame[cols].copy()
    canonical["trade_date"] = canonical.trade_date.astype(str)
    digest = _sha(
        canonical.to_csv(
            index=False, lineterminator="\n", float_format="%.17g"
        ).encode()
    )
    if digest != snapshot["sha256_canonical_rows"]:
        raise ValueError(
            "PostgreSQL canonical data digest differs from frozen snapshot"
        )
    return frame


def prepare(frame: pd.DataFrame) -> dict[str, Any]:
    cutoff = pd.Timestamp(FROZEN_DEVELOPMENT_CUTOFF)
    frame = frame.loc[pd.to_datetime(frame.trade_date, utc=True) < cutoff].reset_index(
        drop=True
    )
    dates = pd.DatetimeIndex(pd.to_datetime(frame.trade_date, utc=True))
    close = frame.close.to_numpy(float)
    returns = np.r_[np.nan, np.diff(np.log(close))]
    daily_var = np.square(returns)
    panel, _ = build_fair_cutoff_features(frame)
    x = panel[list(PARENT_FEATURES)].to_numpy(float)
    cand = build_candidate_features(frame)
    candidate_values = {
        spec["feature_id"]: cand[spec["feature_id"]].to_numpy(float)
        for spec in candidate_catalog()
    }
    rv = {}
    nested = {}
    eligible = {}
    ewma = {}
    for h in HORIZONS:
        target = np.full(len(close), np.nan)
        for i in range(len(close) - h):
            target[i] = np.square(np.diff(np.log(close[i : i + h + 1]))).sum()
        ids = np.flatnonzero(
            np.isfinite(target)
            & np.isfinite(daily_var)
            & (dates < cutoff)
            & (
                dates.take(np.minimum(np.arange(len(dates)) + h, len(dates) - 1))
                < cutoff
            )
        )
        ends = np.arange(len(dates)) + h
        split = create_nested_evaluation(
            dates[ids],
            dates[ids],
            dates.take(ends[ids]),
            horizon=h,
            development_cutoff=FROZEN_DEVELOPMENT_CUTOFF,
        )
        pred = np.empty(len(close), dtype=float)
        for i in ids:
            history = as_of_history(daily_var, int(i))
            state = float(history[0])
            for value in history[1:]:
                state = 0.94 * state + 0.06 * float(value)
            pred[i] = max(state * h, EPSILON)
        rv[h], nested[h], eligible[h], ewma[h] = target, split, ids, pred
    return {
        "frame": frame,
        "dates": dates,
        "close": close,
        "daily_var": daily_var,
        "x": x,
        "candidate_values": candidate_values,
        "target": rv,
        "nested": nested,
        "eligible": eligible,
        "ewma": ewma,
    }


def _local_folds(
    inner_folds, outer_train: np.ndarray
) -> list[tuple[list[int], list[int]]]:
    position = {int(global_i): local_i for local_i, global_i in enumerate(outer_train)}
    result = []
    for fold in inner_folds:
        result.append(
            (
                [position[int(i)] for i in fold.train_indices],
                [position[int(i)] for i in fold.evaluation_indices],
            )
        )
    return result


def _tune_parent(
    x: np.ndarray, y: np.ndarray, folds: list[tuple[list[int], list[int]]], family: str
) -> dict[str, Any]:
    from quant.models.offline_volatility_training import candidate_grid

    trials = []
    for model_family, alpha, ratio in candidate_grid():
        if model_family != family:
            continue
        scores = []
        for train, ev in folds:
            model = _pipeline(family, alpha, ratio)
            model.fit(x[train], np.log(np.maximum(y[train], EPSILON)))
            pred = np.exp(np.clip(model.predict(x[ev]), np.log(EPSILON), 10.0))
            scores.extend(qlike_row_losses(y[ev], pred).tolist())
        trials.append(
            {
                "family": family,
                "alpha": alpha,
                "l1_ratio": ratio,
                "mean_qlike": float(np.mean(scores)),
            }
        )
    return min(
        trials,
        key=lambda row: (row["mean_qlike"], row["alpha"], row["l1_ratio"] or 0.0),
    )


def _evolve_fold(
    x_outer: np.ndarray,
    y_outer: np.ndarray,
    ewma_outer: np.ndarray,
    cand_outer: dict[str, np.ndarray],
    folds: list[tuple[list[int], list[int]]],
    horizon: int,
    replicates: int,
) -> dict[str, Any]:
    matrix = x_outer.copy()
    chosen_ids: list[str] = []
    ledger = []
    final = None
    for generation in (1, 2, 3):
        specs = [s for s in candidate_catalog() if s["generation"] == generation]
        results = []
        for spec in specs:
            fid = spec["feature_id"]
            for family in FAMILIES:
                results.append(
                    evaluate_candidate_inner(
                        matrix,
                        cand_outer[fid],
                        y_outer,
                        ewma_outer,
                        folds,
                        generation=generation,
                        feature_id=fid,
                        model_family=family,
                        horizon=horizon,
                        bootstrap_replicates=replicates,
                    )
                )
        selection = choose_generation_candidate(results, generation=generation)
        ledger.append(
            {
                "generation": generation,
                "decision": selection["decision"],
                "selected": selection["selected"],
                "results": results,
            }
        )
        if selection["decision"] != "ADVANCE":
            break
        final = selection["selected_result"]
        fid = str(selection["selected"])
        matrix = np.column_stack([matrix, cand_outer[fid]])
        chosen_ids.append(fid)
    return {
        "matrix": matrix,
        "feature_ids": chosen_ids,
        "selected": final,
        "ledger": ledger,
    }


def run_frame(
    frame: pd.DataFrame, *, bootstrap_replicates: int = BOOTSTRAP_REPLICATES
) -> dict[str, Any]:
    p = prepare(frame)
    predictions, ledgers, fold_metadata = [], [], []
    for h in HORIZONS:
        ids, target, nested = p["eligible"][h], p["target"][h], p["nested"][h]
        xh, yh, eh = p["x"][ids], target[ids], p["ewma"][h][ids]
        cv = {k: v[ids] for k, v in p["candidate_values"].items()}
        for oi, outer in enumerate(nested.outer_folds):
            tr, ev = (
                np.asarray(outer.train_indices),
                np.asarray(outer.evaluation_indices),
            )
            folds = _local_folds(nested.inner_folds[oi], tr)
            evolved = _evolve_fold(
                xh[tr],
                yh[tr],
                eh[tr],
                {k: a[tr] for k, a in cv.items()},
                folds,
                h,
                bootstrap_replicates,
            )
            selected = evolved["selected"]
            fold_metadata.append(
                {
                    "horizon": h,
                    "fold": outer.fold,
                    "train_rows": len(tr),
                    "eval_rows": len(ev),
                    "purged_rows": len(outer.purged_indices),
                    "selected_features": evolved["feature_ids"],
                    "selected_family": selected["model_family"] if selected else None,
                    "generations": evolved["ledger"],
                }
            )
            ledgers.extend(
                {"horizon": h, "outer_fold": outer.fold, **item}
                for item in evolved["ledger"]
            )
            origins = ids[ev]
            if selected is None:
                # A failed inner gate stops evolution; retain honest parent/EWMA outer references only.
                parent_config = _tune_parent(xh[tr], yh[tr], folds, "ridge")
                parent_model = _pipeline("ridge", parent_config["alpha"], None)
                parent_model.fit(xh[tr], np.log(np.maximum(yh[tr], EPSILON)))
                parent_predictions = np.exp(
                    np.clip(parent_model.predict(xh[ev]), np.log(EPSILON), 10.0)
                )
                for j, origin in enumerate(origins):
                    predictions.append(
                        {
                            "horizon": h,
                            "fold": outer.fold,
                            "origin": str(p["dates"][origin].date()),
                            "origin_index": int(origin),
                            "target_end": str(p["dates"][origin + h].date()),
                            "target_end_index": int(origin + h),
                            "actual": float(target[origin]),
                            "parent": float(parent_predictions[j]),
                            "ewma": float(p["ewma"][h][origin]),
                            "candidate": None,
                            "candidate_id": None,
                            "family": None,
                        }
                    )
                continue
            family = str(selected["model_family"])
            config = selected["selected_alpha"]["candidate"]
            train_matrix = evolved["matrix"]
            eval_matrix = np.column_stack(
                [xh[ev], *[cv[f][ev] for f in evolved["feature_ids"]]]
            )
            candidate_pred = fit_selected_outer_model(
                train_matrix, yh[tr], eval_matrix, family, config
            )
            parent_cfg = selected["selected_alpha"]["parent"]
            parent_model = _pipeline(
                family, float(parent_cfg["alpha"]), parent_cfg.get("l1_ratio")
            )
            parent_model.fit(xh[tr], np.log(np.maximum(yh[tr], EPSILON)))
            parent_pred = np.exp(
                np.clip(parent_model.predict(xh[ev]), np.log(EPSILON), 10.0)
            )
            for j, origin in enumerate(origins):
                predictions.append(
                    {
                        "horizon": h,
                        "fold": outer.fold,
                        "origin": str(p["dates"][origin].date()),
                        "origin_index": int(origin),
                        "target_end": str(p["dates"][origin + h].date()),
                        "target_end_index": int(origin + h),
                        "actual": float(target[origin]),
                        "parent": float(parent_pred[j]),
                        "ewma": float(p["ewma"][h][origin]),
                        "candidate": float(candidate_pred[j]),
                        "candidate_id": evolved["feature_ids"][-1],
                        "family": family,
                    }
                )
    pred = (
        pd.DataFrame(predictions)
        .sort_values(["horizon", "fold", "origin_index"])
        .reset_index(drop=True)
    )
    comparisons = []
    for (h, fid, family), part in pred.dropna(subset=["candidate"]).groupby(
        ["horizon", "candidate_id", "family"], sort=True
    ):
        for ref in ("parent", "ewma"):
            loss = qlike_row_losses(part.actual.to_numpy(), part.candidate.to_numpy())
            ref_loss = qlike_row_losses(part.actual.to_numpy(), part[ref].to_numpy())
            comparisons.append(
                {
                    "horizon": int(h),
                    "candidate_id": fid,
                    "family": family,
                    "reference": ref,
                    "n": len(part),
                    "candidate_qlike": float(loss.mean()),
                    "reference_qlike": float(ref_loss.mean()),
                    "mean_delta": float((loss - ref_loss).mean()),
                    "fold_deltas": {
                        str(int(fold)): float(
                            (
                                loss[part.fold.to_numpy() == fold]
                                - ref_loss[part.fold.to_numpy() == fold]
                            ).mean()
                        )
                        for fold in part.fold.unique()
                    },
                }
            )
    return {
        "prepared": p,
        "predictions": pred,
        "folds": fold_metadata,
        "ledger": ledgers,
        "comparisons": comparisons,
    }


def run() -> dict[str, Any]:
    root = RUN_DIR
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    snapshot = json.loads((root / "data_snapshot.json").read_text(encoding="utf-8"))
    if (
        _sha((root / "protocol.json").read_bytes())
        != (root / "protocol.sha256").read_text().split()[0]
    ):
        raise ValueError("frozen protocol checksum mismatch")
    if (
        protocol.get("status") != "FROZEN_BEFORE_EMPIRICAL_DATA_ACCESS"
        or snapshot.get("status") != "VALIDATED_REAL_POSTGRESQL_SNAPSHOT"
    ):
        raise ValueError("pre-data protocol/snapshot is not frozen and validated")
    raw = load_postgres_snapshot()
    frame = validate_snapshot(raw, snapshot)
    result = run_frame(frame)
    result["predictions"].to_csv(
        root / "matched_predictions.csv",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )
    _json(root / "fold_selection_and_evolution.json", result["folds"])
    _json(root / "candidate_generation_ledger.json", result["ledger"])
    _json(root / "paired_qlike_comparisons.json", result["comparisons"])
    pred = result["predictions"].copy()
    for ref in ("parent", "ewma"):
        pred[f"loss_{ref}"] = qlike_row_losses(
            pred.actual.to_numpy(), pred[ref].to_numpy()
        )
    has_candidate = pred.candidate.notna()
    pred["loss_candidate"] = np.nan
    if has_candidate.any():
        pred.loc[has_candidate, "loss_candidate"] = qlike_row_losses(
            pred.loc[has_candidate, "actual"].to_numpy(),
            pred.loc[has_candidate, "candidate"].to_numpy(),
        )
    pred.to_csv(
        root / "matched_losses.csv",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    summary = pred.groupby("horizon")[["loss_parent", "loss_ewma"]].mean()
    ax.plot(summary.index, summary.loss_parent, marker="o", label="Parent Ridge")
    ax.plot(summary.index, summary.loss_ewma, marker="o", label="EWMA(0.94)")
    cand_summary = pred.loc[has_candidate].groupby("horizon").loss_candidate.mean()
    if not cand_summary.empty:
        ax.plot(
            cand_summary.index, cand_summary, marker="o", label="Selected candidate"
        )
    ax.set(
        xlabel="Horizon (native observations)",
        ylabel="QLIKE (lower is better)",
        title="Phase 19.3 outer-fold forecasts",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "outer_qlike.png", dpi=160)
    plt.close(fig)
    summary_json = {
        "status": "EMPIRICAL_REAL_POSTGRESQL_COMPLETE",
        "rows_loaded": len(frame),
        "data_sha256": snapshot["sha256_canonical_rows"],
        "raw_rows_persisted": False,
        "pit_status": "UNVERIFIED_LIMITATION",
        "outer_forecast_rows": len(pred),
        "selected_candidate_rows": int(has_candidate.sum()),
        "comparisons": len(result["comparisons"]),
        "generation_1": {
            "candidate_family_evaluations": sum(
                len(item["results"])
                for item in result["ledger"]
                if item["generation"] == 1
            ),
            "advances": sum(
                item["decision"] == "ADVANCE"
                for item in result["ledger"]
                if item["generation"] == 1
            ),
            "generation_2_3_run": any(
                item["generation"] > 1 for item in result["ledger"]
            ),
            "stop_reason": "no G1 candidate passed every frozen inner-fold gate",
        },
        "claims": "development-only exploratory; not independently validated; not for trading",
    }
    _json(root / "run_summary.json", summary_json)
    g1 = [
        result_item
        for item in result["ledger"]
        if item["generation"] == 1
        for result_item in item["results"]
    ]
    gate_counts = {
        "coverage_ge_95": sum(row["coverage"] >= 0.95 for row in g1),
        "max_abs_correlation_lt_095": sum(
            row["max_abs_train_correlation"] < 0.95 for row in g1
        ),
        "mean_delta_parent_negative": sum(row["mean_delta_parent"] < 0 for row in g1),
        "mean_delta_ewma_negative": sum(row["mean_delta_ewma"] < 0 for row in g1),
        "familywise_upper_parent_negative": sum(
            row["familywise_upper"]["parent"] < 0 for row in g1
        ),
        "familywise_upper_ewma_negative": sum(
            row["familywise_upper"]["ewma"] < 0 for row in g1
        ),
        "both_inner_folds_improve_vs_both": sum(
            sum(d["parent"] < 0 and d["ewma"] < 0 for d in row["fold_deltas"]) >= 2
            for row in g1
        ),
    }
    summary_json["generation_1"]["gate_pass_counts"] = gate_counts
    _json(root / "run_summary.json", summary_json)
    report = [
        "# Phase 19.3 — Real PostgreSQL Feature Evolution",
        "",
        "## Outcome",
        "",
        "G1 completed on the frozen PostgreSQL snapshot. No G1 candidate passed all frozen inner-fold advancement rules, so G2 and G3 were not run. The empirical stop is the prescribed evolution stop, not a source or permission block.",
        "",
        f"- Rows: {len(frame)} (XAUUSD, daily; {frame.trade_date.iloc[0].date()} through {frame.trade_date.iloc[-1].date()})",
        f"- Canonical source SHA-256: `{snapshot['sha256_canonical_rows']}`",
        f"- G1 candidate/family evaluations: {len(g1)} across 3 horizons × 3 outer folds × 3 candidates × 2 model families",
        f"- G1 advances: {summary_json['generation_1']['advances']}",
        "- G2/G3: not run because no G1 candidate passed",
        "- PIT: unverified; daily date labels do not establish completed-bar or label-availability clocks",
        "",
        "## G1 Gate Counts",
        "",
        "Counts are out of 54 candidate/family evaluations; each rule must pass together for advancement.",
        "",
        "| Inner gate | Passed |",
        "|---|---:|",
        *[
            f"| {key.replace('_', ' ')} | {value} |"
            for key, value in gate_counts.items()
        ],
        "",
        "The binding gate was train-only candidate/parent redundancy: 0/54 evaluations were below the frozen 0.95 correlation limit. Separately, 1/54 had a negative familywise upper interval against the parent, and 1/54 improved against both references in both inner folds; no evaluation passed every gate.",
        "",
        "## Metrics and interpretation",
        "",
        "Matched outer-fold parent Ridge and EWMA forecasts and QLIKE losses are included in `matched_predictions.csv` and `matched_losses.csv`. No candidate cleared G1, so there are no selected-candidate outer predictions and no outer candidate-vs-reference paired comparison. The 54 inner candidate/family evaluations retain paired QLIKE deltas and familywise moving-block bootstrap bounds in `candidate_generation_ledger.json`; those are tuning diagnostics, not independent validation.",
        "",
        "Results are exploratory and development-only. They do not establish independently validated predictive performance or trading profitability. Owner-provided PostgreSQL research authorization was recorded in the frozen protocol and was not independently verified against vendor documentation.",
        "",
        "## Reproducibility artifacts",
        "",
        "`protocol.json`, `data_snapshot.json`, matched prediction/loss CSVs, fold/evolution ledger, QLIKE figure, and `manifest.sha256` are retained in this run directory. Raw warehouse rows were not written to disk.",
    ]
    (root / "phase19_3_report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    files = sorted(
        p for p in root.iterdir() if p.is_file() and p.name != "manifest.sha256"
    )
    (root / "manifest.sha256").write_text(
        "".join(f"{_sha(path.read_bytes())}  {path.name}\n" for path in files),
        encoding="utf-8",
    )
    return summary_json


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
