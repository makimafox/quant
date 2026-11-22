"""Audit, preserve, and consolidate timeframe feature candidates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
HORIZONS = (1, 5, 20)
MIN_COVERAGE = 0.80
MIN_ABS_SPEARMAN = 0.02


def _is_metadata(column: str) -> bool:
    return column in {
        "trade_date",
        "horizon_observations",
        "source_report_date",
        "availability_status",
        "macro_availability_status",
        "macro_row_status",
        "macro_warmup_features",
        "macro_warmup_feature_count",
        "macro_source_missing_feature_count",
    } or column.endswith(
        (
            "_source",
            "_source_obs_date",
            "_age_days",
            "_age_months",
            "_is_carried",
            "_availability_status",
        )
    )


def _audit_one(frame: pd.DataFrame, horizon: int) -> list[dict[str, object]]:
    target = np.log(frame["gold_close"].shift(-horizon) / frame["gold_close"])
    rows: list[dict[str, object]] = []
    for column in frame.columns:
        if column in {"trade_date", "horizon_observations"}:
            continue
        series = frame[column]
        metadata = _is_metadata(column)
        numeric = pd.api.types.is_numeric_dtype(series)
        pair = pd.DataFrame({"feature": series, "target": target}).dropna()
        rho = (
            pair["feature"].corr(pair["target"], method="spearman")
            if numeric
            else np.nan
        )
        non_null = int(series.notna().sum())
        finite = int(np.isfinite(series.dropna()).sum()) if numeric else 0
        coverage = non_null / len(frame)
        future_named = any(
            token in column.lower()
            for token in ("forward", "target", "label_end", "future")
        )
        source_date_ok = True
        if column == "source_report_date":
            source_date = pd.to_datetime(series, errors="coerce")
            source_date_ok = bool(
                (
                    source_date.dropna() < frame.loc[source_date.notna(), "trade_date"]
                ).all()
            )
        hard_reasons: list[str] = []
        if future_named:
            hard_reasons.append("future_named_column")
        if numeric and finite != non_null:
            hard_reasons.append("non_finite")
        if numeric and series.nunique(dropna=True) <= 1:
            hard_reasons.append("constant")
        if not numeric and not metadata:
            hard_reasons.append("non_numeric_feature")
        if column == "source_report_date" and not source_date_ok:
            hard_reasons.append("source_date_not_strictly_prior")
        leakage_reasons = [
            reason
            for reason in hard_reasons
            if reason in {"future_named_column", "source_date_not_strictly_prior"}
        ]
        if hard_reasons:
            status = "DROP_HARD_INVALID"
        elif metadata:
            status = "KEEP_AUDIT_ONLY"
        elif coverage < MIN_COVERAGE:
            status = "REVIEW_LOW_COVERAGE"
        elif pd.isna(rho) or abs(rho) < MIN_ABS_SPEARMAN:
            status = "REVIEW_LOW_SIGNAL"
        else:
            status = "KEEP"
        rows.append(
            {
                "horizon": horizon,
                "feature": column,
                "status": status,
                "coverage": coverage,
                "non_null": non_null,
                "finite_rate": finite / non_null if non_null else 0.0,
                "nunique": int(series.nunique(dropna=True)),
                "spearman_rho": rho,
                "abs_spearman_rho": abs(rho) if pd.notna(rho) else np.nan,
                "n_target_pairs": len(pair),
                "structural_leakage_check": "FAIL" if leakage_reasons else "PASS",
                "reason": ";".join(hard_reasons) or status.lower(),
            }
        )
    return rows


def audit_and_consolidate() -> pd.DataFrame:
    frames: dict[int, pd.DataFrame] = {}
    audit_rows: list[dict[str, object]] = []
    for horizon in HORIZONS:
        frame = pd.read_csv(
            CLEANED / f"h{horizon}_feature.csv",
            parse_dates=["trade_date", "source_report_date"],
        )
        frames[horizon] = frame
        audit_rows.extend(_audit_one(frame, horizon))

    report = pd.DataFrame(audit_rows).sort_values(["horizon", "status", "feature"])
    report.to_csv(CLEANED / "timeframe_feature_quality_report.csv", index=False)
    report.loc[report["status"].str.startswith("REVIEW")].to_csv(
        CLEANED / "timeframe_feature_review.csv", index=False
    )
    report.loc[report["status"].eq("DROP_HARD_INVALID")].to_csv(
        CLEANED / "timeframe_feature_rejected.csv", index=False
    )

    merged = None
    for horizon, frame in frames.items():
        candidate = frame.drop(columns=["horizon_observations"]).copy()
        candidate = candidate.rename(
            columns={
                column: f"h{horizon}_{column}"
                for column in candidate.columns
                if column != "trade_date"
            }
        )
        merged = (
            candidate
            if merged is None
            else merged.merge(
                candidate, on="trade_date", how="outer", validate="one_to_one"
            )
        )
    merged.sort_values("trade_date").to_csv(
        CLEANED / "timeframe_features_all.csv", index=False
    )

    keep = report.loc[report["status"].eq("KEEP"), ["horizon", "feature"]]
    ready = None
    for horizon, frame in frames.items():
        columns = keep.loc[keep["horizon"].eq(horizon), "feature"].tolist()
        candidate = frame[["trade_date", *columns]].rename(
            columns={column: f"h{horizon}_{column}" for column in columns}
        )
        ready = (
            candidate
            if ready is None
            else ready.merge(
                candidate, on="trade_date", how="outer", validate="one_to_one"
            )
        )
    ready.sort_values("trade_date").to_csv(
        CLEANED / "timeframe_features_model_ready.csv", index=False
    )
    for horizon, frame in frames.items():
        columns = keep.loc[keep["horizon"].eq(horizon), "feature"].tolist()
        train = frame[["trade_date", *columns]].dropna().reset_index(drop=True)
        if train.empty:
            raise ValueError(f"h={horizon} has no rows after EDA feature screening")
        train.to_csv(CLEANED / f"h{horizon}_feature_train.csv", index=False)
    return report


if __name__ == "__main__":
    result = audit_and_consolidate()
    print(result.groupby(["horizon", "status"]).size().to_string())
