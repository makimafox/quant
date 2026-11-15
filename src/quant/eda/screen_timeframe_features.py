"""Screen timeframe candidates by descriptive full-sample Spearman correlation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
MIN_ABS_SPEARMAN = 0.05
HORIZONS = (1, 5, 20)


def _screenable_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"trade_date", "horizon_observations"}
    excluded.update(
        column
        for column in frame.columns
        if column.endswith(("_close", "_open", "_high", "_low", "_volume"))
        or column.endswith(("_source", "_age_days", "_is_carried"))
        or column in {"source_report_date"}
    )
    return [
        column
        for column in frame.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def screen_timeframe_features() -> pd.DataFrame:
    report_rows: list[dict[str, object]] = []
    for horizon in HORIZONS:
        path = CLEANED / f"h{horizon}_feature.csv"
        frame = pd.read_csv(path, parse_dates=["trade_date"])
        target = np.log(frame["gold_close"].shift(-horizon) / frame["gold_close"])
        for feature in _screenable_columns(frame):
            pair = pd.DataFrame({"feature": frame[feature], "target": target}).dropna()
            rho = pair["feature"].corr(pair["target"], method="spearman")
            report_rows.append(
                {
                    "horizon": horizon,
                    "feature": feature,
                    "spearman_rho": rho,
                    "abs_spearman_rho": abs(rho) if pd.notna(rho) else np.nan,
                    "n_pairs": len(pair),
                    "selected": bool(pd.notna(rho) and abs(rho) >= MIN_ABS_SPEARMAN),
                }
            )
        report = pd.DataFrame(report_rows)
        selected = report.loc[
            (report["horizon"] == horizon) & report["selected"], "feature"
        ].tolist()
        selected_frame = frame[["trade_date", "horizon_observations", *selected]].copy()
        selected_frame.to_csv(CLEANED / f"h{horizon}_feature_selected.csv", index=False)

    report = pd.DataFrame(report_rows).sort_values(
        ["horizon", "selected", "abs_spearman_rho"],
        ascending=[True, False, False],
    )
    report.to_csv(CLEANED / "timeframe_feature_correlation_report.csv", index=False)
    return report


if __name__ == "__main__":
    result = screen_timeframe_features()
    for horizon in HORIZONS:
        selected = result.loc[
            (result["horizon"] == horizon) & result["selected"], "feature"
        ].tolist()
        print(f"h={horizon}: selected={len(selected)}: {', '.join(selected)}")
