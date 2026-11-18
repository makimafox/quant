"""Read-only descriptive audit of the Gold feature builder on warehouse rows.

This script does not construct future-return labels, fit a model, or write
feature/price observations. It saves only feature coverage and descriptive
correlation summaries for the local HTML report.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.features.gold import (
    GOLD_COT_FEATURES,
    GOLD_CROSS_ASSET_FEATURES,
    GOLD_EXPERIMENTAL_FEATURES,
    GOLD_FEATURE_COLUMNS,
    GOLD_INTERACTION_FEATURES,
    GOLD_MACRO_FEATURES,
    GOLD_PRICE_FEATURES,
    GOLD_RISK_FEATURES,
    build_gold_features,
)


HERE = Path(__file__).resolve().parent
SOURCE_FILE = Path(__file__).resolve().parents[3] / "src/quant/features/gold.py"


def main() -> None:
    engine = get_engine()
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
        with conn.begin():
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            snapshot = conn.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
            prices = pd.read_sql_query(
                text("SELECT * FROM market_prices ORDER BY symbol, trade_date"), conn
            )
            macro = pd.read_sql_query(
                text("SELECT * FROM macro_indicators ORDER BY series_id, obs_date"), conn
            )
            cot = pd.read_sql_query(
                text("SELECT * FROM cot_positioning ORDER BY commodity, report_date"), conn
            )

    feature_frame = build_gold_features(prices, macro, cot)
    values = feature_frame[list(GOLD_FEATURE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    coverage = pd.DataFrame({
        "feature": values.columns,
        "group": [
            "Gold price" if name in GOLD_PRICE_FEATURES else
            "Gold risk" if name in GOLD_RISK_FEATURES else
            "Cross market" if name in GOLD_CROSS_ASSET_FEATURES else
            "Macro" if name in GOLD_MACRO_FEATURES else
            "Gold COT" if name in GOLD_COT_FEATURES else
            "Interactions"
            for name in values.columns
        ],
        "non_null_rows": values.notna().sum().to_numpy(),
        "coverage_pct": (values.notna().mean() * 100).to_numpy(),
        "unique_values": values.nunique(dropna=True).to_numpy(),
        "standard_deviation": values.std(ddof=1).to_numpy(),
    }).sort_values(["group", "feature"])

    # The only return association in this audit is contemporaneous and
    # descriptive: factor rows are paired to gold's same trade_date label.
    # This is not a forward target or a prediction test.
    # Avoid measuring a factor against a return that is also built into that
    # factor (gold level, momentum, or rolling gold-return statistics).
    gold_dependent = {
        "gold_silver_relative_momentum_20_lagged",
        "gold_silver_ratio_z252_lagged",
        "gold_silver_return_correlation_60_lagged",
        "gold_silver_return_beta_120_lagged",
        "gold_gold_minus_sp500_momentum20_lagged",
        "gold_resilience_during_joint_headwind",
        "gold_cot_gold_momentum_4w_at_report",
        "gold_cot_position_price_divergence_4w",
    }
    same_session_candidates = [
        name for name in GOLD_EXPERIMENTAL_FEATURES if name not in gold_dependent
    ]
    gold_return = pd.to_numeric(feature_frame["gold_log_return_1"], errors="coerce")
    associations: list[dict[str, object]] = []
    for name in same_session_candidates:
        x = values[name]
        paired = pd.concat([x.rename("x"), gold_return.rename("gold_return")], axis=1).dropna()
        if len(paired) < 30 or paired["x"].nunique() < 2:
            pearson = spearman = None
        else:
            pearson = float(paired["x"].corr(paired["gold_return"], method="pearson"))
            spearman = float(paired["x"].rank().corr(paired["gold_return"].rank()))
        associations.append({
            "feature": name,
            "n_pairs": int(len(paired)),
            "pearson_with_same_session_gold_return": pearson,
            "spearman_with_same_session_gold_return": spearman,
            "claim_scope": "DESCRIPTIVE_SAME_SESSION_ONLY",
        })
    association_frame = pd.DataFrame(associations)
    association_frame["abs_spearman"] = association_frame[
        "spearman_with_same_session_gold_return"
    ].abs()
    association_frame = association_frame.sort_values(
        ["abs_spearman", "n_pairs"], ascending=[False, False], na_position="last"
    ).drop(columns="abs_spearman")

    # Report high pairwise feature correlations as redundancy flags, not as a
    # feature-selection decision. Require at least 200 common rows.
    redundancy: list[dict[str, object]] = []
    names = list(values.columns)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            pair = values[[left, right]].dropna()
            if len(pair) < 200 or pair[left].nunique() < 2 or pair[right].nunique() < 2:
                continue
            pearson = float(pair[left].corr(pair[right]))
            if abs(pearson) >= 0.85:
                redundancy.append({
                    "feature_1": left,
                    "feature_2": right,
                    "n_pairs": int(len(pair)),
                    "pearson_r": pearson,
                    "abs_r": abs(pearson),
                })
    redundancy_frame = pd.DataFrame(
        redundancy, columns=["feature_1", "feature_2", "n_pairs", "pearson_r", "abs_r"]
    ).sort_values("abs_r", ascending=False)

    coverage.to_csv(HERE / "feature_coverage.csv", index=False)
    association_frame.to_csv(HERE / "same_session_associations.csv", index=False)
    redundancy_frame.to_csv(HERE / "feature_redundancy_abs_r_ge085.csv", index=False)
    latest_gold = feature_frame["trade_date"].max()
    summary = {
        "classification": "DESCRIPTIVE_ONLY",
        "claim_limit": "No future labels, predictive relevance, PIT validity, or training benefit were measured.",
        "snapshot": str(snapshot),
        "gold_rows": int(len(feature_frame)),
        "gold_first_date": str(feature_frame["trade_date"].min().date()),
        "gold_last_date": str(latest_gold.date()),
        "market_source_rows": int(len(prices)),
        "macro_source_rows": int(len(macro)),
        "cot_source_rows": int(len(cot)),
        "candidate_feature_count": int(len(GOLD_FEATURE_COLUMNS)),
        "core_feature_count": int(len(GOLD_PRICE_FEATURES) + len(GOLD_RISK_FEATURES)),
        "experimental_feature_count": int(len(GOLD_EXPERIMENTAL_FEATURES)),
        "features_with_at_least_one_value": int((values.notna().sum() > 0).sum()),
        "redundant_pairs_abs_r_ge_085_min_n_200": int(len(redundancy_frame)),
        "same_session_association_pairs": int(len(association_frame)),
        "same_session_excluded_gold_dependent_features": sorted(gold_dependent),
        "comparison_scope_note": "This live local snapshot ends 2026-09-24 and differs from some earlier EDA snapshots; do not combine row-level conclusions across snapshots without reconciliation.",
        "timing": {
            "market_and_macro_daily_delay": "one calendar day proxy",
            "CPI_delay": "45 calendar day proxy; latest vintage, not first release",
            "COT_delay": "report date plus seven calendar days when release date is absent",
            "bar_close_and_historical_first_available": "UNKNOWN",
        },
        "inputs": ["market_prices", "macro_indicators", "cot_positioning"],
        "query_mode": "REPEATABLE READ READ ONLY",
        "code_sha256": hashlib.sha256(SOURCE_FILE.read_bytes()).hexdigest(),
        "git_head_at_analysis": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=SOURCE_FILE.parents[3], text=True
        ).strip(),
    }
    (HERE / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Top same-session associations:")
    print(association_frame.head(12).to_string(index=False))
    print("Top redundant pairs:")
    if redundancy_frame.empty:
        print("None above |r| >= 0.85 with at least 200 paired rows.")
    else:
        print(redundancy_frame.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
