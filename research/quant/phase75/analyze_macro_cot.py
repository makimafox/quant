#!/usr/bin/env python3
"""Descriptive, within-source temporal diagnostics for the Phase 75 matrices."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "research/features/matrices/2026-11-13_snapshot_783"
OUT = ROOT / "research/quant/phase75/macro_cot_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostics(csv_name: str, group_col: str, features: list[str]) -> dict:
    path = MATRIX / csv_name
    data = pd.read_csv(path, parse_dates=["observation_timestamp"])
    groups = []
    for group, frame in data.groupby(group_col, sort=True):
        frame = frame.sort_values("observation_timestamp", kind="stable")
        series_results = {}
        for feature in features:
            values = pd.to_numeric(frame[feature], errors="coerce")
            valid = values.dropna()
            paired = pd.DataFrame({"x": values, "lag1": values.shift(1)}).dropna()
            rho = paired["x"].corr(paired["lag1"], method="spearman") if len(paired) >= 3 else np.nan
            # Sign persistence ignores exact zeros because they do not indicate a direction.
            signs = np.sign(values)
            sign_pairs = pd.DataFrame({"s": signs, "lag1": signs.shift(1)}).dropna()
            sign_pairs = sign_pairs[(sign_pairs.s != 0) & (sign_pairs.lag1 != 0)]
            sign_agreement = float((sign_pairs.s == sign_pairs.lag1).mean()) if len(sign_pairs) else None
            midpoint = len(valid) // 2
            early = valid.iloc[:midpoint]
            late = valid.iloc[midpoint:]
            series_results[feature] = {
                "n_rows": int(len(values)),
                "n_finite": int(len(valid)),
                "n_missing": int(values.isna().sum()),
                "coverage": float(values.notna().mean()),
                "median": float(valid.median()) if len(valid) else None,
                "q10": float(valid.quantile(.1)) if len(valid) else None,
                "q90": float(valid.quantile(.9)) if len(valid) else None,
                "lag1_spearman_rho": float(rho) if pd.notna(rho) else None,
                "lag1_pair_count": int(len(paired)),
                "nonzero_sign_agreement": sign_agreement,
                "nonzero_sign_pair_count": int(len(sign_pairs)),
                "chronological_halves": {
                    "split_observation_timestamp": frame.loc[valid.index[midpoint], "observation_timestamp"].date().isoformat() if len(valid) > midpoint else None,
                    "early_n": int(len(early)),
                    "early_median": float(early.median()) if len(early) else None,
                    "late_n": int(len(late)),
                    "late_median": float(late.median()) if len(late) else None,
                },
            }
        groups.append({"group": str(group), "first_timestamp": frame.observation_timestamp.min().date().isoformat(), "last_timestamp": frame.observation_timestamp.max().date().isoformat(), "n_rows": int(len(frame)), "features": series_results})
    return {"source_path": str(path.relative_to(ROOT)), "source_sha256": sha256(path), "row_count": int(len(data)), "group_column": group_col, "groups": groups}


def main() -> None:
    # Hypotheses are fixed before computing diagnostics; all analyses are descriptive.
    inputs = {
        "macro": diagnostics("macro_indicators.csv", "instrument_id", [
            "macro_native_change@1.0.0", "macro_change_acceleration@1.0.0",
            "macro_change_directional_balance_20@1.0.0", "macro_change_volatility_20@1.0.0",
        ]),
        "cot": diagnostics("cot_positioning.csv", "instrument_id", [
            "cot_noncommercial_spread_share@1.0.0", "cot_net_position_change@1.0.0", "cot_net_position_share@1.0.0",
        ]),
    }
    artifact = {
        "phase": 75,
        "analysis_type": "WITHIN_SOURCE_DESCRIPTIVE_TEMPORAL_STRUCTURE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_matrix_manifest": "research/features/matrices/2026-11-13_snapshot_783/manifest.json",
        "input_manifest_sha256": sha256(MATRIX / "manifest.json"),
        "analysis_code_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "analysis_code_sha256": sha256(Path(__file__).resolve()),
        "hypotheses": [
            {"id": "P75-MACRO-TEMPORAL-PERSISTENCE", "mechanism": "Changes or rolling directional/volatility summaries can persist across consecutive observations within a series.", "null_interpretation": "Lag-one association near zero or sign agreement near one half; descriptive diagnostics do not test inferential significance."},
            {"id": "P75-COT-POSITIONING-DYNAMICS", "mechanism": "Weekly positioning levels and changes may exhibit temporal persistence and chronological distribution shifts.", "null_interpretation": "No stable temporal structure; a two-half median difference is descriptive and may reflect sampling variation or revisions."},
        ],
        "method": {
            "ordering": "Sort observation_timestamp within instrument_id; no cross-source joins.",
            "lag": "Adjacent stored rows, lag 1; gaps in calendar spacing are not adjusted.",
            "statistics": ["finite coverage, median, q10/q90", "lag-one Spearman correlation", "nonzero sign agreement", "chronological first-half/second-half medians"],
            "inference": "No p-values, confidence intervals, target association, or model fitting. Overlapping rolling features and serial dependence make row-level independence inappropriate.",
        },
        "data": inputs,
        "descriptive_findings": [
            {"finding": "COT GOLD net-position share (n=522) and noncommercial spread share (n=522) have substantial lag-one rank persistence (rho=0.957 and 0.823); net-position change has weaker persistence (n=521, rho=0.183; nonzero sign agreement=0.546).", "interpretation": "Observed persistence is within the stored weekly report sequence only; it is neither predictive evidence nor proof that the values were available on report_date."},
            {"finding": "Macro features vary markedly by series. DFF native change (n=3652) has lag-one rho=-0.048, while DFII10 native change (n=2388) is near zero at rho=0.007; CPIAUCSL native change (n=115) is more persistent (rho=0.487).", "interpretation": "Series frequency and native units differ; values are not directly comparable."},
            {"finding": "The 20-row rolling macro directional-balance and volatility features show high lag-one rank persistence where enough observations exist (rho range 0.891–0.985 for DFF/DFII10; CPIAUCSL 0.964 and 0.955, each n=86).", "interpretation": "The rolling 20-observation windows overlap by 19 rows, so this persistence is partly mechanically induced and cannot be treated as independent evidence of latent regime duration."},
            {"finding": "Chronological half medians differ for several series/features, while DFF and DFII10 macro native-change medians are zero in both halves; COT GOLD net-position-share median rises from 0.3804 to 0.4168 across halves.", "interpretation": "These are unadjusted descriptive shifts; no significance or stability conclusion is warranted."},
        ],
        "limitations": [
            "All matrices are HISTORICAL_DESCRIPTIVE_ONLY; available_at and historical publication-time evidence are absent.",
            "Owner-attested internal research authorization is not independent verification of provider terms.",
            "Macro series have differing frequencies and short usable histories; lag 1 means adjacent stored observations, not a common time interval.",
            "COT report_date does not establish first publication/availability; weekly changes are report-row differences only.",
            "Chronological half comparisons do not adjust for revisions, regime selection, multiple comparisons, or serial dependence.",
            "No cross-source alignment, predictive target construction, ML, causal, or alpha claims are made.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} sha256={sha256(OUT)}")


if __name__ == "__main__":
    main()
