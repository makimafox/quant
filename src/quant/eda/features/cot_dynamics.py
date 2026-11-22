"""Descriptive composition dynamics for native COT positioning reports.

The warehouse records CFTC report dates but no publication or vintage clock.
Outputs therefore describe stored report rows and remain non-PIT.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


AVAILABILITY_CLASS = "HISTORICAL_DESCRIPTIVE_ONLY"
FEATURE_DEFINITIONS: list[dict[str, Any]] = [
    {
        "feature_id": "cot_noncommercial_spread_share",
        "dataset_id": "public.cot_positioning",
        "source_columns": [
            "commodity",
            "report_date",
            "noncomm_long",
            "noncomm_short",
            "noncomm_spread",
            "source",
            "ingested_at",
        ],
        "formula": "noncomm_spread_t / (noncomm_long_t + noncomm_short_t + noncomm_spread_t)",
        "lookback": 0,
        "required_history": 1,
        "availability_rule": "Uses one stored CFTC report row; report_date is not a publication or first-availability time.",
        "missing_value_policy": "NaN if any component is missing or total noncommercial positions are zero; no filling.",
        "hypothesis_id": "DESCRIPTIVE-COT-NONCOMMERCIAL-SPREAD-COMPOSITION",
        "version": "1.0.0",
        "availability_status": AVAILABILITY_CLASS,
        "predictive_eligible": False,
        "prior_work": "Distinct composition ratio; rejects the previously screened speculative net-position/open-interest crowding ratio.",
    }
]


def feature_definitions() -> list[dict[str, Any]]:
    """Return stable, serializable feature contracts."""
    return [dict(item) for item in FEATURE_DEFINITIONS]


def build_cot_dynamics_features(observations: pd.DataFrame) -> pd.DataFrame:
    """Compute noncommercial spreading as a share of reported noncommercial positions.

    Rows are never carried forward or reordered. Each commodity must be in
    strictly increasing, unique report-date order. The ratio is a descriptive
    composition of aggregate report counts, not participant-level concentration.
    """
    required = {
        "commodity",
        "report_date",
        "noncomm_long",
        "noncomm_short",
        "noncomm_spread",
        "source",
        "ingested_at",
    }
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(
            f"COT observations missing required columns: {sorted(missing)}"
        )
    if not observations.index.is_unique:
        raise ValueError("input index must be unique to preserve row identity")
    if observations["commodity"].isna().any():
        raise ValueError("commodity must be present")
    dates = pd.to_datetime(observations["report_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("report_date must contain valid timestamps")

    groups = observations.groupby(
        "commodity", sort=False, dropna=False
    ).indices.values()
    for positions in groups:
        group_dates = dates.iloc[np.asarray(positions, dtype=int)]
        if group_dates.duplicated().any() or not group_dates.is_monotonic_increasing:
            raise ValueError(
                "report_date must be strictly increasing and unique within each commodity"
            )

    values: dict[str, np.ndarray] = {}
    for column in ("noncomm_long", "noncomm_short", "noncomm_spread"):
        raw = observations[column]
        numeric = pd.to_numeric(raw, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if (raw.notna().to_numpy() & ~np.isfinite(numeric)).any():
            raise ValueError(
                f"{column} must contain finite numeric counts where present"
            )
        if (numeric[np.isfinite(numeric)] < 0).any():
            raise ValueError(f"{column} must be nonnegative where present")
        values[column] = numeric

    components = np.column_stack(
        [values[name] for name in ("noncomm_long", "noncomm_short", "noncomm_spread")]
    )
    valid = np.isfinite(components).all(axis=1)
    total = np.sum(components, axis=1)
    valid &= total > 0
    share = np.full(len(observations), np.nan, dtype=float)
    share[valid] = values["noncomm_spread"][valid] / total[valid]

    return pd.DataFrame(
        {
            "dataset_id": "public.cot_positioning",
            "commodity": observations["commodity"].to_numpy(),
            "report_date": dates.to_numpy(),
            "source": observations["source"].to_numpy(),
            "ingested_at": observations["ingested_at"].to_numpy(),
            "cot_noncommercial_spread_share": share,
            "feature_version": "1.0.0",
            "availability_status": AVAILABILITY_CLASS,
        },
        index=observations.index,
    )
