"""Point-in-time as-of joins for timestamped macro or COT releases."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant.eda.provenance_contract import strict_utc_series


def join_latest_available_release(
    decisions: pd.DataFrame,
    releases: pd.DataFrame,
    *,
    decision_time: str,
    observation_period: str,
    available_at: str,
    vintage_id: str,
    value: str,
    feature_name: str,
) -> pd.DataFrame:
    """Attach the latest observation period and its latest known vintage.

    Releases must contain an explicit timezone-aware ``available_at``. When
    publication and ingestion are separate, provide their effective maximum as
    ``available_at`` or use the general ``pit_asof_join`` API, which accepts
    those clocks separately. For a decision, it keeps only releases available
    by that instant,
    selects the latest vintage per observation period, then chooses the newest
    observation period. This prevents a late revision to an older period from
    replacing a newer period already released. It handles one series per call;
    callers should not combine series with different clocks or identities.

    The result preserves input decision order and adds ``feature_name``,
    ``<feature_name>__observation_period``, ``<feature_name>__vintage_id``,
    ``<feature_name>__available_at``, and ``<feature_name>__pit_status``.
    Missing releases remain null and are marked ``NO_AVAILABLE_RELEASE``;
    a published release with a missing source value is marked
    ``AVAILABLE_VALUE_MISSING``. Multiple source/series identities are refused.
    """
    if not isinstance(feature_name, str) or not feature_name.strip():
        raise ValueError("feature_name must be a non-empty string")
    required_decisions = {decision_time}
    required_releases = {observation_period, available_at, vintage_id, value}
    if not required_decisions <= set(decisions.columns):
        raise ValueError(f"decision table is missing required column: {decision_time}")
    missing = sorted(required_releases - set(releases.columns))
    if missing:
        raise ValueError(f"release table is missing required columns: {missing}")
    output_columns = {
        feature_name, f"{feature_name}__observation_period", f"{feature_name}__vintage_id",
        f"{feature_name}__available_at", f"{feature_name}__pit_status",
    }
    collisions = output_columns & set(decisions.columns)
    if collisions:
        raise ValueError(f"decision table already contains PIT output columns: {sorted(collisions)}")

    decision_clocks = strict_utc_series(decisions[decision_time].reset_index(drop=True), decision_time)
    if decision_clocks.empty or decision_clocks.isna().any():
        raise ValueError("decision times must be nonempty, valid, timezone-aware timestamps")
    for identity_column in ("source_id", "source", "instrument_id", "series_id", "symbol"):
        if identity_column in releases and releases[identity_column].dropna().astype(str).nunique() > 1:
            raise ValueError(f"release table must contain one {identity_column} per join")
    result = decisions.copy()
    if releases.empty:
        result[feature_name] = np.nan
        result[f"{feature_name}__observation_period"] = None
        result[f"{feature_name}__vintage_id"] = None
        result[f"{feature_name}__available_at"] = None
        result[f"{feature_name}__pit_status"] = "NO_AVAILABLE_RELEASE"
        return result
    release_clocks = strict_utc_series(releases[available_at].reset_index(drop=True), available_at)
    if release_clocks.empty or release_clocks.isna().any():
        raise ValueError("release available_at values must be nonempty, valid, timezone-aware timestamps")
    periods = pd.to_datetime(releases[observation_period], errors="coerce", utc=True)
    if periods.isna().any():
        raise ValueError("observation periods must be parseable date or timestamp labels")
    vintage_ids = releases[vintage_id].astype("string")
    if vintage_ids.isna().any() or vintage_ids.str.strip().eq("").any():
        raise ValueError("vintage IDs must be non-empty")
    numeric_values = pd.to_numeric(releases[value], errors="coerce")
    invalid_values = releases[value].notna() & numeric_values.isna()
    if invalid_values.any() or np.isinf(numeric_values.dropna().to_numpy(dtype=float)).any():
        raise ValueError("release values must be numeric or missing, and may not be infinite")
    if pd.DataFrame({"period": periods.tolist(), "available_at": release_clocks.tolist()}).duplicated().any():
        raise ValueError("multiple vintages for one observation period share an available_at timestamp")
    if pd.DataFrame({"period": periods.tolist(), "vintage_id": vintage_ids.tolist()}).duplicated().any():
        raise ValueError("vintage IDs must be unique within each observation period")

    release_rows: list[dict[str, Any]] = []
    for position in range(len(releases)):
        release_rows.append({
            "period": periods.iloc[position], "available_at": release_clocks.iloc[position],
            "vintage_id": str(vintage_ids.iloc[position]), "value": numeric_values.iloc[position],
            "position": position,
        })
    release_rows.sort(key=lambda row: (row["available_at"], row["period"], row["vintage_id"]))
    decision_order = sorted(range(len(decisions)), key=lambda i: (decision_clocks.iloc[i], i))

    latest_by_period: dict[pd.Timestamp, dict[str, Any]] = {}
    cursor = 0
    matched: list[dict[str, Any] | None] = [None] * len(decisions)
    for decision_position in decision_order:
        cutoff = decision_clocks.iloc[decision_position]
        while cursor < len(release_rows) and release_rows[cursor]["available_at"] <= cutoff:
            row = release_rows[cursor]
            latest_by_period[row["period"]] = row
            cursor += 1
        if latest_by_period:
            matched[decision_position] = latest_by_period[max(latest_by_period)]

    result[feature_name] = [np.nan if row is None else row["value"] for row in matched]
    result[f"{feature_name}__observation_period"] = [
        None if row is None else row["period"].date().isoformat() for row in matched
    ]
    result[f"{feature_name}__vintage_id"] = [None if row is None else row["vintage_id"] for row in matched]
    result[f"{feature_name}__available_at"] = [
        None if row is None else row["available_at"].isoformat() for row in matched
    ]
    result[f"{feature_name}__pit_status"] = [
        "NO_AVAILABLE_RELEASE" if row is None else
        "AVAILABLE_VALUE_MISSING" if pd.isna(row["value"]) else "AVAILABLE_AS_OF_DECISION"
        for row in matched
    ]
    return result
