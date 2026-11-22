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
        feature_name,
        f"{feature_name}__observation_period",
        f"{feature_name}__vintage_id",
        f"{feature_name}__available_at",
        f"{feature_name}__pit_status",
    }
    collisions = output_columns & set(decisions.columns)
    if collisions:
        raise ValueError(
            f"decision table already contains PIT output columns: {sorted(collisions)}"
        )

    decision_clocks = strict_utc_series(
        decisions[decision_time].reset_index(drop=True), decision_time
    )
    if decision_clocks.empty or decision_clocks.isna().any():
        raise ValueError(
            "decision times must be nonempty, valid, timezone-aware timestamps"
        )
    for identity_column in (
        "source_id",
        "source",
        "instrument_id",
        "series_id",
        "symbol",
    ):
        if (
            identity_column in releases
            and releases[identity_column].dropna().astype(str).nunique() > 1
        ):
            raise ValueError(
                f"release table must contain one {identity_column} per join"
            )
    result = decisions.copy()
    if releases.empty:
        result[feature_name] = np.nan
        result[f"{feature_name}__observation_period"] = None
        result[f"{feature_name}__vintage_id"] = None
        result[f"{feature_name}__available_at"] = None
        result[f"{feature_name}__pit_status"] = "NO_AVAILABLE_RELEASE"
        return result
    release_clocks = strict_utc_series(
        releases[available_at].reset_index(drop=True), available_at
    )
    if release_clocks.empty or release_clocks.isna().any():
        raise ValueError(
            "release available_at values must be nonempty, valid, timezone-aware timestamps"
        )
    periods = pd.to_datetime(releases[observation_period], errors="coerce", utc=True)
    if periods.isna().any():
        raise ValueError(
            "observation periods must be parseable date or timestamp labels"
        )
    vintage_ids = releases[vintage_id].astype("string")
    if vintage_ids.isna().any() or vintage_ids.str.strip().eq("").any():
        raise ValueError("vintage IDs must be non-empty")
    numeric_values = pd.to_numeric(releases[value], errors="coerce")
    invalid_values = releases[value].notna() & numeric_values.isna()
    if (
        invalid_values.any()
        or np.isinf(numeric_values.dropna().to_numpy(dtype=float)).any()
    ):
        raise ValueError(
            "release values must be numeric or missing, and may not be infinite"
        )
    if (
        pd.DataFrame(
            {"period": periods.tolist(), "available_at": release_clocks.tolist()}
        )
        .duplicated()
        .any()
    ):
        raise ValueError(
            "multiple vintages for one observation period share an available_at timestamp"
        )
    if (
        pd.DataFrame({"period": periods.tolist(), "vintage_id": vintage_ids.tolist()})
        .duplicated()
        .any()
    ):
        raise ValueError("vintage IDs must be unique within each observation period")

    release_rows: list[dict[str, Any]] = []
    for position in range(len(releases)):
        release_rows.append(
            {
                "period": periods.iloc[position],
                "available_at": release_clocks.iloc[position],
                "vintage_id": str(vintage_ids.iloc[position]),
                "value": numeric_values.iloc[position],
                "position": position,
            }
        )
    release_rows.sort(
        key=lambda row: (row["available_at"], row["period"], row["vintage_id"])
    )
    decision_order = sorted(
        range(len(decisions)), key=lambda i: (decision_clocks.iloc[i], i)
    )

    latest_by_period: dict[pd.Timestamp, dict[str, Any]] = {}
    cursor = 0
    matched: list[dict[str, Any] | None] = [None] * len(decisions)
    for decision_position in decision_order:
        cutoff = decision_clocks.iloc[decision_position]
        while (
            cursor < len(release_rows)
            and release_rows[cursor]["available_at"] <= cutoff
        ):
            row = release_rows[cursor]
            latest_by_period[row["period"]] = row
            cursor += 1
        if latest_by_period:
            matched[decision_position] = latest_by_period[max(latest_by_period)]

    result[feature_name] = [np.nan if row is None else row["value"] for row in matched]
    result[f"{feature_name}__observation_period"] = [
        None if row is None else row["period"].date().isoformat() for row in matched
    ]
    result[f"{feature_name}__vintage_id"] = [
        None if row is None else row["vintage_id"] for row in matched
    ]
    result[f"{feature_name}__available_at"] = [
        None if row is None else row["available_at"].isoformat() for row in matched
    ]
    result[f"{feature_name}__pit_status"] = [
        "NO_AVAILABLE_RELEASE"
        if row is None
        else "AVAILABLE_VALUE_MISSING"
        if pd.isna(row["value"])
        else "AVAILABLE_AS_OF_DECISION"
        for row in matched
    ]
    return result


def _strict_utc_series(values: pd.Series, field_name: str) -> pd.Series:
    """Parse timestamps only when every populated value explicitly carries a timezone."""
    parsed: list[pd.Timestamp | pd.NaT] = []
    for value in values:
        if pd.isna(value):
            parsed.append(pd.NaT)
            continue
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError(f"{field_name} must contain timezone-aware timestamps")
        parsed.append(timestamp.tz_convert("UTC"))
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns, UTC]")


def pit_asof_join(
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    decision_time_column: str,
    event_time_column: str,
    available_at_column: str,
    key_columns: list[str],
    value_columns: list[str],
    complete_column: str | None = None,
    max_age: str | pd.Timedelta | None = None,
    published_at_column: str | None = None,
    ingested_at_column: str | None = None,
    vintage_id_column: str | None = None,
) -> pd.DataFrame:
    """Attach latest source event/revision provably available by each decision time.

    Revision identity is ``key_columns + event_time_column``; the latest revision
    with every supplied knowledge clock at or before ``decision_time`` is used.
    For retrospective macro/COT data, supply publication, ingestion, and vintage
    columns: effective knowledge time is the maximum of available, published,
    and ingested timestamps. Records with unknown clocks,
    future event times, future availability, or a false/missing completion flag
    are ineligible. Naive timestamps fail closed rather than being assumed UTC.
    """
    required_decisions = [decision_time_column, *key_columns]
    clock_columns = [
        available_at_column,
        *[
            column
            for column in (published_at_column, ingested_at_column)
            if column is not None
        ],
    ]
    required_observations = [
        event_time_column,
        *clock_columns,
        *key_columns,
        *value_columns,
    ]
    if vintage_id_column is not None:
        required_observations.append(vintage_id_column)
    if complete_column:
        required_observations.append(complete_column)
    missing_decisions = [
        column for column in required_decisions if column not in decisions
    ]
    missing_observations = [
        column for column in required_observations if column not in observations
    ]
    if missing_decisions or missing_observations:
        raise ValueError(
            f"missing PIT columns: decisions={missing_decisions}, observations={missing_observations}"
        )
    if len(set(required_observations)) != len(required_observations):
        raise ValueError("PIT observation column names must be distinct")
    missing_flag_columns = [f"pit_value_missing_{column}" for column in value_columns]
    generated_columns = [
        *value_columns,
        *missing_flag_columns,
        "pit_event_time",
        "pit_available_at",
        "pit_known_at",
        "pit_vintage_id",
        "pit_age",
        "pit_status",
    ]
    if len(set(generated_columns)) != len(generated_columns):
        raise ValueError("PIT output column names must be distinct")
    collisions = set(generated_columns) & set(decisions.columns)
    if collisions:
        raise ValueError(
            f"PIT output columns already exist in decisions: {sorted(collisions)}"
        )

    left = decisions.copy().reset_index(drop=True)
    right = observations.copy().reset_index(drop=True)
    left["_pit_decision_utc"] = _strict_utc_series(
        left[decision_time_column], decision_time_column
    )
    right["_pit_event_utc"] = _strict_utc_series(
        right[event_time_column], event_time_column
    )
    parsed_clock_columns = {}
    for column in clock_columns:
        parsed_name = f"_pit_clock_{len(parsed_clock_columns)}_utc"
        right[parsed_name] = _strict_utc_series(right[column], column)
        parsed_clock_columns[column] = parsed_name
    right["_pit_available_utc"] = right[parsed_clock_columns[available_at_column]]
    right["_pit_known_utc"] = right[list(parsed_clock_columns.values())].max(axis=1)
    if complete_column:
        complete = right[complete_column].eq(True).fillna(False)
    else:
        complete = pd.Series(True, index=right.index)
    revision_key = [*key_columns, "_pit_event_utc", "_pit_known_utc"]
    if vintage_id_column is not None:
        vintage_valid = right[vintage_id_column].notna() & right[
            vintage_id_column
        ].astype(str).str.strip().ne("")
    else:
        vintage_valid = pd.Series(True, index=right.index)
    every_clock_known = right[list(parsed_clock_columns.values())].notna().all(axis=1)
    known = right[revision_key].notna().all(axis=1) & every_clock_known & vintage_valid
    if right.loc[known].duplicated(revision_key, keep=False).any():
        raise ValueError(
            "ambiguous duplicate PIT revision keys; resolve source duplicates first"
        )
    age_limit = pd.Timedelta(max_age) if max_age is not None else None
    output = left.copy()
    result_columns = {
        column: []
        for column in [
            *value_columns,
            *missing_flag_columns,
            "pit_event_time",
            "pit_available_at",
            "pit_known_at",
            "pit_vintage_id",
            "pit_age",
            "pit_status",
        ]
    }
    for _, decision in left.iterrows():
        decision_time = decision["_pit_decision_utc"]
        candidates = right.loc[known & complete].copy()
        for key in key_columns:
            candidates = candidates.loc[candidates[key].eq(decision[key])]
        candidates = candidates.loc[
            (candidates["_pit_known_utc"] <= decision_time)
            & (candidates["_pit_event_utc"] <= decision_time)
        ]
        if age_limit is not None:
            candidates = candidates.loc[
                (decision_time - candidates["_pit_event_utc"]) <= age_limit
            ]
        if candidates.empty:
            selected = None
        else:
            # Resolve revisions independently for each event before choosing the newest event.
            candidates = candidates.sort_values(
                ["_pit_event_utc", "_pit_known_utc"], kind="stable"
            )
            candidates = candidates.drop_duplicates(
                [*key_columns, "_pit_event_utc"], keep="last"
            )
            selected = candidates.sort_values(
                ["_pit_event_utc", "_pit_known_utc"], kind="stable"
            ).iloc[-1]
        if selected is None:
            for column in value_columns:
                result_columns[column].append(np.nan)
                result_columns[f"pit_value_missing_{column}"].append(True)
            result_columns["pit_event_time"].append(pd.NaT)
            result_columns["pit_available_at"].append(pd.NaT)
            result_columns["pit_known_at"].append(pd.NaT)
            result_columns["pit_vintage_id"].append(None)
            result_columns["pit_age"].append(pd.NaT)
            result_columns["pit_status"].append("no_eligible_observation")
        else:
            missing_values = []
            for column in value_columns:
                result_columns[column].append(selected[column])
                value_missing = bool(pd.isna(selected[column]))
                result_columns[f"pit_value_missing_{column}"].append(value_missing)
                missing_values.append(value_missing)
            result_columns["pit_event_time"].append(selected["_pit_event_utc"])
            result_columns["pit_available_at"].append(selected["_pit_available_utc"])
            result_columns["pit_known_at"].append(selected["_pit_known_utc"])
            result_columns["pit_vintage_id"].append(
                selected[vintage_id_column] if vintage_id_column else None
            )
            result_columns["pit_age"].append(decision_time - selected["_pit_event_utc"])
            result_columns["pit_status"].append(
                "eligible_with_missing_values"
                if any(missing_values)
                else "eligible_as_of_decision"
            )
    for column, values in result_columns.items():
        output[column] = values
    return output.drop(columns=["_pit_decision_utc"])
