"""Bounded proposal and materialization for VIX stress transmission features.

Definitions are exploratory: dates establish strict-prior label ordering only,
and do not authenticate publication or provider availability times.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .feature_evolution import FeatureEvolution, FeatureSpec
from .features.registry import build_candidate_features


FAMILY = "conditional_volatility_transmission"
HYPOTHESIS = "MS_H_VIX_GOLD_VOL_TRANSMISSION"
RATIONALE = (
    "VIX stress transmission hypothesis: a lagged VIX shock may condition the "
    "relationship between gold's trailing realized volatility and subsequent "
    "forward return or realized volatility. VIX source availability remains assumed."
)


@dataclass(frozen=True)
class MultiSourceFeatureResult:
    """Proposed specs, aligned feature values, catalog, and all attempt records."""

    features: pd.DataFrame
    candidate_specs: tuple[FeatureSpec, ...]
    seed_specs: Mapping[str, FeatureSpec]
    catalog: tuple[Mapping[str, Any], ...]
    attempt_ledger: tuple[Mapping[str, Any], ...]


def _source_spec(
    feature_id: str, source: str, provenance: Mapping[str, str], lag: int
) -> FeatureSpec:
    path, digest = provenance["path"], provenance["sha256"]
    offsets = (
        -(lag + 1),
        -lag,
    )  # source-native return endpoints; chronology remains source-specific
    return FeatureSpec(
        feature_id=feature_id,
        semantic_version="0.1.0",
        name=feature_id,
        formula=f"source_log_return at strict-prior source-native lag {lag}",
        operation="seed",
        feature_type="numeric",
        parameters=(("source_native_lag", lag),),
        parent_ids=(),
        source_columns=("close",),
        units="dimensionless",
        lookback=lag + 1,
        minimum_observations=lag + 2,
        dependency_offsets=offsets,
        lag=lag,
        horizon_applicability=(1, 5, 20),
        fill_policy="preserve missing; no fill",
        known_at_rule="source return observation date strictly before decision date label",
        known_at_status="ASSUMED",
        lineage=(
            f"source={source}",
            f"source_path={path}",
            f"source_sha256={digest}",
            f"source_native_lag={lag}",
            "dependency_offsets_unit=source_native_observations",
            "actual_available_at=UNKNOWN",
            "availability=ASSUMED_AVAILABILITY",
        ),
        rationale="Strict-prior VIX return scenario; provider publication time is unverified.",
        failure_modes=(
            "Source publication and historical availability time are unknown.",
        ),
        pit_status="UNVERIFIED_SOURCE_AVAILABILITY",
        computation_cost_estimate="O(n)",
        evaluation_permission="UNVERIFIED_EXPLORATORY_REAL_ONLY; source availability assumed.",
        generation=0,
        complexity=1,
        research_only=True,
    )


def _gold_vol_spec(provenance: Mapping[str, str]) -> FeatureSpec:
    return FeatureSpec(
        feature_id="realized_volatility_20",
        semantic_version="0.1.0",
        name="realized_volatility_20",
        formula="sqrt(sum(log_return_1^2, trailing 20))",
        operation="seed",
        feature_type="numeric",
        parameters=(("window", 20),),
        parent_ids=(),
        source_columns=("close",),
        units="dimensionless",
        lookback=20,
        minimum_observations=21,
        dependency_offsets=tuple(range(-20, 1)),
        lag=0,
        horizon_applicability=(1, 5, 20),
        fill_policy="preserve NaN warmup; no fill",
        known_at_rule="gold close observations through decision date label",
        known_at_status="ASSUMED",
        lineage=(
            "source=gold",
            f"source_path={provenance['path']}",
            f"source_sha256={provenance['sha256']}",
            "actual_available_at=UNKNOWN",
        ),
        rationale="Trailing 20-return gold realized volatility seed.",
        failure_modes=(
            "Gold bar completion and provider availability time are unverified.",
        ),
        pit_status="UNVERIFIED_SOURCE_AVAILABILITY",
        computation_cost_estimate="O(n)",
        evaluation_permission="UNVERIFIED_EXPLORATORY_REAL_ONLY; source availability assumed.",
        generation=0,
        complexity=1,
        research_only=True,
    )


def build_vix_gold_volatility_interactions(
    gold_bars: pd.DataFrame,
    vix_lag_scenarios: Mapping[int, pd.DataFrame],
    *,
    decision_dates: list[object] | tuple[object, ...],
    source_provenance: Mapping[str, Mapping[str, str]],
    seed: int = 2718,
) -> MultiSourceFeatureResult:
    """Propose and materialize exactly three strict-prior VIX × gold-vol features.

    ``source_provenance`` requires ``gold`` and ``vix`` entries, each containing
    ``path`` and a lowercase/uppercase 64-character SHA-256 digest. Output rows
    follow ``gold_bars.index`` and are keyed by deterministic candidate IDs.
    Missing scenarios are retained as rejected ledger attempts.
    """
    if "close" not in gold_bars:
        raise ValueError("gold_bars must contain close")
    dates = pd.Series(list(decision_dates), dtype="string")
    if len(dates) != len(gold_bars) or dates.isna().any():
        raise ValueError("decision_dates must align one-to-one with gold bars")
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("decision_dates must be unique and strictly increasing")
    provenance: dict[str, dict[str, str]] = {}
    for key in ("gold", "vix"):
        entry = source_provenance.get(key)
        if not isinstance(entry, Mapping) or not entry.get("path"):
            raise ValueError(f"source_provenance requires {key} path and SHA-256")
        digest = entry.get("sha256", "")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{key} SHA-256 must contain 64 hexadecimal characters")
        provenance[key] = {"path": str(entry["path"]), "sha256": digest.lower()}

    seeds: dict[str, FeatureSpec] = {
        f"vix_log_return_lag_{lag}": _source_spec(
            f"vix_log_return_lag_{lag}", "^VIX", provenance["vix"], lag
        )
        for lag in (1, 2, 3)
    }
    gold_vol_spec = _gold_vol_spec(provenance["gold"])
    seeds[gold_vol_spec.feature_id] = gold_vol_spec
    evolution = FeatureEvolution(
        seed=seed,
        horizons=(1, 5, 20),
        max_generations=1,
        max_candidates=3,
        max_interaction_families=1,
        seeds=seeds,
    )
    proposals = []
    candidates = []
    for lag in (1, 2, 3):
        parent_id = f"vix_log_return_lag_{lag}"
        attempt = evolution.compose_interaction(
            generation=1,
            left_parent=parent_id,
            right_parent="realized_volatility_20",
            family=FAMILY,
            rationale=RATIONALE,
        )
        proposals.append(attempt)
        if attempt.specification is None:
            raise RuntimeError(f"proposal unexpectedly rejected: {attempt.reasons}")
        original = evolution.archive[attempt.feature_id]
        enriched = replace(
            original,
            feature_family=FAMILY,
            hypothesis_id=HYPOTHESIS,
            target_applicability=("forward_log_return", "forward_realized_volatility"),
            rationale=RATIONALE,
            lineage=tuple(
                dict.fromkeys(
                    (
                        *original.lineage,
                        *seeds[parent_id].lineage,
                        *gold_vol_spec.lineage,
                    )
                )
            ),
        )
        candidates.append(enriched)

    gold_vol = build_candidate_features(gold_bars)["realized_volatility_20"].astype(
        float
    )
    output = pd.DataFrame(index=gold_bars.index)
    ledger: list[dict[str, Any]] = []
    catalog: list[dict[str, Any]] = [spec.to_dict() for spec in seeds.values()]
    for lag, attempt, spec in zip((1, 2, 3), proposals, candidates):
        catalog.append(spec.to_dict())
        record = attempt.to_dict()
        record["specification"] = spec.to_dict()
        scenario = vix_lag_scenarios.get(lag)
        if scenario is None:
            record.update(status="REJECTED", reasons=["missing_lag_scenario"])
            ledger.append(record)
            continue
        required = {
            "decision_date",
            "source_observation_date",
            "source_log_return",
            "availability_status",
            "actual_known_at",
        }
        if not required.issubset(scenario.columns):
            raise ValueError(f"lag {lag} scenario is missing required columns")
        if scenario["decision_date"].astype(str).tolist() != dates.tolist():
            raise ValueError(f"lag {lag} scenario decision dates do not align")
        observation_dates = pd.to_datetime(
            scenario["source_observation_date"], errors="coerce", utc=True
        )
        decision_stamps = pd.to_datetime(dates, errors="raise", utc=True)
        raw_source_returns = scenario["source_log_return"]
        matched = raw_source_returns.notna()
        if observation_dates[matched].isna().any():
            raise ValueError("matched VIX source observation dates must be valid")
        if (
            observation_dates[matched].to_numpy() >= decision_stamps[matched].to_numpy()
        ).any():
            raise ValueError(
                "VIX source observations must be strictly prior to decisions"
            )
        if (
            not scenario.loc[matched, "availability_status"]
            .eq("ASSUMED_AVAILABILITY")
            .all()
        ):
            raise ValueError("matched VIX values must be marked ASSUMED_AVAILABILITY")
        if not scenario["actual_known_at"].astype(str).eq("UNKNOWN").all():
            raise ValueError("actual VIX available time must remain UNKNOWN")
        source_return = pd.to_numeric(raw_source_returns, errors="coerce").to_numpy(
            dtype=float
        )
        if not np.isfinite(source_return[matched.to_numpy()]).all():
            raise ValueError("matched VIX source returns must be finite numeric values")
        values = source_return * gold_vol.to_numpy(dtype=float)
        values[~np.isfinite(values)] = np.nan
        output[spec.feature_id] = values
        ledger.append(record)
    return MultiSourceFeatureResult(
        features=output,
        candidate_specs=tuple(candidates),
        seed_specs=seeds,
        catalog=tuple(catalog),
        attempt_ledger=tuple(ledger),
    )
