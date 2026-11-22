"""Bounded, deterministic feature proposal and archive machinery.

The module deliberately separates feature *definition* from model scoring.  It
never fits against labels and it cannot certify source availability or PIT
eligibility.  Real-data outputs therefore remain exploratory.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .features.registry import (
    FEATURE_REGISTRY,
    FeatureDefinition,
    build_candidate_features,
)

MAX_GENERATIONS = 3
MAX_NEW_CANDIDATES = 20
MAX_INTERACTION_FAMILIES = 2
MAX_LOOKBACK = 260
MAX_COMPLEXITY = 8
DIVISION_EPSILON = 1e-12


@dataclass(frozen=True)
class FeatureSpec:
    """Immutable contract for one seed or generated feature."""

    feature_id: str
    semantic_version: str
    name: str
    formula: str
    operation: str
    feature_type: str
    parameters: tuple[tuple[str, int | float | str], ...]
    parent_ids: tuple[str, ...]
    source_columns: tuple[str, ...]
    units: str
    lookback: int
    minimum_observations: int
    dependency_offsets: tuple[int, ...]
    lag: int
    horizon_applicability: tuple[int, ...]
    fill_policy: str
    known_at_rule: str
    known_at_status: str
    lineage: tuple[str, ...]
    rationale: str
    failure_modes: tuple[str, ...]
    pit_status: str
    computation_cost_estimate: str
    evaluation_permission: str
    generation: int
    complexity: int
    research_only: bool = True
    hypothesis_id: str = ""
    feature_family: str = ""
    target_applicability: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""
        record = asdict(self)
        record["parameters"] = dict(self.parameters)
        return record


@dataclass(frozen=True)
class CandidateAttempt:
    """Append-only record for accepted and rejected proposals."""

    attempt_id: str
    generation: int
    feature_id: str
    status: str
    reasons: tuple[str, ...]
    operation: str
    parent_ids: tuple[str, ...]
    interaction_family: str | None
    specification: Mapping[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["reasons"] = list(self.reasons)
        record["parent_ids"] = list(self.parent_ids)
        return record


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stable_id(
    seed: int,
    generation: int,
    operation: str,
    parents: tuple[str, ...],
    parameters: Mapping[str, Any],
    family: str | None,
) -> str:
    safe_parameters = {
        key: (
            "NaN"
            if isinstance(value, (int, float))
            and not np.isfinite(value)
            and np.isnan(value)
            else "Infinity"
            if isinstance(value, (int, float)) and not np.isfinite(value) and value > 0
            else "-Infinity"
            if isinstance(value, (int, float)) and not np.isfinite(value)
            else value
        )
        for key, value in parameters.items()
    }
    identity = {
        "seed": int(seed),
        "generation": generation,
        "operation": operation,
        "parents": list(parents),
        "parameters": safe_parameters,
        "family": family,
    }
    digest = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()[:12]
    return f"evo_g{generation}_{operation}_{digest}"


def registry_seed_specs(horizons: Iterable[int] = (1, 5, 20)) -> dict[str, FeatureSpec]:
    """Convert vetted close-only registry entries into explicit seed contracts.

    Entries with no finite dependency offsets or disabled predictive screening
    are excluded.  Registry status is copied as an assumption; no source gate
    is promoted by this conversion.
    """
    allowed_horizons = tuple(sorted({int(h) for h in horizons}))
    seeds: dict[str, FeatureSpec] = {}
    for feature_id, definition in sorted(FEATURE_REGISTRY.items()):
        if (
            not definition.eligible_for_predictive_screening
            or definition.dependency_offsets is None
        ):
            continue
        if definition.required_inputs != ("close",):
            continue
        seeds[feature_id] = _from_registry(definition, allowed_horizons)
    return seeds


def _from_registry(
    definition: FeatureDefinition, horizons: tuple[int, ...]
) -> FeatureSpec:
    offsets = tuple(sorted(set(int(x) for x in (definition.dependency_offsets or ()))))
    return FeatureSpec(
        feature_id=definition.feature_id,
        semantic_version=definition.semantic_version,
        name=definition.feature_id,
        formula=definition.formula,
        operation="seed",
        feature_type="numeric",
        parameters=tuple(),
        parent_ids=tuple(),
        source_columns=tuple(definition.required_inputs),
        units=definition.units,
        lookback=max(0, -min(offsets, default=0)),
        minimum_observations=max(1, -min(offsets, default=0) + 1),
        dependency_offsets=offsets,
        lag=definition.lag_offset,
        horizon_applicability=horizons,
        fill_policy=definition.fill_policy,
        known_at_rule=definition.known_at_rule,
        known_at_status=definition.known_at_status,
        lineage=tuple(definition.lineage),
        rationale="Existing Phase 10 causal close-derived registry seed; source clock remains unauthenticated.",
        failure_modes=tuple(definition.expected_failure_modes),
        pit_status="UNVERIFIED_SOURCE_AVAILABILITY",
        computation_cost_estimate="O(n) per feature build; registry implementation.",
        evaluation_permission="UNVERIFIED_EXPLORATORY_REAL_ONLY; source availability assumed.",
        generation=0,
        complexity=1,
    )


class FeatureEvolution:
    """Deterministic proposal generator with hard budgets and a rejection ledger."""

    def __init__(
        self,
        *,
        seed: int = 2718,
        horizons: Iterable[int] = (1, 5, 20),
        max_generations: int = MAX_GENERATIONS,
        max_candidates: int = MAX_NEW_CANDIDATES,
        max_interaction_families: int = MAX_INTERACTION_FAMILIES,
        seeds: Mapping[str, FeatureSpec] | None = None,
    ):
        if not 1 <= max_generations <= MAX_GENERATIONS:
            raise ValueError(f"max_generations must be in [1, {MAX_GENERATIONS}]")
        if not 1 <= max_candidates <= MAX_NEW_CANDIDATES:
            raise ValueError(f"max_candidates must be in [1, {MAX_NEW_CANDIDATES}]")
        if not 0 <= max_interaction_families <= MAX_INTERACTION_FAMILIES:
            raise ValueError(
                f"max_interaction_families must be in [0, {MAX_INTERACTION_FAMILIES}]"
            )
        self.seed = int(seed)
        self.horizons = tuple(sorted({int(h) for h in horizons}))
        if not self.horizons or any(h <= 0 for h in self.horizons):
            raise ValueError("horizons must contain positive integers")
        self.max_generations = max_generations
        self.max_candidates = max_candidates
        self.max_interaction_families = max_interaction_families
        self.seeds = dict(
            seeds if seeds is not None else registry_seed_specs(self.horizons)
        )
        self.archive: dict[str, FeatureSpec] = dict(self.seeds)
        self.attempts: list[CandidateAttempt] = []
        self._signatures = {self._signature(spec) for spec in self.seeds.values()}
        self._interaction_families: set[str] = set()

    @staticmethod
    def _signature(spec: FeatureSpec) -> str:
        return _canonical(
            {
                "operation": spec.operation,
                "formula": spec.formula,
                "parents": list(spec.parent_ids),
                "parameters": dict(spec.parameters),
                "source_columns": list(spec.source_columns),
                "dependency_offsets": list(spec.dependency_offsets),
            }
        )

    @property
    def candidate_count(self) -> int:
        return len(self.attempts)

    def propose(
        self,
        *,
        generation: int,
        operation: str,
        parent_ids: Iterable[str],
        parameters: Mapping[str, int | float | str] | None = None,
        interaction_family: str | None = None,
        rationale: str = "Pre-registered candidate hypothesis.",
    ) -> CandidateAttempt:
        """Validate and archive a candidate definition, including rejection."""
        if len(self.attempts) >= self.max_candidates:
            raise RuntimeError("candidate definition budget exhausted")
        parents = tuple(parent_ids)
        params = dict(parameters or {})
        feature_id = _stable_id(
            self.seed, generation, operation, parents, params, interaction_family
        )
        reasons = self._validate(
            generation, operation, parents, params, interaction_family
        )
        proposed = None
        if not reasons:
            proposed = self._construct(
                feature_id,
                generation,
                operation,
                parents,
                params,
                interaction_family,
                rationale,
            )
            if self._signature(proposed) in self._signatures:
                reasons.append("duplicate_definition")
        if reasons:
            attempt = CandidateAttempt(
                attempt_id=f"attempt_{len(self.attempts) + 1:03d}_{feature_id}",
                generation=generation,
                feature_id=feature_id,
                status="REJECTED",
                reasons=tuple(dict.fromkeys(reasons)),
                operation=operation,
                parent_ids=parents,
                interaction_family=interaction_family,
                specification=proposed.to_dict() if proposed is not None else None,
            )
        else:
            assert proposed is not None
            self.archive[feature_id] = proposed
            self._signatures.add(self._signature(proposed))
            if interaction_family:
                self._interaction_families.add(interaction_family)
            attempt = CandidateAttempt(
                attempt_id=f"attempt_{len(self.attempts) + 1:03d}_{feature_id}",
                generation=generation,
                feature_id=feature_id,
                status="PROPOSED",
                reasons=tuple(),
                operation=operation,
                parent_ids=parents,
                interaction_family=interaction_family,
                specification=proposed.to_dict(),
            )
        self.attempts.append(attempt)
        return attempt

    def mutate_normalized_momentum(
        self,
        generation: int,
        momentum_horizon: int,
        volatility_window: int,
        rationale: str = "Normalize trailing momentum by trailing volatility.",
        *,
        epsilon: float = DIVISION_EPSILON,
    ) -> CandidateAttempt:
        return self.propose(
            generation=generation,
            operation="normalized_momentum",
            parent_ids=(),
            parameters={
                "momentum_horizon": momentum_horizon,
                "volatility_window": volatility_window,
                "epsilon": epsilon,
            },
            rationale=rationale,
        )

    def mutate_robust_shock(
        self,
        *,
        generation: int,
        return_parent: str = "log_return_1",
        window: int = 20,
        rationale: str = "Scale a trailing return shock with median absolute deviation.",
    ) -> CandidateAttempt:
        return self.propose(
            generation=generation,
            operation="robust_shock",
            parent_ids=(return_parent,),
            parameters={"window": window},
            rationale=rationale,
        )

    def compose_interaction(
        self,
        *,
        generation: int,
        left_parent: str,
        right_parent: str,
        family: str,
        rationale: str,
    ) -> CandidateAttempt:
        return self.propose(
            generation=generation,
            operation="interaction_product",
            parent_ids=(left_parent, right_parent),
            interaction_family=family,
            rationale=rationale,
        )

    def _validate(
        self,
        generation: int,
        operation: str,
        parents: tuple[str, ...],
        params: Mapping[str, Any],
        family: str | None,
    ) -> list[str]:
        reasons: list[str] = []
        if generation < 1 or generation > self.max_generations:
            reasons.append("generation_out_of_budget")
        if operation not in {
            "normalized_momentum",
            "robust_shock",
            "interaction_product",
            "lagged_ohlc_body",
            "lagged_parkinson_volatility",
        }:
            reasons.append("unsupported_operator")
        if operation in {
            "normalized_momentum",
            "lagged_ohlc_body",
            "lagged_parkinson_volatility",
        }:
            if parents:
                reasons.append("source_operator_does_not_accept_feature_parents")
            parent_specs: list[FeatureSpec] = []
        elif not parents or any(parent not in self.archive for parent in parents):
            reasons.append("unknown_parent")
            parent_specs: list[FeatureSpec] = []
        else:
            parent_specs = [self.archive[parent] for parent in parents]
        if any(
            any(offset > 0 for offset in spec.dependency_offsets)
            for spec in parent_specs
        ):
            reasons.append("future_dated_parent_dependency")
        if any(spec.pit_status == "VERIFIED_PIT" for spec in parent_specs):
            # A child cannot inherit a stronger evidence status through lineage.
            pass
        if operation == "normalized_momentum":
            momentum_horizon = params.get("momentum_horizon")
            volatility_window = params.get("volatility_window")
            if (momentum_horizon, volatility_window) not in {
                (5, 20),
                (10, 40),
                (20, 60),
            }:
                reasons.append("unsupported_normalized_momentum_windows")
            epsilon = params.get("epsilon", DIVISION_EPSILON)
            if (
                not isinstance(epsilon, (int, float))
                or not np.isfinite(epsilon)
                or epsilon <= 0
            ):
                reasons.append("requires_positive_epsilon")
        elif operation == "robust_shock":
            window = params.get("window")
            if (
                len(parents) != 1
                or not isinstance(window, int)
                or window < 5
                or window > MAX_LOOKBACK
            ):
                reasons.append("invalid_robust_shock_parameters")
            elif parent_specs and parent_specs[0].units not in {
                "log return",
                "dimensionless",
            }:
                reasons.append("robust_shock_requires_return_or_dimensionless_parent")
            elif parent_specs and parent_specs[0].lookback + window - 1 > MAX_LOOKBACK:
                reasons.append("maximum_lookback_exceeded")
        elif operation == "lagged_ohlc_body":
            if dict(params) != {"lag": 1}:
                reasons.append("lagged_body_requires_lag_one")
        elif operation == "lagged_parkinson_volatility":
            if dict(params) != {"lag": 1, "window": 20}:
                reasons.append("parkinson_requires_lag_one_window_20")
        elif operation == "interaction_product":
            if len(parents) != 2 or not family:
                reasons.append("interaction_requires_two_parents_and_family")
            elif parent_specs and any(
                not self._dimensionless(spec.units) for spec in parent_specs
            ):
                reasons.append("incompatible_interaction_units")
            if (
                family
                and family not in self._interaction_families
                and len(self._interaction_families) >= self.max_interaction_families
            ):
                reasons.append("interaction_family_budget_exhausted")
        for key, value in params.items():
            if isinstance(value, float) and not np.isfinite(value):
                reasons.append(f"non_finite_parameter:{key}")
        if parent_specs and len(parent_specs) + 2 > MAX_COMPLEXITY:
            reasons.append("complexity_limit_exceeded")
        return reasons

    @staticmethod
    def _dimensionless(units: str) -> bool:
        normalized = units.casefold()
        return (
            normalized == "dimensionless"
            or "dimensionless" in normalized
            or "ratio" in normalized
        )

    def _construct(
        self,
        feature_id: str,
        generation: int,
        operation: str,
        parents: tuple[str, ...],
        params: Mapping[str, Any],
        family: str | None,
        rationale: str,
    ) -> FeatureSpec:
        parent_specs = [self.archive[parent] for parent in parents]
        all_offsets = (
            set().union(*(set(parent.dependency_offsets) for parent in parent_specs))
            if parent_specs
            else set()
        )
        lookback = max(0, -min(all_offsets, default=0))
        if operation == "normalized_momentum":
            momentum_horizon = int(params["momentum_horizon"])
            volatility_window = int(params["volatility_window"])
            lookback = max(momentum_horizon, volatility_window)
            all_offsets = set(range(-lookback, 1))
            formula = (
                f"log(close_t / close_t-{momentum_horizon}) / "
                f"sqrt(mean(r_i^2, i=t-{volatility_window - 1}..t)); "
                "r_i=log(close_i/close_i-1)"
            )
            units = "dimensionless"
            source_columns = ("close",)
            lineage = ("close",)
        elif operation == "lagged_ohlc_body":
            all_offsets = {-1}
            lookback = 1
            formula = "log(close[t-1] / open[t-1])"
            units = "log return"
            source_columns = ("open", "close")
            lineage = source_columns
        elif operation == "lagged_parkinson_volatility":
            all_offsets = set(range(-20, 0))
            lookback = 20
            formula = "sqrt(mean(log(high[i]/low[i])**2, i=t-20..t-1)/(4*ln(2)))"
            units = "log return volatility per observation"
            source_columns = ("high", "low")
            lineage = source_columns
        elif operation == "robust_shock":
            window = int(params["window"])
            all_offsets = set(range(-(window + 1), 1))
            lookback = window + 1
            formula = (
                f"(r_t - median(r[t-{window}:t])) / (1.4826 * MAD(r[t-{window}:t]))"
            )
            units = "dimensionless"
            parents = (parents[0],)
            source_columns = tuple(
                sorted(
                    set().union(*(set(spec.source_columns) for spec in parent_specs))
                )
            )
            lineage = tuple(
                dict.fromkeys(
                    [
                        *parents,
                        *(item for spec in parent_specs for item in spec.lineage),
                    ]
                )
            )
        else:
            formula = f"{parents[0]} * {parents[1]}"
            units = "dimensionless"
            source_columns = tuple(
                sorted(
                    set().union(*(set(spec.source_columns) for spec in parent_specs))
                )
            )
            lineage = tuple(
                dict.fromkeys(
                    [
                        *parents,
                        *(item for spec in parent_specs for item in spec.lineage),
                    ]
                )
            )
        if any(offset > 0 for offset in all_offsets):
            raise ValueError("generated feature has a future dependency")
        if lookback > MAX_LOOKBACK:
            raise ValueError("generated feature exceeds maximum lookback")
        param_tuple = tuple(sorted(params.items()))
        name = feature_id
        return FeatureSpec(
            feature_id=feature_id,
            semantic_version="0.1.0",
            name=name,
            formula=formula,
            operation=operation,
            feature_type="numeric",
            parameters=param_tuple,
            parent_ids=parents,
            source_columns=source_columns,
            units=units,
            lookback=lookback,
            minimum_observations=lookback + 1,
            dependency_offsets=tuple(sorted(all_offsets)),
            lag=1
            if operation in {"lagged_ohlc_body", "lagged_parkinson_volatility"}
            else 0,
            horizon_applicability=self.horizons,
            fill_policy="preserve NaN warmup; no fill; invalid divisions are NaN",
            known_at_rule="maximum known_at of every transitive dependency; require <= decision_time",
            known_at_status="ASSUMED",
            lineage=lineage,
            rationale=rationale,
            failure_modes=(
                "Underlying provider bar completion and known_at are unauthenticated.",
                "Near-zero denominators produce NaN; no forward fill is permitted.",
            ),
            pit_status="UNVERIFIED_SOURCE_AVAILABILITY",
            computation_cost_estimate="O(n * lookback) for rolling windows; O(n) normalized momentum.",
            evaluation_permission="UNVERIFIED_EXPLORATORY_REAL_ONLY; source availability assumed.",
            generation=generation,
            complexity=len(parent_specs) + 2,
            hypothesis_id=(
                {
                    "lagged_ohlc_body": "P12_H_RETURN_BODY",
                    "lagged_parkinson_volatility": "P12_H_VOL_RANGE",
                }.get(operation, "")
            ),
            feature_family=(
                "prior_bar_ohlc"
                if operation in {"lagged_ohlc_body", "lagged_parkinson_volatility"}
                else ""
            ),
            target_applicability=(
                {
                    "lagged_ohlc_body": ("forward_log_return",),
                    "lagged_parkinson_volatility": ("forward_realized_volatility",),
                }.get(operation, ())
            ),
        )

    def generation_records(self, generation: int) -> list[dict[str, Any]]:
        return [
            attempt.to_dict()
            for attempt in self.attempts
            if attempt.generation == generation
        ]

    def ledger(self) -> list[dict[str, Any]]:
        """Return all attempts in append order, including every rejection."""
        return [attempt.to_dict() for attempt in self.attempts]


def materialize_candidates(
    bars: pd.DataFrame, candidates: Iterable[FeatureSpec]
) -> pd.DataFrame:
    """Build candidate columns without fitting on labels or filling missing values."""
    base = build_candidate_features(bars)
    output = pd.DataFrame(index=bars.index)
    pending = {spec.feature_id: spec for spec in candidates}
    while pending:
        progressed = False
        for feature_id, spec in list(pending.items()):
            if spec.operation == "seed":
                if feature_id in base:
                    output[feature_id] = base[feature_id]
                    del pending[feature_id]
                    progressed = True
                else:
                    raise ValueError(f"seed feature cannot be built: {feature_id}")
                continue
            if any(offset > 0 for offset in spec.dependency_offsets):
                raise ValueError(f"future dependency is forbidden: {feature_id}")
            if not set(spec.parent_ids).issubset(
                set(base.columns) | set(output.columns)
            ):
                continue

            def parent(key: str) -> pd.Series:
                return output[key] if key in output else base[key]

            if spec.operation == "normalized_momentum":
                momentum_horizon = int(dict(spec.parameters)["momentum_horizon"])
                volatility_window = int(dict(spec.parameters)["volatility_window"])
                epsilon = float(dict(spec.parameters).get("epsilon", DIVISION_EPSILON))
                close = pd.to_numeric(bars["close"], errors="coerce").astype(float)
                returns = np.log(close).diff()
                numerator = np.log(close).diff(momentum_horizon)
                denominator = (
                    returns.pow(2)
                    .rolling(volatility_window, min_periods=volatility_window)
                    .mean()
                    .pow(0.5)
                )
                output[feature_id] = numerator.div(
                    denominator.where(denominator > epsilon)
                )
            elif spec.operation in {"lagged_ohlc_body", "lagged_parkinson_volatility"}:
                from .data_capability import audit_ohlc

                audit = audit_ohlc(bars)
                if any(
                    audit[key]
                    for key in (
                        "missing_or_nonfinite",
                        "nonpositive",
                        "ordering_violations",
                    )
                ):
                    raise ValueError(
                        "OHLC candidate requires complete, positive, coherent bars"
                    )
                if spec.operation == "lagged_ohlc_body":
                    output[feature_id] = np.log(
                        bars["close"].astype(float) / bars["open"].astype(float)
                    ).shift(1)
                else:
                    squared_range = np.log(
                        bars["high"].astype(float) / bars["low"].astype(float)
                    ).pow(2)
                    output[feature_id] = (
                        squared_range.shift(1).rolling(20, min_periods=20).mean()
                        / (4 * np.log(2))
                    ).pow(0.5)
            elif spec.operation == "robust_shock":
                window = int(dict(spec.parameters)["window"])
                returns = parent(spec.parent_ids[0])
                prior_returns = returns.shift(1)
                median = prior_returns.rolling(window, min_periods=window).median()
                mad = prior_returns.rolling(window, min_periods=window).apply(
                    lambda values: float(np.median(np.abs(values - np.median(values)))),
                    raw=True,
                )
                denominator = (1.4826 * mad).where(1.4826 * mad > DIVISION_EPSILON)
                output[feature_id] = (returns - median).div(denominator)
            elif spec.operation == "interaction_product":
                output[feature_id] = parent(spec.parent_ids[0]) * parent(
                    spec.parent_ids[1]
                )
            else:
                raise ValueError(f"unsupported operation: {spec.operation}")
            output[feature_id] = output[feature_id].replace([np.inf, -np.inf], np.nan)
            del pending[feature_id]
            progressed = True
        if not progressed:
            raise ValueError(f"unresolved candidate parents: {sorted(pending)}")
    return output
