"""Pure validation and chronological split construction for protocol design."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ChronologicalSplit:
    """Position ranges for one ordered instrument; ranges are half-open."""

    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]
    purged: tuple[int, ...]
    embargoed: tuple[int, ...]
    boundaries: Mapping[str, int]
    target_horizon_rows: int
    embargo_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train": list(self.train),
            "validation": list(self.validation),
            "test": list(self.test),
            "purged": list(self.purged),
            "embargoed": list(self.embargoed),
            "boundaries": dict(self.boundaries),
            "target_horizon_rows": self.target_horizon_rows,
            "embargo_rows": self.embargo_rows,
            "status": "PROTOCOL_BOUNDARIES_ONLY; NO_TARGETS_OR_MODELS_COMPUTED",
        }


def validate_specification(specification: Mapping[str, Any]) -> None:
    """Reject malformed proposals and any claim that evaluation already ran."""
    if specification.get("schema_version") != 1:
        raise ValueError("unsupported benchmark specification schema_version")
    if specification.get("status") != "BENCHMARK_SPECIFIED":
        raise ValueError("specification must remain BENCHMARK_SPECIFIED")
    if specification.get("evaluation_completed") is not False:
        raise ValueError(
            "benchmark specification cannot claim completed predictive evaluation"
        )
    scope = specification.get("scope", {})
    if (
        scope.get("target_generation") != "NOT_PERFORMED"
        or scope.get("model_fitting") != "NOT_PERFORMED"
    ):
        raise ValueError(
            "specification must not claim target generation or model fitting"
        )
    protocols = specification.get("candidate_protocols")
    if not isinstance(protocols, list) or not protocols:
        raise ValueError("at least one candidate protocol is required")
    ids: set[str] = set()
    for protocol in protocols:
        protocol_id = protocol.get("protocol_id")
        if not protocol_id or protocol_id in ids:
            raise ValueError("candidate protocol IDs must be present and unique")
        ids.add(protocol_id)
        horizons = protocol.get("horizons_native_rows")
        if (
            not isinstance(horizons, list)
            or not horizons
            or any(type(row) is not int or row <= 0 for row in horizons)
        ):
            raise ValueError(
                f"protocol {protocol_id} needs positive integer native-row horizons"
            )
        if not protocol.get("target_definition") or not protocol.get(
            "candidate_metrics"
        ):
            raise ValueError(
                f"protocol {protocol_id} needs a target definition and candidate metrics"
            )
        if not protocol.get("naive_baseline") or not protocol.get(
            "statistical_baseline"
        ):
            raise ValueError(
                f"protocol {protocol_id} needs naive and statistical baselines"
            )
    design = specification.get("evaluation_design", {})
    fractions = design.get("split_fractions", {})
    if set(fractions) != {"train", "validation", "test"}:
        raise ValueError("split fractions must define train, validation, and test")
    if (
        any(not isinstance(v, (int, float)) or v <= 0 for v in fractions.values())
        or abs(sum(fractions.values()) - 1) > 1e-9
    ):
        raise ValueError("split fractions must be positive and sum to 1")
    if "training rows only" not in design.get("preprocessing", ""):
        raise ValueError(
            "preprocessing must explicitly fit learned transforms on training rows only"
        )


def make_chronological_split(
    n_observations: int,
    *,
    target_horizon_rows: int,
    embargo_rows: int = 0,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> ChronologicalSplit:
    """Create contiguous ordered splits with horizon purges and embargo gaps.

    Split points are based on raw chronological positions. Up to ``horizon``
    rows immediately before validation and test are purged because their
    forward targets may overlap the next interval. ``embargo_rows`` additional
    positions after each raw boundary are excluded so the total separation at
    each boundary is ``max(target_horizon_rows, embargo_rows)``. The horizon
    portion is purged immediately before the boundary; when embargo is longer,
    the remaining rows are embargoed after it. No randomization occurs.
    Call separately for each instrument and only after sorting its observations.
    """
    if type(n_observations) is not int or n_observations < 1:
        raise ValueError("n_observations must be a positive integer")
    if type(target_horizon_rows) is not int or target_horizon_rows < 1:
        raise ValueError("target_horizon_rows must be a positive integer")
    if type(embargo_rows) is not int or embargo_rows < 0:
        raise ValueError("embargo_rows must be a nonnegative integer")
    if not (
        0 < train_fraction < 1
        and 0 < validation_fraction < 1
        and train_fraction + validation_fraction < 1
    ):
        raise ValueError(
            "train and validation fractions must be positive and leave a test interval"
        )

    train_end = int(n_observations * train_fraction)
    validation_end = int(n_observations * (train_fraction + validation_fraction))
    if (
        train_end <= 0
        or validation_end <= train_end
        or validation_end >= n_observations
    ):
        raise ValueError("fractions produce an empty chronological partition")
    gap = max(target_horizon_rows, embargo_rows)
    post_boundary_embargo = max(0, gap - target_horizon_rows)
    train_stop = max(0, train_end - target_horizon_rows)
    validation_start = min(n_observations, train_end + post_boundary_embargo)
    validation_stop = max(validation_start, validation_end - target_horizon_rows)
    test_start = min(n_observations, validation_end + post_boundary_embargo)
    train = tuple(range(0, train_stop))
    validation = tuple(range(validation_start, validation_stop))
    test = tuple(range(test_start, n_observations))
    used = set(train) | set(validation) | set(test)
    excluded = set(range(n_observations)) - used
    embargoed: set[int] = set()
    if post_boundary_embargo:
        embargoed.update(
            range(train_end, min(n_observations, train_end + post_boundary_embargo))
        )
        embargoed.update(
            range(
                validation_end,
                min(n_observations, validation_end + post_boundary_embargo),
            )
        )
    purged = excluded - embargoed
    # Expose nominal boundaries and effective gap separately for auditability.
    return ChronologicalSplit(
        train=train,
        validation=validation,
        test=test,
        purged=tuple(sorted(purged)),
        embargoed=tuple(sorted(embargoed)),
        boundaries={
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
            "validation_start_effective": validation_start,
            "test_start_effective": test_start,
            "effective_boundary_gap_rows": gap,
        },
        target_horizon_rows=target_horizon_rows,
        embargo_rows=embargo_rows,
    )
