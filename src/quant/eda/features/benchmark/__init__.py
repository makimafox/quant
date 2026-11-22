"""Preparation-only contracts for future chronological quant experiments.

Nothing in this package constructs targets from warehouse observations or fits
models. It records candidate protocols and checks whether evidence gates have
been met before a separate, authorized evaluation is considered.
"""

from .eligibility import EligibilityEvidence, evaluate_eligibility
from .specification import benchmark_specification
from .validation import (
    ChronologicalSplit,
    make_chronological_split,
    validate_specification,
)

__all__ = [
    "ChronologicalSplit",
    "EligibilityEvidence",
    "benchmark_specification",
    "evaluate_eligibility",
    "make_chronological_split",
    "validate_specification",
]
