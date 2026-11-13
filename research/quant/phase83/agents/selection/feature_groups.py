"""Fail-closed feature-group and development-selection helpers.

This module does not load observations, construct targets, fit models, or
calculate predictive scores. Actual splitting, preprocessing and fitting stay
in the existing quant.eda.features.benchmark runner.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

GROUPS: dict[str, tuple[str, ...]] = {
    "no_engineered_features": (),
    "market_only": ("market",),
    "market_macro": ("market", "macro"),
    "market_cot": ("market", "cot"),
    "market_cross_asset": ("market", "cross_asset"),
    "market_macro_cot": ("market", "macro", "cot"),
    "full_eligible": ("market", "macro", "cot", "cross_asset"),
    "development_selected": ("market", "macro", "cot", "cross_asset"),
}


def build_group_manifest(
    candidates: Sequence[Mapping[str, object]], *, snapshot_id: str,
) -> dict[str, dict[str, object]]:
    """List only eligibility-approved features matching one exact snapshot."""
    eligible = []
    excluded: list[dict[str, str]] = []
    for row in candidates:
        fid = str(row.get("feature_id", ""))
        family = str(row.get("family", ""))
        if not fid or family not in {"market", "macro", "cot", "cross_asset"}:
            excluded.append({"feature_id": fid or "<missing>", "reason": "invalid_feature_identity_or_family"})
        elif row.get("predictive_eligible") is not True:
            excluded.append({"feature_id": fid, "reason": "predictive_eligibility_not_true"})
        elif str(row.get("snapshot_id")) != snapshot_id:
            excluded.append({"feature_id": fid, "reason": "snapshot_mismatch"})
        else:
            eligible.append((fid, family))

    groups: dict[str, dict[str, object]] = {}
    for group, families in GROUPS.items():
        ids = sorted(fid for fid, family in eligible if family in families)
        if group == "no_engineered_features":
            state = "READY_BASELINE_ONLY"
        elif group == "development_selected":
            state = "READY_FOR_NESTED_DEVELOPMENT_SELECTION" if ids else "NO_ELIGIBLE_FEATURES"
        else:
            state = "READY" if ids else "NO_ELIGIBLE_FEATURES"
        groups[group] = {
            "families": list(families),
            "feature_ids": ids,
            "snapshot_id": snapshot_id,
            "status": state,
            "excluded_candidates": excluded,
        }
    return groups


def select_development_subset(
    candidate_scores: Sequence[Mapping[str, object]], *, partition: str,
) -> tuple[str, ...]:
    """Select by inner development price MAE; reject outer/evaluation metrics."""
    if partition != "DEVELOPMENT_VALIDATION":
        raise ValueError("feature selection may use DEVELOPMENT_VALIDATION metrics only")
    if not candidate_scores:
        raise ValueError("at least one development candidate is required")
    parsed: list[tuple[float, int, tuple[str, ...]]] = []
    for row in candidate_scores:
        mae = row.get("mean_price_mae")
        ids = tuple(sorted(str(x) for x in row.get("feature_ids", ())))
        if not isinstance(mae, (int, float)) or not math.isfinite(float(mae)) or mae < 0:
            raise ValueError("development mean_price_mae must be finite and nonnegative")
        parsed.append((float(mae), len(ids), ids))
    return min(parsed)[2]
