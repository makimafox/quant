"""Tests for fail-closed selection metadata; no predictive scores or fitting."""
import pytest

from research.quant.phase83.agents.selection.feature_groups import (
    build_group_manifest,
    select_development_subset,
)


def test_groups_include_only_eligible_same_snapshot_features():
    rows = [
        {"feature_id":"m1","family":"market","snapshot_id":"787:787:","predictive_eligible":True},
        {"feature_id":"macro1","family":"macro","snapshot_id":"783:783:","predictive_eligible":True},
        {"feature_id":"cot1","family":"cot","snapshot_id":"787:787:","predictive_eligible":False},
    ]
    groups = build_group_manifest(rows, snapshot_id="787:787:")
    assert groups["market_only"]["feature_ids"] == ["m1"]
    assert groups["market_macro"]["feature_ids"] == ["m1"]
    assert groups["no_engineered_features"]["feature_ids"] == []
    assert len(groups["market_only"]["excluded_candidates"]) == 2


def test_development_selection_uses_frozen_metric_and_simpler_tie_break():
    candidates = [
        {"feature_ids":["b","a"], "mean_price_mae":2.0},
        {"feature_ids":["a"], "mean_price_mae":2.0},
        {"feature_ids":["c"], "mean_price_mae":2.1},
    ]
    assert select_development_subset(candidates, partition="DEVELOPMENT_VALIDATION") == ("a",)


def test_outer_evaluation_metrics_cannot_select_features():
    with pytest.raises(ValueError, match="DEVELOPMENT_VALIDATION"):
        select_development_subset([{"feature_ids":["a"],"mean_price_mae":1.0}], partition="OUTER_EVALUATION")


def test_empty_candidate_selection_fails_loudly():
    with pytest.raises(ValueError, match="at least one"):
        select_development_subset([], partition="DEVELOPMENT_VALIDATION")
