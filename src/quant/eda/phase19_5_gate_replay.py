"""Isolated, G1-only replay of Phase 19.3's train-correlation gate.

The replay is protocol-gated and intentionally exports only aggregate fold
summaries. The CLI's default action is a no-database protocol freeze; empirical
execution requires a separate explicit --run invocation.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.eda import phase19_2_feature_evolution as p192
from quant.eda import phase19_3_real_evolution as p193
from quant.eda.phase15_3_fair_cutoff import qlike_row_losses
from quant.models.offline_volatility_training import (
    ALPHAS,
    ELASTIC_L1_RATIOS,
    VARIANCE_FLOOR,
    _pipeline,
    candidate_grid,
)


P193_DIR = Path("reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real")
P192_DIR = Path("reports/figures/2026-11-08_12-59-14_phase19_2_evolution")
P194_DIR = Path("reports/figures/2026-11-08_14-10-51_xauusd_phase19_4_redundancy_audit")
DEFAULT_PROTOCOL = None
HORIZONS = (1, 5, 20)
FAMILIES = ("ridge", "elasticnet")
PARENT_FEATURES = p193.PARENT_FEATURES
G1_SPECS = tuple(row for row in p192.candidate_catalog() if row["generation"] == 1)
G1_IDS = tuple(str(row["feature_id"]) for row in G1_SPECS)
GATE_THRESHOLD = 0.95
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 19_501
OUTER_FAMILY_SIZE = 108


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _canonical_sha(payload: Any) -> str:
    return _sha(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        ).encode()
    )


def _code_fingerprints() -> dict[str, str]:
    files = {
        "phase19_2_feature_evolution.py": Path(p192.__file__),
        "phase19_3_real_evolution.py": Path(p193.__file__),
        "evaluation.py": Path("src/quant/models/evaluation.py"),
        "offline_volatility_training.py": Path(
            "src/quant/models/offline_volatility_training.py"
        ),
        "phase19_4_conditional.py": Path("src/quant/eda/phase19_4_conditional.py"),
        "phase19_4_redundancy.py": Path("src/quant/eda/phase19_4_redundancy.py"),
        "phase19_5_gate_replay.py": Path(__file__),
    }
    return {name: _sha(path.read_bytes()) for name, path in files.items()}


def _new_protocol_path() -> Path:
    stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y-%m-%d_%H-%M-%S")
    parent = Path("reports/figures")
    candidate = parent / f"{stamp}_xauusd_phase19_5_gate_replay" / "protocol.json"
    suffix = 1
    while candidate.parent.exists():
        candidate = (
            parent
            / f"{stamp}_{suffix:02d}_xauusd_phase19_5_gate_replay"
            / "protocol.json"
        )
        suffix += 1
    return candidate


def freeze_protocol(path: Path | None = None) -> dict[str, Any]:
    """Write a separately invoked protocol from frozen P19.3 inputs; no DB access."""
    path = path or _new_protocol_path()
    p192_protocol_path = P192_DIR / "protocol.json"
    p192_ledger_path = P192_DIR / "candidate_generation_ledger.json"
    p193_protocol_path = P193_DIR / "protocol.json"
    p193_ledger_path = P193_DIR / "candidate_generation_ledger.json"
    p193_folds_path = P193_DIR / "fold_selection_and_evolution.json"
    p194_protocol_path = P194_DIR / "protocol.json"
    p194_clarification_path = P194_DIR / "protocol_stage3_clarification.json"
    p194_conditional_path = P194_DIR / "conditional_tests.json"
    p194_pair_table_path = P194_DIR / "gate_pair_attribution.csv"
    p193_protocol = json.loads(p193_protocol_path.read_text(encoding="utf-8"))
    p192_protocol = json.loads(p192_protocol_path.read_text(encoding="utf-8"))
    p194_protocol = json.loads(p194_protocol_path.read_text(encoding="utf-8"))
    p194_conditional = json.loads(p194_conditional_path.read_text(encoding="utf-8"))
    p194_diagnostics_path = P194_DIR / "feature_diagnostics.json"
    p194_diagnostics = json.loads(p194_diagnostics_path.read_text(encoding="utf-8"))
    p193_folds = json.loads(p193_folds_path.read_text(encoding="utf-8"))
    pair_frame = pd.read_csv(p194_pair_table_path)
    snapshot = json.loads((P193_DIR / "data_snapshot.json").read_text(encoding="utf-8"))
    gap_contexts = []
    for context in p194_diagnostics["contexts"]:
        for feature_id in ("downside_gap_sq", "downside_gap_range"):
            pair = next(
                (
                    item
                    for item in context["pairwise_metrics"]
                    if item["left"] == "log_gap" and item["right"] == feature_id
                ),
                None,
            )
            if pair is None:
                raise ValueError(
                    f"saved gap context missing pair metrics for {feature_id}"
                )
            gap_contexts.append(
                {
                    "candidate_id": feature_id,
                    "horizon": context["horizon"],
                    "outer_fold": context["outer_fold"],
                    "inner_fold": context["inner_fold"],
                    "training_pair_n": pair["n_valid"],
                    "candidate_missing": pair["right_missing"],
                    "candidate_unique_count": (
                        1
                        if pair["right_constant"] and pair["right_missing"] == 0
                        else None
                    ),
                    "candidate_constant": pair["right_constant"],
                    "candidate_exactly_equal_log_gap": pair["exact_equal"],
                    "gate_reason_code": pair["pearson_status"],
                }
            )
    if len(gap_contexts) != 36:
        raise ValueError(
            f"expected 36 saved Phase 19.4 gap contexts; got {len(gap_contexts)}"
        )
    gap_failures = []
    for test in p194_conditional["paired_tests"]:
        if test["candidate_id"] in ("downside_gap_sq", "downside_gap_range"):
            for fold_status in test["outer_fold_statuses"]:
                gap_failures.append(
                    {
                        "candidate_id": test["candidate_id"],
                        "horizon": test["horizon"],
                        **fold_status,
                    }
                )
    gate_by_identity = {}
    for (feature_id, horizon, outer_fold), group in pair_frame.groupby(
        ["candidate_id", "horizon", "outer_fold"], sort=True
    ):
        valid = group.loc[
            (group["pearson_status"] == "OK") & group["pearson_r"].notna(), "pearson_r"
        ].abs()
        maximum = None if valid.empty else float(valid.max())
        status = (
            "NOT_COMPARABLE"
            if maximum is None
            else ("COMPARABLE" if maximum < 0.95 else "REDUNDANT")
        )
        gate_by_identity[(str(feature_id), int(horizon), int(outer_fold))] = {
            "status": status,
            "comparable_pair_count": int(len(valid)),
            "undefined_pair_count": int(len(group) - len(valid)),
            "max_abs_train_correlation": maximum,
        }
    preflight_identities = []
    for fold in p193_folds:
        generation_one = next(
            (g for g in fold["generations"] if g["generation"] == 1), None
        )
        if generation_one is None:
            continue
        for result in generation_one["results"]:
            gate = gate_by_identity[
                (str(result["feature_id"]), int(fold["horizon"]), int(fold["fold"]))
            ]
            familywise = result["familywise_upper"]
            both_folds = len(result["fold_deltas"]) == 2 and all(
                part["parent"] < 0 and part["ewma"] < 0
                for part in result["fold_deltas"]
            )
            tests = {
                "coverage_ge_0_95": result["coverage"] >= 0.95,
                "mean_delta_parent_lt_0": result["mean_delta_parent"] < 0,
                "mean_delta_ewma_lt_0": result["mean_delta_ewma"] < 0,
                "familywise_upper_parent_lt_0": familywise["parent"] < 0,
                "familywise_upper_ewma_lt_0": familywise["ewma"] < 0,
                "both_inner_folds_improve_vs_both": both_folds,
            }
            preflight_identities.append(
                {
                    "horizon": int(fold["horizon"]),
                    "outer_fold": int(fold["fold"]),
                    "candidate_id": result["feature_id"],
                    "model_family": result["model_family"],
                    **gate,
                    "saved_inner_gate_criteria": tests,
                    "saved_all_continuation_criteria_pass": gate["status"]
                    == "COMPARABLE"
                    and all(tests.values()),
                }
            )
    comparable_prior = [
        item for item in preflight_identities if item["status"] == "COMPARABLE"
    ]
    prior_criterion_counts = {
        name: sum(
            bool(row["saved_inner_gate_criteria"][name]) for row in comparable_prior
        )
        for name in (
            "coverage_ge_0_95",
            "mean_delta_parent_lt_0",
            "mean_delta_ewma_lt_0",
            "familywise_upper_parent_lt_0",
            "familywise_upper_ewma_lt_0",
            "both_inner_folds_improve_vs_both",
        )
    }
    frozen_inputs = [
        p192_protocol_path,
        p192_ledger_path,
        p193_protocol_path,
        p193_ledger_path,
        p193_folds_path,
        P193_DIR / "data_snapshot.json",
        p194_protocol_path,
        p194_clarification_path,
        p194_conditional_path,
        p194_diagnostics_path,
        p194_pair_table_path,
        P194_DIR / "paired_loss_summary.json",
    ]
    input_fingerprints = {str(file): _sha(file.read_bytes()) for file in frozen_inputs}
    block_rule = (
        "For each fold n, form {h,ceil(n^(1/3)),max(h,ceil(n^(1/3))),min(n,2h)}; "
        "union these requested lengths, cap each union length at the minimum fold n, "
        "sort/deduplicate; within each fold use min(block,n), sample circular moving blocks "
        "with replacement, concatenate/truncate to n; pool fold means weighted by fold row counts."
    )
    protocol = {
        "phase": "19.5",
        "version": "1.0.0",
        "status": "FROZEN_BEFORE_EMPIRICAL_REPLAY",
        "empirical_scoring_performed_at_freeze": False,
        "parent_protocol_sha256": _sha(p193_protocol_path.read_bytes()),
        "phase19_2_protocol_sha256": _sha(p192_protocol_path.read_bytes()),
        "phase19_4_protocol_sha256": _sha(p194_protocol_path.read_bytes()),
        "expected_snapshot_sha256": snapshot["sha256_canonical_rows"],
        "expected_snapshot_rows": snapshot["rows"],
        "source_snapshot": str(P193_DIR / "data_snapshot.json"),
        "input_artifact_fingerprints": input_fingerprints,
        "prior_protocol_metadata": {
            "phase19_2": {
                "status": p192_protocol.get("status"),
                "source_gate": p192_protocol.get("source_gate"),
                "generation_budget": p192_protocol.get("generation_budget"),
            },
            "phase19_3": {
                "status": p193_protocol.get("status"),
                "authorization_record": p193_protocol.get("authorization_record"),
                "pit_limitation": p193_protocol.get("pit_limitation"),
            },
        },
        "authorization": {
            "phase19_3_record": p193_protocol.get("authorization_record"),
            "phase19_4_basis": p194_protocol.get("authorization_basis"),
            "scope": "Owner-provided academic research and model training/evaluation authorization; not independently authenticated vendor documentation.",
        },
        "claims_and_pit": {
            "claims": p194_protocol.get("claims"),
            "historical_pit": "unverified: date-only labels do not authenticate event or availability clocks; not validated and not for trading.",
        },
        "historical_gap_gate_evidence": {
            "source_file": str(p194_conditional_path),
            "source_sha256": _sha(p194_conditional_path.read_bytes()),
            "gap_candidate_inner_contexts": gap_contexts,
            "gap_candidate_outer_failures": gap_failures,
            "p193_outer_fold_geometry": [
                {
                    "horizon": r["horizon"],
                    "outer_fold": r["fold"],
                    "train_rows": r["train_rows"],
                    "evaluation_rows": r["eval_rows"],
                    "purged_rows": r["purged_rows"],
                }
                for r in p193_folds
            ],
            "note": "Saved P19.4 Stage3 association n_train/n_validation values are zero placeholders after residualizer failure; pairwise_metrics above supply the training context finite counts and constant/equality evidence.",
        },
        "saved_p19_3_inner_preflight": {
            "source_pair_table": str(p194_pair_table_path),
            "source_pair_table_sha256": _sha(p194_pair_table_path.read_bytes()),
            "status_counts_across_54": {
                key: sum(row["status"] == key for row in preflight_identities)
                for key in ("COMPARABLE", "REDUNDANT", "NOT_COMPARABLE")
            },
            "comparable_identity_count": len(comparable_prior),
            "criterion_pass_counts_among_comparable": prior_criterion_counts,
            "all_continuation_criteria_pass_count": sum(
                row["saved_all_continuation_criteria_pass"]
                for row in preflight_identities
            ),
            "identities": preflight_identities,
            "interpretation": "Read-only application of repaired gate status to saved Phase 19.3 inner summaries; not a new replay or a substitute for actual replay output.",
        },
        "target_horizons_cutoff_folds": {
            "horizons": list(HORIZONS),
            "cutoff": p193_protocol["cutoff"],
            "outer_folds": 3,
            "inner_folds": 2,
            "purge": "Phase 19.3 create_nested_evaluation over closed label intervals; zero additional embargo",
        },
        "target": {
            "formula": "RV[t,h]=sum((log(C[t+j]/C[t+j-1]))^2 for j=1..h)",
            "horizons": list(HORIZONS),
            "start": "t+1",
            "label_end": "t+h",
            "row_basis": "native daily rows",
        },
        "candidate_scope": {
            "generation": 1,
            "candidate_ids": list(G1_IDS),
            "definitions": [dict(row) for row in G1_SPECS],
            "parent_features": list(PARENT_FEATURES),
            "feature_lineage": "g_t=log(O_t/C[t-1]); b_t=log(C_t/O_t); q_t=log(H_t/L_t); formulas use same-row completed daily OHLC only; no lookback, all inputs <=t",
            "daily_bar_semantics": "source_interval=1d; no authenticated session calendar is available. g_t is an open-to-prior-close interbar discontinuity and is not asserted to be an economically meaningful overnight gap.",
        },
        "generation_scope": {
            "enabled_generations": [1],
            "g2_g3_executed": False,
            "gate_identity_count": 54,
        },
        "families": list(FAMILIES),
        "models": {
            "grid": [
                {"family": family, "alpha": alpha, "l1_ratio": ratio}
                for family, alpha, ratio in candidate_grid()
            ],
            "ridge": "sklearn Ridge with intercept",
            "elasticnet": {"max_iter": 100000, "tol": 1e-8},
            "preprocessing": "SimpleImputer(strategy=median) then StandardScaler then model; each fit learns transforms only from its training rows",
            "forecast_transform": "exp(clip(predicted_log_variance, log(1e-12), 10))",
            "target_log_floor": float(p192.EPSILON),
            "forecast_floor": float(p192.EPSILON),
            "qlike_variance_floor": float(VARIANCE_FLOOR),
            "alpha_tie_order": "lower alpha then lower l1_ratio",
            "family_tie_order": ["ridge", "elasticnet"],
            "candidate_selection_tie_order": "lowest sum of mean deltas vs parent and EWMA, then feature_id",
        },
        "gate": {
            "threshold": GATE_THRESHOLD,
            "comparison": "strict max absolute train-only Pearson < 0.95; >=0.95 is REDUNDANT",
            "pair_comparability": "joint finite n>=3 and each series nonconstant under 8*machine-epsilon scale-relative rule",
            "helper": "quant.eda.phase19_2_feature_evolution.train_only_correlation_gate",
            "aggregation": "maximum across each of 2 inner training folds × 5 parent features",
            "skip_model_fit_when": ["REDUNDANT", "NOT_COMPARABLE"],
        },
        "inner_evaluator": {
            "function": "quant.eda.phase19_2_feature_evolution.evaluate_candidate_inner",
            "criteria": "coverage>=0.95; max abs train correlation<0.95; negative mean QLIKE delta vs parent and EWMA; both 108-familywise upper intervals<0; both comparisons improve in both inner folds",
            "frozen_alpha_grid": list(ALPHAS),
            "frozen_l1_ratio_grid": list(ELASTIC_L1_RATIOS),
        },
        "outer_scoring": "Only an inner-selected G1 candidate is fit/scored on outer validation, with matched parent and EWMA forecasts on exact same origins and targets; aggregate QLIKE deltas only",
        "ewma": {
            "decay": 0.94,
            "formula": "h-scaled EWMA of past squared daily close returns; updated by .94 previous state + .06 new squared return",
        },
        "inner_bootstrap": {
            "replicates": int(p192.BOOTSTRAP_REPLICATES),
            "seed_base": int(p192.BOOTSTRAP_SEED),
            "family_size": int(p192.FAMILYWISE_TESTS),
            "tail_probability_per_side": 0.05 / (2 * p192.FAMILYWISE_TESTS),
            "block_rule": block_rule,
            "seed_rule": "19201 + generation*1000 + sum(ord(feature_id)) + horizon*10 + family_offset; family_offset=1 Ridge, 2 ElasticNet",
        },
        "outer_inference": {
            "method": "paired circular moving-block bootstrap inside disjoint outer folds, pooled by fold row-count weights",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed_rule": "19201 + generation(1)*1000 + sum(ord(feature_id)) + horizon*10 + family_offset; same seed for parent and EWMA comparisons",
            "family_size": OUTER_FAMILY_SIZE,
            "tail_probability_per_side": 0.05 / (2 * OUTER_FAMILY_SIZE),
            "block_rule": block_rule,
            "minimum_valid_outer_folds": 2,
            "scope_note": "Inference is conditional on the outer folds where the inner-only procedure selected that candidate/family; report fold count. No candidate score means no comparison or CI.",
            "when_no_candidate_selected": "no outer candidate comparison or CI exists",
            "p_values": "not computed",
        },
        "no_row_level_exports": True,
        "code_fingerprints": _code_fingerprints(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(".sha256")
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite frozen protocol: {path}")
    payload = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
    sidecar.write_text(f"{_sha(payload.encode())}  {path.name}\n", encoding="utf-8")
    return protocol


def load_frozen_protocol(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError(
            "frozen protocol and SHA256 sidecar are required before data loading"
        )
    raw = path.read_bytes()
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    if _sha(raw) != expected:
        raise ValueError("frozen protocol checksum mismatch")
    protocol = json.loads(raw)
    if protocol.get("status") != "FROZEN_BEFORE_EMPIRICAL_REPLAY":
        raise ValueError("protocol is not frozen for replay")
    if protocol.get("code_fingerprints") != _code_fingerprints():
        raise ValueError("replay source fingerprints differ from frozen protocol")
    if _sha((P193_DIR / "protocol.json").read_bytes()) != protocol.get(
        "parent_protocol_sha256"
    ):
        raise ValueError(
            "Phase 19.3 parent protocol differs from frozen replay protocol"
        )
    for name, expected_sha in protocol.get("input_artifact_fingerprints", {}).items():
        if _sha(Path(name).read_bytes()) != expected_sha:
            raise ValueError(f"frozen input artifact changed: {name}")
    return protocol


def repaired_gate(
    parents: np.ndarray,
    candidate: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    threshold: float = GATE_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate only train correlations, before any candidate model is fitted."""
    x, c = np.asarray(parents, float), np.asarray(candidate, float)
    if x.ndim != 2 or c.shape != (len(x),) or len(folds) != 2:
        raise ValueError(
            "gate inputs require aligned vectors/matrix and exactly two inner folds"
        )
    if np.isinf(x).any() or np.isinf(c).any():
        raise ValueError("gate arrays cannot contain infinities")
    for train, evaluate in folds:
        train = np.asarray(train, int)
        evaluate = np.asarray(evaluate, int)
        if (
            not len(train)
            or not len(evaluate)
            or np.intersect1d(train, evaluate).size
            or np.any(train < 0)
            or np.any(evaluate < 0)
            or np.any(train >= len(c))
            or np.any(evaluate >= len(c))
        ):
            raise ValueError("gate folds must be nonempty, disjoint and in bounds")
    result = p192.train_only_correlation_gate(
        x, c, [(np.asarray(a, int), np.asarray(b, int)) for a, b in folds]
    )
    if float(threshold) != 0.95:
        raise ValueError("the frozen P19.2 gate threshold is exactly 0.95")
    attr = result.get("max_correlation_attribution")
    attribution = (
        None
        if attr is None
        else {
            "inner_fold": int(attr["inner_fold"]),
            "parent_feature": PARENT_FEATURES[int(attr["parent_feature_index"])],
        }
    )
    comparable = int(result["correlation_pairs_checked"])
    undefined = int(result["constant_or_insufficient_correlation_pairs"])
    return {
        "status": result["correlation_gate_status"],
        "threshold": 0.95,
        "max_abs_train_correlation": result["max_abs_train_correlation"],
        "max_correlation_attribution": attribution,
        "comparable_pair_count": comparable,
        "undefined_pair_count": undefined,
        "pair_status_counts": result["correlation_pair_status_counts"],
        "pair_checks_total": int(result["correlation_pairs_total"]),
    }


def _fold_signature(fold: Any) -> tuple[Any, ...]:
    return (
        int(fold.fold),
        tuple(fold.train_indices),
        tuple(fold.evaluation_indices),
        tuple(fold.purged_indices),
        tuple(fold.embargoed_indices),
    )


def validate_prepared_integrity(
    prepared: dict[str, Any], *, execution_mode: str
) -> dict[str, Any]:
    """Validate array shapes, shared row keys, fold indexing, and source recomputation."""
    allowed_modes = {"SYNTHETIC_UNIT", "EMPIRICAL_READ_ONLY_POSTGRESQL"}
    if execution_mode not in allowed_modes:
        raise ValueError(f"execution_mode must be one of {sorted(allowed_modes)}")
    required = {
        "dates",
        "x",
        "candidate_values",
        "target",
        "ewma",
        "eligible",
        "nested",
    }
    if not required.issubset(prepared):
        raise ValueError(
            f"prepared data missing keys: {sorted(required - set(prepared))}"
        )
    dates = pd.DatetimeIndex(
        pd.to_datetime(prepared["dates"], utc=True, errors="raise")
    )
    n = len(dates)
    if (
        n < 1
        or dates.isna().any()
        or not dates.is_monotonic_increasing
        or dates.has_duplicates
    ):
        raise ValueError(
            "prepared origin dates must be nonempty, unique and chronological"
        )
    x = np.asarray(prepared["x"], dtype=float)
    if x.shape != (n, len(PARENT_FEATURES)) or np.isinf(x).any():
        raise ValueError(
            "parent features must have one finite-or-missing row per origin and five columns"
        )
    candidate_values = prepared["candidate_values"]
    if not set(G1_IDS).issubset(candidate_values):
        raise ValueError(
            "prepared candidate arrays are missing one or more G1 features"
        )
    for feature_id, raw in candidate_values.items():
        values = np.asarray(raw, dtype=float)
        if values.shape != (n,) or np.isinf(values).any():
            raise ValueError(
                f"candidate array {feature_id} must align one-to-one with origin dates"
            )
    for mapping in (
        prepared["target"],
        prepared["ewma"],
        prepared["eligible"],
        prepared["nested"],
    ):
        if set(mapping) != set(HORIZONS):
            raise ValueError(
                "target, EWMA, eligible, and nested mappings must cover exactly h=1/5/20"
            )
    for horizon in HORIZONS:
        target = np.asarray(prepared["target"][horizon], dtype=float)
        ewma = np.asarray(prepared["ewma"][horizon], dtype=float)
        ids = np.asarray(prepared["eligible"][horizon], dtype=int)
        nested = prepared["nested"][horizon]
        if target.shape != (n,) or ewma.shape != (n,) or np.isinf(target).any():
            raise ValueError(
                f"h={horizon} target/EWMA arrays must align with origin dates and contain no infinities"
            )
        if (
            ids.ndim != 1
            or not len(ids)
            or np.any(ids < 0)
            or np.any(ids >= n)
            or len(np.unique(ids)) != len(ids)
            or np.any(np.diff(ids) <= 0)
        ):
            raise ValueError(
                f"h={horizon} eligible origin indices must be unique, increasing, and in bounds"
            )
        if (
            not np.isfinite(target[ids]).all()
            or (target[ids] < 0).any()
            or not np.isfinite(ewma[ids]).all()
            or (ewma[ids] <= 0).any()
        ):
            raise ValueError(
                f"h={horizon} eligible targets/EWMA forecasts must be finite and valid"
            )
        if (
            nested.horizon != horizon
            or len(nested.outer_folds) != 3
            or len(nested.inner_folds) != 3
        ):
            raise ValueError(
                f"h={horizon} nested folds do not match the frozen 3x2 design"
            )
        outer_evaluations = []
        for oi, outer in enumerate(nested.outer_folds):
            train = np.asarray(outer.train_indices, dtype=int)
            evaluate = np.asarray(outer.evaluation_indices, dtype=int)
            if (
                not len(train)
                or not len(evaluate)
                or np.any(train < 0)
                or np.any(evaluate < 0)
                or np.any(train >= len(ids))
                or np.any(evaluate >= len(ids))
                or len(np.unique(train)) != len(train)
                or len(np.unique(evaluate)) != len(evaluate)
                or np.intersect1d(train, evaluate).size
                or np.any(np.diff(train) <= 0)
                or np.any(np.diff(evaluate) <= 0)
                or ids[train[-1]] >= ids[evaluate[0]]
            ):
                raise ValueError(
                    f"h={horizon} outer fold {oi + 1} indices are not aligned chronological eligible rows"
                )
            outer_evaluations.extend(evaluate.tolist())
            if (
                not np.isfinite(target[ids[train]]).all()
                or not np.isfinite(target[ids[evaluate]]).all()
            ):
                raise ValueError(
                    f"h={horizon} outer fold {oi + 1} has invalid target rows"
                )
            if len(nested.inner_folds[oi]) != 2:
                raise ValueError(
                    f"h={horizon} outer fold {oi + 1} must contain two inner folds"
                )
            local_inner = p193._local_folds(nested.inner_folds[oi], train)
            for inner_i, (inner_train, inner_eval) in enumerate(local_inner, start=1):
                itr, iev = np.asarray(inner_train, int), np.asarray(inner_eval, int)
                if (
                    not len(itr)
                    or not len(iev)
                    or np.intersect1d(itr, iev).size
                    or np.any(itr < 0)
                    or np.any(iev < 0)
                    or np.any(itr >= len(train))
                    or np.any(iev >= len(train))
                    or np.any(np.diff(itr) <= 0)
                    or np.any(np.diff(iev) <= 0)
                    or itr[-1] >= iev[0]
                ):
                    raise ValueError(
                        f"h={horizon} outer {oi + 1} inner {inner_i} indices do not share ordered eligible rows"
                    )
        if len(np.unique(outer_evaluations)) != len(outer_evaluations):
            raise ValueError(f"h={horizon} outer evaluation origins overlap")

    deep = False
    if "frame" in prepared:
        recomputed = p193.prepare(prepared["frame"].copy())
        for key in ("x", "close", "daily_var"):
            if key not in prepared or not np.array_equal(
                np.asarray(prepared[key]), np.asarray(recomputed[key]), equal_nan=True
            ):
                raise ValueError(
                    f"prepared {key} values/order differ from source-frame recomputation"
                )
        left_dates = pd.DatetimeIndex(pd.to_datetime(prepared["dates"], utc=True))
        right_dates = pd.DatetimeIndex(pd.to_datetime(recomputed["dates"], utc=True))
        if not left_dates.equals(right_dates):
            raise ValueError(
                "prepared origin dates/order differ from source-frame recomputation"
            )
        for key in ("candidate_values", "target", "ewma", "eligible"):
            if set(prepared[key]) != set(recomputed[key]):
                raise ValueError(
                    f"prepared {key} horizon/feature keys differ from source-frame recomputation"
                )
            for subkey in prepared[key]:
                if key == "ewma":
                    valid_ids = np.asarray(prepared["eligible"][subkey], dtype=int)
                    same = np.array_equal(
                        np.asarray(prepared[key][subkey])[valid_ids],
                        np.asarray(recomputed[key][subkey])[valid_ids],
                        equal_nan=True,
                    )
                else:
                    same = np.array_equal(
                        np.asarray(prepared[key][subkey]),
                        np.asarray(recomputed[key][subkey]),
                        equal_nan=True,
                    )
                if not same:
                    raise ValueError(
                        f"prepared {key}[{subkey}] values/order differ from source-frame recomputation"
                    )
        for horizon in HORIZONS:
            left = prepared["nested"][horizon]
            right = recomputed["nested"][horizon]
            if [_fold_signature(f) for f in left.outer_folds] != [
                _fold_signature(f) for f in right.outer_folds
            ] or [
                [_fold_signature(f) for f in group] for group in left.inner_folds
            ] != [[_fold_signature(f) for f in group] for group in right.inner_folds]:
                raise ValueError(
                    f"prepared h={horizon} fold origins differ from source-frame recomputation"
                )
        deep = True
    elif execution_mode == "EMPIRICAL_READ_ONLY_POSTGRESQL":
        raise ValueError(
            "empirical mode requires the source frame for prepared-array integrity recomputation"
        )
    return {
        "status": "VALIDATED",
        "rows": n,
        "deep_source_recomputation": deep,
        "origin_arrays_aligned": True,
        "fold_indices_share_eligible_rows": True,
    }


def _validate_outer_forecast_keys(
    prepared: dict[str, Any], horizon: int, outer: Any, forecast: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(prepared["eligible"][horizon], dtype=int)
    expected_origins = ids[np.asarray(outer.evaluation_indices, dtype=int)]
    origins = np.asarray(forecast.get("origins"), dtype=int)
    actual = np.asarray(forecast.get("actual"), dtype=float)
    expected_actual = np.asarray(prepared["target"][horizon], dtype=float)[
        expected_origins
    ]
    dates = pd.DatetimeIndex(pd.to_datetime(prepared["dates"], utc=True))
    if (
        not np.array_equal(origins, expected_origins)
        or not np.array_equal(actual, expected_actual)
        or np.any(origins + horizon >= len(dates))
        or not (dates[origins + horizon] > dates[origins]).all()
    ):
        raise ValueError(
            "outer forecast origins/targets do not match prepared eligible origin-to-label-end keys"
        )
    return origins, expected_actual


def _outer_forecasts(
    p: dict[str, Any],
    h: int,
    outer_index: int,
    selection: dict[str, Any],
) -> dict[str, Any]:
    ids = np.asarray(p["eligible"][h], int)
    nested = p["nested"][h]
    outer = nested.outer_folds[outer_index]
    train, evaluate = (
        np.asarray(outer.train_indices, int),
        np.asarray(outer.evaluation_indices, int),
    )
    x, y = np.asarray(p["x"], float)[ids], np.asarray(p["target"][h], float)[ids]
    ewma = np.asarray(p["ewma"][h], float)[ids]
    _folds = p193._local_folds(nested.inner_folds[outer_index], train)
    selected_result = selection.get("selected")
    if selected_result is None:
        return {
            "origins": ids[evaluate],
            "actual": y[evaluate],
            "ewma": ewma[evaluate],
            "candidate": None,
        }
    family = str(selected_result["model_family"])
    parent_cfg = selected_result["selected_alpha"]["parent"]
    parent_model = _pipeline(
        family, float(parent_cfg["alpha"]), parent_cfg.get("l1_ratio")
    )
    parent_model.fit(x[train], np.log(np.maximum(y[train], p192.EPSILON)))
    parent_pred = np.exp(
        np.clip(parent_model.predict(x[evaluate]), np.log(p192.EPSILON), 10.0)
    )
    feature_id = str(selected_result["feature_id"])
    candidate = np.asarray(p["candidate_values"][feature_id], float)[ids]
    matrix_train = np.column_stack([x[train], candidate[train]])
    matrix_eval = np.column_stack([x[evaluate], candidate[evaluate]])
    cfg = selected_result["selected_alpha"]["candidate"]
    candidate_pred = p192.fit_selected_outer_model(
        matrix_train, y[train], matrix_eval, family, cfg
    )
    return {
        "origins": ids[evaluate],
        "actual": y[evaluate],
        "parent": parent_pred,
        "ewma": ewma[evaluate],
        "candidate": candidate_pred,
        "candidate_id": feature_id,
        "model_family": family,
    }


def paired_outer_block_bootstrap(
    fold_deltas: list[np.ndarray],
    horizon: int,
    *,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
    family_size: int = OUTER_FAMILY_SIZE,
) -> dict[str, Any]:
    """Conservative familywise percentile interval using P19.2 circular blocks."""
    arrays = [np.asarray(values, dtype=float) for values in fold_deltas]
    if len(arrays) < 1 or any(
        a.ndim != 1 or not len(a) or not np.isfinite(a).all() for a in arrays
    ):
        raise ValueError(
            "outer bootstrap requires at least one nonempty finite fold vector"
        )
    fold_blocks = []
    for values in arrays:
        n = len(values)
        cube = int(np.ceil(n ** (1 / 3)))
        fold_blocks.append(
            sorted(
                {int(horizon), cube, max(int(horizon), cube), min(n, 2 * int(horizon))}
            )
        )
    min_fold_n = min(map(len, arrays))
    union = sorted(
        {max(1, min(block, min_fold_n)) for blocks in fold_blocks for block in blocks}
    )
    distributions = {}
    weights = np.asarray([len(a) for a in arrays], dtype=float)
    rng = np.random.default_rng(seed)
    for block in union:
        fold_means = []
        for fold_i, values in enumerate(arrays):
            n = len(values)
            local_block = min(max(1, int(block)), n)
            number_blocks = int(np.ceil(n / local_block))
            starts = rng.integers(0, n, size=(replicates, number_blocks))
            indices = (starts[..., None] + np.arange(local_block)) % n
            indices = indices.reshape(replicates, -1)[:, :n]
            fold_means.append(values[indices].mean(axis=1))
        distributions[block] = np.average(
            np.vstack(fold_means), axis=0, weights=weights
        )
    longest = max(union)
    tail = 0.05 / (2 * family_size)
    dist = distributions[longest]
    return {
        "status": "OK",
        "observed_mean": float(np.average([a.mean() for a in arrays], weights=weights)),
        "interval": [
            float(np.quantile(dist, tail)),
            float(np.quantile(dist, 1 - tail)),
        ],
        "familywise_level": 0.95,
        "family_size": family_size,
        "tail_probability_per_side": tail,
        "bootstrap_replicates": replicates,
        "seed": seed,
        "fold_n": [int(len(a)) for a in arrays],
        "block_candidates_by_fold": fold_blocks,
        "block_union": union,
        "registered_longest_block": longest,
    }


def run_replay(
    prepared: dict[str, Any],
    protocol: dict[str, Any],
    *,
    evaluator: Callable[..., dict[str, Any]] = p192.evaluate_candidate_inner,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    execution_mode: str = "SYNTHETIC_UNIT",
    source_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    """Run G1 only and return aggregate artifacts; no row-level forecasts."""
    integrity = validate_prepared_integrity(prepared, execution_mode=execution_mode)
    expected_snapshot_sha = protocol.get("expected_snapshot_sha256")
    if (
        execution_mode == "EMPIRICAL_READ_ONLY_POSTGRESQL"
        and source_snapshot_sha256 != expected_snapshot_sha
    ):
        raise ValueError("empirical snapshot SHA does not match the frozen protocol")
    scope = protocol.get("candidate_scope", {})
    folds = protocol.get("target_horizons_cutoff_folds", {})
    gate_spec = protocol.get("gate", {})
    if (
        tuple(scope.get("candidate_ids", ())) != G1_IDS
        or tuple(scope.get("parent_features", ())) != PARENT_FEATURES
        or tuple(protocol.get("families", ())) != FAMILIES
        or tuple(folds.get("horizons", ())) != HORIZONS
        or folds.get("outer_folds") != 3
        or folds.get("inner_folds") != 2
        or gate_spec.get("threshold") != 0.95
        or protocol.get("inner_bootstrap", {}).get("family_size") != 108
        or protocol.get("outer_inference", {}).get("family_size") != 108
    ):
        raise ValueError(
            "replay protocol does not match the fixed Phase 19.5 G1 contract"
        )
    ledger: list[dict[str, Any]] = []
    fold_scores: list[dict[str, Any]] = []
    paired_deltas: dict[tuple[int, str, str], dict[str, list[np.ndarray]]] = {}
    counts = {
        "gate_identities": 0,
        "eligible_model_evaluations": 0,
        "inner_model_fit_calls": 0,
        "outer_model_fit_calls": 0,
        "inner_reference_comparisons": 0,
        "outer_reference_comparisons": 0,
        "outer_origin_keys_hashed": 0,
        "candidate_selected_outer_folds": 0,
        "skipped_by_reason": {},
        "counting_units": {
            "inner_evaluation": "one candidate×family×outer-fold invocation; 2 references×2 inner folds=comparison count 4",
            "inner_model_fit_call": "one sklearn estimator fit; 2 variants×configuration count×2 inner folds",
            "outer_model_fit_call": "one sklearn estimator fit for selected candidate or matched parent",
            "outer_reference_comparison": "one candidate loss vector paired with parent or EWMA on one outer fold",
        },
    }
    for h in HORIZONS:
        ids = np.asarray(prepared["eligible"][h], int)
        nested = prepared["nested"][h]
        xh = np.asarray(prepared["x"], float)[ids]
        yh = np.asarray(prepared["target"][h], float)[ids]
        eh = np.asarray(prepared["ewma"][h], float)[ids]
        candidates = {
            fid: np.asarray(prepared["candidate_values"][fid], float)[ids]
            for fid in G1_IDS
        }
        for oi, outer in enumerate(nested.outer_folds):
            train, _evaluate = (
                np.asarray(outer.train_indices, int),
                np.asarray(outer.evaluation_indices, int),
            )
            folds = p193._local_folds(nested.inner_folds[oi], train)
            evaluable = []
            for fid in G1_IDS:
                gate = repaired_gate(
                    xh[train],
                    candidates[fid][train],
                    [(np.asarray(a), np.asarray(b)) for a, b in folds],
                )
                for family in FAMILIES:
                    identity = {
                        "horizon": h,
                        "outer_fold": int(outer.fold),
                        "candidate_id": fid,
                        "model_family": family,
                    }
                    counts["gate_identities"] += 1
                    reason = (
                        "NO_DEFINED_PARENT_CORRELATION_PAIRS"
                        if gate["status"] == "NOT_COMPARABLE"
                        else (
                            "MAX_ABS_TRAIN_CORRELATION_GE_0.95"
                            if gate["status"] == "REDUNDANT"
                            else "GATE_PASSED"
                        )
                    )
                    if gate["status"] != "COMPARABLE":
                        ledger.append(
                            {
                                **identity,
                                "gate_status": gate["status"],
                                "reason": reason,
                                "status": "SKIPPED_BEFORE_MODEL_FIT",
                                "gate": gate,
                            }
                        )
                        counts["skipped_by_reason"][gate["status"]] = (
                            counts["skipped_by_reason"].get(gate["status"], 0) + 1
                        )
                        continue
                    result = evaluator(
                        xh[train],
                        candidates[fid][train],
                        yh[train],
                        eh[train],
                        folds,
                        generation=1,
                        feature_id=fid,
                        model_family=family,
                        horizon=h,
                        bootstrap_replicates=bootstrap_replicates,
                    )
                    result = dict(result)
                    passed = p192.choose_generation_candidate([result], generation=1)
                    rec = {
                        **identity,
                        "gate_status": gate["status"],
                        "gate": gate,
                        "reason": reason,
                        "status": "INNER_EVALUATED",
                        "inner_criteria_pass": passed["decision"] == "ADVANCE",
                        "inner_result": result,
                    }
                    ledger.append(rec)
                    counts["eligible_model_evaluations"] += 1
                    counts["inner_reference_comparisons"] += 4
                    config_count = (
                        len(ALPHAS)
                        if family == "ridge"
                        else len(ALPHAS) * len(ELASTIC_L1_RATIOS)
                    )
                    counts["inner_model_fit_calls"] += 4 * config_count
                    evaluable.append(result)
            selected = p192.choose_generation_candidate(evaluable, generation=1)
            selection = {
                "selected": selected.get("selected_result"),
                "model_family": (selected.get("selected_result") or {}).get(
                    "model_family", "ridge"
                ),
            }
            if selection["selected"] is not None:
                counts["candidate_selected_outer_folds"] += 1
            forecast = _outer_forecasts(prepared, h, oi, selection)
            origins, matched_actual = _validate_outer_forecast_keys(
                prepared, h, outer, forecast
            )
            if forecast["candidate"] is None:
                counts["skipped_by_reason"]["NO_G1_CANDIDATE_SELECTED"] = (
                    counts["skipped_by_reason"].get("NO_G1_CANDIDATE_SELECTED", 0) + 1
                )
                fold_scores.append(
                    {
                        "horizon": h,
                        "outer_fold": int(outer.fold),
                        "candidate_id": None,
                        "status": "NO_G1_CANDIDATE_SELECTED",
                        "n_matched": 0,
                    }
                )
                continue
            # Exact common origin/target keys are inherent in this shared outer index.
            actual = matched_actual
            candidate_pred = np.asarray(forecast["candidate"], dtype=float)
            parent_pred = np.asarray(forecast["parent"], dtype=float)
            ewma_pred = np.asarray(forecast["ewma"], dtype=float)
            if (
                not len(origins)
                or len(np.unique(origins)) != len(origins)
                or np.any(np.diff(origins) <= 0)
                or any(
                    array.shape != actual.shape
                    for array in (candidate_pred, parent_pred, ewma_pred)
                )
                or not all(
                    np.isfinite(array).all()
                    for array in (actual, candidate_pred, parent_pred, ewma_pred)
                )
                or not all(
                    (array > 0).all()
                    for array in (candidate_pred, parent_pred, ewma_pred)
                )
            ):
                raise ValueError(
                    "outer predictions must have exact ordered common-origin alignment and finite values"
                )
            c_loss = qlike_row_losses(actual, candidate_pred)
            p_loss = qlike_row_losses(actual, parent_pred)
            e_loss = qlike_row_losses(actual, ewma_pred)
            key = (h, forecast["candidate_id"], forecast["model_family"])
            counts["outer_origin_keys_hashed"] += int(len(origins))
            deltas = paired_deltas.setdefault(key, {"parent": [], "ewma": []})
            deltas["parent"].append(c_loss - p_loss)
            deltas["ewma"].append(c_loss - e_loss)
            counts["outer_model_fit_calls"] += 2
            counts["outer_reference_comparisons"] += 2
            fold_scores.append(
                {
                    "horizon": h,
                    "outer_fold": int(outer.fold),
                    "candidate_id": forecast["candidate_id"],
                    "model_family": forecast["model_family"],
                    "status": "PAIRED_DIAGNOSTIC_ONLY_NOT_PREDICTIVE",
                    "n_matched": int(len(c_loss)),
                    "origin_keys_sha256": _canonical_sha(
                        [[int(i), int(i + h)] for i in origins]
                    ),
                    "mean_delta_parent": float(np.mean(c_loss - p_loss)),
                    "mean_delta_ewma": float(np.mean(c_loss - e_loss)),
                    "parent_qlike": float(np.mean(p_loss)),
                    "ewma_qlike": float(np.mean(e_loss)),
                    "candidate_qlike": float(np.mean(c_loss)),
                }
            )
    outer_inference = []
    for h in HORIZONS:
        for fid in G1_IDS:
            for family in FAMILIES:
                key = (h, fid, family)
                deltas = paired_deltas.get(key)
                if not deltas:
                    outer_inference.append(
                        {
                            "horizon": h,
                            "candidate_id": fid,
                            "model_family": family,
                            "status": "NO_OUTER_CANDIDATE_SCORES",
                            "reason": "no eligible G1 candidate selected for outer scoring",
                        }
                    )
                    continue
                per_ref = {}
                for reference in ("parent", "ewma"):
                    arrays = deltas[reference]
                    if len(arrays) < 2:
                        per_ref[reference] = {
                            "status": "INSUFFICIENT_VALID_OUTER_FOLDS",
                            "valid_outer_folds": len(arrays),
                            "interval": None,
                        }
                    else:
                        seed = (
                            int(p192.BOOTSTRAP_SEED)
                            + 1000
                            + sum(map(ord, fid))
                            + h * 10
                            + (1 if family == "ridge" else 2)
                        )
                        per_ref[reference] = paired_outer_block_bootstrap(
                            arrays,
                            h,
                            seed=seed,
                            replicates=bootstrap_replicates,
                            family_size=OUTER_FAMILY_SIZE,
                        )
                outer_inference.append(
                    {
                        "horizon": h,
                        "candidate_id": fid,
                        "model_family": family,
                        "status": "OK"
                        if len(deltas["parent"]) >= 2
                        else "INSUFFICIENT_VALID_OUTER_FOLDS",
                        "valid_outer_folds": len(deltas["parent"]),
                        "references": per_ref,
                    }
                )
    expected = len(HORIZONS) * 3 * len(G1_IDS) * len(FAMILIES)
    if len(ledger) != expected:
        raise AssertionError(
            f"gate ledger has {len(ledger)} identities; expected {expected}"
        )
    if any(row["candidate_id"] not in G1_IDS for row in ledger):
        raise AssertionError("non-G1 candidate entered the gate ledger")
    counts["model_fit_calls"] = (
        counts["inner_model_fit_calls"] + counts["outer_model_fit_calls"]
    )
    decision = (
        "ELIGIBLE_FOR_NEW_FROZEN_EVOLUTION_PROTOCOL"
        if counts["candidate_selected_outer_folds"]
        else "FIX_VALIDATED_G1_REPLAY_NEGATIVE"
    )
    return {
        "phase": "19.5",
        "status": "SYNTHETIC_UNIT_COMPLETE"
        if execution_mode == "SYNTHETIC_UNIT"
        else "EMPIRICAL_REPLAY_COMPLETE",
        "decision": decision,
        "predictive_claim": False,
        "gate_ledger": ledger,
        "outer_fold_scores": fold_scores,
        "outer_inference": outer_inference,
        "counts": counts,
        "row_level_predictions_persisted": False,
        "candidate_forecast_rows_persisted": False,
        "outer_inference_limitation": protocol["outer_inference"],
        "prepared_integrity": integrity,
        "source_snapshot_sha256": source_snapshot_sha256 or expected_snapshot_sha,
        "git_head": _git_head(),
        "gate_ledger_identity_count": len(ledger),
    }


def _new_run_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")
    for suffix in range(1000):
        path = parent / f"run_{stamp}_{suffix:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not allocate a collision-safe run directory")


def _write_aggregate_plots(result: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    statuses = ("COMPARABLE", "REDUNDANT", "NOT_COMPARABLE")
    colors = {
        "COMPARABLE": "#3b8f65",
        "REDUNDANT": "#b44b4b",
        "NOT_COMPARABLE": "#8c8c8c",
    }
    gate = result["gate_ledger"]
    labels = [f"{candidate}\nh={h}" for h in HORIZONS for candidate in G1_IDS]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottoms = np.zeros(len(labels), dtype=float)
    for status in statuses:
        values = []
        for h in HORIZONS:
            for candidate in G1_IDS:
                values.append(
                    sum(
                        row["horizon"] == h
                        and row["candidate_id"] == candidate
                        and row["gate_status"] == status
                        for row in gate
                    )
                )
        ax.bar(
            np.arange(len(labels)),
            values,
            bottom=bottoms,
            color=colors[status],
            label=status,
        )
        bottoms += np.asarray(values, float)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20, ha="right")
    ax.set_ylabel("Gate identities (two model families per fold)")
    ax.set_title("Phase 19.5 repaired G1 gate counts — exploratory")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    gate_path = run_dir / "gate_status_summary.png"
    fig.savefig(gate_path, dpi=160)
    plt.close(fig)

    scored = [row for row in result["outer_inference"] if row["status"] == "OK"]
    if not scored:
        return {
            "gate_status_plot": gate_path.name,
            "qlike_plot": None,
            "qlike_plot_reason": "NO_SELECTED_G1_CANDIDATE_WITH_AT_LEAST_TWO_VALID_OUTER_FOLDS",
        }
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, reference in zip(axes, ("parent", "ewma")):
        entries = []
        for row in scored:
            summary = row["references"][reference]
            entries.append(
                (
                    f"{row['candidate_id']} h={row['horizon']} {row['model_family']}",
                    summary["observed_mean"],
                    summary["interval"],
                )
            )
        xs = np.arange(len(entries))
        means = np.asarray([entry[1] for entry in entries], float)
        ci = np.asarray([entry[2] for entry in entries], float)
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        ax.vlines(xs, ci[:, 0], ci[:, 1], color="#315f83", linewidth=1.3)
        ax.scatter(xs, means, color="#315f83", zorder=3)
        ax.set_ylabel(f"QLIKE Δ vs {reference}")
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(
        np.arange(len(scored)),
        [
            f"{row['candidate_id']} h={row['horizon']} {row['model_family']}"
            for row in scored
        ],
        rotation=35,
        ha="right",
    )
    axes[0].set_title(
        "Phase 19.5 paired outer QLIKE intervals — development only; not predictive"
    )
    fig.tight_layout()
    qlike_path = run_dir / "outer_qlike_intervals.png"
    fig.savefig(qlike_path, dpi=160)
    plt.close(fig)
    return {
        "gate_status_plot": gate_path.name,
        "qlike_plot": qlike_path.name,
        "qlike_plot_reason": None,
    }


def write_artifacts(
    result: dict[str, Any], run_parent: Path, protocol_path: Path
) -> Path:
    run_dir = _new_run_dir(run_parent)
    protocol_bytes = protocol_path.read_bytes()
    plot_status = _write_aggregate_plots(result, run_dir)
    (run_dir / "gate_ledger.json").write_text(
        json.dumps(result["gate_ledger"], indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    (run_dir / "outer_fold_scores.json").write_text(
        json.dumps(
            result["outer_fold_scores"], indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    (run_dir / "outer_inference.json").write_text(
        json.dumps(result["outer_inference"], indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    summary = {
        k: v
        for k, v in result.items()
        if k not in ("gate_ledger", "outer_fold_scores", "outer_inference")
    }
    summary["plots"] = plot_status
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    files = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file():
            files[path.name] = {
                "sha256": _sha(path.read_bytes()),
                "size_bytes": path.stat().st_size,
            }
    manifest = {
        "phase": "19.5",
        "protocol_sha256": _sha(protocol_bytes),
        "git_head": result.get("git_head", _git_head()),
        "source_snapshot_sha256": result.get("source_snapshot_sha256"),
        "code_fingerprints": _code_fingerprints(),
        "raw_observations_persisted": False,
        "row_level_predictions_persisted": False,
        "artifacts": files,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    verify_manifest(run_dir)
    return run_dir


def verify_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    for relative, expected in manifest["artifacts"].items():
        path = run_dir / relative
        if not path.is_file():
            errors.append({"artifact": relative, "reason": "MISSING"})
            continue
        if _sha(path.read_bytes()) != expected["sha256"]:
            errors.append({"artifact": relative, "reason": "SHA256_MISMATCH"})
        if path.stat().st_size != expected["size_bytes"]:
            errors.append({"artifact": relative, "reason": "SIZE_MISMATCH"})
    if errors:
        raise ValueError(f"manifest verification failed: {errors}")
    return {"verified_files": len(manifest["artifacts"]), "errors": errors}


def reproducibility_digest(result: dict[str, Any]) -> str:
    """Stable digest for aggregate gate/score content, excluding run metadata."""
    payload = {k: v for k, v in result.items() if k != "reproducibility"}
    return _canonical_sha(payload)


def run_replay_reproducibly(
    prepared: dict[str, Any],
    protocol: dict[str, Any],
    *,
    evaluator: Callable[..., dict[str, Any]] = p192.evaluate_candidate_inner,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    execution_mode: str = "SYNTHETIC_UNIT",
    source_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    """Repeat deterministic computation on the same in-memory prepared snapshot."""
    first = run_replay(
        prepared,
        protocol,
        evaluator=evaluator,
        bootstrap_replicates=bootstrap_replicates,
        execution_mode=execution_mode,
        source_snapshot_sha256=source_snapshot_sha256,
    )
    second = run_replay(
        prepared,
        protocol,
        evaluator=evaluator,
        bootstrap_replicates=bootstrap_replicates,
        execution_mode=execution_mode,
        source_snapshot_sha256=source_snapshot_sha256,
    )
    first_hash, second_hash = (
        reproducibility_digest(first),
        reproducibility_digest(second),
    )
    if first_hash != second_hash:
        raise RuntimeError("same-snapshot replay was not deterministic")
    first["reproducibility"] = {
        "same_in_memory_snapshot_reused": True,
        "first_result_sha256": first_hash,
        "second_result_sha256": second_hash,
        "identical": True,
    }
    return first


def run_cli(protocol_path: Path, run_parent: Path | None = None) -> Path:
    protocol = load_frozen_protocol(
        protocol_path
    )  # fingerprint/checksum gate precedes data load
    snapshot = json.loads(Path(protocol["source_snapshot"]).read_text(encoding="utf-8"))
    if snapshot["sha256_canonical_rows"] != protocol["expected_snapshot_sha256"]:
        raise ValueError("frozen snapshot metadata SHA differs from replay protocol")
    raw = p193.load_postgres_snapshot()
    frame = p193.validate_snapshot(raw, snapshot)
    prepared = p193.prepare(frame)
    result = run_replay_reproducibly(
        prepared,
        protocol,
        execution_mode="EMPIRICAL_READ_ONLY_POSTGRESQL",
        source_snapshot_sha256=protocol["expected_snapshot_sha256"],
    )
    return write_artifacts(
        result, run_parent or protocol_path.parent / "runs", protocol_path
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--freeze", action="store_true", help="write a new protocol; no database access"
    )
    group.add_argument(
        "--run",
        action="store_true",
        help="verify frozen protocol then execute the replay",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        help="protocol path; required for --run, optional for --freeze",
    )
    parser.add_argument(
        "--run-parent",
        type=Path,
        help="override default protocol-folder runs/ output directory",
    )
    args = parser.parse_args(argv)
    if args.freeze:
        if args.protocol is None:
            path = _new_protocol_path()
            freeze_protocol(path)
            print(path)
        else:
            freeze_protocol(args.protocol)
        return 0
    if args.protocol is None:
        parser.error("--protocol is required for --run")
    run_cli(args.protocol, args.run_parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
