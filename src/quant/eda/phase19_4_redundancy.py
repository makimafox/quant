"""Reconstruct Phase 19.3 G1 correlation failures and run bounded geometry diagnostics.

Empirical geometry uses only the frozen PostgreSQL snapshot and the exact inner
training rows from the Phase 19.3 nested expanding folds. This module does not
fit conditional target models or evaluate forecast losses.
"""

from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quant.eda.phase19_2_feature_evolution import (
    PARENT_FEATURES,
    candidate_catalog,
    build_candidate_features as build_candidate_features,
)
from quant.eda.phase19_3_real_evolution import (
    RUN_DIR as PHASE193_RUN_DIR,
    load_postgres_snapshot,
    validate_snapshot,
    prepare,
)


RUN_DIR = Path("reports/figures/2026-11-08_14-10-51_xauusd_phase19_4_redundancy_audit")
PROTOCOL_PATH = RUN_DIR / "protocol.json"
PROTOCOL_HASH_PATH = RUN_DIR / "protocol.sha256"
P193_HORIZONS = (1, 5, 20)
G1_IDS = tuple(
    str(item["feature_id"]) for item in candidate_catalog() if item["generation"] == 1
)
ALL_FEATURES = (*PARENT_FEATURES, *G1_IDS)
CORRELATION_LIMIT = 0.95
RIDGE_ALPHA = 1.0


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def _fingerprints(protocol: dict[str, Any]) -> dict[str, str]:
    base = protocol["historical_protocol_fingerprints"]
    paths = {
        "evaluation_code_sha256": Path("src/quant/models/evaluation.py"),
        "feature_builder_code_sha256": Path("src/quant/eda/phase15_3_fair_cutoff.py"),
        "phase19_2_code_sha256": Path("src/quant/eda/phase19_2_feature_evolution.py"),
        "phase19_2_protocol_sha256": Path(
            "reports/figures/2026-11-08_12-42-44_phase19_2_evolution/protocol.json"
        ),
        "phase19_3_code_sha256": Path("src/quant/eda/phase19_3_real_evolution.py"),
        "phase19_3_fold_evolution_sha256": PHASE193_RUN_DIR
        / "fold_selection_and_evolution.json",
        "phase19_3_gate_ledger_sha256": PHASE193_RUN_DIR
        / "candidate_generation_ledger.json",
        "phase19_3_protocol_sha256": PHASE193_RUN_DIR / "protocol.json",
    }
    actual = {key: sha256(path.read_bytes()) for key, path in paths.items()}
    mismatch = {
        key: (base.get(key), value)
        for key, value in actual.items()
        if base.get(key) != value
    }
    if mismatch:
        raise ValueError(f"historical protocol/code fingerprints changed: {mismatch}")
    return actual


def _load_frozen_source() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    frozen_hash = PROTOCOL_HASH_PATH.read_text(encoding="utf-8").split()[0]
    if sha256(protocol_bytes) != frozen_hash:
        raise ValueError("Phase 19.4 protocol checksum mismatch")
    protocol = json.loads(protocol_bytes)
    if protocol.get("status") != "FROZEN_BEFORE_PHASE19_4_DIAGNOSTICS":
        raise ValueError("Phase 19.4 diagnostic protocol is not frozen")
    fingerprints = _fingerprints(protocol)
    amendment_path = RUN_DIR / "protocol_amendment.json"
    amendment_hash_path = RUN_DIR / "protocol_amendment.sha256"
    amendment_bytes = amendment_path.read_bytes()
    amendment_hash = amendment_hash_path.read_text(encoding="utf-8").split()[0]
    if sha256(amendment_bytes) != amendment_hash:
        raise ValueError("Phase 19.4 protocol amendment checksum mismatch")
    amendment = json.loads(amendment_bytes)
    if amendment.get("base_protocol_sha256") != frozen_hash:
        raise ValueError(
            "Phase 19.4 amendment does not bind to the frozen base protocol"
        )
    snapshot = json.loads(
        (PHASE193_RUN_DIR / "data_snapshot.json").read_text(encoding="utf-8")
    )
    if (
        sha256((PHASE193_RUN_DIR / "data_snapshot.json").read_bytes())
        != protocol["source"]["prior_snapshot_metadata_sha256"]
    ):
        raise ValueError(
            "Phase 19.3 snapshot metadata differs from Phase 19.4 protocol"
        )
    if snapshot["sha256_canonical_rows"] != protocol["source"]["canonical_rows_sha256"]:
        raise ValueError(
            "Phase 19.3 canonical row hash differs from Phase 19.4 protocol"
        )
    raw = load_postgres_snapshot()
    frame = validate_snapshot(raw, snapshot)
    if len(frame) != protocol["source"]["snapshot_rows"]:
        raise ValueError("PostgreSQL row count differs from frozen Phase 19.4 snapshot")
    return (
        frame,
        protocol,
        {
            "protocol_sha256": frozen_hash,
            "protocol_amendment_sha256": amendment_hash,
            "snapshot_metadata_sha256": protocol["source"][
                "prior_snapshot_metadata_sha256"
            ],
            "canonical_rows_sha256": protocol["source"]["canonical_rows_sha256"],
            "historical_fingerprints": fingerprints,
        },
    )


def _correlation(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(left, float), np.asarray(right, float)
    valid = np.isfinite(a) & np.isfinite(b)
    av, bv = a[valid], b[valid]
    n = int(valid.sum())
    result: dict[str, Any] = {
        "n_valid": n,
        "left_missing": int((~np.isfinite(a)).sum()),
        "right_missing": int((~np.isfinite(b)).sum()),
        "left_constant": bool(n > 0 and np.ptp(av) == 0),
        "right_constant": bool(n > 0 and np.ptp(bv) == 0),
        "exact_equal": bool(n == len(a) == len(b) and np.array_equal(av, bv)),
    }
    if n < 3:
        result.update(
            {
                "pearson_r": None,
                "spearman_rho": None,
                "pearson_status": "INSUFFICIENT_N",
            }
        )
    elif result["left_constant"] or result["right_constant"]:
        result.update(
            {"pearson_r": None, "spearman_rho": None, "pearson_status": "CONSTANT_PAIR"}
        )
    else:
        result.update(
            {
                "pearson_r": float(pearsonr(av, bv).statistic),
                "spearman_rho": float(spearmanr(av, bv).statistic),
                "pearson_status": "OK",
            }
        )
    return result


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    stat = _correlation(a, b)
    return stat["pearson_r"]


def _inner_train_contexts(prepared: dict[str, Any]) -> list[dict[str, Any]]:
    contexts = []
    for horizon in P193_HORIZONS:
        ids = np.asarray(prepared["eligible"][horizon], dtype=int)
        nested = prepared["nested"][horizon]
        for oi, outer in enumerate(nested.outer_folds):
            outer_train = np.asarray(outer.train_indices, dtype=int)
            global_to_local = {
                int(global_id): j for j, global_id in enumerate(outer_train)
            }
            for inner in nested.inner_folds[oi]:
                local = np.asarray(
                    [global_to_local[int(g)] for g in inner.train_indices], dtype=int
                )
                row_ids = ids[outer_train[local]]
                contexts.append(
                    {
                        "horizon": horizon,
                        "outer_fold": int(outer.fold),
                        "inner_fold": int(inner.fold),
                        "row_indices": row_ids,
                        "row_count": int(len(row_ids)),
                        "purged_count": int(len(inner.purged_indices)),
                    }
                )
    return contexts


def _old_gate_reconstruction(
    prepared: dict[str, Any], ledger: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = prepared["candidate_values"]
    parents = prepared["x"]
    parent_ids = tuple(PARENT_FEATURES)
    context_by_id = {}
    # Recreate each inner train set directly from the same nested fold builder.
    for context in _inner_train_contexts(prepared):
        context_by_id[
            (context["horizon"], context["outer_fold"], context["inner_fold"])
        ] = context
    pair_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    ledger_lookup = {}
    for entry in ledger:
        for result in entry["results"]:
            key = (
                int(entry["horizon"]),
                int(entry["outer_fold"]),
                str(result["feature_id"]),
                str(result["model_family"]),
            )
            ledger_lookup[key] = result
    expected_identities = len(P193_HORIZONS) * 3 * len(G1_IDS) * 2
    if len(ledger_lookup) != expected_identities:
        raise ValueError(
            f"Phase 19.3 ledger has {len(ledger_lookup)} unique identities; expected {expected_identities}"
        )
    for horizon in P193_HORIZONS:
        ids = np.asarray(prepared["eligible"][horizon], dtype=int)
        nested = prepared["nested"][horizon]
        _xh = parents[ids]
        _ch = {fid: values[ids] for fid, values in candidates.items()}
        for oi, outer in enumerate(nested.outer_folds):
            _tr = np.asarray(outer.train_indices, dtype=int)
            fold_inner = nested.inner_folds[oi]
            inner_rows = []
            for inner in fold_inner:
                row_ids = context_by_id[(horizon, int(outer.fold), int(inner.fold))][
                    "row_indices"
                ]
                inner_rows.append((int(inner.fold), row_ids))
            for feature_id in G1_IDS:
                per_pair = {}
                for inner_fold, row_ids in inner_rows:
                    # `row_ids` are original PostgreSQL row positions; all feature vectors are aligned to them.
                    for col_i, parent_id in enumerate(parent_ids):
                        stat = _correlation(
                            parents[row_ids, col_i], candidates[feature_id][row_ids]
                        )
                        pair = {
                            "horizon": horizon,
                            "outer_fold": int(outer.fold),
                            "inner_fold": inner_fold,
                            "candidate_id": feature_id,
                            "parent_feature_id": parent_id,
                            "candidate_rows": int(len(row_ids)),
                            "n_valid": stat["n_valid"],
                            "candidate_missing": stat["right_missing"],
                            "parent_missing": stat["left_missing"],
                            "pearson_r": stat["pearson_r"],
                            "abs_pearson_r_for_gate": (
                                1.0
                                if stat["pearson_status"] == "CONSTANT_PAIR"
                                else abs(stat["pearson_r"])
                                if stat["pearson_r"] is not None
                                else None
                            ),
                            "spearman_rho": stat["spearman_rho"],
                            "exact_equal": stat["exact_equal"],
                            "parent_constant": stat["left_constant"],
                            "candidate_constant": stat["right_constant"],
                            "pearson_status": stat["pearson_status"],
                        }
                        pair_rows.append(pair)
                        per_pair[(inner_fold, parent_id)] = pair
                pair_order = [
                    (inner, parent) for inner, _ in inner_rows for parent in parent_ids
                ]
                evaluable = [
                    per_pair[key]
                    for key in pair_order
                    if per_pair[key]["abs_pearson_r_for_gate"] is not None
                ]
                attributed = (
                    max(evaluable, key=lambda row: row["abs_pearson_r_for_gate"])
                    if evaluable
                    else None
                )
                reconstructed = (
                    float(attributed["abs_pearson_r_for_gate"]) if attributed else 1.0
                )
                for family in ("ridge", "elasticnet"):
                    identity = (horizon, int(outer.fold), feature_id, family)
                    original = ledger_lookup.get(identity)
                    if original is None:
                        raise ValueError(
                            f"missing Phase 19.3 ledger identity {identity}"
                        )
                    original_stat = float(original["max_abs_train_correlation"])
                    pass_gate = reconstructed < CORRELATION_LIMIT
                    original_pass = original_stat < CORRELATION_LIMIT
                    matrix_rows.append(
                        {
                            "horizon": horizon,
                            "outer_fold": int(outer.fold),
                            "candidate_id": feature_id,
                            "model_family": family,
                            "n_inner_folds": len(inner_rows),
                            "inner_train_rows": sum(
                                len(rows) for _, rows in inner_rows
                            ),
                            "inner_train_rows_by_fold": json.dumps(
                                {str(fold): len(rows) for fold, rows in inner_rows},
                                sort_keys=True,
                            ),
                            "pairwise_correlation_checks": len(parent_ids)
                            * len(inner_rows),
                            "max_abs_train_correlation_reconstructed": reconstructed,
                            "max_abs_train_correlation_original": original_stat,
                            "max_stat_comparator": attributed["parent_feature_id"]
                            if attributed
                            else None,
                            "max_stat_inner_fold": attributed["inner_fold"]
                            if attributed
                            else None,
                            "max_stat_signed_pearson": attributed["pearson_r"]
                            if attributed
                            else None,
                            "max_stat_spearman": attributed["spearman_rho"]
                            if attributed
                            else None,
                            "max_stat_constant_pair": bool(
                                attributed
                                and attributed["pearson_status"] == "CONSTANT_PAIR"
                            ),
                            "max_stat_exact_equal": bool(
                                attributed and attributed["exact_equal"]
                            ),
                            "attribution_class": _attribution_class(attributed)
                            if attributed
                            else "NO_EVALUABLE_PAIR_DEFAULT",
                            "threshold_strict_lt": CORRELATION_LIMIT,
                            "reconstructed_gate_pass": pass_gate,
                            "original_gate_pass": original_pass,
                            "ledger_max_matches_reconstruction": bool(
                                np.isclose(
                                    original_stat, reconstructed, rtol=0, atol=1e-12
                                )
                            ),
                            "coverage": float(original["coverage"]),
                            "mean_delta_parent": float(original["mean_delta_parent"]),
                            "mean_delta_ewma": float(original["mean_delta_ewma"]),
                            "familywise_upper_parent": float(
                                original["familywise_upper"]["parent"]
                            ),
                            "familywise_upper_ewma": float(
                                original["familywise_upper"]["ewma"]
                            ),
                            "inner_fold_delta_records": len(original["fold_deltas"]),
                        }
                    )
    return pd.DataFrame(matrix_rows), pd.DataFrame(pair_rows)


def _attribution_class(pair: dict[str, Any]) -> str:
    if pair["pearson_status"] == "CONSTANT_PAIR":
        return "CONSTANT_OR_DEGENERATE_PAIR_FALLBACK"
    if pair["pearson_status"] == "INSUFFICIENT_N":
        return "INSUFFICIENT_PAIR_FALLBACK"
    if pair["exact_equal"]:
        return "DIRECT_EXACT_DUPLICATE"
    if pair["pearson_r"] is not None and abs(abs(pair["pearson_r"]) - 1.0) <= 1e-12:
        return "PERFECT_LINEAR_RELATION"
    if (
        pair["spearman_rho"] is not None
        and abs(abs(pair["spearman_rho"]) - 1.0) <= 1e-12
    ):
        return "PERFECT_MONOTONE_TRANSFORM"
    if pair["pearson_r"] is not None and abs(pair["pearson_r"]) >= CORRELATION_LIMIT:
        return "HIGH_LINEAR_REDUNDANCY"
    return "GATE_STATISTIC_MISMATCH_REVIEW"


def _winsorized_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    valid = np.isfinite(a) & np.isfinite(b)
    av, bv = np.asarray(a[valid], float), np.asarray(b[valid], float)
    if len(av) < 3 or np.ptp(av) == 0 or np.ptp(bv) == 0:
        return None
    av = np.clip(av, *np.quantile(av, [0.01, 0.99]))
    bv = np.clip(bv, *np.quantile(bv, [0.01, 0.99]))
    if np.ptp(av) == 0 or np.ptp(bv) == 0:
        return None
    return float(pearsonr(av, bv).statistic)


def _rank_clusters(
    features: dict[str, np.ndarray], feature_ids: tuple[str, ...]
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    edges = []
    adjacency = {name: set() for name in feature_ids}
    complete = np.isfinite(
        np.column_stack([features[name] for name in feature_ids])
    ).all(axis=1)
    for i, left in enumerate(feature_ids):
        for right in feature_ids[i + 1 :]:
            stat = _correlation(features[left][complete], features[right][complete])
            rho = stat["spearman_rho"]
            if rho is not None and abs(rho) >= CORRELATION_LIMIT:
                edges.append(
                    {
                        "left": left,
                        "right": right,
                        "spearman_rho": rho,
                        "complete_case_n": int(complete.sum()),
                        "n_valid": stat["n_valid"],
                    }
                )
                adjacency[left].add(right)
                adjacency[right].add(left)
    groups = []
    unseen = set(feature_ids)
    while unseen:
        first = min(unseen, key=feature_ids.index)
        todo, group = [first], set()
        while todo:
            node = todo.pop()
            if node in group:
                continue
            group.add(node)
            unseen.discard(node)
            todo.extend(adjacency[node] - group)
        if len(group) > 1:
            groups.append([name for name in feature_ids if name in group])
    return groups, edges


def _vif_diagnostics(
    features: dict[str, np.ndarray], feature_ids: tuple[str, ...]
) -> dict[str, Any]:
    frame = pd.DataFrame({name: features[name] for name in feature_ids}).replace(
        [np.inf, -np.inf], np.nan
    )
    complete = frame.dropna()
    n = len(complete)
    if n < 2:
        return {
            "complete_case_n": n,
            "condition_number": None,
            "rank": 0,
            "design_columns": len(feature_ids),
            "singular": True,
            "vif": {},
        }
    values = complete.to_numpy(float)
    means = values.mean(axis=0)
    scales = values.std(axis=0, ddof=0)
    constants = [feature_ids[i] for i, scale in enumerate(scales) if scale == 0]
    if constants:
        return {
            "complete_case_n": n,
            "condition_number": None,
            "rank": None,
            "design_columns": len(feature_ids),
            "singular": True,
            "constant_columns": constants,
            "vif": {name: None for name in feature_ids},
            "reason": "constant complete-case column",
        }
    z = (values - means) / scales
    rank = int(np.linalg.matrix_rank(z))
    condition = float(np.linalg.cond(z))
    singular = rank < z.shape[1]
    if singular:
        vif = {name: None for name in feature_ids}
    else:
        inverse = np.linalg.inv(np.corrcoef(z, rowvar=False))
        vif = {name: float(inverse[i, i]) for i, name in enumerate(feature_ids)}
    return {
        "complete_case_n": n,
        "condition_number": condition,
        "rank": rank,
        "design_columns": len(feature_ids),
        "singular": singular,
        "constant_columns": [],
        "vif": vif,
        "reason": "rank-deficient complete-case standardized design"
        if singular
        else None,
    }


def _residual_fraction(parent: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(candidate)
    y = np.asarray(candidate[valid], float)
    x = np.asarray(parent[valid], float)
    if len(y) < 3 or np.std(y, ddof=0) == 0:
        return {
            "n_valid": len(y),
            "variance_fraction": None,
            "r2": None,
            "status": "INSUFFICIENT_OR_CONSTANT_CANDIDATE",
        }
    response_mean = float(y.mean())
    response_scale = float(y.std(ddof=0))
    y_scaled = (y - response_mean) / response_scale
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA)
    )
    model.fit(x, y_scaled)
    residual = y_scaled - model.predict(x)
    fraction = float(np.var(residual, ddof=0) / np.var(y_scaled, ddof=0))
    return {
        "n_valid": len(y),
        "variance_fraction": fraction,
        "r2": float(1 - fraction),
        "response_mean_fit": response_mean,
        "response_sd_fit": response_scale,
        "status": "OK",
    }


def _stage2(prepared: dict[str, Any], contexts: list[dict[str, Any]]) -> dict[str, Any]:
    parents = prepared["x"]
    values = prepared["candidate_values"]
    parent_ids = tuple(PARENT_FEATURES)
    feature_ids = tuple(ALL_FEATURES)
    feature_arrays = {name: parents[:, i] for i, name in enumerate(parent_ids)}
    feature_arrays.update(values)
    context_results = []
    pair_summaries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    rolling_records = []
    residual_records = []
    window, step = 252, 126
    for context in contexts:
        ids = context["row_indices"]
        local = {name: feature_arrays[name][ids] for name in feature_ids}
        pairs = []
        for i, left in enumerate(feature_ids):
            for right in feature_ids[i + 1 :]:
                stat = _correlation(local[left], local[right])
                winsorized = _winsorized_pearson(local[left], local[right])
                row = {
                    "left": left,
                    "right": right,
                    **stat,
                    "winsorized_pearson_r": winsorized,
                    "winsorization": "clip both variables at their own 1st/99th training quantiles",
                }
                pairs.append(row)
                pair_summaries.setdefault((left, right), []).append(row)
        clusters, edges = _rank_clusters(local, feature_ids)
        vif = _vif_diagnostics(local, feature_ids)
        rank_complete_n = int(
            np.isfinite(np.column_stack([local[name] for name in feature_ids]))
            .all(axis=1)
            .sum()
        )
        for candidate_id in G1_IDS:
            fraction = _residual_fraction(parents[ids], values[candidate_id][ids])
            residual_records.append(
                {
                    "horizon": context["horizon"],
                    "outer_fold": context["outer_fold"],
                    "inner_fold": context["inner_fold"],
                    "candidate_id": candidate_id,
                    "training_rows": len(ids),
                    **fraction,
                }
            )
        if len(ids) < window:
            for candidate_id in G1_IDS:
                rolling_records.append(
                    {
                        "horizon": context["horizon"],
                        "outer_fold": context["outer_fold"],
                        "inner_fold": context["inner_fold"],
                        "candidate_id": candidate_id,
                        "status": "INSUFFICIENT_WINDOW",
                        "training_rows": len(ids),
                        "required_window": window,
                        "step": step,
                    }
                )
        else:
            for start in range(0, len(ids) - window + 1, step):
                wids = ids[start : start + window]
                for candidate_id in G1_IDS:
                    fraction = _residual_fraction(
                        parents[wids], values[candidate_id][wids]
                    )
                    corrs = [
                        _correlation(parents[wids, j], values[candidate_id][wids])[
                            "pearson_r"
                        ]
                        for j in range(len(parent_ids))
                    ]
                    corr_values = [abs(x) for x in corrs if x is not None]
                    rolling_records.append(
                        {
                            "horizon": context["horizon"],
                            "outer_fold": context["outer_fold"],
                            "inner_fold": context["inner_fold"],
                            "candidate_id": candidate_id,
                            "window_start_label": str(
                                prepared["dates"][wids[0]].date()
                            ),
                            "window_end_label": str(prepared["dates"][wids[-1]].date()),
                            "window_start_row": int(wids[0]),
                            "window_end_row": int(wids[-1]),
                            "status": "OK",
                            "training_rows": int(len(wids)),
                            "max_abs_parent_pearson": max(corr_values)
                            if corr_values
                            else None,
                            "residual_variance_fraction": fraction["variance_fraction"],
                        }
                    )
        context_results.append(
            {
                "horizon": context["horizon"],
                "outer_fold": context["outer_fold"],
                "inner_fold": context["inner_fold"],
                "training_rows": len(ids),
                "rank_cluster_complete_case_n": rank_complete_n,
                "pairwise_metrics": pairs,
                "rank_clusters_abs_rho_ge_0_95": clusters,
                "rank_edges": edges,
                "condition_vif": vif,
            }
        )
    pair_aggregate = []
    for (left, right), rows in pair_summaries.items():
        pearsons = [r["pearson_r"] for r in rows if r["pearson_r"] is not None]
        spearmans = [r["spearman_rho"] for r in rows if r["spearman_rho"] is not None]
        pair_aggregate.append(
            {
                "left": left,
                "right": right,
                "contexts": len(rows),
                "pearson_median": float(np.median(pearsons)) if pearsons else None,
                "pearson_min": float(min(pearsons)) if pearsons else None,
                "pearson_max": float(max(pearsons)) if pearsons else None,
                "spearman_median": float(np.median(spearmans)) if spearmans else None,
                "spearman_min": float(min(spearmans)) if spearmans else None,
                "spearman_max": float(max(spearmans)) if spearmans else None,
                "winsorized_pearson_median": float(
                    np.median(
                        [
                            r["winsorized_pearson_r"]
                            for r in rows
                            if r["winsorized_pearson_r"] is not None
                        ]
                    )
                )
                if any(r["winsorized_pearson_r"] is not None for r in rows)
                else None,
                "min_n_valid": min(r["n_valid"] for r in rows),
                "max_n_valid": max(r["n_valid"] for r in rows),
            }
        )
    residual_summary = []
    trigger_passes = 0
    by_candidate = {}
    for candidate_id in G1_IDS:
        groups = []
        passed_horizons = []
        for h in P193_HORIZONS:
            rows = [
                r
                for r in residual_records
                if r["candidate_id"] == candidate_id and r["horizon"] == h
            ]
            eligible_rows = [
                r for r in rows if r["n_valid"] >= 100 and r["status"] == "OK"
            ]
            median = (
                float(np.median([r["variance_fraction"] for r in eligible_rows]))
                if eligible_rows
                else None
            )
            horizon_eligible = len(eligible_rows) >= 3
            group = {
                "horizon": h,
                "all_contexts": len(rows),
                "eligible_contexts_n_ge_100_nonconstant": len(eligible_rows),
                "horizon_eligible_ge_3_of_6": horizon_eligible,
                "median_residual_variance_fraction": median,
                "contexts_n": [r["n_valid"] for r in eligible_rows],
            }
            groups.append(group)
            if horizon_eligible and median is not None and median >= 0.01:
                passed_horizons.append(h)
        candidate_trigger = len(passed_horizons) >= 2
        trigger_passes += int(candidate_trigger)
        by_candidate[candidate_id] = {
            "horizons": groups,
            "passes_trigger": candidate_trigger,
            "trigger_horizons": passed_horizons,
        }
        residual_summary.append(
            {"candidate_id": candidate_id, **by_candidate[candidate_id]}
        )
    trigger = trigger_passes > 0
    return {
        "contexts": context_results,
        "pairwise_aggregate": pair_aggregate,
        "residual_variance_fraction": residual_records,
        "rolling_window_diagnostics": rolling_records,
        "residual_trigger_summary": residual_summary,
        "conditional_stage_triggered": trigger,
        "trigger_reason": (
            "at least one candidate met >=1% median residual-variance fraction in >=2 horizon groups with n>=100 contexts"
            if trigger
            else "no candidate met the frozen residual-information trigger"
        ),
        "conditional_questions": list(G1_IDS) if trigger else [],
        "conditional_tests_run": False,
        "forecast_tests_run": False,
    }


def _write_plots(root: Path, matrix: pd.DataFrame, stage2: dict[str, Any]) -> list[str]:
    plot_dir = root / "plots"
    plot_dir.mkdir(exist_ok=True)
    files = []
    candidates = list(G1_IDS)
    parents = list(PARENT_FEATURES)
    arr = np.full((len(candidates), len(parents)), np.nan)
    defined = np.zeros((len(candidates), len(parents)), dtype=int)
    valid_n_median = np.full((len(candidates), len(parents)), np.nan)
    total_contexts = len(stage2["contexts"])
    for i, candidate in enumerate(candidates):
        for j, parent in enumerate(parents):
            values = []
            sample_counts = []
            for context in stage2["contexts"]:
                pair = next(
                    (
                        p
                        for p in context["pairwise_metrics"]
                        if p["left"] == parent and p["right"] == candidate
                    ),
                    None,
                )
                if pair and pair["pearson_r"] is not None:
                    values.append(float(pair["pearson_r"]))
                    sample_counts.append(int(pair["n_valid"]))
            defined[i, j] = len(values)
            if values:
                arr[i, j] = float(np.median(values))
                valid_n_median[i, j] = float(np.median(sample_counts))
    fig, ax = plt.subplots(figsize=(11, 5))
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#bdbdbd")
    image = ax.imshow(
        np.ma.masked_invalid(arr), vmin=-1, vmax=1, cmap=cmap, aspect="auto"
    )
    ax.set_xticks(range(len(parents)), parents, rotation=30, ha="right")
    ax.set_yticks(range(len(candidates)), candidates)
    ax.set_title(
        f"Training-only exploratory Pearson correlation (median; {total_contexts} contexts)"
    )
    for i in range(len(candidates)):
        for j in range(len(parents)):
            if defined[i, j]:
                label = f"r={arr[i, j]:.2f}\nn≈{valid_n_median[i, j]:.0f}; {defined[i, j]}/{total_contexts} ctx"
                color = "black" if abs(arr[i, j]) < 0.62 else "white"
            else:
                label = f"undefined\n0/{total_contexts}"
                color = "black"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(image, ax=ax, label="Pearson r")
    fig.tight_layout()
    path = plot_dir / "candidate_parent_correlations.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    files.append(str(path.relative_to(root)))
    residual = stage2["residual_variance_fraction"]
    fig, ax = plt.subplots(figsize=(15, 7))
    positions = []
    labels = []
    undefined_counts = []
    for i, candidate in enumerate(candidates):
        for j, h in enumerate(P193_HORIZONS):
            x = i * 4 + j
            rows = [
                r
                for r in residual
                if r["candidate_id"] == candidate and r["horizon"] == h
            ]
            defined_rows = [
                r
                for r in rows
                if r["status"] == "OK" and r["variance_fraction"] is not None
            ]
            eligible_rows = [r for r in defined_rows if r["n_valid"] >= 100]
            positions.append((x, rows))
            short_name = candidate.replace("downside_", "").replace("_", " ")
            labels.append(
                f"{short_name} h{h}\nD {len(defined_rows)}/6 · E {len(eligible_rows)}/6"
            )
            undefined_count = 0
            for k, row in enumerate(
                sorted(rows, key=lambda item: (item["outer_fold"], item["inner_fold"]))
            ):
                jitter = (k - (len(rows) - 1) / 2) * 0.17
                if row["status"] == "OK" and row["variance_fraction"] is not None:
                    eligible = row["n_valid"] >= 100
                    ax.scatter(
                        x + jitter,
                        row["variance_fraction"],
                        s=32,
                        color="#2878b5" if eligible else "#8c8c8c",
                        marker="o" if eligible else "D",
                        label=(
                            "eligible context (n≥100)"
                            if eligible and x == positions[0][0] and k == 0
                            else "defined, n<100"
                            if not eligible and x == positions[0][0] and k == 0
                            else None
                        ),
                        zorder=3,
                    )
                    text_dx = 8 if k % 2 == 0 else -8
                    ax.annotate(
                        f"n={row['n_valid']}",
                        (x + jitter, row["variance_fraction"]),
                        xytext=(text_dx, 7 if k % 3 else -8),
                        textcoords="offset points",
                        ha="left" if text_dx > 0 else "right",
                        fontsize=5,
                    )
                else:
                    undefined_count += 1
            undefined_counts.append(undefined_count)
    for x, _ in positions:
        ax.axvline(x, color="#e5e5e5", linewidth=0.6, zorder=0)
    ax.axhline(0.01, color="red", linestyle="--", label="Frozen 1% trigger")
    ax.set_xticks(
        [x for x, _ in positions], labels, rotation=0, ha="center", fontsize=7
    )
    ax.set_ylabel("Residual variance / candidate variance")
    ax.set_ylim(0, 1.06)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    for (x, _), count in zip(positions, undefined_counts):
        ax.text(
            x,
            -0.16,
            f"Undefined {count}/6",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6,
            color="#666666",
            clip_on=False,
        )
    ax.text(
        0.01,
        0.02,
        "Undefined counts are listed below each group; they are not plotted as negative variance.",
        transform=ax.transAxes,
        fontsize=7,
        color="#555555",
        va="bottom",
    )
    ax.set_title("Training-only exploratory residual variance fraction")
    ax.text(
        0.01,
        0.98,
        "18 nested training contexts per candidate/horizon · D=defined · E=eligible (n≥100) · n labels are finite response rows",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        va="top",
    )
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#2878b5",
            label="eligible context (n≥100)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="#8c8c8c",
            label="defined, n<100",
        ),
        Line2D([0], [0], color="red", linestyle="--", label="Frozen 1% trigger"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    path = plot_dir / "training_residual_variance_fraction.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    files.append(str(path.relative_to(root)))
    return files


def _write_manifest(
    root: Path, protocol: dict[str, Any], fingerprints: dict[str, str]
) -> None:
    manifest_files = [
        p for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"
    ]
    manifest = {
        "phase": "19.4",
        "protocol_version": protocol["version"],
        "protocol_sha256": fingerprints["protocol_sha256"],
        "protocol_amendment_sha256": fingerprints["protocol_amendment_sha256"],
        "implementation_sha256": sha256(Path(__file__).read_bytes()),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_snapshot_sha256": protocol["source"]["canonical_rows_sha256"],
        "raw_observations_persisted": False,
        "artifacts": {
            str(p.relative_to(root)): {
                "sha256": sha256(p.read_bytes()),
                "size_bytes": p.stat().st_size,
            }
            for p in sorted(manifest_files)
        },
    }
    _json(root / "manifest.json", manifest)


def regenerate_saved_plots() -> list[str]:
    """Regenerate diagnostic plots from saved aggregates only; never query PostgreSQL."""
    root = RUN_DIR
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    status_path = root / "stage_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        {
            "status": "STAGE_2_COMPLETE",
            "empirical_diagnostics_started": True,
            "conditional_scores_examined": False,
            "stage3_status": "TRIGGERED_PENDING_CHIEF_REVIEW",
        }
    )
    _json(status_path, status)
    fingerprints = {
        "protocol_sha256": sha256(PROTOCOL_PATH.read_bytes()),
        "protocol_amendment_sha256": sha256(
            (root / "protocol_amendment.json").read_bytes()
        ),
    }
    matrix = pd.read_csv(root / "gate_failure_matrix.csv")
    stage2 = json.loads((root / "feature_diagnostics.json").read_text(encoding="utf-8"))
    plots = _write_plots(root, matrix, stage2)
    _write_manifest(root, protocol, fingerprints)
    return plots


def _reproducibility_artifact_hashes(root: Path) -> dict[str, str]:
    names = (
        "gate_failure_matrix.csv",
        "gate_pair_attribution.csv",
        "feature_diagnostics.json",
        "feature_clusters.json",
        "run_summary.json",
        "stage3_trigger.json",
        "stage_status.json",
        "plots/candidate_parent_correlations.png",
        "plots/training_residual_variance_fraction.png",
    )
    return {name: sha256((root / name).read_bytes()) for name in names}


def verify_saved_vs_recomputed_reproducibility() -> dict[str, Any]:
    """Compare persisted Stage1/2 artifacts with a fresh frozen-snapshot rerun."""
    root = RUN_DIR
    first = _reproducibility_artifact_hashes(root)
    first_summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    protocol_sha = sha256(PROTOCOL_PATH.read_bytes())
    amendment_sha = sha256((root / "protocol_amendment.json").read_bytes())
    second_summary = (
        run()
    )  # read-only repeatable-read PostgreSQL source; hash-validated in run()
    second = _reproducibility_artifact_hashes(root)
    identical = first == second
    result = {
        "status": "IDENTICAL" if identical else "MISMATCH",
        "protocol_sha256": protocol_sha,
        "protocol_amendment_sha256": amendment_sha,
        "canonical_source_snapshot_sha256": first_summary["canonical_rows_sha256"],
        "rerun_source_snapshot_sha256": second_summary["canonical_rows_sha256"],
        "same_source_snapshot": first_summary["canonical_rows_sha256"]
        == second_summary["canonical_rows_sha256"],
        "randomness": "none in Stage 1/2 geometry or residual diagnostics",
        "raw_rows_persisted": False,
        "conditional_scores_examined": False,
        "first_run_sha256": first,
        "second_run_sha256": second,
        "all_stage1_stage2_artifacts_identical": identical,
    }
    _json(root / "reproducibility_check.json", result)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    _write_manifest(
        root,
        protocol,
        {"protocol_sha256": protocol_sha, "protocol_amendment_sha256": amendment_sha},
    )
    return result


def run() -> dict[str, Any]:
    root = RUN_DIR
    frame, protocol, fingerprints = _load_frozen_source()
    # Guard that only the exact original fold-generation path is used.
    prepared = prepare(frame)
    contexts = _inner_train_contexts(prepared)
    ledger = json.loads(
        (PHASE193_RUN_DIR / "candidate_generation_ledger.json").read_text(
            encoding="utf-8"
        )
    )
    matrix, pairs = _old_gate_reconstruction(prepared, ledger)
    if len(matrix) != 54 or len(pairs) != 270:
        raise ValueError(
            f"unexpected reconstructed gate geometry: {len(matrix)} evaluations, {len(pairs)} pairs"
        )
    if not matrix.ledger_max_matches_reconstruction.all():
        raise ValueError(
            "independent gate statistic reconstruction does not match Phase 19.3 ledger"
        )
    matrix.to_csv(
        root / "gate_failure_matrix.csv",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )
    pairs.to_csv(
        root / "gate_pair_attribution.csv",
        index=False,
        float_format="%.17g",
        lineterminator="\n",
    )
    stage2 = _stage2(prepared, contexts)
    _json(root / "feature_diagnostics.json", stage2)
    clusters = {
        "threshold": "abs(Spearman rho) >= 0.95",
        "scope": "each exact inner-training context only",
        "contexts": [
            {
                k: v
                for k, v in context.items()
                if k
                in (
                    "horizon",
                    "outer_fold",
                    "inner_fold",
                    "training_rows",
                    "rank_cluster_complete_case_n",
                    "rank_clusters_abs_rho_ge_0_95",
                    "rank_edges",
                )
            }
            for context in stage2["contexts"]
        ],
        "aggregate_pairwise": stage2["pairwise_aggregate"],
    }
    _json(root / "feature_clusters.json", clusters)
    plots = _write_plots(root, matrix, stage2)
    reconstructed = matrix.max_abs_train_correlation_reconstructed.to_numpy(float)
    gate_breakdowns = {}
    for dimension in ("candidate_id", "horizon", "outer_fold"):
        grouped = matrix.groupby(dimension, sort=True)
        gate_breakdowns[dimension] = {
            str(key): {
                "identities": int(len(group)),
                "correlation_gate_passes": int(group.reconstructed_gate_pass.sum()),
                "all_original_maxima_match": bool(
                    group.ledger_max_matches_reconstruction.all()
                ),
                "constant_fallback_attributions": int(
                    group.max_stat_constant_pair.sum()
                ),
            }
            for key, group in grouped
        }
    summary = {
        "decision": "CONDITIONAL_INFORMATION_DIAGNOSTICS_REQUIRED"
        if stage2["conditional_stage_triggered"]
        else "STOP_REDUNDANT_FEATURE_FAMILY",
        "status": "STAGE_2_COMPLETE",
        "classification": "UNVERIFIED_EXPLORATORY_REAL",
        "claims": "NOT VALIDATED / NOT FOR TRADING",
        "source": "existing PostgreSQL warehouse only; read-only snapshot",
        "canonical_rows_sha256": protocol["source"]["canonical_rows_sha256"],
        "protocol_sha256": fingerprints["protocol_sha256"],
        "rows_loaded": len(frame),
        "raw_rows_persisted": False,
        "gate_identities_reconstructed": len(matrix),
        "gate_pair_attributions": len(pairs),
        "unique_g1_candidates": len(G1_IDS),
        "model_families": ["ridge", "elasticnet"],
        "horizons": list(P193_HORIZONS),
        "outer_folds": 3,
        "inner_train_contexts": len(contexts),
        "original_gate_records_all_matched": bool(
            matrix.ledger_max_matches_reconstruction.all()
        ),
        "reconstructed_corr_min": float(np.min(reconstructed)),
        "reconstructed_corr_median": float(np.median(reconstructed)),
        "reconstructed_corr_max": float(np.max(reconstructed)),
        "correlation_gate_passes": int(matrix.reconstructed_gate_pass.sum()),
        "gate_breakdowns": gate_breakdowns,
        "conditional_stage_triggered": stage2["conditional_stage_triggered"],
        "conditional_tests_run": False,
        "forecast_tests_run": False,
        "plots": plots,
    }
    _json(
        root / "stage3_trigger.json",
        {
            "triggered": stage2["conditional_stage_triggered"],
            "reason": stage2["trigger_reason"],
            "per_candidate": stage2["residual_trigger_summary"],
            "conditional_tests_run": False,
            "forecast_tests_run": False,
        },
    )
    _json(root / "run_summary.json", summary)
    _write_manifest(root, protocol, fingerprints)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="regenerate plots from saved aggregate diagnostics; do not query PostgreSQL",
    )
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="compare saved Stage1/2 artifacts to one same-snapshot read-only recomputation",
    )
    args = parser.parse_args()
    if args.plots_only and args.reproduce:
        parser.error("--plots-only and --reproduce are mutually exclusive")
    if args.reproduce:
        print(json.dumps(verify_saved_vs_recomputed_reproducibility(), indent=2))
    elif args.plots_only:
        print(
            json.dumps(
                {
                    "plots": regenerate_saved_plots(),
                    "source": "saved Stage 1/2 diagnostics only",
                    "postgresql_queried": False,
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(run(), indent=2))
