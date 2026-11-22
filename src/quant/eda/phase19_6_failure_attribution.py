"""Retrospective, aggregate-only attribution of Phase 19.5 G1 gate failures.

The runner verifies a separately frozen protocol before using the existing
read-only PostgreSQL snapshot loader. It never writes source rows, origins,
labels, forecasts, or per-origin losses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant.eda import phase19_2_feature_evolution as p192
from quant.eda import phase19_3_real_evolution as p193
from quant.eda.phase15_3_fair_cutoff import qlike_row_losses
from quant.models.offline_volatility_training import _pipeline


DEFAULT_PROTOCOL = Path(
    "reports/figures/2026-11-08_16-01-49_xauusd_phase19_6_failure_attribution/protocol.json"
)
AMENDMENT_PATH = DEFAULT_PROTOCOL.parent / "protocol_amendment_A1.json"
AMENDMENT_A2_PATH = DEFAULT_PROTOCOL.parent / "protocol_amendment_A2.json"
P195_ROOT = Path("reports/figures/2026-11-08_15-38-55_xauusd_phase19_5_gate_replay")
P195_RUN = P195_ROOT / "runs/run_20261108T083934448996Z_000"
PARENT_FEATURES = tuple(p193.PARENT_FEATURES)
G1_IDS = tuple(
    str(row["feature_id"]) for row in p192.candidate_catalog() if row["generation"] == 1
)
HORIZONS = (1, 5, 20)
FAMILIES = ("ridge", "elasticnet")
IDENTITY_COUNT = 54
PAIR_COUNT = 10
VARIANCE_FLOOR = 1e-12
PARITY_ATOL = 1e-10


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha(value: Any) -> str:
    return _sha(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        ).encode()
    )


def _code_fingerprints() -> dict[str, str]:
    paths = {
        "phase19_2_feature_evolution.py": Path(p192.__file__),
        "phase19_3_real_evolution.py": Path(p193.__file__),
        "phase19_5_gate_replay.py": Path("src/quant/eda/phase19_5_gate_replay.py"),
        "phase15_3_fair_cutoff.py": Path("src/quant/eda/phase15_3_fair_cutoff.py"),
        "evaluation.py": Path("src/quant/models/evaluation.py"),
        "offline_volatility_training.py": Path(
            "src/quant/models/offline_volatility_training.py"
        ),
        "phase19_6_failure_attribution.py": Path(__file__),
    }
    return {name: _sha(path.read_bytes()) for name, path in paths.items()}


def load_protocol(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise ValueError("Phase 19.6 protocol and SHA256 sidecar are required")
    payload = path.read_bytes()
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    if _sha(payload) != expected:
        raise ValueError("Phase 19.6 protocol checksum mismatch")
    protocol = json.loads(payload)
    if (
        protocol.get("phase") != "19.6"
        or protocol.get("status") != "FROZEN_BEFORE_NEW_DIAGNOSTICS"
    ):
        raise ValueError("protocol is not a frozen Phase 19.6 diagnostic protocol")
    frozen_fingerprints = protocol.get("source_and_model_fingerprints", {})
    current_fingerprints = _code_fingerprints()
    if not frozen_fingerprints or any(
        current_fingerprints.get(name) != digest
        for name, digest in frozen_fingerprints.items()
    ):
        raise ValueError("frozen model/source code fingerprints changed")
    for name, expected_sha in protocol.get("input_fingerprints", {}).items():
        file = Path(name)
        if not file.is_file() or _sha(file.read_bytes()) != expected_sha:
            raise ValueError(f"frozen diagnostic input changed or missing: {name}")
    if protocol.get("parent_phase19_5", {}).get("protocol_sha256") != _sha(
        (P195_ROOT / "protocol.json").read_bytes()
    ):
        raise ValueError(
            "Phase 19.5 protocol fingerprint differs from diagnostic protocol"
        )
    amendment_path = path.parent / "protocol_amendment_A1.json"
    amendment_sidecar = amendment_path.with_suffix(".sha256")
    if not amendment_path.is_file() or not amendment_sidecar.is_file():
        raise ValueError(
            "frozen Phase 19.6 A1 date-spacing amendment and checksum are required"
        )
    amendment_bytes = amendment_path.read_bytes()
    amendment_sha = amendment_sidecar.read_text(encoding="utf-8").split()[0]
    if _sha(amendment_bytes) != amendment_sha:
        raise ValueError("Phase 19.6 A1 amendment checksum mismatch")
    amendment = json.loads(amendment_bytes)
    if (
        amendment.get("parent_protocol_sha256") != _sha(payload)
        or amendment.get("status") != "FROZEN_BEFORE_NEW_DIAGNOSTICS"
    ):
        raise ValueError("Phase 19.6 A1 amendment does not bind the frozen protocol")
    protocol["_amendment_sha256"] = amendment_sha
    a2_path = path.parent / "protocol_amendment_A2.json"
    a2_sidecar = a2_path.with_suffix(".sha256")
    if not a2_path.is_file() or not a2_sidecar.is_file():
        raise ValueError(
            "frozen Phase 19.6 A2 code-binding amendment and checksum are required"
        )
    a2_bytes = a2_path.read_bytes()
    a2_sha = a2_sidecar.read_text(encoding="utf-8").split()[0]
    if _sha(a2_bytes) != a2_sha:
        raise ValueError("Phase 19.6 A2 amendment checksum mismatch")
    a2 = json.loads(a2_bytes)
    if (
        a2.get("amendment") != "A2"
        or a2.get("status") != "FROZEN_BEFORE_NEW_DIAGNOSTICS"
        or a2.get("parent_protocol_sha256") != _sha(payload)
        or a2.get("a1_sha256") != _sha(amendment_bytes)
        or not a2.get("phase19_6_runner_sha256")
    ):
        raise ValueError("Phase 19.6 A2 amendment protocol/A1 binding mismatch")
    protocol["_amendment_a2_sha256"] = a2_sha
    a3_path = path.parent / "protocol_amendment_A3.json"
    a3_sidecar = a3_path.with_suffix(".sha256")
    if not a3_path.is_file() or not a3_sidecar.is_file():
        raise ValueError(
            "frozen Phase 19.6 A3 reconciliation-fix amendment and checksum are required"
        )
    a3_bytes = a3_path.read_bytes()
    a3_sha = a3_sidecar.read_text(encoding="utf-8").split()[0]
    if _sha(a3_bytes) != a3_sha:
        raise ValueError("Phase 19.6 A3 amendment checksum mismatch")
    a3 = json.loads(a3_bytes)
    if (
        a3.get("amendment") != "A3"
        or a3.get("status") != "FROZEN_BEFORE_REDIAGNOSTIC"
        or a3.get("parent_protocol_sha256") != _sha(payload)
        or a3.get("a1_sha256") != _sha(amendment_bytes)
        or a3.get("a2_sha256") != _sha(a2_bytes)
        or a3.get("previous_runner_sha256") != a2.get("phase19_6_runner_sha256")
        or a3.get("phase19_6_runner_sha256") != _sha(Path(__file__).read_bytes())
    ):
        raise ValueError(
            "Phase 19.6 A3 amendment protocol/A1/A2/runner binding mismatch"
        )
    protocol["_amendment_a3_sha256"] = a3_sha
    return protocol


def index_saved_ledger(
    saved_ledger: list[dict[str, Any]],
) -> dict[tuple[str, int, int, str], dict[str, Any]]:
    """Require exactly one record for each of the frozen 54 identities."""
    if len(saved_ledger) != IDENTITY_COUNT:
        raise ValueError(
            f"frozen P19.5 ledger has {len(saved_ledger)} rows, expected exactly {IDENTITY_COUNT}"
        )
    expected = {
        (feature, horizon, fold, family)
        for feature in G1_IDS
        for horizon in HORIZONS
        for fold in (1, 2, 3)
        for family in FAMILIES
    }
    indexed: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for row in saved_ledger:
        key = (
            str(row["candidate_id"]),
            int(row["horizon"]),
            int(row["outer_fold"]),
            str(row["model_family"]),
        )
        if key in indexed:
            raise ValueError(f"duplicate frozen P19.5 identity: {key}")
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError(
            f"frozen P19.5 ledger keys differ from the exact G1 54-identity design; found {len(indexed)}"
        )
    return indexed


def _finite_summary(values: np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    finite = a[np.isfinite(a)]
    unique = np.unique(finite)
    with np.errstate(over="ignore", invalid="ignore"):
        variance = None if len(finite) < 2 else float(np.var(finite, ddof=1))
    variance_status = (
        "DEFINED"
        if variance is not None and np.isfinite(variance)
        else ("INSUFFICIENT_N" if len(finite) < 2 else "NUMERICALLY_UNDEFINED_OVERFLOW")
    )
    if variance is not None and not np.isfinite(variance):
        variance = None
    return {
        "n_total": int(len(a)),
        "n_finite": int(len(finite)),
        "n_missing_or_nonfinite": int(len(a) - len(finite)),
        "unique_finite": int(len(unique)),
        "variance_ddof1": variance,
        "variance_status": variance_status,
        "minimum": None if not len(finite) else float(np.min(finite)),
        "maximum": None if not len(finite) else float(np.max(finite)),
    }


def _transformed_feature_stats(
    matrix: np.ndarray, names: list[str]
) -> list[dict[str, Any]]:
    """Summarize the frozen median-imputer/standard-scaler fit on one train fold."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(np.asarray(matrix, float))
    transformed_names = list(imputer.get_feature_names_out(names))
    scaler = StandardScaler()
    z = scaler.fit_transform(imputed)
    output = []
    for index, name in enumerate(transformed_names):
        summary = _finite_summary(z[:, index])
        output.append(
            {
                "feature": str(name),
                "imputer_status": "RETAINED",
                "post_transform_variance_ddof1": summary["variance_ddof1"],
                "post_transform_unique": summary["unique_finite"],
                "post_transform_min": summary["minimum"],
                "post_transform_max": summary["maximum"],
            }
        )
    kept = set(transformed_names)
    for name in names:
        if name not in kept:
            output.append(
                {
                    "feature": name,
                    "imputer_status": "DROPPED_ALL_MISSING",
                    "post_transform_variance_ddof1": None,
                    "post_transform_unique": 0,
                    "post_transform_min": None,
                    "post_transform_max": None,
                }
            )
    return output


def _gate_pair_diagnostics(
    x_train: np.ndarray, candidate_train: np.ndarray, inner_fold: int
) -> list[dict[str, Any]]:
    records = []
    for j, parent_id in enumerate(PARENT_FEATURES):
        parent = np.asarray(x_train[:, j], float)
        candidate = np.asarray(candidate_train, float)
        pearson = p192._pairwise_pearson(parent, candidate)
        joint = np.isfinite(parent) & np.isfinite(candidate)
        ps, cs = _finite_summary(parent), _finite_summary(candidate)
        status = str(pearson["status"])
        flags = []
        if status == "NO_OVERLAP":
            flags.append("NO_COMMON_FINITE_OBSERVATIONS")
        if status == "INSUFFICIENT_N":
            flags.append("INSUFFICIENT_FINITE_OVERLAP")
        if status == "CONSTANT_OR_NEAR_CONSTANT_X":
            flags.append("PARENT_CONSTANT")
        if status == "CONSTANT_OR_NEAR_CONSTANT_Y":
            flags.append("CANDIDATE_CONSTANT")
        if status == "CONSTANT_OR_NEAR_CONSTANT_BOTH":
            flags.extend(("PARENT_CONSTANT", "CANDIDATE_CONSTANT", "BOTH_CONSTANT"))
        if status == "NUMERICAL_FAILURE":
            flags.append("NUMERICALLY_UNDEFINED")
        records.append(
            {
                "inner_fold": inner_fold,
                "parent_feature": parent_id,
                "pair_status": status,
                "pearson_r": pearson["pearson_r"],
                "n_joint_finite": int(joint.sum()),
                "joint_finite_fraction_of_training_rows": float(joint.mean())
                if len(joint)
                else 0.0,
                "parent": ps,
                "candidate": cs,
                "root_cause_flags": flags,
            }
        )
    return records


def _identity_reason(
    pair_records: list[dict[str, Any]], candidate_summaries: list[dict[str, Any]]
) -> tuple[list[str], str]:
    candidate_all_missing = bool(candidate_summaries) and all(
        item["n_finite"] == 0 for item in candidate_summaries
    )
    candidate_missing_in_fold = any(
        item["n_finite"] == 0 for item in candidate_summaries
    )
    all_missing_parent = bool(pair_records) and all(
        row["parent"]["n_finite"] == 0 for row in pair_records
    )
    parent_missing_in_pair = any(row["parent"]["n_finite"] == 0 for row in pair_records)
    statuses = [row["pair_status"] for row in pair_records]
    valid = sum(s == "VALID" for s in statuses)
    flags = ["NO_VALID_PAIR"]
    if candidate_all_missing:
        flags.append("ALL_MISSING_CANDIDATE")
    elif candidate_missing_in_fold:
        flags.append("CANDIDATE_ALL_MISSING_INNER_FOLD")
    if valid:
        return [], "NOT_APPLICABLE_COMPARABLE"
    if any(s == "INSUFFICIENT_N" for s in statuses):
        flags.append("INSUFFICIENT_FINITE_OVERLAP")
    if any(s == "NO_OVERLAP" for s in statuses):
        flags.append("ZERO_COMPARABLE_OVERLAP")
    if all_missing_parent:
        flags.append("ALL_MISSING_PARENT")
    elif parent_missing_in_pair:
        flags.append("PARENT_ALL_MISSING_INNER_FOLD")
    if any("CANDIDATE_CONSTANT" in row["root_cause_flags"] for row in pair_records):
        flags.append("CANDIDATE_CONSTANT")
    if any("PARENT_CONSTANT" in row["root_cause_flags"] for row in pair_records):
        flags.append("PARENT_CONSTANT")
    if any("BOTH_CONSTANT" in row["root_cause_flags"] for row in pair_records):
        flags.append("BOTH_CONSTANT")
    if any(s == "NUMERICAL_FAILURE" for s in statuses):
        flags.append("NUMERICALLY_UNDEFINED")
    if candidate_all_missing:
        primary = "ALL_MISSING_CANDIDATE"
    elif all_missing_parent:
        primary = "ALL_MISSING_PARENT"
    elif "CANDIDATE_CONSTANT" in flags and not any(
        s in ("NO_OVERLAP", "INSUFFICIENT_N") for s in statuses
    ):
        primary = "CANDIDATE_CONSTANT"
    elif "ZERO_COMPARABLE_OVERLAP" in flags:
        primary = "ZERO_COMPARABLE_OVERLAP"
    elif "INSUFFICIENT_FINITE_OVERLAP" in flags:
        primary = "INSUFFICIENT_FINITE_OVERLAP"
    else:
        primary = "UNRESOLVED_MULTI_CAUSE"
    return flags, primary


def verify_gate_parity(
    recomputed: dict[str, Any],
    frozen: dict[str, Any],
    identity: tuple[str, int, int, str],
) -> None:
    """Reconcile complete pair counts, statuses and maximum against P19.5."""
    required = (
        "status",
        "comparable_pair_count",
        "undefined_pair_count",
        "max_abs_train_correlation",
        "pair_status_counts",
        "pair_checks_total",
    )
    if any(name not in frozen for name in required):
        raise ValueError(f"frozen gate diagnostics incomplete for {identity}")
    if (
        recomputed["status"] != frozen["status"]
        or recomputed["comparable_pair_count"] != frozen["comparable_pair_count"]
        or recomputed["undefined_pair_count"] != frozen["undefined_pair_count"]
        or recomputed["pair_status_counts"] != frozen["pair_status_counts"]
        or recomputed["pair_checks_total"] != frozen["pair_checks_total"]
    ):
        raise ValueError(
            f"recomputed gate pair counts/statuses differ from frozen P19.5 for {identity}"
        )
    a, b = recomputed["max_abs_train_correlation"], frozen["max_abs_train_correlation"]
    if (a is None) != (b is None) or (
        a is not None and not np.isclose(float(a), float(b), rtol=0, atol=1e-12)
    ):
        raise ValueError(
            f"recomputed max correlation differs from frozen P19.5 for {identity}"
        )


def build_gate_ledger(
    prepared: dict[str, Any], saved_ledger: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int, str], dict[str, Any]]]:
    saved = index_saved_ledger(saved_ledger)
    output, runtime = [], {}
    for horizon in HORIZONS:
        ids = np.asarray(prepared["eligible"][horizon], int)
        nested = prepared["nested"][horizon]
        x = np.asarray(prepared["x"], float)[ids]
        y = np.asarray(prepared["target"][horizon], float)[ids]
        for oi, outer in enumerate(nested.outer_folds):
            train = np.asarray(outer.train_indices, int)
            inner = p193._local_folds(nested.inner_folds[oi], train)
            for feature_id in G1_IDS:
                candidate = np.asarray(prepared["candidate_values"][feature_id], float)[
                    ids
                ]
                pair_records, fold_summaries, transformed = [], [], []
                for fold_no, (inner_train, inner_eval) in enumerate(inner, start=1):
                    tr, ev = np.asarray(inner_train, int), np.asarray(inner_eval, int)
                    if (
                        not len(tr)
                        or not len(ev)
                        or np.intersect1d(tr, ev).size
                        or np.any(np.diff(tr) <= 0)
                        or np.any(np.diff(ev) <= 0)
                        or tr[-1] >= ev[0]
                    ):
                        raise ValueError(
                            "frozen inner fold must be nonempty, ordered, disjoint and chronological"
                        )
                    xtr, ctr = x[train][tr], candidate[train][tr]
                    fold_summaries.append(
                        {
                            "inner_fold": fold_no,
                            "training_n": len(tr),
                            "target": _finite_summary(y[train][tr]),
                            "candidate": _finite_summary(ctr),
                            "parents": {
                                name: _finite_summary(xtr[:, j])
                                for j, name in enumerate(PARENT_FEATURES)
                            },
                            "candidate_validation_coverage": float(
                                np.isfinite(candidate[train][ev]).mean()
                            ),
                        }
                    )
                    pair_records.extend(_gate_pair_diagnostics(xtr, ctr, fold_no))
                    transformed.append(
                        {
                            "inner_fold": fold_no,
                            "parent_only": _transformed_feature_stats(
                                xtr, list(PARENT_FEATURES)
                            ),
                            "parent_plus_candidate": _transformed_feature_stats(
                                np.column_stack([xtr, ctr]),
                                [*PARENT_FEATURES, feature_id],
                            ),
                        }
                    )
                valid_pairs = [p for p in pair_records if p["pair_status"] == "VALID"]
                maximum = max(
                    (abs(float(p["pearson_r"])) for p in valid_pairs), default=None
                )
                status = (
                    "NOT_COMPARABLE"
                    if maximum is None
                    else "COMPARABLE"
                    if maximum < 0.95
                    else "REDUNDANT"
                )
                from collections import Counter

                pair_status_counts = dict(
                    Counter(p["pair_status"] for p in pair_records)
                )
                recomputed_gate = {
                    "status": status,
                    "comparable_pair_count": len(valid_pairs),
                    "undefined_pair_count": PAIR_COUNT - len(valid_pairs),
                    "max_abs_train_correlation": maximum,
                    "pair_status_counts": pair_status_counts,
                    "pair_checks_total": len(pair_records),
                }
                identity_flags, primary = _identity_reason(
                    pair_records, [row["candidate"] for row in fold_summaries]
                )
                geometry = {
                    "candidate_id": feature_id,
                    "horizon": horizon,
                    "outer_fold": int(outer.fold),
                    "gate_status": status,
                    "gate_threshold": 0.95,
                    "gate_comparison": "strict max abs Pearson < 0.95",
                    "pair_checks": pair_records,
                    "valid_pair_count": len(valid_pairs),
                    "undefined_pair_count": PAIR_COUNT - len(valid_pairs),
                    "max_abs_train_correlation": maximum,
                    "fold_training_summaries": fold_summaries,
                    "training_only_transformed_feature_stats": transformed,
                    "root_cause_flags": identity_flags,
                    "primary_attribution": primary,
                }
                runtime[(feature_id, horizon, int(outer.fold))] = {
                    "geometry": geometry,
                    "x": x,
                    "y": y,
                    "candidate": candidate,
                    "ewma": np.asarray(prepared["ewma"][horizon], float)[ids],
                    "train": train,
                    "inner": inner,
                    "saved": saved,
                }
                for family in FAMILIES:
                    key = (feature_id, horizon, int(outer.fold), family)
                    prior = saved.get(key)
                    if prior is None:
                        raise ValueError(f"missing frozen P19.5 identity {key}")
                    verify_gate_parity(recomputed_gate, prior.get("gate", {}), key)
                    output.append(
                        {
                            "identity": {
                                "candidate_id": feature_id,
                                "horizon": horizon,
                                "outer_fold": int(outer.fold),
                                "model_family": family,
                            },
                            "gate_status": status,
                            "gate_evaluated": True,
                            "gate_input_n_inner_folds": 2,
                            "gate_input_pair_count": PAIR_COUNT,
                            "gate_max_abs_train_correlation": maximum,
                            "gate_threshold": 0.95,
                            "reason_codes": identity_flags or ["GATE_COMPARABLE"],
                            "primary_attribution": primary,
                            "effective_training_n_by_inner_fold": [
                                row["training_n"] for row in fold_summaries
                            ],
                            "outer_training_n": int(len(train)),
                            "valid_pair_count": len(valid_pairs),
                            "undefined_pair_count": PAIR_COUNT - len(valid_pairs),
                            "pair_diagnostics_by_inner_fold_and_parent": pair_records,
                            "fold_training_summaries": fold_summaries,
                            "training_only_transformed_feature_stats": transformed,
                            "detail_ref": f"{feature_id}|h{horizon}|outer{int(outer.fold)}",
                            "frozen_p195_status_match": True,
                        }
                    )
    if len(output) != IDENTITY_COUNT:
        raise AssertionError(
            f"generated {len(output)} gate identity rows, expected {IDENTITY_COUNT}"
        )
    return output, runtime


def continuation_predicates(inner: dict[str, Any]) -> dict[str, bool]:
    folds = inner["fold_deltas"]
    familywise = inner["familywise_upper"]
    return {
        "coverage_ge_0_95": float(inner["coverage"]) >= 0.95,
        "max_correlation_lt_0_95": inner["max_abs_train_correlation"] is not None
        and float(inner["max_abs_train_correlation"]) < 0.95,
        "mean_delta_parent_lt_0": float(inner["mean_delta_parent"]) < 0,
        "mean_delta_ewma_lt_0": float(inner["mean_delta_ewma"]) < 0,
        "familywise_upper_parent_lt_0": float(familywise["parent"]) < 0,
        "familywise_upper_ewma_lt_0": float(familywise["ewma"]) < 0,
        "both_inner_folds_improve_vs_both": len(folds) == 2
        and all(float(f["parent"]) < 0 and float(f["ewma"]) < 0 for f in folds),
    }


WATERFALL_GATES = (
    "comparable",
    "coverage_ge_0_95",
    "max_correlation_lt_0_95",
    "mean_delta_parent_lt_0",
    "mean_delta_ewma_lt_0",
    "familywise_upper_parent_lt_0",
    "familywise_upper_ewma_lt_0",
    "both_inner_folds_improve_vs_both",
)


def build_waterfall(
    saved_ledger: list[dict[str, Any]], gate_ledger: list[dict[str, Any]]
) -> dict[str, Any]:
    lookup = {
        (
            r["identity"]["candidate_id"],
            r["identity"]["horizon"],
            r["identity"]["outer_fold"],
            r["identity"]["model_family"],
        ): r
        for r in gate_ledger
    }
    expected = {
        (
            str(r["candidate_id"]),
            int(r["horizon"]),
            int(r["outer_fold"]),
            str(r["model_family"]),
        ): r
        for r in saved_ledger
    }
    if len(lookup) != 54 or set(lookup) != set(expected):
        raise ValueError(
            "waterfall identity keys do not reconcile to frozen 54-row ledger"
        )
    comparable = [
        r for key, r in expected.items() if lookup[key]["gate_status"] == "COMPARABLE"
    ]
    if len(comparable) != 30:
        raise ValueError(
            f"waterfall expected 30 comparable identities, found {len(comparable)}"
        )
    rows, cumulative = [], len(comparable)
    for gate in WATERFALL_GATES:
        passed = 0
        for record in comparable:
            inner = record["inner_result"]
            predicates = continuation_predicates(inner)
            gate_pass = gate == "comparable" or predicates[gate]
            if gate_pass:
                passed += 1
        if gate == "comparable":
            cumulative = passed
        else:
            cumulative = sum(
                all(
                    continuation_predicates(r["inner_result"])[g]
                    for g in WATERFALL_GATES[1 : WATERFALL_GATES.index(gate) + 1]
                )
                for r in comparable
            )
        rows.append(
            {
                "gate": gate,
                "population": len(comparable),
                "marginal_pass": passed,
                "marginal_fail": len(comparable) - passed,
                "cumulative_survivors": cumulative,
            }
        )
    identity_rows = []
    first_failure_counts: dict[str, int] = {}
    for key, record in expected.items():
        gate_record = lookup[key]
        if gate_record["gate_status"] != "COMPARABLE":
            identity_rows.append(
                {
                    "identity": {
                        "candidate_id": key[0],
                        "horizon": key[1],
                        "outer_fold": key[2],
                        "model_family": key[3],
                    },
                    "status": "NOT_COMPARABLE",
                    "predicates": {},
                    "first_failure": "NOT_COMPARABLE",
                    "measurements": {
                        "status": "NOT_EVALUATED_GATE_SKIPPED",
                        "coverage": None,
                        "max_abs_train_correlation": gate_record.get(
                            "gate_max_abs_train_correlation"
                        ),
                        "mean_delta_parent": None,
                        "mean_delta_ewma": None,
                        "familywise_upper_parent": None,
                        "familywise_upper_ewma": None,
                        "fold_mean_deltas": [],
                    },
                }
            )
            first_failure_counts["NOT_COMPARABLE"] = (
                first_failure_counts.get("NOT_COMPARABLE", 0) + 1
            )
            continue
        predicates = continuation_predicates(record["inner_result"])
        if bool(record.get("inner_criteria_pass")) != all(predicates.values()):
            raise ValueError(
                f"saved P19.5 continuation decision does not match reconstructed predicates: {key}"
            )
        first = next(
            (g for g in WATERFALL_GATES[1:] if not predicates[g]), "NONE_ALL_PASSED"
        )
        first_failure_counts[first] = first_failure_counts.get(first, 0) + 1
        identity_rows.append(
            {
                "identity": {
                    "candidate_id": key[0],
                    "horizon": key[1],
                    "outer_fold": key[2],
                    "model_family": key[3],
                },
                "status": "COMPARABLE_INNER_EVALUATED",
                "predicates": predicates,
                "first_failure": first,
                "measurements": {
                    "status": "FROZEN_INNER_SUMMARIES",
                    "coverage": float(record["inner_result"]["coverage"]),
                    "max_abs_train_correlation": record["inner_result"][
                        "max_abs_train_correlation"
                    ],
                    "mean_delta_parent": float(
                        record["inner_result"]["mean_delta_parent"]
                    ),
                    "mean_delta_ewma": float(record["inner_result"]["mean_delta_ewma"]),
                    "familywise_upper_parent": float(
                        record["inner_result"]["familywise_upper"]["parent"]
                    ),
                    "familywise_upper_ewma": float(
                        record["inner_result"]["familywise_upper"]["ewma"]
                    ),
                    "fold_mean_deltas": [
                        {
                            "inner_fold": i + 1,
                            "candidate_minus_parent": float(f["parent"]),
                            "candidate_minus_ewma": float(f["ewma"]),
                        }
                        for i, f in enumerate(record["inner_result"]["fold_deltas"])
                    ],
                },
            }
        )
    return {
        "gate_order": list(WATERFALL_GATES),
        "criteria_are_conjunctive": True,
        "nonexclusive_marginal_counts": rows,
        "first_failure_counts": first_failure_counts,
        "identity_decisions": identity_rows,
        "selected_count": sum(r["inner_criteria_pass"] for r in comparable),
        "all_54_identity_count": 54,
        "comparable_count": 30,
        "not_comparable_count": 24,
        "redundant_count": 0,
    }


def _distribution(values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("paired loss diagnostics require nonempty finite vectors")
    quantiles = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    abs_total = float(np.abs(x).sum())
    tail_n = max(1, int(np.ceil(0.05 * len(x))))
    tail_order = np.argsort(np.abs(x))[-tail_n:]
    trimmed = x[np.argsort(np.abs(x))[:-tail_n]] if len(x) - tail_n else x
    return {
        "n": len(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "positive_fraction": float(np.mean(x > 0)),
        "absolute_top_5pct_tail_share": None
        if abs_total == 0
        else float(np.abs(x[tail_order]).sum() / abs_total),
        "absolute_top_5pct_removed_mean": float(np.mean(trimmed)),
        "tail_rows_removed": tail_n,
    }


def _scale_summary(values: np.ndarray, *, floor: float) -> dict[str, Any]:
    x = np.asarray(values, float)
    finite = x[np.isfinite(x)]
    return {
        "n": len(x),
        "n_finite": len(finite),
        "n_nonfinite": int(len(x) - len(finite)),
        "n_at_or_below_floor": int(np.sum(finite <= floor)),
        "minimum": None if not len(finite) else float(finite.min()),
        "p05": None if not len(finite) else float(np.quantile(finite, 0.05)),
        "median": None if not len(finite) else float(np.median(finite)),
        "p95": None if not len(finite) else float(np.quantile(finite, 0.95)),
        "maximum": None if not len(finite) else float(finite.max()),
        "strictly_positive": bool(len(finite) == len(x) and np.all(finite > 0)),
    }


def recompute_inner_losses(
    runtime: dict[tuple[str, int, int], dict[str, Any]],
    saved_ledger: list[dict[str, Any]],
) -> dict[str, Any]:
    saved = {
        (
            str(r["candidate_id"]),
            int(r["horizon"]),
            int(r["outer_fold"]),
            str(r["model_family"]),
        ): r
        for r in saved_ledger
    }
    entries = []
    aggregate_deltas = {"parent": [], "ewma": []}
    for (feature_id, horizon, outer_fold), ctx in sorted(runtime.items()):
        geometry = ctx["geometry"]
        if geometry["gate_status"] != "COMPARABLE":
            continue
        x, y, candidate, ewma, train, inner = (
            ctx[k] for k in ("x", "y", "candidate", "ewma", "train", "inner")
        )
        for family in FAMILIES:
            key = (feature_id, horizon, outer_fold, family)
            record = saved[key]
            inner_result = record["inner_result"]
            chosen = inner_result["selected_alpha"]
            c_cfg, p_cfg = chosen["candidate"], chosen["parent"]
            if c_cfg["family"] != family or p_cfg["family"] != family:
                raise ValueError(f"saved selected family mismatch for {key}")
            y_train = y[train]
            fold_rows = []
            for fold_i, (inner_train, inner_eval) in enumerate(inner):
                tr, ev = np.asarray(inner_train, int), np.asarray(inner_eval, int)
                if not len(tr) or not len(ev) or np.intersect1d(tr, ev).size:
                    raise ValueError(
                        "loss diagnostics require nonempty disjoint inner rows"
                    )
                X_parent = x[train]
                X_candidate = np.column_stack([X_parent, candidate[train]])
                models = {}
                for variant, matrix, cfg in (
                    ("parent", X_parent, p_cfg),
                    ("candidate", X_candidate, c_cfg),
                ):
                    model = _pipeline(family, float(cfg["alpha"]), cfg.get("l1_ratio"))
                    model.fit(matrix[tr], np.log(np.maximum(y_train[tr], p192.EPSILON)))
                    test_matrix = (
                        x[train][ev]
                        if variant == "parent"
                        else np.column_stack([x[train][ev], candidate[train][ev]])
                    )
                    models[variant] = np.exp(
                        np.clip(model.predict(test_matrix), np.log(p192.EPSILON), 10.0)
                    )
                actual = y_train[ev]
                pred_ewma = ewma[train][ev]
                if (
                    not np.isfinite(actual).all()
                    or (actual < 0).any()
                    or not np.isfinite(pred_ewma).all()
                    or (pred_ewma <= 0).any()
                ):
                    raise ValueError(
                        f"nonfinite or invalid development targets/reference forecast at {key}"
                    )
                lc = qlike_row_losses(actual, models["candidate"])
                lp = qlike_row_losses(actual, models["parent"])
                le = qlike_row_losses(actual, pred_ewma)
                dp, de = lc - lp, lc - le
                saved_delta = inner_result["fold_deltas"][fold_i]
                mean_parent, mean_ewma = float(dp.mean()), float(de.mean())
                if not np.isclose(
                    mean_parent, float(saved_delta["parent"]), rtol=0, atol=PARITY_ATOL
                ) or not np.isclose(
                    mean_ewma, float(saved_delta["ewma"]), rtol=0, atol=PARITY_ATOL
                ):
                    raise ValueError(
                        f"inner QLIKE parity mismatch for {key} fold {fold_i + 1}: {mean_parent}/{mean_ewma} vs saved {saved_delta}"
                    )
                fold_rows.append(
                    {
                        "inner_fold": fold_i + 1,
                        "n": len(ev),
                        "delta_sign": "candidate_minus_reference; positive_is_worse",
                        "delta_vs_parent": _distribution(dp),
                        "delta_vs_ewma": _distribution(de),
                        "realized_variance": _scale_summary(
                            actual, floor=VARIANCE_FLOOR
                        ),
                        "candidate_forecast": _scale_summary(
                            models["candidate"], floor=VARIANCE_FLOOR
                        ),
                        "parent_forecast": _scale_summary(
                            models["parent"], floor=VARIANCE_FLOOR
                        ),
                        "ewma_forecast": _scale_summary(
                            pred_ewma, floor=VARIANCE_FLOOR
                        ),
                        "saved_fold_delta_parity": {
                            "parent_abs_error": abs(
                                mean_parent - float(saved_delta["parent"])
                            ),
                            "ewma_abs_error": abs(
                                mean_ewma - float(saved_delta["ewma"])
                            ),
                        },
                    }
                )
                aggregate_deltas["parent"].extend(dp.tolist())
                aggregate_deltas["ewma"].extend(de.tolist())
            entries.append(
                {
                    "identity": {
                        "candidate_id": feature_id,
                        "horizon": horizon,
                        "outer_fold": outer_fold,
                        "model_family": family,
                    },
                    "selected_configuration_source": "frozen Phase 19.5 selected alpha/ratio; no retuning",
                    "scoring_scope": "two inner validation folds within outer-training development partition",
                    "folds": fold_rows,
                }
            )
    if len(entries) != 30:
        raise ValueError(
            f"inner loss recomputation covered {len(entries)} identities, expected 30"
        )
    return {
        "status": "ESTIMATED_FROM_FROZEN_INNER_DEVELOPMENT_SCOPE",
        "recomputation": "fixed saved-selected configs; exact frozen train/evaluation rows; no hyperparameter search",
        "parity_absolute_tolerance": PARITY_ATOL,
        "identity_count": len(entries),
        "identities": entries,
        "pooled_descriptive_inner_loss_distribution": {
            "delta_vs_parent": _distribution(np.asarray(aggregate_deltas["parent"])),
            "delta_vs_ewma": _distribution(np.asarray(aggregate_deltas["ewma"])),
        },
        "pooled_scope": "micro-pooled descriptive rows across identities with overlapping origins; not an independent-sample estimate",
        "inference": "No new p-values or confidence intervals. Frozen familywise upper endpoints remain those in the Phase 19.5 saved inner results.",
        "row_level_values_persisted": False,
    }


def build_noncomparability(
    ledger: list[dict[str, Any]], runtime: dict[tuple[str, int, int], dict[str, Any]]
) -> dict[str, Any]:
    rows = []
    for row in ledger:
        if row["gate_status"] != "NOT_COMPARABLE":
            continue
        _geometry = runtime[
            (
                row["identity"]["candidate_id"],
                row["identity"]["horizon"],
                row["identity"]["outer_fold"],
            )
        ]["geometry"]
        rows.append(
            {
                "identity": row["identity"],
                "reason_codes": row["reason_codes"],
                "primary_attribution": row["primary_attribution"],
                "detail_ref": row["detail_ref"],
            }
        )
    return {
        "identity_count": len(rows),
        "identities": rows,
        "root_cause_flag_counts": {
            flag: sum(flag in row["reason_codes"] for row in rows)
            for flag in (
                "ALL_MISSING_CANDIDATE",
                "CANDIDATE_ALL_MISSING_INNER_FOLD",
                "ALL_MISSING_PARENT",
                "PARENT_ALL_MISSING_INNER_FOLD",
                "CANDIDATE_CONSTANT",
                "PARENT_CONSTANT",
                "BOTH_CONSTANT",
                "INSUFFICIENT_FINITE_OVERLAP",
                "ZERO_COMPARABLE_OVERLAP",
                "NUMERICALLY_UNDEFINED",
                "NO_VALID_PAIR",
            )
        },
        "interpretation": "Flags may co-occur. Primary attribution is only assigned when pair diagnostics support it.",
    }


def reconcile_and_summarize(
    gate_ledger: list[dict[str, Any]], waterfall: dict[str, Any], losses: dict[str, Any]
) -> dict[str, Any]:
    from collections import Counter

    statuses = Counter(row["gate_status"] for row in gate_ledger)
    expected = {"COMPARABLE": 30, "NOT_COMPARABLE": 24, "REDUNDANT": 0}
    observed = {status: int(statuses.get(status, 0)) for status in expected}
    if len(gate_ledger) != 54 or observed != expected:
        raise ValueError(
            f"recomputed identity reconciliation differs from frozen 54/30/24/0 contract: {len(gate_ledger)} {observed}"
        )
    if waterfall["selected_count"] != 0 or losses["identity_count"] != 30:
        raise ValueError(
            "diagnostics do not reconcile to zero selected and 30 comparable identities"
        )
    return {
        "decision": "G1_DIAGNOSTICS_NEGATIVE",
        "phase19_5_historical_decision_preserved": "FIX_VALIDATED_G1_REPLAY_NEGATIVE",
        "identity_counts": {"total": 54, **observed, "selected": 0},
        "inner_loss_recomputations": 30,
        "new_outer_candidate_scores": 0,
        "g2_g3_run": False,
        "raw_rows_persisted": False,
        "per_origin_rows_persisted": False,
        "limitations": [
            "Historical PIT and source event/availability clock remain unverified.",
            "Inner-fold losses are development diagnostics, not outer predictive evidence.",
            "No independent or untouched forward-sample validation was performed.",
            "Any plausible economic mechanism is unproven by these diagnostics.",
        ],
    }


def diagnostic_digest(artifacts: dict[str, Any]) -> str:
    return _canonical_sha(artifacts)


def audit_development_targets(
    prepared: dict[str, Any], *, cutoff: str = "2024-11-20"
) -> dict[str, Any]:
    """Independently verify target indices only on nested development origins.

    Outer validation target values are deliberately excluded from this audit.
    """
    close = np.asarray(prepared["close"], float)
    dates = pd.DatetimeIndex(pd.to_datetime(prepared["dates"], utc=True))
    results = []
    limit = pd.Timestamp(cutoff, tz="UTC")
    for horizon in HORIZONS:
        ids = np.asarray(prepared["eligible"][horizon], int)
        nested = prepared["nested"][horizon]
        dev_origins = set()
        for outer, inner_group in zip(nested.outer_folds, nested.inner_folds):
            outer_train = np.asarray(outer.train_indices, int)
            for inner in inner_group:
                # Inner train and validation origins are both inside outer training.
                dev_origins.update(map(int, inner.train_indices))
                dev_origins.update(map(int, inner.evaluation_indices))
            if not set(map(int, outer_train)).issuperset(
                set(map(int, np.concatenate([f.train_indices for f in inner_group])))
                | set(
                    map(
                        int, np.concatenate([f.evaluation_indices for f in inner_group])
                    )
                )
            ):
                raise ValueError("inner fold contains origin outside outer training")
        origins = ids[np.asarray(sorted(dev_origins), int)]
        checked = 0
        target = np.asarray(prepared["target"][horizon], float)
        for origin in origins:
            end = int(origin) + horizon
            if end >= len(close) or not dates[end] < limit:
                raise ValueError(
                    "development target endpoint violates horizon/cutoff contract"
                )
            returns = np.log(close[origin + 1 : end + 1] / close[origin:end])
            independently_computed = float(np.sum(returns * returns))
            if not np.isclose(
                independently_computed, target[origin], rtol=1e-12, atol=1e-15
            ):
                raise ValueError(
                    f"development target origin/end mismatch at h={horizon}"
                )
            checked += 1
        results.append(
            {
                "horizon": horizon,
                "development_origins_checked": checked,
                "outer_validation_origins_used": 0,
                "formula": "sum squared close log-returns t+1..t+h",
                "status": "PASS",
            }
        )
    return {
        "status": "PASS",
        "horizons": results,
        "outer_validation_labels_used": False,
    }


def date_spacing_summary(dates: Any, *, expected_rows: int) -> dict[str, Any]:
    """Calendar-day spacing aggregate; does not infer missing sessions."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True, errors="raise"))
    if (
        len(idx) != expected_rows
        or idx.has_duplicates
        or not idx.is_monotonic_increasing
    ):
        raise ValueError(
            "validated dates must match frozen row count and be unique/sorted"
        )
    epoch_ns = idx.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    delta_ns = np.diff(epoch_ns)
    delta = delta_ns // (24 * 60 * 60 * 1_000_000_000)
    if not len(delta) or np.any(delta <= 0):
        raise ValueError(
            "date spacing requires positive consecutive whole-day intervals"
        )
    if np.any(delta_ns % (24 * 60 * 60 * 1_000_000_000) != 0):
        raise ValueError("date spacing must be measured in whole calendar days")
    from collections import Counter

    hist = {str(k): int(v) for k, v in sorted(Counter(map(int, delta)).items())}
    return {
        "status": "DESCRIPTIVE_ONLY",
        "rows": int(len(idx)),
        "interval_count": int(len(delta)),
        "gap_days_histogram": hist,
        "min_gap_days": int(delta.min()),
        "median_gap_days": float(np.median(delta)),
        "p95_gap_days": float(np.quantile(delta, 0.95)),
        "max_gap_days": int(delta.max()),
        "interpretation": "calendar spacing only; no claim of missing trading session, closure, holiday, or data defect without an authenticated schedule",
    }


def compute_diagnostics(
    prepared: dict[str, Any], saved_ledger: list[dict[str, Any]]
) -> dict[str, Any]:
    target_audit = audit_development_targets(prepared)
    spacing = date_spacing_summary(prepared["dates"], expected_rows=2076)
    gate_ledger, runtime = build_gate_ledger(prepared, saved_ledger)
    waterfall = build_waterfall(saved_ledger, gate_ledger)
    noncomp = build_noncomparability(gate_ledger, runtime)
    losses = recompute_inner_losses(runtime, saved_ledger)
    summary = reconcile_and_summarize(gate_ledger, waterfall, losses)
    summary["target_alignment_audit"] = target_audit
    summary["date_spacing_summary"] = spacing
    artifacts = {
        "gate_failure_ledger": gate_ledger,
        "failure_waterfall": waterfall,
        "noncomparability_diagnostics": noncomp,
        "conditional_loss_diagnostics": losses,
        "audit_summary": summary,
    }
    artifacts["deterministic_diagnostic_sha256"] = diagnostic_digest(artifacts)
    return artifacts


def _plot_artifacts(artifacts: dict[str, Any], out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    waterfall = artifacts["failure_waterfall"]["nonexclusive_marginal_counts"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    names = [x["gate"].replace("_", "\n") for x in waterfall]
    ax.bar(
        np.arange(len(names)),
        [x["cumulative_survivors"] for x in waterfall],
        color="#4477aa",
    )
    ax.set_xticks(np.arange(len(names)), names, rotation=0, fontsize=8)
    ax.set_ylabel("Identities remaining of 30 comparable")
    ax.set_title("Phase 19.6 frozen inner-gate waterfall — diagnostic only")
    ax.set_ylim(0, 32)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    name = "failure_waterfall.png"
    fig.savefig(out / name, dpi=150, metadata={})
    plt.close(fig)
    files.append(name)

    flags = artifacts["noncomparability_diagnostics"]["root_cause_flag_counts"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = list(flags)
    values = [flags[x] for x in names]
    ax.bar(np.arange(len(names)), values, color="#cc6677")
    ax.set_xticks(
        np.arange(len(names)), [x.replace("_", "\n") for x in names], fontsize=8
    )
    ax.set_ylabel("NOT_COMPARABLE identities with flag (nonexclusive)")
    ax.set_title("Pairwise non-comparability causes — overlapping flags")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    name = "noncomparability_breakdown.png"
    fig.savefig(out / name, dpi=150, metadata={})
    plt.close(fig)
    files.append(name)

    losses = artifacts["conditional_loss_diagnostics"]
    if losses["status"] == "ESTIMATED_FROM_FROZEN_INNER_DEVELOPMENT_SCOPE":
        vals_parent = []
        vals_ewma = []
        # Only aggregate per-origin values in memory were used; figures contain histograms, no rows or keys.
        for identity in losses["identities"]:
            for fold in identity["folds"]:
                # Reconstructing distributions from summary quantiles is forbidden; use the stored distribution
                # summaries only for an identity-level mean visualization instead of a false per-row histogram.
                vals_parent.append(fold["delta_vs_parent"]["mean"])
                vals_ewma.append(fold["delta_vs_ewma"]["mean"])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = 12
        ax.hist(vals_parent, bins=bins, alpha=0.65, label="vs parent", color="#4477aa")
        ax.hist(vals_ewma, bins=bins, alpha=0.65, label="vs EWMA", color="#ee6677")
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(
            "Inner-fold mean candidate-minus-reference QLIKE (positive=worse)"
        )
        ax.set_ylabel("Identity × inner fold count")
        ax.set_title(
            "Inner-fold mean QLIKE differences — descriptive; overlapping origins"
        )
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        name = "inner_fold_paired_loss_distribution.png"
        fig.savefig(out / name, dpi=150, metadata={})
        plt.close(fig)
        files.append(name)
    return files


def _run_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%Y%m%dT%H%M%S%f")
    for suffix in range(1000):
        path = parent / f"diagnostic_{stamp}_{suffix:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("unable to allocate a collision-safe diagnostics directory")


def verify_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text())
    errors = []
    for name, record in manifest["artifacts"].items():
        file = path / name
        if not file.is_file():
            errors.append({"file": name, "reason": "MISSING"})
            continue
        if (
            file.stat().st_size != record["size_bytes"]
            or _sha(file.read_bytes()) != record["sha256"]
        ):
            errors.append({"file": name, "reason": "SIZE_OR_HASH_MISMATCH"})
    if errors:
        raise ValueError(f"Phase 19.6 manifest verification failed: {errors}")
    return {"verified_files": len(manifest["artifacts"]), "errors": []}


def write_artifacts(
    artifacts: dict[str, Any], protocol_path: Path, out_parent: Path
) -> Path:
    out = _run_dir(out_parent)
    for key in (
        "gate_failure_ledger",
        "failure_waterfall",
        "noncomparability_diagnostics",
        "conditional_loss_diagnostics",
        "audit_summary",
    ):
        (out / f"{key}.json").write_text(
            json.dumps(artifacts[key], indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    figures = _plot_artifacts(artifacts, out)
    protocol_sha = _sha(protocol_path.read_bytes())
    amendment_path = protocol_path.parent / "protocol_amendment_A1.json"
    manifest = {
        "phase": "19.6",
        "protocol_sha256": protocol_sha,
        "protocol_amendment": {
            "file": amendment_path.name,
            "sha256": _sha(amendment_path.read_bytes()),
        },
        "protocol_amendment_A2": {
            "file": (protocol_path.parent / "protocol_amendment_A2.json").name,
            "sha256": _sha(
                (protocol_path.parent / "protocol_amendment_A2.json").read_bytes()
            ),
        },
        "protocol_amendment_A3": {
            "file": (protocol_path.parent / "protocol_amendment_A3.json").name,
            "sha256": _sha(
                (protocol_path.parent / "protocol_amendment_A3.json").read_bytes()
            ),
        },
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_snapshot_sha256": artifacts["audit_summary"].get(
            "source_snapshot_sha256"
        ),
        "source_and_model_fingerprints": _code_fingerprints(),
        "deterministic_diagnostic_sha256": artifacts["deterministic_diagnostic_sha256"],
        "raw_rows_persisted": False,
        "per_origin_predictions_or_losses_persisted": False,
        "credentials_persisted": False,
        "figures": figures,
        "artifacts": {},
    }
    for file in sorted(out.iterdir()):
        if file.is_file():
            manifest["artifacts"][file.name] = {
                "size_bytes": file.stat().st_size,
                "sha256": _sha(file.read_bytes()),
            }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    verify_manifest(out)
    return out


def run_cli(
    protocol_path: Path = DEFAULT_PROTOCOL, out_parent: Path | None = None
) -> Path:
    protocol = load_protocol(protocol_path)
    snapshot_path = Path(
        "reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real/data_snapshot.json"
    )
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if (
        snapshot["sha256_canonical_rows"]
        != protocol["source_policy"]["expected_snapshot_sha256"]
        or snapshot["sha256_canonical_rows"]
        != protocol["parent_phase19_5"]["snapshot_sha256"]
    ):
        raise ValueError(
            "frozen source snapshot metadata differs before PostgreSQL access"
        )
    raw = p193.load_postgres_snapshot()
    frame = p193.validate_snapshot(raw, snapshot)
    if len(frame) != protocol["parent_phase19_5"]["snapshot_rows"]:
        raise ValueError(
            "validated PostgreSQL row count differs from frozen Phase 19.5 snapshot"
        )
    date_spacing_summary(
        frame["trade_date"], expected_rows=protocol["parent_phase19_5"]["snapshot_rows"]
    )
    prepared = p193.prepare(frame)
    prior_ledger_path = P195_RUN / "gate_ledger.json"
    saved_ledger = json.loads(prior_ledger_path.read_text(encoding="utf-8"))
    # In-memory repeat is the preregistered deterministic check; no second DB read.
    first = compute_diagnostics(prepared, saved_ledger)
    second = compute_diagnostics(prepared, saved_ledger)
    if (
        first["deterministic_diagnostic_sha256"]
        != second["deterministic_diagnostic_sha256"]
    ):
        raise RuntimeError("same-snapshot Phase 19.6 diagnostic repeat did not match")
    first["audit_summary"]["source_snapshot_sha256"] = snapshot["sha256_canonical_rows"]
    first["audit_summary"]["git_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    first["audit_summary"]["repeatability"] = {
        "same_in_memory_snapshot": True,
        "identical": True,
        "diagnostic_sha256": first["deterministic_diagnostic_sha256"],
    }
    # Recalculate digest with provenance-bearing but non-analytic audit fields excluded.
    parent = out_parent or protocol_path.parent / "runs"
    return write_artifacts(first, protocol_path, parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        required=True,
        help="run frozen Phase 19.6 diagnostics",
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument(
        "--out-parent",
        type=Path,
        help="diagnostic output parent; defaults to protocol folder/runs",
    )
    args = parser.parse_args(argv)
    print(run_cli(args.protocol, args.out_parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
