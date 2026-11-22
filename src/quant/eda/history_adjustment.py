"""Family-wise inference across persisted EDA run histories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.eda.provenance import _sha256
from quant.eda.volatility import _holm_adjust

if TYPE_CHECKING:
    from quant.eda.pipeline import EDAConfig


def _persisted_suite_history_adjustment(
    output_root: Path, family: list[dict[str, Any]], reference_manifest: dict[str, Any]
) -> dict[str, Any]:
    """Adjust a declared horizon suite against all matching prior per-run tests."""
    reference_input = reference_manifest.get("input", {})
    reference_config = reference_manifest.get("config", {})
    current_run_ids = {item.get("run_id") for item in family}
    targets_by_horizon = {
        item.get("horizon_native_observations"): item.get("target") for item in family
    }
    prior_suites: dict[str, dict[str, Any]] = {}
    prior_runs: list[dict[str, Any]] = []
    historical: list[dict[str, Any]] = []
    for run_dir in (
        sorted(Path(output_root).iterdir()) if Path(output_root).exists() else []
    ):
        manifest_path = run_dir / "manifest.json"
        evaluation_path = run_dir / "evaluation.json"
        if (
            not run_dir.is_dir()
            or not manifest_path.is_file()
            or not evaluation_path.is_file()
        ):
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        suite = manifest.get("multi_horizon_suite")
        prior_input = manifest.get("input", {})
        prior_config = manifest.get("config", {})
        if (
            prior_input.get("sha256") != reference_input.get("sha256")
            or any(
                prior_input.get(key) != reference_input.get(key)
                for key in ("asset_column", "asset", "date_column", "value_column")
            )
            or prior_config.get("rolling_window")
            != reference_config.get("rolling_window")
        ):
            continue
        run_id = manifest.get("run_id", run_dir.name)
        horizon = prior_config.get("horizon")
        if run_id in current_run_ids or horizon not in targets_by_horizon:
            continue
        if prior_evaluation.get("target") != targets_by_horizon[horizon]:
            continue
        prior_runs.append(
            {
                "run_id": run_id,
                "horizon_native_observations": horizon,
                "evaluation_sha256": _sha256(evaluation_path),
                "candidate_count": len(prior_evaluation.get("features", [])),
            }
        )
        if isinstance(suite, dict) and suite.get("suite_id"):
            prior_suites.setdefault(
                suite["suite_id"],
                {
                    "suite_id": suite["suite_id"],
                    "manifest_sha256": _sha256(manifest_path),
                    "horizons_native_observations": suite.get(
                        "horizons_native_observations", []
                    ),
                },
            )
        for item in prior_evaluation.get("features", []):
            historical.append(
                {
                    "run_id": run_id,
                    "suite_id": suite.get("suite_id")
                    if isinstance(suite, dict)
                    else None,
                    "horizon_native_observations": horizon,
                    "target": prior_evaluation.get("target"),
                    "feature": item.get("feature"),
                    "status": item.get("status"),
                    "raw_p_value": item.get("validation_loss_p_value"),
                }
            )
    combined = [*family, *historical]
    _holm_adjust(combined)
    for item in combined[: len(family)]:
        item["research_suite_history_holm_p_value"] = item[
            "validation_loss_p_value_holm"
        ]
    return {
        "adjustment": "Holm-Bonferroni",
        "family_scope": "current declared horizons plus every matching prior per-run evaluation in this output_root for those horizons, input hash, asset/columns, target, and rolling window",
        "input_sha256": reference_input.get("sha256"),
        "matching_prior_suite_count": len(prior_suites),
        "matching_prior_run_count": len(prior_runs),
        "matching_prior_hypothesis_count": len(historical),
        "current_hypothesis_count": len(family),
        "family_hypothesis_count": len(combined),
        "reported_raw_p_value_count": sum(
            item.get("raw_p_value") is not None for item in combined
        ),
        "unavailable_p_values_counted_as_one": sum(
            item.get("raw_p_value") is None for item in combined
        ),
        "prior_suites": [
            {key: value for key, value in suite.items() if key != "hypotheses"}
            for suite in prior_suites.values()
        ],
        "prior_runs": prior_runs,
        "prior_hypotheses": [
            {
                key: item.get(key)
                for key in (
                    "run_id",
                    "suite_id",
                    "horizon_native_observations",
                    "target",
                    "feature",
                    "raw_p_value",
                    "holm_adjustment_input_p_value",
                    "holm_adjustment_input_status",
                    "validation_loss_p_value_holm",
                )
            }
            for item in combined[len(family) :]
        ],
        "limitations": [
            "only completed matching per-run evaluations under this output_root are discoverable; other roots, notebooks and manual hypotheses are outside this family",
            "this correction does not remove adaptivity from repeated research or authenticate source availability",
        ],
    }


def _persisted_search_history_adjustment(
    output_root: Path,
    current_evaluation: dict[str, Any],
    config: EDAConfig,
    input_sha256: str,
) -> dict[str, Any]:
    """Conservatively adjust current tests over matching persisted prior-run hypotheses."""
    current_features = current_evaluation.get("features", [])
    family: list[dict[str, Any]] = []
    for index, item in enumerate(current_features):
        raw_p = item.get("validation_loss_p_value")
        family.append(
            {
                "run_id": "CURRENT_RUN",
                "feature": item.get("feature"),
                "status": item.get("status"),
                "raw_p_value": raw_p,
                "current_feature_index": index,
                "validation_loss_p_value": raw_p,
            }
        )

    prior_runs: list[dict[str, Any]] = []
    signature = {
        "asset": config.asset,
        "asset_column": config.asset_column,
        "date_column": config.date_column,
        "value_column": config.value_column,
        "horizon": config.horizon,
    }
    for run_dir in (
        sorted(Path(output_root).iterdir()) if Path(output_root).exists() else []
    ):
        if not run_dir.is_dir():
            continue
        manifest_path, evaluation_path = (
            run_dir / "manifest.json",
            run_dir / "evaluation.json",
        )
        if not manifest_path.is_file() or not evaluation_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        prior_config = manifest.get("config", {})
        if (
            manifest.get("input", {}).get("sha256") != input_sha256
            or any(prior_config.get(key) != value for key, value in signature.items())
            or prior_evaluation.get("target") != current_evaluation.get("target")
        ):
            continue
        features = prior_evaluation.get("features", [])
        prior_runs.append(
            {
                "run_id": manifest.get("run_id", run_dir.name),
                "evaluation_sha256": _sha256(evaluation_path),
                "candidate_count": len(features),
            }
        )
        for item in features:
            family.append(
                {
                    "run_id": manifest.get("run_id", run_dir.name),
                    "feature": item.get("feature"),
                    "status": item.get("status"),
                    "raw_p_value": item.get("validation_loss_p_value"),
                    "validation_loss_p_value": item.get("validation_loss_p_value"),
                }
            )

    _holm_adjust(family)
    for item in family:
        if item["run_id"] == "CURRENT_RUN":
            index = item["current_feature_index"]
            current_features[index]["research_history_holm_p_value"] = item[
                "validation_loss_p_value_holm"
            ]
    prior_candidate_count = sum(run["candidate_count"] for run in prior_runs)
    reported_raw_p_count = sum(item.get("raw_p_value") is not None for item in family)
    return {
        "adjustment": "Holm-Bonferroni",
        "family_scope": "current candidate hypotheses plus all persisted matching runs in output_root with the same input SHA-256, selected asset/columns, target, and horizon",
        "input_sha256": input_sha256,
        "target": current_evaluation.get("target"),
        "horizon_native_observations": config.horizon,
        "matching_prior_run_count": len(prior_runs),
        "matching_prior_candidate_count": prior_candidate_count,
        "current_candidate_count": len(current_features),
        "family_hypothesis_count": len(family),
        "reported_raw_p_value_count": int(reported_raw_p_count),
        "unavailable_p_values_counted_as_one": int(len(family) - reported_raw_p_count),
        "current_hypotheses": [
            {
                "feature": item.get("feature"),
                "raw_p_value": item.get("validation_loss_p_value"),
                "holm_adjusted_p_value": item.get("research_history_holm_p_value"),
            }
            for item in current_features
        ],
        "prior_runs": prior_runs,
        "historical_hypotheses": [
            {
                "run_id": item["run_id"],
                "feature": item["feature"],
                "status": item["status"],
                "raw_p_value": item.get("raw_p_value"),
                "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                "holm_adjusted_p_value": item["validation_loss_p_value_holm"],
            }
            for item in family
            if item["run_id"] != "CURRENT_RUN"
        ],
        "limitations": [
            "only persisted matching runs under this output_root are included; notebook/manual/other-root analyses are not discoverable",
            "repeated candidate tests across runs are counted separately; HAC p-values and repeated adaptive research remain exploratory",
        ],
    }


def _persisted_garch_search_adjustment(
    output_root: Path,
    current_evaluation: dict[str, Any],
    config: EDAConfig,
    input_sha256: str,
) -> dict[str, Any]:
    """Adjust GARCH QLIKE fold tests across persisted runs as a separate target family."""
    current_garch = current_evaluation.get("garch_volatility_oos", {})
    current_folds = current_garch.get("folds", [])
    family: list[dict[str, Any]] = []
    for index, fold in enumerate(current_folds):
        p_value = fold.get("qlike_improvement_p_value")
        family.append(
            {
                "run_id": "CURRENT_RUN",
                "fold": fold.get("fold", index + 1),
                "status": fold.get("status"),
                "raw_p_value": p_value,
                "current_fold_index": index,
                "validation_loss_p_value": p_value,
            }
        )

    signature = {
        "asset": config.asset,
        "asset_column": config.asset_column,
        "date_column": config.date_column,
        "value_column": config.value_column,
        "horizon": config.horizon,
    }
    prior_runs: list[dict[str, Any]] = []
    root = Path(output_root)
    for run_dir in sorted(root.iterdir()) if root.exists() else []:
        if not run_dir.is_dir():
            continue
        manifest_path, evaluation_path = (
            run_dir / "manifest.json",
            run_dir / "evaluation.json",
        )
        if not manifest_path.is_file() or not evaluation_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
            prior_evaluation = json.loads(evaluation_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        prior_config = manifest.get("config", {})
        if manifest.get("input", {}).get("sha256") != input_sha256 or any(
            prior_config.get(key) != value for key, value in signature.items()
        ):
            continue
        garch = prior_evaluation.get("garch_volatility_oos", {})
        folds = garch.get("folds", [])
        if not folds:
            continue
        run_id = manifest.get("run_id", run_dir.name)
        prior_runs.append(
            {
                "run_id": run_id,
                "evaluation_sha256": _sha256(evaluation_path),
                "fold_hypothesis_count": len(folds),
            }
        )
        for fold in folds:
            p_value = fold.get("qlike_improvement_p_value")
            family.append(
                {
                    "run_id": run_id,
                    "fold": fold.get("fold"),
                    "status": fold.get("status"),
                    "raw_p_value": p_value,
                    "validation_loss_p_value": p_value,
                }
            )

    _holm_adjust(family)
    for item in family:
        if item["run_id"] == "CURRENT_RUN":
            fold = current_folds[item["current_fold_index"]]
            fold["qlike_improvement_p_value_persisted_holm"] = item[
                "validation_loss_p_value_holm"
            ]
            fold["qlike_improvement_adjustment_input_p_value"] = item[
                "holm_adjustment_input_p_value"
            ]
            fold["qlike_improvement_adjustment_input_status"] = item[
                "holm_adjustment_input_status"
            ]
    raw_count = sum(item.get("raw_p_value") is not None for item in family)
    return {
        "adjustment": "Holm-Bonferroni",
        "target": "next_observation_squared_log_return_variance via QLIKE",
        "family_scope": "current GARCH fold hypotheses plus persisted matching runs with identical input SHA-256, asset/columns and horizon",
        "input_sha256": input_sha256,
        "horizon_native_observations": config.horizon,
        "matching_prior_run_count": len(prior_runs),
        "matching_prior_fold_hypothesis_count": sum(
            item["fold_hypothesis_count"] for item in prior_runs
        ),
        "current_fold_hypothesis_count": len(current_folds),
        "family_hypothesis_count": len(family),
        "reported_raw_p_value_count": raw_count,
        "unavailable_p_values_counted_as_one": len(family) - raw_count,
        "current_folds": [
            {
                "fold": fold.get("fold"),
                "status": fold.get("status"),
                "raw_p_value": fold.get("qlike_improvement_p_value"),
                "holm_adjusted_p_value": fold.get(
                    "qlike_improvement_p_value_persisted_holm"
                ),
            }
            for fold in current_folds
        ],
        "prior_runs": prior_runs,
        "historical_fold_hypotheses": [
            {
                "run_id": item["run_id"],
                "fold": item["fold"],
                "status": item["status"],
                "raw_p_value": item.get("raw_p_value"),
                "adjustment_input_p_value": item["holm_adjustment_input_p_value"],
                "holm_adjusted_p_value": item["validation_loss_p_value_holm"],
            }
            for item in family
            if item["run_id"] != "CURRENT_RUN"
        ],
        "limitations": [
            "only persisted matching GARCH fold tests under this output_root are included",
            "fold tests and repeated adaptive use of inspected history remain exploratory",
        ],
    }
