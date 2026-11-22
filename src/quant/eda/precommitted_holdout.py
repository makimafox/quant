"""One-time scoring workflow for sealed, precommitted forward EDA batches."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from quant.eda.pipeline import EDAConfig


def run_precommitted_holdout_eda_impl(
    config: EDAConfig,
    output_root: Path,
    horizons: list[int],
    *,
    collection_root: Path,
    protocol: dict[str, Any],
    confirmation_protocol_sha256: str,
    reference_run_dirs: list[Path],
    forward_reference_fingerprints: Any,
    portable_path: Any,
    sha256: Any,
    claim_one_time_unseal: Any,
    forward_collection_status: Any,
    record_one_time_evaluation_outcome: Any,
    verify_precommit_protocol: Any,
    run_eda: Any,
    run_eda_horizons: Any,
    replace_config: Any,
) -> list[dict[str, Any]]:
    """Claim once, then and only then read and score the sealed forward batches.

    Reference-run/code/catalog/config compatibility is independently checked
    here as well as in the CLI. The collection layer verifies its persisted
    protocol, source/governance declarations, sample floor, batch manifests and
    raw batch checksums before the claim.
    """
    verify_precommit_protocol(protocol)
    bundle = forward_reference_fingerprints(reference_run_dirs)
    normalized_horizons = sorted(set(horizons))
    if (
        normalized_horizons != protocol["horizons_native_observations"]
        or len(normalized_horizons) != len(horizons)
        or normalized_horizons != bundle["horizons"]
    ):
        raise ValueError("requested horizons do not match the precommitted protocol")
    expected_hashes = {
        key: bundle[key]
        for key in (
            "development_input_sha256",
            "code_sha256",
            "feature_catalog_sha256",
            "scoring_config_sha256",
        )
    }
    if (
        protocol.get("hashes") != expected_hashes
        or sha256(config.input_path) != bundle["development_input_sha256"]
    ):
        raise ValueError(
            "development input/code/catalog/scoring config differs from the precommitted references"
        )
    configs_by_horizon = {row["horizon"]: row for row in bundle["configs"]}
    for horizon in normalized_horizons:
        expected = configs_by_horizon[horizon]
        actual = {
            "input_path": portable_path(config.input_path),
            "date_column": config.date_column,
            "value_column": config.value_column,
            "asset_column": config.asset_column,
            "asset": config.asset,
            "horizon": horizon,
            "rolling_window": config.rolling_window,
            "macro_input_path": portable_path(config.macro_input_path),
            "cot_input_path": portable_path(config.cot_input_path),
            "holdout_input_path": None,
            "fred_vintages_input_path": portable_path(config.fred_vintages_input_path),
        }
        if expected != actual:
            raise ValueError(
                f"scoring configuration differs from the frozen reference for horizon {horizon}"
            )
    if config.holdout_input_path is not None:
        raise ValueError(
            "do not combine status-only --holdout-input with a sealed forward collection"
        )

    before = forward_collection_status(collection_root, protocol)
    if before["status"] != "READY_FOR_ONE_TIME_GOVERNANCE_REVIEW":
        raise ValueError(
            "forward collection is not eligible for one-time review: "
            + "; ".join(before["blockers"])
        )
    claim_one_time_unseal(
        collection_root,
        protocol,
        confirmation_protocol_sha256=confirmation_protocol_sha256,
        claimed_at=datetime.now(timezone.utc),
    )
    try:
        # Verify every byte hash after the exclusive claim and before parsing any
        # CSV value. A mutated batch consumes the sole attempt and cannot retry.
        batch_bytes: list[bytes] = []
        for batch in before["batches"]:
            path = Path(collection_root) / f"batch-{batch['batch_id']}" / "bars.csv"
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != batch["bars_sha256"]:
                raise ValueError(
                    "sealed forward batch checksum changed after the claim"
                )
            batch_bytes.append(payload)
        if not batch_bytes:
            raise ValueError("sealed forward collection contains no batches")
        records = pd.concat(
            [pd.read_csv(BytesIO(payload)) for payload in batch_bytes],
            ignore_index=True,
        )
        if config.value_column not in records:
            if "close" in records and config.value_column != "close":
                records = records.rename(columns={"close": config.value_column})
            else:
                raise ValueError(
                    f"sealed bars are missing the scoring value column {config.value_column!r}"
                )
        if records[config.value_column].isna().any():
            raise ValueError("sealed scoring values contain missing rows")
        # The forward protocol uses explicit bar_start; preserve it as an observed
        # source time label and do not call it a decision or bar-close time.
        external = pd.DataFrame(
            {
                "timestamp": records["bar_start"],
                "close": pd.to_numeric(records[config.value_column], errors="raise"),
            }
        )
        external["source_identity_observed"] = (
            records["source_id"].astype("string").to_numpy()
        )
        external["provider_symbol_observed"] = (
            records["instrument_id"].astype("string").to_numpy()
        )
        external["provider_timestamp_observed_raw"] = (
            records["bar_start"].astype("string").to_numpy()
        )
        external["ingested_at_observed_raw"] = (
            records["ingested_at"].astype("string").to_numpy()
        )
        if len(horizons) > 1:
            results = run_eda_horizons(
                config,
                output_root,
                horizons,
                _unsealed_holdout=external,
                _forward_protocol_sha256=protocol["protocol_sha256"],
                _forward_collection_root=collection_root,
                _forward_embargo_native_observations=protocol[
                    "embargo_native_observations"
                ],
            )
        else:
            results = [
                run_eda(
                    replace_config(config, horizon=horizons[0]),
                    output_root,
                    _unsealed_holdout=external,
                    _forward_protocol_sha256=protocol["protocol_sha256"],
                    _forward_collection_root=collection_root,
                    _forward_embargo_native_observations=protocol[
                        "embargo_native_observations"
                    ],
                )
            ]
        result_hashes = [
            hashlib.sha256(
                (result["run_dir"] / "manifest.json").read_bytes()
            ).hexdigest()
            for result in results
        ]
        aggregate_result_hash = hashlib.sha256(
            "\n".join(result_hashes).encode("ascii")
        ).hexdigest()
        record_one_time_evaluation_outcome(
            collection_root,
            protocol,
            outcome="SCORED_ONCE",
            result_manifest_sha256=aggregate_result_hash,
        )
        return results
    except Exception as exc:
        try:
            record_one_time_evaluation_outcome(
                collection_root,
                protocol,
                outcome="FAILED_CONSUMED",
                failure_code=type(exc).__name__,
            )
        except Exception:
            pass
        raise
