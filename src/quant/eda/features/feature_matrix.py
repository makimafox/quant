"""Build reproducible, dataset-separated feature matrices from the warehouse."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from quant.data.warehouse import commit_snapshot_transaction, get_engine
from quant.eda.features.contracts import (
    FeatureDefinition,
    HISTORICAL_DESCRIPTIVE_ONLY,
    build_feature_matrix,
    verify_data_use_authorization,
)
from quant.eda.features.cot_dynamics import build_cot_dynamics_features
from quant.eda.features.dataset_catalog import (
    CATALOG_VERSION,
    build_multi_dataset_feature_registry,
)
from quant.eda.features.macro_dynamics import build_macro_dynamics_features
from quant.eda.features.macro_cot_features import (
    build_cot_features,
    build_macro_features,
)
from quant.eda.features.market_dynamics import build_market_dynamics_features
from quant.eda.features.price_structure import build_price_structure_features
from quant.eda.features.supplemental_features import (
    build_cot_supplemental_features,
    build_macro_supplemental_features,
    build_market_supplemental_features,
)
from quant.eda.features.volatility_dynamics import build_volatility_dynamics_features
from quant.eda.features.volatility_features import build_volatility_features


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _market_transform(frame: pd.DataFrame) -> pd.DataFrame:
    price = build_price_structure_features(frame, lookback=20)
    volatility = build_volatility_features(frame, window=20)
    market_dynamics = build_market_dynamics_features(frame)
    volatility_dynamics = build_volatility_dynamics_features(frame, window=20)
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    valid = frame["price_status"].astype(str).eq("observed")
    valid &= frame["ohlc_valid"].astype(bool)
    width = (high - low).where(valid & (high > low))
    close_location = (2 * close - high - low).div(width)
    features = (
        price.join(volatility)
        .join(market_dynamics)
        .join(volatility_dynamics)
        .join(build_market_supplemental_features(frame))
    )
    features["close_location_value"] = close_location.replace([np.inf, -np.inf], np.nan)
    return features


def _macro_transform(frame: pd.DataFrame) -> pd.DataFrame:
    native = build_macro_features(frame)
    dynamics = build_macro_dynamics_features(frame, window=20)
    value_columns = [column for column in dynamics if column.startswith("macro_")]
    return native.join(dynamics[value_columns]).join(
        build_macro_supplemental_features(frame)
    )


def _cot_transform(frame: pd.DataFrame) -> pd.DataFrame:
    native = build_cot_features(frame)
    dynamics = build_cot_dynamics_features(frame)
    return native.join(dynamics[["cot_noncommercial_spread_share"]]).join(
        build_cot_supplemental_features(frame)
    )


def _dataset_definitions(
    registry: dict[str, FeatureDefinition], dataset_id: str
) -> list[FeatureDefinition]:
    return [item for item in registry.values() if item.dataset_id == dataset_id]


def build_hypothesis_registry(
    registry: dict[str, FeatureDefinition] | None = None,
    source_snapshot_id: str | None = None,
) -> dict[str, Any]:
    """Record implemented transforms separately from blocked research claims."""
    registry = registry or build_multi_dataset_feature_registry()
    implemented = []
    for feature_id in sorted(registry):
        item = registry[feature_id]
        reused = item.hypothesis_id.startswith(
            "REUSE-"
        ) or item.hypothesis_id.startswith("H46-")
        implemented.append(
            {
                "hypothesis_id": item.hypothesis_id,
                "feature_id": feature_id,
                "status": "REUSED_DESCRIPTIVE_IMPLEMENTATION"
                if reused
                else "DESCRIPTIVE_ENGINEERING_COMPLETE; NOVELTY_NOT_ESTABLISHED",
                "dataset_id": item.dataset_id,
                "availability_status": item.availability_status,
                "prediction_target": None,
                "predictive_eligible": False,
                "formula": item.formula,
                "reason": "No historical source availability evidence or eligible predictive evaluation; implementation is for reusable descriptive research only.",
            }
        )
    return {
        "schema_version": 1,
        "source_snapshot_id": source_snapshot_id,
        "hypotheses": implemented,
        "screened_but_not_implemented": [
            {
                "hypothesis_id": "CROSS-ASSET-ASOF-RELATIONSHIPS",
                "status": "BLOCKED_TEMPORAL_VALIDITY",
                "reason": "Market, macro, and COT source fields contain observation/report dates and batch ingestion timestamps, not authenticated historical availability times; no cross-source join was performed.",
            },
            {
                "hypothesis_id": "MULTI-SOURCE-FEATURE-INTERACTIONS",
                "status": "BLOCKED_ALIGNMENT_AND_NO_DISTINCT_PREREGISTERED_MECHANISM",
                "reason": "Required upstream inputs lack a common verified decision-time information set; no arbitrary products were generated.",
            },
            {
                "hypothesis_id": "INTRADAY-COJUMP",
                "status": "BLOCKED_DATA",
                "reason": "Live warehouse inventory contains no intraday synchronized quote/event table.",
            },
            {
                "hypothesis_id": "QUANT-DAILY-FEATURES-REUSE",
                "status": "EXCLUDED_FROM_NEW_FEATURE_COMPUTATION",
                "reason": "This existing 2,068-row derived table is observation-date-aligned and explicitly non-PIT; its 93 unresolved outlier flags and source carry fields remain inventoried but were not re-promoted into a feature matrix.",
            },
        ],
        "limitations": [
            "All implemented matrix values are HISTORICAL_DESCRIPTIVE_ONLY.",
            "Feature implementation, descriptive statistics, and redundancy screening are not predictive validation.",
            "Data use relies on the owner-provided academic-research attestation; source/vendor terms are not independently verified.",
        ],
    }


def build_warehouse_feature_matrices(
    *,
    engine: Engine | None = None,
    price_lookback: int = 20,
    volatility_window: int = 20,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Read eligible native sources once and build separate descriptive matrices.

    Market prices, macro series, and COT rows remain separate matrices. The
    live warehouse has no authenticated historical availability clocks for
    cross-source as-of joins, so this builder never joins them.
    """
    if price_lookback != 20 or volatility_window != 20:
        raise ValueError(
            "the registered multi-dataset feature catalog is frozen at 20-row windows"
        )
    db_engine = engine or get_engine()
    registry = build_multi_dataset_feature_registry(price_lookback, volatility_window)
    repository_root = Path(__file__).resolve().parents[4]
    authorization_path = (
        repository_root / "research/features/data_use_authorization.json"
    )
    if not authorization_path.is_file():
        raise ValueError(
            "dataset-specific data-use authorization is required before warehouse access"
        )
    authorization_sha256 = _sha(authorization_path.read_bytes())
    definitions = {
        dataset_id: _dataset_definitions(registry, dataset_id)
        for dataset_id in (
            "public.market_prices",
            "public.macro_indicators",
            "public.cot_positioning",
        )
    }
    authorization_records = {
        dataset_id: verify_data_use_authorization(
            path=str(authorization_path),
            sha256=authorization_sha256,
            dataset_id=dataset_id,
            purpose="feature_engineering",
        )
        for dataset_id in definitions
    }

    with db_engine.connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snapshot = (
            connection.execute(
                text(
                    "SELECT current_database() AS database, current_user AS database_role, "
                    "current_setting('transaction_read_only') AS transaction_read_only, "
                    "txid_current_snapshot()::text AS snapshot_id, transaction_timestamp() AS snapshot_started_at"
                )
            )
            .mappings()
            .one()
        )
        if snapshot["transaction_read_only"] != "on":
            raise RuntimeError("source transaction is not read-only")

        market = pd.read_sql(
            text(
                "SELECT symbol, trade_date, open, high, low, close, price_status, ohlc_valid, "
                "source, provider_symbol, source_exchange, source_interval, source_timestamp_th, "
                "provider_timestamp_raw, ingested_at FROM public.market_prices "
                "ORDER BY symbol, trade_date"
            ),
            connection,
        )
        macro = pd.read_sql(
            text(
                "SELECT series_id, obs_date, source_obs_date, value, value_status, source, ingested_at "
                "FROM public.macro_indicators ORDER BY series_id, obs_date"
            ),
            connection,
        )
        cot = pd.read_sql(
            text(
                "SELECT commodity, report_date, market_name, net_speculative_position, open_interest, "
                "noncomm_long, noncomm_short, noncomm_spread, source, ingested_at "
                "FROM public.cot_positioning ORDER BY commodity, report_date"
            ),
            connection,
        )
        commit_snapshot_transaction(connection)

    snapshot_id = str(snapshot["snapshot_id"])
    common = {
        "source_snapshot_id": snapshot_id,
        "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
    }
    market_matrix, market_manifest = build_feature_matrix(
        market,
        definitions["public.market_prices"],
        _market_transform,
        dataset_id="public.market_prices",
        timestamp_column="trade_date",
        instrument_column="symbol",
        lineage_columns=(
            "source",
            "provider_symbol",
            "source_exchange",
            "source_interval",
            "source_timestamp_th",
            "provider_timestamp_raw",
            "ingested_at",
        ),
        data_use_authorization_path=str(authorization_path),
        data_use_authorization_sha256=authorization_sha256,
        **common,
    )
    macro_matrix, macro_manifest = build_feature_matrix(
        macro,
        definitions["public.macro_indicators"],
        _macro_transform,
        dataset_id="public.macro_indicators",
        timestamp_column="obs_date",
        instrument_column="series_id",
        lineage_columns=("source", "source_obs_date", "ingested_at"),
        data_use_authorization_path=str(authorization_path),
        data_use_authorization_sha256=authorization_sha256,
        **common,
    )
    cot_matrix, cot_manifest = build_feature_matrix(
        cot,
        definitions["public.cot_positioning"],
        _cot_transform,
        dataset_id="public.cot_positioning",
        timestamp_column="report_date",
        instrument_column="commodity",
        lineage_columns=("source", "market_name", "ingested_at"),
        data_use_authorization_path=str(authorization_path),
        data_use_authorization_sha256=authorization_sha256,
        **common,
    )

    matrices = {
        "market_prices": market_matrix,
        "macro_indicators": macro_matrix,
        "cot_positioning": cot_matrix,
    }
    manifests = {
        "market_prices": market_manifest,
        "macro_indicators": macro_manifest,
        "cot_positioning": cot_manifest,
    }
    return matrices, {
        "manifest_version": 1,
        "feature_catalog_version": CATALOG_VERSION,
        "database": str(snapshot["database"]),
        "database_role": str(snapshot["database_role"]),
        "database_snapshot_id": snapshot_id,
        "snapshot_started_at": pd.Timestamp(
            snapshot["snapshot_started_at"]
        ).isoformat(),
        "transaction_read_only": True,
        "authorization_evidence": "Owner attestation recorded in EDA_MISSION.md:117; source/vendor terms are not independently verified.",
        "data_use_authorization": {
            "path": "research/features/data_use_authorization.json",
            "sha256": authorization_sha256,
            "dataset_scope_verified_for": sorted(authorization_records),
        },
        "matrices": manifests,
        "alignment_status": "NOT_JOINED; source availability clocks are not verified",
        "predictive_status": "NOT_ELIGIBLE; every output is HISTORICAL_DESCRIPTIVE_ONLY",
    }


def write_warehouse_feature_matrices(output_dir: str | Path) -> dict[str, Any]:
    """Write stable CSV matrices, feature catalog, and a hash manifest."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    matrices, manifest = build_warehouse_feature_matrices()
    registry = build_multi_dataset_feature_registry()
    catalog = [registry[key].to_record() for key in sorted(registry)]
    repository_root = Path(__file__).resolve().parents[4]
    inventory_path = repository_root / "research/features/dataset_inventory.json"
    if not inventory_path.is_file():
        raise ValueError(
            "read-only dataset inventory is required before feature matrix generation"
        )
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory_snapshot = inventory.get("snapshot", {})
    if inventory_snapshot.get("db") != manifest["database"]:
        raise ValueError(
            "dataset inventory database differs from feature matrix source database"
        )
    # Inventory is schema/count evidence captured in its own read-only
    # transaction. PostgreSQL transaction IDs naturally advance between that
    # inventory and this matrix build, so compare the source populations and
    # retain both snapshot IDs instead of requiring transaction identity.
    inventory_counts = {
        item.get("dataset_id"): item.get("row_count")
        for item in inventory.get("datasets", [])
    }
    for table, dataset_id in (
        ("market_prices", "public.market_prices"),
        ("macro_indicators", "public.macro_indicators"),
        ("cot_positioning", "public.cot_positioning"),
    ):
        expected = inventory_counts.get(dataset_id)
        actual = manifest["matrices"][table]["row_count"]
        if expected is None or int(expected) != int(actual):
            raise ValueError(
                f"dataset inventory row count for {dataset_id} does not match matrix source "
                f"({expected!r} != {actual})"
            )
    manifest["dataset_inventory"] = {
        "path": "research/features/dataset_inventory.json",
        "sha256": _sha(inventory_path.read_bytes()),
        "database_snapshot_id": inventory_snapshot.get("snapshot"),
        "population_counts_match": True,
    }
    code_paths = (
        "src/quant/eda/features/contracts.py",
        "src/quant/eda/features/dataset_catalog.py",
        "src/quant/eda/features/feature_matrix.py",
        "src/quant/eda/features/price_structure.py",
        "src/quant/eda/features/volatility_features.py",
        "src/quant/eda/features/market_dynamics.py",
        "src/quant/eda/features/volatility_dynamics.py",
        "src/quant/eda/features/macro_dynamics.py",
        "src/quant/eda/features/cot_dynamics.py",
        "src/quant/eda/features/macro_cot_features.py",
        "src/quant/eda/features/supplemental_features.py",
    )
    manifest["implementation_hashes"] = {
        code_path: _sha((repository_root / code_path).read_bytes())
        for code_path in code_paths
    }
    catalog_path = output / "feature_registry.json"
    catalog_path.write_text(
        json.dumps(catalog, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest["feature_registry_path"] = catalog_path.name
    manifest["feature_registry_sha256"] = _sha(catalog_path.read_bytes())
    global_registry_path = repository_root / "research/features/registry.json"
    if not global_registry_path.is_file():
        raise ValueError("canonical research/features/registry.json is required")
    global_registry = json.loads(global_registry_path.read_text(encoding="utf-8"))
    prior_records = {
        item["feature_id"]: item for item in global_registry.get("features", [])
    }
    matrix_root = output.resolve().relative_to(repository_root).as_posix()
    for feature_id, definition in registry.items():
        record = definition.to_record()
        reused = definition.hypothesis_id.startswith(("REUSE-", "H46-"))
        source_table = f"quant_warehouse.{definition.dataset_id}"
        matrix_name = {
            "public.market_prices": "market_prices.csv",
            "public.macro_indicators": "macro_indicators.csv",
            "public.cot_positioning": "cot_positioning.csv",
        }[definition.dataset_id]
        prior_records[feature_id] = {
            **record,
            "semantic_version": definition.version,
            "source_table": source_table,
            "matrix": f"{matrix_root}/{matrix_name}",
            "lineage_contract": "Per-row dependency-window hash, source-group fingerprint, database snapshot ID, source identity, and computation hash.",
            "predictive_eligible": False,
            "status": "REUSED_DESCRIPTIVE_IMPLEMENTATION"
            if reused
            else "DESCRIPTIVE_ENGINEERING_COMPLETE; NOVELTY_NOT_ESTABLISHED",
        }
    global_registry["features"] = [prior_records[key] for key in sorted(prior_records)]
    global_registry_path.write_text(
        json.dumps(global_registry, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest["global_feature_registry"] = {
        "path": "research/features/registry.json",
        "sha256": _sha(global_registry_path.read_bytes()),
    }
    authorization_path = (
        repository_root / "research/features/data_use_authorization.json"
    )
    manifest["data_use_authorization"]["sha256"] = _sha(authorization_path.read_bytes())
    hypotheses_path = repository_root / "research/features/hypotheses.json"
    hypotheses = build_hypothesis_registry(registry, manifest["database_snapshot_id"])
    hypotheses_path.write_text(
        json.dumps(hypotheses, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest["hypothesis_registry"] = {
        "path": "research/features/hypotheses.json",
        "sha256": _sha(hypotheses_path.read_bytes()),
    }
    screening_path = repository_root / "research/features/phase68_screening.json"
    if screening_path.is_file():
        manifest["phase68_screening"] = {
            "path": "research/features/phase68_screening.json",
            "sha256": _sha(screening_path.read_bytes()),
        }
    manifest["matrix_files"] = {}
    for name, frame in matrices.items():
        path = output / f"{name}.csv"
        frame.to_csv(
            path, index=False, na_rep="", float_format="%.17g", lineterminator="\n"
        )
        manifest["matrix_files"][name] = {
            "path": path.name,
            "sha256": _sha(path.read_bytes()),
            "rows": len(frame),
            "columns": list(frame.columns),
            "missing_values": {
                column: int(frame[column].isna().sum()) for column in frame.columns
            },
        }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(_to_jsonable(manifest), sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build read-only multi-dataset historical descriptive feature matrices"
    )
    parser.add_argument("--output-dir", default="research/features/matrices")
    args = parser.parse_args()
    manifest = write_warehouse_feature_matrices(args.output_dir)
    print(
        json.dumps(
            {
                "database_snapshot_id": manifest["database_snapshot_id"],
                "matrices": {
                    name: {
                        "rows": data["row_count"],
                        "features": data["feature_columns"],
                    }
                    for name, data in manifest["matrices"].items()
                },
                "alignment_status": manifest["alignment_status"],
                "predictive_status": manifest["predictive_status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
