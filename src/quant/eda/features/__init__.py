"""Causal candidate features for exploratory quant research.

Values are computed from trailing observations only. The registry describes
engineering eligibility; it cannot authenticate inputs or grant PIT approval.
"""

from quant.eda.features.registry import (
    FEATURE_REGISTRY,
    FEATURE_REGISTRY_VERSION,
    build_candidate_features,
    feature_catalog,
)
from quant.eda.features.readiness import build_feature_readiness
from quant.eda.features.database_snapshot import (
    FEATURE_ID as DATABASE_SNAPSHOT_FEATURE_ID,
    build_live_snapshot_feature,
    calculate_snapshot_feature,
    write_live_snapshot_feature,
)
from quant.eda.features.ohlc_snapshot import (
    FEATURE_ID as OHLC_SNAPSHOT_FEATURE_ID,
    build_live_close_location_snapshot,
    calculate_close_location_snapshot,
    write_live_close_location_snapshot,
)
from quant.eda.features.contracts import (
    FeatureDefinition as DatasetFeatureDefinition,
    HISTORICAL_DESCRIPTIVE_ONLY,
    PIT_VERIFIED,
    align_features_asof,
    build_feature_matrix,
    combine_feature_matrices_asof,
    verify_availability_evidence,
    verify_data_use_authorization,
)
from quant.eda.features.dataset_catalog import (
    build_multi_dataset_feature_registry,
    multi_dataset_feature_catalog,
)
from quant.eda.features.feature_matrix import (
    build_warehouse_feature_matrices,
    write_warehouse_feature_matrices,
)

__all__ = [
    "FEATURE_REGISTRY",
    "FEATURE_REGISTRY_VERSION",
    "build_candidate_features",
    "build_feature_readiness",
    "feature_catalog",
    "DATABASE_SNAPSHOT_FEATURE_ID",
    "build_live_snapshot_feature",
    "calculate_snapshot_feature",
    "write_live_snapshot_feature",
    "OHLC_SNAPSHOT_FEATURE_ID",
    "build_live_close_location_snapshot",
    "calculate_close_location_snapshot",
    "write_live_close_location_snapshot",
    "DatasetFeatureDefinition",
    "HISTORICAL_DESCRIPTIVE_ONLY",
    "PIT_VERIFIED",
    "align_features_asof",
    "build_feature_matrix",
    "build_multi_dataset_feature_registry",
    "multi_dataset_feature_catalog",
    "build_warehouse_feature_matrices",
    "write_warehouse_feature_matrices",
    "combine_feature_matrices_asof",
    "verify_availability_evidence",
    "verify_data_use_authorization",
]
