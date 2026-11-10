"""Causal candidate features for exploratory quant research.

Values are computed from trailing observations only. The registry describes
engineering eligibility; it cannot authenticate inputs or grant PIT approval.
"""

from quant.eda.features.registry import FEATURE_REGISTRY, FEATURE_REGISTRY_VERSION, build_candidate_features, feature_catalog
from quant.eda.features.readiness import build_feature_readiness

__all__ = ["FEATURE_REGISTRY", "FEATURE_REGISTRY_VERSION", "build_candidate_features",
           "build_feature_readiness", "feature_catalog"]
