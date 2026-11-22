"""Reproducible descriptive feature quality diagnostics."""

from quant.eda.features.quality.diagnostics import (
    analyze_feature_pairs,
    analyze_temporal_windows,
    outlier_sensitivity,
    verify_matrix_bundle,
)
from quant.eda.features.quality.registry import (
    build_feature_quality_registry,
    write_feature_quality_registry,
)
from quant.eda.features.quality.research import (
    build_quality_research,
    write_quality_research,
)

__all__ = [
    "analyze_feature_pairs",
    "analyze_temporal_windows",
    "outlier_sensitivity",
    "verify_matrix_bundle",
    "build_feature_quality_registry",
    "write_feature_quality_registry",
    "build_quality_research",
    "write_quality_research",
]
