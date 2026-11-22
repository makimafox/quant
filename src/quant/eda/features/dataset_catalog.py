"""Versioned registry for the reusable multi-dataset feature batch."""

from __future__ import annotations

import json

from quant.eda.features.contracts import FeatureDefinition, HISTORICAL_DESCRIPTIVE_ONLY
from quant.eda.features.macro_cot_features import (
    FEATURE_DEFINITIONS as MACRO_COT_DEFINITIONS,
)
from quant.eda.features.macro_cot_features import (
    AVAILABILITY_CLASS as AVAILABILITY_CLASS,
)
from quant.eda.features.cot_dynamics import (
    feature_definitions as cot_dynamics_feature_definitions,
)
from quant.eda.features.macro_dynamics import (
    feature_definitions as macro_dynamics_feature_definitions,
)
from quant.eda.features.market_dynamics import (
    feature_definitions as market_dynamics_feature_definitions,
)
from quant.eda.features.price_structure import price_structure_feature_definitions
from quant.eda.features.volatility_dynamics import (
    feature_definitions as volatility_dynamics_feature_definitions,
)
from quant.eda.features.volatility_features import (
    feature_definitions as volatility_feature_definitions,
)


CATALOG_VERSION = "1.1.0"


def _from_record(record: dict) -> FeatureDefinition:
    formula = record["formula"]
    if not isinstance(formula, str):
        formula = json.dumps(formula, sort_keys=True, separators=(",", ":"))
    return FeatureDefinition(
        feature_id=record["feature_id"],
        dataset_id=record["dataset_id"],
        source_columns=tuple(record["source_columns"]),
        formula=formula,
        lookback=int(record["lookback"]),
        required_history=int(record["required_history"]),
        availability_rule=record["availability_rule"],
        missing_value_policy=record["missing_value_policy"],
        hypothesis_id=record["hypothesis_id"],
        version=str(record.get("version", record.get("semantic_version", "1.0.0"))),
        availability_status=record.get(
            "availability_status",
            record.get("availability_class", HISTORICAL_DESCRIPTIVE_ONLY),
        ),
    )


def build_multi_dataset_feature_registry(
    price_lookback: int = 20,
    volatility_window: int = 20,
) -> dict[str, FeatureDefinition]:
    """Assemble source-family definitions without granting PIT eligibility."""
    records = []
    records.extend(price_structure_feature_definitions(price_lookback))
    records.extend(volatility_feature_definitions(volatility_window))
    records.extend(market_dynamics_feature_definitions())
    records.extend(volatility_dynamics_feature_definitions())
    records.extend(macro_dynamics_feature_definitions())
    records.extend(cot_dynamics_feature_definitions())
    records.append(
        {
            "feature_id": "close_location_value",
            "dataset_id": "public.market_prices",
            "source_columns": [
                "symbol",
                "trade_date",
                "high",
                "low",
                "close",
                "price_status",
                "ohlc_valid",
            ],
            "formula": "(2*close_t - high_t - low_t) / (high_t - low_t)",
            "lookback": 0,
            "required_history": 1,
            "availability_rule": "Current stored OHLC row only; historical bar completion and first availability are unverified.",
            "missing_value_policy": "NaN for invalid OHLC, missing/unobserved status, nonpositive inputs, or zero range.",
            "hypothesis_id": "REUSE-DESCRIPTIVE-CLOSE-LOCATION",
            "version": "1.0.0",
            "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            "units": "bounded range position [-1,1]",
        }
    )
    records.extend(MACRO_COT_DEFINITIONS.values())
    records.extend(
        [
            {
                "feature_id": "momentum_5",
                "dataset_id": "public.market_prices",
                "source_columns": ["symbol", "trade_date", "close", "price_status"],
                "formula": "close_t / close_(t-5) - 1",
                "lookback": 5,
                "required_history": 6,
                "availability_rule": "Current and five prior stored market rows; historical bar availability is unverified.",
                "missing_value_policy": "NaN when either endpoint close is missing or not observed; no filling.",
                "hypothesis_id": "DESCRIPTIVE-MARKET-MOMENTUM-5",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "momentum_60",
                "dataset_id": "public.market_prices",
                "source_columns": ["symbol", "trade_date", "close", "price_status"],
                "formula": "close_t / close_(t-60) - 1",
                "lookback": 60,
                "required_history": 61,
                "availability_rule": "Current and 60 prior stored market rows; historical bar availability is unverified.",
                "missing_value_policy": "NaN when either endpoint close is missing or not observed; no filling.",
                "hypothesis_id": "DESCRIPTIVE-MARKET-MOMENTUM-60",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "drawdown_20",
                "dataset_id": "public.market_prices",
                "source_columns": ["symbol", "trade_date", "close", "price_status"],
                "formula": "close_t / max(close[t-19:t]) - 1",
                "lookback": 20,
                "required_history": 20,
                "availability_rule": "Current 20 stored closes; historical bar availability is unverified.",
                "missing_value_policy": "NaN unless a complete 20-row observed-close window exists; no filling.",
                "hypothesis_id": "DESCRIPTIVE-MARKET-ROLLING-DRAWDOWN",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "opening_gap_to_prior_range_pct",
                "dataset_id": "public.market_prices",
                "source_columns": [
                    "symbol",
                    "trade_date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "price_status",
                    "ohlc_valid",
                ],
                "formula": "(open_t - high_(t-1))/close_(t-1) if open_t > high_(t-1); (open_t - low_(t-1))/close_(t-1) if open_t < low_(t-1); else 0",
                "lookback": 1,
                "required_history": 2,
                "availability_rule": "Uses current stored OHLC and previous stored valid OHLC row for the same instrument; no session or overnight interpretation is inferred.",
                "missing_value_policy": "NaN if either adjacent row is not observed or fails the stored OHLC validity flag; zero when a valid open is within the prior high-low range.",
                "hypothesis_id": "DESCRIPTIVE-OPENING-GAP-TO-PRIOR-RANGE",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "macro_level_zscore_20",
                "dataset_id": "public.macro_indicators",
                "source_columns": ["series_id", "obs_date", "value", "value_status"],
                "formula": "(value_t - mean(value[t-19:t])) / population_std(value[t-19:t])",
                "lookback": 20,
                "required_history": 20,
                "availability_rule": "Current and 19 prior native observations in the same series; release/vintage time is unavailable.",
                "missing_value_policy": "NaN unless the full 20-observation window is finite with nonzero standard deviation.",
                "hypothesis_id": "DESCRIPTIVE-MACRO-LEVEL-ZSCORE",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "cot_net_position_change_13_reports",
                "dataset_id": "public.cot_positioning",
                "source_columns": [
                    "commodity",
                    "report_date",
                    "net_speculative_position",
                ],
                "formula": "net_speculative_position_t - net_speculative_position_(t-13)",
                "lookback": 13,
                "required_history": 14,
                "availability_rule": "Current and 13 prior stored COT reports; report publication time is unavailable.",
                "missing_value_policy": "NaN when either endpoint net position is missing; no filling.",
                "hypothesis_id": "DESCRIPTIVE-COT-QUARTERLY-NET-CHANGE",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
            {
                "feature_id": "cot_net_to_gross_position_share",
                "dataset_id": "public.cot_positioning",
                "source_columns": [
                    "commodity",
                    "report_date",
                    "net_speculative_position",
                    "noncomm_long",
                    "noncomm_short",
                    "noncomm_spread",
                ],
                "formula": "net_speculative_position / (noncomm_long + noncomm_short + noncomm_spread)",
                "lookback": 0,
                "required_history": 1,
                "availability_rule": "Current stored COT report only; report publication time is unavailable.",
                "missing_value_policy": "NaN if any component is missing or gross positions are zero; no filling.",
                "hypothesis_id": "DESCRIPTIVE-COT-NET-TO-GROSS-SHARE",
                "version": "1.0.0",
                "availability_status": HISTORICAL_DESCRIPTIVE_ONLY,
            },
        ]
    )
    registry = {}
    for record in records:
        definition = _from_record(record)
        if definition.feature_id in registry:
            raise ValueError(
                f"duplicate feature id in multi-dataset registry: {definition.feature_id}"
            )
        registry[definition.feature_id] = definition
    return registry


def multi_dataset_feature_catalog(**kwargs) -> list[dict]:
    """Return the stable, serializable dataset-aware catalog."""
    registry = build_multi_dataset_feature_registry(**kwargs)
    return [registry[key].to_record() for key in sorted(registry)]
