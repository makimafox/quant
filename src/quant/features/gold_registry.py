"""Build the registered 117 Gold, market, and Silver features from cleaned inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.features.gold import GOLD_FEATURE_COLUMNS, build_gold_features
from quant.features.market import build_market_features
from quant.features.silver import build_silver_features


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
REGISTRY_PATH = ROOT / "research/quant/benchmarks/gold_117_feature_registry.json"


def build_registered_gold_features(
    cleaned_dir: Path = CLEANED,
    registry_path: Path = REGISTRY_PATH,
    *,
    max_market_age_days: int = 3,
) -> pd.DataFrame:
    """Rebuild every registered base feature from current cleaned source files."""
    cleaned_dir = Path(cleaned_dir)
    market = pd.read_csv(
        cleaned_dir / "cleaned_market_prices.csv", parse_dates=["trade_date"]
    )
    macro = pd.read_csv(
        cleaned_dir / "cleaned_macro_indicators.csv", parse_dates=["obs_date"]
    )
    cot = pd.read_csv(
        cleaned_dir / "cleaned_cot_positioning.csv", parse_dates=["report_date"]
    )

    gold = build_gold_features(
        market, macro, cot, max_market_age_days=max_market_age_days
    )[
        ["trade_date", *GOLD_FEATURE_COLUMNS]
    ]
    market_features = build_market_features(
        market, max_age_days=max_market_age_days
    )
    market_features = market_features.rename(
        columns={
            column: f"market_{column}"
            for column in market_features.columns
            if column != "trade_date"
        }
    )
    silver_features = build_silver_features(
        market, max_age_days=max_market_age_days
    )
    silver_features = silver_features.rename(
        columns={
            column: f"silver_{column}"
            for column in silver_features.columns
            if column != "trade_date"
        }
    )

    frames = []
    for frame in (gold, market_features, silver_features):
        frame = frame.copy()
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
        if frame["trade_date"].isna().any() or frame["trade_date"].duplicated().any():
            raise ValueError(
                "feature builders must return unique, valid trade_date rows"
            )
        frames.append(frame.set_index("trade_date"))
    combined = frames[0].join(frames[1], how="outer", validate="one_to_one")
    combined = combined.join(frames[2], how="outer", validate="one_to_one")
    combined = combined.sort_index().reset_index()

    import json

    registry = json.loads(Path(registry_path).read_text())
    entries = registry.get("features", [])
    names = [
        row["feature_id"]
        for row in sorted(entries, key=lambda row: row["column_position"])
    ]
    produced = [column for column in combined.columns if column != "trade_date"]
    if len(names) != 117 or len(set(produced)) != len(produced):
        raise ValueError("registered base features must contain 117 unique columns")
    missing, extra = set(names) - set(produced), set(produced) - set(names)
    if missing or extra:
        raise ValueError(
            f"feature builder/registry mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return combined[["trade_date", *names]]
