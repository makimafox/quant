"""Build conservative, cleaned-data-only feature tables for h=1/5/20."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "src" / "quant" / "data" / "cleaned"
TIMEFRAMES = {1: "h1_feature.csv", 5: "h5_feature.csv", 20: "h20_feature.csv"}
MODEL_READY_TIMEFRAMES = {
    1: "h1_feature_model_ready.csv",
    5: "h5_feature_model_ready.csv",
    20: "h20_feature_model_ready.csv",
}
TRAIN_TIMEFRAMES = {
    1: "h1_feature_train.csv",
    5: "h5_feature_train.csv",
    20: "h20_feature_train.csv",
}


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def _load_base(cleaned_dir: Path = CLEANED) -> pd.DataFrame:
    wide = pd.read_csv(
        cleaned_dir / "quant_daily_features.csv", parse_dates=["trade_date"]
    )
    market = pd.read_csv(
        cleaned_dir / "cleaned_market_prices.csv", parse_dates=["trade_date"]
    )
    macro = pd.read_csv(
        cleaned_dir / "cleaned_macro_indicators.csv", parse_dates=["obs_date"]
    )
    cot = pd.read_csv(
        cleaned_dir / "cleaned_cot_positioning.csv", parse_dates=["report_date"]
    )
    _require_columns(
        wide,
        {
            "trade_date",
            "gold_close",
            "silver_close",
            "sp500_close",
            "vix_close",
            "dxy_close",
            "fed_funds_rate",
            "real_yield_10y",
            "cpi",
            "gold_return_1d",
            "sp500_return_1d",
        },
        "quant_daily_features.csv",
    )
    _require_columns(
        market,
        {
            "trade_date",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ohlc_valid",
        },
        "cleaned_market_prices.csv",
    )
    _require_columns(
        macro,
        {"obs_date", "series_id", "value", "value_status"},
        "cleaned_macro_indicators.csv",
    )
    _require_columns(
        cot,
        {"report_date", "open_interest", "net_speculative_position"},
        "cleaned_cot_positioning.csv",
    )
    expected_symbols = {"XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB"}
    if not expected_symbols.issubset(set(market["symbol"].dropna().unique())):
        raise ValueError(
            "cleaned_market_prices.csv does not contain all expected symbols"
        )
    expected_macro = {"CPIAUCSL", "DFF", "DFII10"}
    if not expected_macro.issubset(set(macro["series_id"].dropna().unique())):
        raise ValueError(
            "cleaned_macro_indicators.csv does not contain all expected series"
        )

    gold = market.loc[market["symbol"].eq("XAUUSD")].copy()
    gold = gold[["trade_date", "open", "high", "low", "volume", "ohlc_valid"]].rename(
        columns={
            "open": "gold_open",
            "high": "gold_high",
            "low": "gold_low",
            "volume": "gold_volume",
            "ohlc_valid": "gold_ohlc_valid_source",
        }
    )
    frame = wide.merge(gold, on="trade_date", how="inner", validate="one_to_one")
    frame = frame.sort_values("trade_date").reset_index(drop=True)

    # A report is joined only after the next report date, conservatively avoiding
    # use of a report on its label date when publication timing is unverified.
    cot = cot.sort_values("report_date").copy()
    cot["source_report_date"] = cot["report_date"].shift(1)
    cot["cot_net_speculative_position"] = cot["net_speculative_position"].shift(1)
    cot["cot_open_interest"] = cot["open_interest"].shift(1)
    cot = cot[
        ["source_report_date", "cot_net_speculative_position", "cot_open_interest"]
    ].dropna(subset=["source_report_date"])
    frame = pd.merge_asof(
        frame.sort_values("trade_date"),
        cot.sort_values("source_report_date"),
        left_on="trade_date",
        right_on="source_report_date",
        direction="backward",
        allow_exact_matches=False,
    )
    frame["cot_age_days"] = (frame["trade_date"] - frame["source_report_date"]).dt.days
    return frame


def _load_macro_features(cleaned_dir: Path = CLEANED) -> pd.DataFrame:
    path = cleaned_dir / "macro_specific_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run quant.data.pipeline.macro_enrichment first"
        )
    macro = pd.read_csv(path, parse_dates=["trade_date"])
    if macro["trade_date"].duplicated().any():
        raise ValueError(
            "macro_specific_features.csv contains duplicate trade_date values"
        )
    if not macro["trade_date"].equals(
        macro["trade_date"].sort_values().reset_index(drop=True)
    ):
        raise ValueError("macro_specific_features.csv must be sorted by trade_date")
    return macro


def _merge_macro_features(
    frame: pd.DataFrame, cleaned_dir: Path = CLEANED
) -> pd.DataFrame:
    macro = _load_macro_features(cleaned_dir).copy()
    macro = macro.rename(
        columns={
            column: f"macro_{column}"
            for column in macro.columns
            if column != "trade_date"
        }
    )
    result = frame.merge(macro, on="trade_date", how="left", validate="one_to_one")
    if len(result) != len(frame):
        raise ValueError("macro feature merge changed the gold-session row count")
    return result


def _training_columns(frame: pd.DataFrame) -> list[str]:
    metadata = {
        "trade_date",
        "horizon_observations",
        "source_report_date",
        "cot_age_days",
        "gold_ohlc_valid_source",
        "macro_availability_status",
        "macro_row_status",
        "macro_warmup_features",
        "macro_warmup_feature_count",
        "macro_source_missing_feature_count",
    }
    return [
        column
        for column in frame.columns
        if column not in metadata
        and not column.endswith(
            ("_obs_date", "_age_days", "_age_months", "_availability_status")
        )
    ]


def _add_common_features(frame: pd.DataFrame) -> pd.DataFrame:
    close = frame["gold_close"].astype(float)
    frame["gold_log_return"] = np.log(close).diff()
    frame["gold_range_pct"] = (frame["gold_high"] - frame["gold_low"]) / close
    frame["gold_log_range"] = np.log(frame["gold_high"] / frame["gold_low"])
    frame["gold_volume_log1p"] = np.log1p(frame["gold_volume"].clip(lower=0))
    frame["gold_silver_ratio"] = frame["gold_close"] / frame["silver_close"]
    frame["gold_dxy_return_spread"] = (
        frame["gold_log_return"] - np.log(frame["dxy_close"]).diff()
    )
    frame["gold_sp500_return_spread"] = (
        frame["gold_log_return"] - np.log(frame["sp500_close"]).diff()
    )
    frame["vix_change"] = frame["vix_close"].diff()
    frame["cot_net_oi_ratio"] = (
        frame["cot_net_speculative_position"] / frame["cot_open_interest"]
    )
    return frame


def _add_horizon_features(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    ret = frame["gold_log_return"]
    frame[f"gold_return_lag_{horizon}"] = ret.shift(horizon)
    frame[f"gold_momentum_{horizon}"] = ret.rolling(horizon, min_periods=horizon).sum()
    if horizon == 1:
        frame[f"gold_volatility_{horizon}"] = ret.abs()
    else:
        frame[f"gold_volatility_{horizon}"] = ret.rolling(
            horizon, min_periods=horizon
        ).std()
    frame[f"gold_range_mean_{horizon}"] = (
        frame["gold_range_pct"].rolling(horizon, min_periods=horizon).mean()
    )
    frame[f"dxy_return_{horizon}"] = np.log(frame["dxy_close"]).diff(horizon)
    frame[f"sp500_return_{horizon}"] = np.log(frame["sp500_close"]).diff(horizon)
    frame[f"vix_change_{horizon}"] = frame["vix_close"].diff(horizon)
    frame[f"real_yield_change_{horizon}"] = frame["real_yield_10y"].diff(horizon)
    frame[f"fed_funds_change_{horizon}"] = frame["fed_funds_rate"].diff(horizon)
    if horizon > 1:
        close = frame["gold_close"]
        frame[f"gold_drawdown_{horizon}"] = (
            close / close.rolling(horizon, min_periods=horizon).max() - 1
        )
    return frame


def build_timeframe_features(cleaned_dir: Path = CLEANED) -> dict[int, Path]:
    """Build horizon tables from a directory of warehouse-shaped source CSVs."""
    cleaned_dir = Path(cleaned_dir)
    base = _merge_macro_features(
        _add_common_features(_load_base(cleaned_dir)), cleaned_dir
    )
    outputs: dict[int, Path] = {}
    source_columns = {
        "trade_date",
        "gold_close",
        "silver_close",
        "sp500_close",
        "vix_close",
        "dxy_close",
        "fed_funds_rate",
        "real_yield_10y",
        "cpi",
        "gold_return_1d",
        "sp500_return_1d",
        "gold_open",
        "gold_high",
        "gold_low",
        "gold_volume",
        "gold_ohlc_valid_source",
        "source_report_date",
        "cot_net_speculative_position",
        "cot_open_interest",
        "cot_age_days",
    }
    derived_columns = {
        "gold_log_return",
        "gold_range_pct",
        "gold_log_range",
        "gold_volume_log1p",
        "gold_silver_ratio",
        "gold_dxy_return_spread",
        "gold_sp500_return_spread",
        "vix_change",
        "cot_net_oi_ratio",
    }
    macro_columns = {
        column
        for column in base.columns
        if column.startswith("macro_")
        and not any(column.endswith(f"_{candidate}") for candidate in (1, 5, 20))
    }
    for horizon, filename in TIMEFRAMES.items():
        frame = _add_horizon_features(base.copy(), horizon)
        frame[f"yield_shock_x_gold_volatility_{horizon}"] = (
            frame[f"macro_real_yield_change_{horizon}"].abs()
            * frame[f"gold_volatility_{horizon}"]
        )
        horizon_columns = [
            column
            for column in frame.columns
            if column.endswith(f"_{horizon}")
            or column.startswith(f"gold_return_lag_{horizon}")
            or column.startswith(f"gold_momentum_{horizon}")
            or column.startswith(f"gold_volatility_{horizon}")
            or column.startswith(f"gold_range_mean_{horizon}")
            or column.startswith(f"gold_drawdown_{horizon}")
            or column.startswith(f"yield_shock_x_gold_volatility_{horizon}")
        ]
        macro_horizon_columns = {
            column
            for column in base.columns
            if column.startswith("macro_") and column.endswith(f"_{horizon}")
        }
        selected = sorted(
            source_columns
            | derived_columns
            | set(horizon_columns)
            | macro_columns
            | macro_horizon_columns
        )
        output = frame[selected].copy()
        output.insert(1, "horizon_observations", horizon)
        path = cleaned_dir / filename
        output.to_csv(path, index=False)
        training_columns = _training_columns(output)
        model_ready = output.loc[
            output[training_columns].notna().all(axis=1)
        ].reset_index(drop=True)
        if model_ready.empty:
            raise ValueError(f"h={horizon} has no complete rows for model-ready export")
        if model_ready[training_columns].isna().any().any():
            raise ValueError(
                f"h={horizon} model-ready feature columns contain missing values"
            )
        model_ready.to_csv(cleaned_dir / MODEL_READY_TIMEFRAMES[horizon], index=False)
        train_matrix = model_ready[
            ["trade_date", "horizon_observations", *training_columns]
        ]
        train_matrix.to_csv(cleaned_dir / TRAIN_TIMEFRAMES[horizon], index=False)
        outputs[horizon] = path
    return outputs


if __name__ == "__main__":
    for horizon, path in build_timeframe_features().items():
        print(f"h={horizon}: {path}")
