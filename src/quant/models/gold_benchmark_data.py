"""Frozen input contract and shared preprocessing for the Gold 117 benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.unified_research_pipeline import _canonical_inputs

CONTRACT_PATH = Path("research/quant/benchmarks/gold_117_feature_contract.json")
CONTRACT_SHA256 = "9d2c36890ec77401f566fb7ce1b770cbcf925e048557bd256f12666d5872ceeb"
LOOKBACK = 8


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_feature_frame(frame: pd.DataFrame, names: list[str]) -> None:
    if len(names) != 117 or len(set(names)) != 117 or list(frame.columns) != names:
        raise ValueError(
            "feature count, names, or order violate the 117-feature registry"
        )
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("all registered features must be numeric")


def validate_predictions(
    expected_ids: np.ndarray, expected_y: np.ndarray, frame: pd.DataFrame
) -> None:
    if not {"sample_id", "actual", "prediction"}.issubset(frame.columns):
        raise ValueError("prediction artifact lacks sample_id, actual, or prediction")
    ids = frame["sample_id"].to_numpy()
    if not np.array_equal(ids, expected_ids) or len(np.unique(ids)) != len(ids):
        raise ValueError(
            "prediction sample IDs do not match the frozen ordered sample IDs"
        )
    if not np.array_equal(frame["actual"].to_numpy(float), expected_y):
        raise ValueError("prediction targets do not match the canonical targets")
    if not np.isfinite(frame["prediction"].to_numpy(float)).all():
        raise ValueError("all predictions must be finite")


def assert_contract_unchanged(contract: dict) -> None:
    """Reject changes to frozen input files before any result is published."""
    if sha256_file(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError("benchmark contract changed during run")
    if (
        sha256_file(Path(contract["feature_registry"]["path"]))
        != contract["feature_registry"]["sha256"]
    ):
        raise ValueError("feature registry changed during run")
    dataset = Path(contract["dataset"]["path"])
    for name, digest in contract["dataset"]["sha256"].items():
        if sha256_file(dataset / name) != digest:
            raise ValueError(f"dataset changed during run: {name}")


@dataclass(frozen=True)
class BenchmarkData:
    contract: dict
    contract_sha256: str
    feature_names: tuple[str, ...]
    windows_by_horizon: dict
    dates: np.ndarray
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    preprocessing_fit_rows: np.ndarray
    closes: np.ndarray
    raw_feature_values: np.ndarray | None = None

    def batch(self, horizon: int, partition: str):
        return self.windows_by_horizon[horizon][partition]


def load_benchmark(
    contract_path: Path = CONTRACT_PATH,
    *,
    feature_frame: pd.DataFrame | None = None,
) -> BenchmarkData:
    """Verify the frozen contract, all dataset bytes, and sample identities before fitting."""
    if sha256_file(contract_path) != CONTRACT_SHA256:
        raise ValueError("benchmark contract hash differs from the frozen version")
    contract = json.loads(contract_path.read_text())
    if (
        contract["protocol_version"] != "gold-117-controlled-v1"
        or contract["mode"] != "CONTROLLED_ARCHITECTURE"
        or contract["lookback"] != 8
        or contract["horizons"] != [1, 5, 20]
    ):
        raise ValueError("controlled benchmark protocol differs from frozen version")
    dataset = Path(contract["dataset"]["path"])
    for filename, digest in contract["dataset"]["sha256"].items():
        if sha256_file(dataset / filename) != digest:
            raise ValueError(f"dataset hash mismatch: {filename}")
    registry_path = Path(contract["feature_registry"]["path"])
    if sha256_file(registry_path) != contract["feature_registry"]["sha256"]:
        raise ValueError("ordered feature registry hash mismatch")
    registry = json.loads(registry_path.read_text())
    names = contract["feature_registry"]["ordered_feature_ids"]
    if [e["feature_id"] for e in registry["features"]] != names or [
        e["column_position"] for e in registry["features"]
    ] != list(range(117)):
        raise ValueError("ordered registry entries do not match contract")
    raw = pd.read_csv(dataset / "X.csv")
    validate_feature_frame(raw, names)
    x, timeline, _, feature_rows, closes, _ = _canonical_inputs(dataset)
    validate_feature_frame(x, names)
    if feature_frame is not None:
        feature_frame = feature_frame.copy()
        if "trade_date" not in feature_frame.columns:
            raise ValueError("rebuilt feature frame requires trade_date")
        feature_frame["trade_date"] = pd.to_datetime(
            feature_frame["trade_date"], errors="coerce"
        )
        if (
            feature_frame["trade_date"].isna().any()
            or feature_frame["trade_date"].duplicated().any()
        ):
            raise ValueError("rebuilt feature dates must be valid and unique")
        validate_feature_frame(feature_frame[names], names)
        metadata = pd.read_csv(
            dataset / "metadata.csv", parse_dates=["feature_observation_date"]
        )
        source_rows = feature_frame.set_index("trade_date")[names]
        aligned = source_rows.reindex(
            pd.DatetimeIndex(metadata.feature_observation_date)
        )
        if len(aligned) != len(feature_rows):
            raise ValueError("rebuilt features do not align with frozen sample rows")
        x = pd.DataFrame(
            np.nan, index=np.arange(len(timeline)), columns=names, dtype=float
        )
        x.iloc[feature_rows] = aligned.replace([np.inf, -np.inf], np.nan).to_numpy(
            float
        )
    boundaries = contract["split"]
    if not (
        0
        == boundaries["train_start"]
        < boundaries["validation_start"]
        < boundaries["evaluation_start"]
        < boundaries["end_exclusive"]
        == len(timeline)
    ):
        raise ValueError("invalid chronological split boundaries")
    split = json.loads((dataset / "development_split.json").read_text())[
        "final_development_split"
    ]
    evaluation_row = split["evaluation_row_indices"][0]
    if boundaries["evaluation_start"] != int(
        feature_rows[evaluation_row]
    ) or boundaries["validation_start"] != int(feature_rows[int(evaluation_row * 0.8)]):
        raise ValueError("split boundaries differ from frozen split rule")
    fit_rows = feature_rows[feature_rows < boundaries["validation_start"]]
    raw_full = x.to_numpy(float)
    train = raw_full[fit_rows]
    if np.any(np.sum(np.isfinite(train), axis=0) == 0):
        raise ValueError("registered feature has no finite training data")
    medians = np.array([np.median(col[np.isfinite(col)]) for col in train.T])
    filled = np.where(np.isfinite(raw_full), raw_full, medians)
    means = filled[fit_rows].mean(axis=0)
    scales = filled[fit_rows].std(axis=0)
    scales[scales == 0] = 1.0
    values = (filled - means) / scales
    available = np.zeros(len(timeline), dtype=bool)
    available[feature_rows] = True
    all_batches = {}
    for h in contract["horizons"]:
        partitions = {}
        for name, start, end, purge in [
            ("train", 0, boundaries["validation_start"], True),
            (
                "validation",
                boundaries["validation_start"],
                boundaries["evaluation_start"],
                True,
            ),
            ("evaluation", boundaries["evaluation_start"], len(timeline), False),
        ]:
            expected = np.array(
                [
                    i
                    for i in range(
                        start + contract["lookback"] - 1, end - h if purge else end
                    )
                    if i + h < len(timeline)
                    and available[i - contract["lookback"] + 1 : i + 1].all()
                ],
                dtype=int,
            )
            ids = np.asarray(contract["sample_ids"][str(h)][name], dtype=int)
            if not np.array_equal(ids, expected) or not len(ids):
                raise ValueError(
                    f"{name} sample IDs differ from frozen horizon {h} contract"
                )
            windows = np.stack(
                [values[i - contract["lookback"] + 1 : i + 1] for i in ids]
            )
            target = np.log(closes[ids + h] / closes[ids])
            if (
                windows.shape != (len(ids), 8, 117)
                or not np.isfinite(windows).all()
                or not np.isfinite(target).all()
            ):
                raise ValueError("invalid controlled model inputs or targets")
            for array in (ids, windows, target):
                array.setflags(write=False)
            partitions[name] = (ids, windows, target)
        all_batches[h] = partitions
    return BenchmarkData(
        contract,
        CONTRACT_SHA256,
        tuple(names),
        all_batches,
        timeline["observation_date"].astype(str).to_numpy(),
        medians,
        means,
        scales,
        fit_rows,
        closes,
    )


def load_snapshot_benchmark(
    market_prices: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    dataset_path: Path,
    train_fraction: float = 0.64,
    validation_fraction: float = 0.16,
    window_years: int = 10,
    common_source_start: str | pd.Timestamp | None = None,
    split_anchor_policy: str = "gold-window",
) -> BenchmarkData:
    """Build targets, windows, and chronological splits from one warehouse snapshot."""
    if (
        not np.isfinite(train_fraction)
        or not np.isfinite(validation_fraction)
        or train_fraction <= 0
        or validation_fraction <= 0
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError("train and validation fractions must be positive and sum below 1")
    if isinstance(window_years, bool) or not isinstance(window_years, int) or window_years < 1:
        raise ValueError("window_years must be a positive integer")
    if split_anchor_policy != "gold-window":
        raise ValueError("split_anchor_policy must be 'gold-window'")

    frozen_contract = json.loads(CONTRACT_PATH.read_text())
    names = frozen_contract["feature_registry"]["ordered_feature_ids"]
    panel = feature_frame.copy()
    if "trade_date" not in panel:
        raise ValueError("snapshot feature frame requires trade_date")
    panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="coerce")
    if panel["trade_date"].isna().any() or panel["trade_date"].duplicated().any():
        raise ValueError("snapshot feature dates must be valid and unique")
    validate_feature_frame(panel[names], names)

    prices = market_prices.loc[
        market_prices["symbol"].astype(str).eq("XAUUSD"),
        ["trade_date", "close", *( ["price_status"] if "price_status" in market_prices else [])],
    ].copy()
    prices["trade_date"] = pd.to_datetime(prices["trade_date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    if "price_status" in prices:
        prices = prices.loc[prices["price_status"].astype(str).eq("observed")]
    prices = prices.loc[
        prices["trade_date"].notna()
        & prices["close"].notna()
        & np.isfinite(prices["close"])
        & prices["close"].gt(0),
        ["trade_date", "close"],
    ].sort_values("trade_date")
    if prices.empty or prices["trade_date"].duplicated().any():
        raise ValueError("snapshot must contain unique, valid observed XAUUSD closes")

    window_end = prices["trade_date"].max()
    window_start = window_end - pd.DateOffset(years=window_years)
    reference_prices = prices.loc[prices["trade_date"].ge(window_start)].reset_index(
        drop=True
    )
    if reference_prices.empty:
        raise ValueError("snapshot has no Gold rows in the configured window")
    reference_rows = len(reference_prices)
    validation_anchor = reference_prices.iloc[
        int(reference_rows * train_fraction)
    ]["trade_date"]
    evaluation_anchor = reference_prices.iloc[
        int(reference_rows * (train_fraction + validation_fraction))
    ]["trade_date"]
    pre_window_rows = int(prices["trade_date"].lt(window_start).sum())
    common_start = (
        pd.Timestamp(common_source_start).normalize()
        if common_source_start is not None
        else window_start
    )
    modeling_start = max(window_start, common_start)
    pre_common_start_rows = int(
        prices["trade_date"].ge(window_start)
        .mul(prices["trade_date"].lt(common_start))
        .sum()
    )
    prices = prices.loc[prices["trade_date"].ge(modeling_start)].reset_index(drop=True)
    if prices.empty:
        raise ValueError("snapshot has no XAUUSD rows inside the requested window")

    timeline = prices["trade_date"].reset_index(drop=True)
    closes = prices["close"].to_numpy(dtype=float)
    raw = (
        panel.set_index("trade_date")[names]
        .reindex(pd.DatetimeIndex(timeline))
        .shift(1)
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=float)
    )
    available = np.isfinite(raw).any(axis=1)
    n_rows = len(timeline)
    train_end = int(timeline.searchsorted(validation_anchor, side="left"))
    validation_end = int(timeline.searchsorted(evaluation_anchor, side="left"))
    if train_end <= LOOKBACK or validation_end - train_end <= LOOKBACK:
        raise ValueError("snapshot is too small for requested temporal splits")
    split = {
        "train_start": 0,
        "validation_start": train_end,
        "evaluation_start": validation_end,
        "end_exclusive": n_rows,
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "evaluation_fraction": 1.0 - train_fraction - validation_fraction,
        "split_anchor_policy": split_anchor_policy,
        "validation_start_date": pd.Timestamp(validation_anchor).strftime("%Y-%m-%d"),
        "evaluation_start_date": pd.Timestamp(evaluation_anchor).strftime("%Y-%m-%d"),
        "split_source": "current repeatable-read warehouse snapshot",
        "window_years": window_years,
        "window_start": window_start.strftime("%Y-%m-%d"),
        "window_end": window_end.strftime("%Y-%m-%d"),
        "common_source_start": common_start.strftime("%Y-%m-%d"),
        "modeling_start": modeling_start.strftime("%Y-%m-%d"),
        "timeline_rows": n_rows,
        "pre_window_xau_rows_excluded_from_modeling": pre_window_rows,
        "pre_common_start_xau_rows_excluded_from_modeling": pre_common_start_rows,
        "warmup_policy": "feature builders receive the full snapshot; only Gold target origins are restricted to the modeling window",
        "purge_rule": "remove horizon observations before validation and evaluation boundaries",
    }

    fit_rows = np.flatnonzero(available & (np.arange(n_rows) < train_end))
    train_values = raw[fit_rows]
    finite_counts = np.isfinite(train_values).sum(axis=0)
    if len(fit_rows) == 0 or np.any(finite_counts == 0):
        missing = [names[i] for i in np.flatnonzero(finite_counts == 0)]
        raise ValueError(f"snapshot training rows lack feature support: {missing}")
    medians = np.nanmedian(train_values, axis=0)
    filled = np.where(np.isfinite(raw), raw, medians)
    means = filled[fit_rows].mean(axis=0)
    scales = filled[fit_rows].std(axis=0)
    scales[scales == 0] = 1.0
    values = (filled - means) / scales

    batches = {}
    for horizon in (1, 5, 20):
        partitions = {}
        for name, start, end, purge in (
            ("train", 0, train_end, True),
            ("validation", train_end, validation_end, True),
            ("evaluation", validation_end, n_rows, False),
        ):
            stop = end - horizon if purge else end - horizon
            first = start + LOOKBACK - 1
            ids = np.asarray(
                [
                    i
                    for i in range(first, stop)
                    if i + horizon < n_rows
                    and available[i - LOOKBACK + 1 : i + 1].all()
                ],
                dtype=int,
            )
            if len(ids) == 0:
                raise ValueError(f"snapshot has no usable {name} samples at h={horizon}")
            windows = np.stack(
                [values[i - LOOKBACK + 1 : i + 1] for i in ids]
            )
            target = np.log(closes[ids + horizon] / closes[ids])
            for array in (ids, windows, target):
                array.setflags(write=False)
            partitions[name] = (ids, windows, target)
        batches[horizon] = partitions

    digest = hashlib.sha256()
    digest.update(timeline.astype(str).to_numpy().tobytes())
    digest.update(closes.tobytes())
    digest.update(np.nan_to_num(raw, nan=np.inf).tobytes())
    contract = {
        "protocol_version": "gold-warehouse-snapshot-v1",
        "mode": "EXPLORATORY_UNVERIFIED_TIMING",
        "lookback": LOOKBACK,
        "horizons": [1, 5, 20],
        "feature_count": len(names),
        "dataset": {"path": str(dataset_path)},
        "split": split,
    }
    return BenchmarkData(
        contract=contract,
        contract_sha256=digest.hexdigest(),
        feature_names=tuple(names),
        windows_by_horizon=batches,
        dates=timeline.dt.strftime("%Y-%m-%d").to_numpy(),
        medians=medians,
        means=means,
        scales=scales,
        preprocessing_fit_rows=fit_rows,
        closes=closes,
        raw_feature_values=raw,
    )
