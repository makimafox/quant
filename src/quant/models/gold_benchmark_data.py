"""Frozen input contract and shared preprocessing for the Gold 117 benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant.models.unified_research_pipeline import _canonical_inputs

CONTRACT_PATH = Path('research/quant/benchmarks/gold_117_feature_contract.json')
CONTRACT_SHA256 = '9d2c36890ec77401f566fb7ce1b770cbcf925e048557bd256f12666d5872ceeb'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_feature_frame(frame: pd.DataFrame, names: list[str]) -> None:
    if len(names) != 117 or len(set(names)) != 117 or list(frame.columns) != names:
        raise ValueError('feature count, names, or order violate the 117-feature registry')
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError('all registered features must be numeric')


def validate_predictions(expected_ids: np.ndarray, expected_y: np.ndarray, frame: pd.DataFrame) -> None:
    if not {'sample_id', 'actual', 'prediction'}.issubset(frame.columns):
        raise ValueError('prediction artifact lacks sample_id, actual, or prediction')
    ids = frame['sample_id'].to_numpy()
    if not np.array_equal(ids, expected_ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('prediction sample IDs do not match the frozen ordered sample IDs')
    if not np.array_equal(frame['actual'].to_numpy(float), expected_y):
        raise ValueError('prediction targets do not match the canonical targets')
    if not np.isfinite(frame['prediction'].to_numpy(float)).all():
        raise ValueError('all predictions must be finite')


def assert_contract_unchanged(contract: dict) -> None:
    """Reject changes to frozen input files before any result is published."""
    if sha256_file(CONTRACT_PATH) != CONTRACT_SHA256:
        raise ValueError('benchmark contract changed during run')
    if sha256_file(Path(contract['feature_registry']['path'])) != contract['feature_registry']['sha256']:
        raise ValueError('feature registry changed during run')
    dataset = Path(contract['dataset']['path'])
    for name, digest in contract['dataset']['sha256'].items():
        if sha256_file(dataset / name) != digest:
            raise ValueError(f'dataset changed during run: {name}')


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

    def batch(self, horizon: int, partition: str):
        return self.windows_by_horizon[horizon][partition]


def load_benchmark(contract_path: Path = CONTRACT_PATH) -> BenchmarkData:
    """Verify the frozen contract, all dataset bytes, and sample identities before fitting."""
    if sha256_file(contract_path) != CONTRACT_SHA256:
        raise ValueError('benchmark contract hash differs from the frozen version')
    contract = json.loads(contract_path.read_text())
    if (contract['protocol_version'] != 'gold-117-controlled-v1'
            or contract['mode'] != 'CONTROLLED_ARCHITECTURE' or contract['lookback'] != 8
            or contract['horizons'] != [1, 5, 20]):
        raise ValueError('controlled benchmark protocol differs from frozen version')
    dataset = Path(contract['dataset']['path'])
    for filename, digest in contract['dataset']['sha256'].items():
        if sha256_file(dataset / filename) != digest:
            raise ValueError(f'dataset hash mismatch: {filename}')
    registry_path = Path(contract['feature_registry']['path'])
    if sha256_file(registry_path) != contract['feature_registry']['sha256']:
        raise ValueError('ordered feature registry hash mismatch')
    registry = json.loads(registry_path.read_text())
    names = contract['feature_registry']['ordered_feature_ids']
    if ([e['feature_id'] for e in registry['features']] != names
            or [e['column_position'] for e in registry['features']] != list(range(117))):
        raise ValueError('ordered registry entries do not match contract')
    raw = pd.read_csv(dataset / 'X.csv')
    validate_feature_frame(raw, names)
    x, timeline, _, feature_rows, closes, _ = _canonical_inputs(dataset)
    validate_feature_frame(x, names)
    boundaries = contract['split']
    if not (0 == boundaries['train_start'] < boundaries['validation_start']
            < boundaries['evaluation_start'] < boundaries['end_exclusive'] == len(timeline)):
        raise ValueError('invalid chronological split boundaries')
    split = json.loads((dataset / 'development_split.json').read_text())['final_development_split']
    evaluation_row = split['evaluation_row_indices'][0]
    if (boundaries['evaluation_start'] != int(feature_rows[evaluation_row])
            or boundaries['validation_start'] != int(feature_rows[int(evaluation_row * .8)])):
        raise ValueError('split boundaries differ from frozen split rule')
    fit_rows = feature_rows[feature_rows < boundaries['validation_start']]
    raw_full = x.to_numpy(float)
    train = raw_full[fit_rows]
    if np.any(np.sum(np.isfinite(train), axis=0) == 0):
        raise ValueError('registered feature has no finite training data')
    medians = np.array([np.median(col[np.isfinite(col)]) for col in train.T])
    filled = np.where(np.isfinite(raw_full), raw_full, medians)
    means = filled[fit_rows].mean(axis=0)
    scales = filled[fit_rows].std(axis=0)
    scales[scales == 0] = 1.0
    values = (filled - means) / scales
    available = np.zeros(len(timeline), dtype=bool)
    available[feature_rows] = True
    all_batches = {}
    for h in contract['horizons']:
        partitions = {}
        for name, start, end, purge in [
            ('train', 0, boundaries['validation_start'], True),
            ('validation', boundaries['validation_start'], boundaries['evaluation_start'], True),
            ('evaluation', boundaries['evaluation_start'], len(timeline), False),
        ]:
            expected = np.array([i for i in range(start + contract['lookback'] - 1, end - h if purge else end)
                                 if i + h < len(timeline) and available[i-contract['lookback']+1:i+1].all()], dtype=int)
            ids = np.asarray(contract['sample_ids'][str(h)][name], dtype=int)
            if not np.array_equal(ids, expected) or not len(ids):
                raise ValueError(f'{name} sample IDs differ from frozen horizon {h} contract')
            windows = np.stack([values[i-contract['lookback']+1:i+1] for i in ids])
            target = np.log(closes[ids+h] / closes[ids])
            if windows.shape != (len(ids), 8, 117) or not np.isfinite(windows).all() or not np.isfinite(target).all():
                raise ValueError('invalid controlled model inputs or targets')
            for array in (ids, windows, target):
                array.setflags(write=False)
            partitions[name] = (ids, windows, target)
        all_batches[h] = partitions
    return BenchmarkData(contract, CONTRACT_SHA256, tuple(names), all_batches,
                         timeline['observation_date'].astype(str).to_numpy(), medians, means, scales, fit_rows)
