"""Inventory archived real Gold snapshots for a sealed future test period."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

SNAPSHOTS = Path('research/features/matrices')
BENCHMARK = Path('reports/models/gold/online-40')
OUT_JSON = 'prospective_data_inventory.json'
OUT_CSV = 'prospective_data_inventory.csv'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = output / OUT_JSON, output / OUT_CSV
    if json_path.exists() or csv_path.exists():
        raise FileExistsError('refusing to overwrite prospective inventory')
    timeline_path = Path('data/processed/gold-model-dataset-all-features-timeline/canonical_timeline.csv')
    timeline = pd.read_csv(timeline_path, parse_dates=['observation_date'])
    predictions = pd.read_csv(BENCHMARK / 'predictions.csv', usecols=['horizon', 'sample_id'])
    max_target = int((predictions.sample_id + predictions.horizon).max())
    evaluation_end = timeline.iloc[max_target].observation_date.date().isoformat()
    rows = []
    for directory in sorted(SNAPSHOTS.glob('*')):
        if not directory.is_dir() or not (directory / 'manifest.json').is_file():
            continue
        manifest = json.loads((directory / 'manifest.json').read_text())
        matrices = manifest.get('matrix_files', {})
        record = matrices.get('market_prices')
        if not record:
            continue
        source = directory / record['path']
        actual_hash = sha256(source)
        if actual_hash != record['sha256']:
            raise ValueError(f"snapshot file hash mismatch: {source}")
        market = pd.read_csv(source, usecols=['instrument_id', 'observation_timestamp', 'availability_status', 'available_at'])
        gold = market.loc[market.instrument_id.astype(str).str.upper().eq('XAUUSD')].copy()
        if gold.empty:
            raise ValueError(f'no XAUUSD rows in {source}')
        dates = pd.to_datetime(gold.observation_timestamp, errors='coerce')
        if dates.isna().any():
            raise ValueError(f'invalid Gold date in {source}')
        end = dates.max().date().isoformat()
        gold_statuses = sorted(gold.availability_status.dropna().astype(str).unique().tolist())
        available_count = int(gold.available_at.notna().sum())
        rows.append({
            'snapshot': directory.name,
            'snapshot_started_at': manifest.get('snapshot_started_at'),
            'database_snapshot_id': manifest.get('database_snapshot_id'),
            'market_prices_sha256': actual_hash,
            'gold_rows': len(gold),
            'gold_first_observation': dates.min().date().isoformat(),
            'gold_last_observation': end,
            'evaluation_target_end': evaluation_end,
            'gold_rows_after_evaluation_target_end': int((dates.dt.date > pd.Timestamp(evaluation_end).date()).sum()),
            'availability_statuses': '|'.join(gold_statuses),
            'available_at_nonnull_rows': available_count,
            'predictive_status': manifest.get('predictive_status', 'not_recorded'),
            'alignment_status': manifest.get('alignment_status', 'not_recorded'),
            'eligible_for_untouched_test': bool(end > evaluation_end and available_count == len(gold)
                                                and all(v == 'POINT_IN_TIME_VERIFIED' for v in gold_statuses)
                                                and str(manifest.get('predictive_status', '')).startswith('ELIGIBLE')),
        })
    if not rows:
        raise ValueError('no archived Gold source snapshots found')
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    result = {
        'evaluation_target_end': evaluation_end,
        'snapshots_checked': len(frame),
        'all_snapshot_hashes_match_manifest': True,
        'eligible_snapshot_count': int(frame.eligible_for_untouched_test.sum()),
        'latest_gold_observation_across_checked_snapshots': frame.gold_last_observation.max(),
        'status': 'NO_ELIGIBLE_POST_EVALUATION_GOLD_DATA' if not frame.eligible_for_untouched_test.any() else 'ELIGIBLE_POST_EVALUATION_GOLD_DATA_FOUND',
        'scope': 'Archived research/features/matrices snapshots only; this does not query a live source database or establish availability outside these snapshots.',
        'snapshots': rows,
    }
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('evaluation_target_end', 'snapshots_checked', 'eligible_snapshot_count', 'latest_gold_observation_across_checked_snapshots', 'status')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
