"""Offset-aware overlap diagnostics on frozen Phase75 market/macro matrices."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('.')
DATA = ROOT / 'research/features/matrices/2026-11-13_snapshot_783'
SPECS = {
    'market_prices': [
        'realized_volatility_20@1.0.0', 'parkinson_volatility_20@1.0.0',
        'garman_klass_volatility_20@1.0.0', 'price_directional_balance_20@1.0.0',
        'price_path_efficiency_20@1.0.0', 'log_range_autocorrelation_1_20@1.0.0',
    ],
    'macro_indicators': [
        'macro_change_directional_balance_20@1.0.0', 'macro_change_volatility_20@1.0.0',
    ],
}


def corr(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    x, y = a[valid], b[valid]
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {'n_pairs': n, 'r': None}
    return {'n_pairs': n, 'r': float(np.corrcoef(x, y)[0, 1])}


def acf(values, lag):
    return corr(values[:-lag], values[lag:]) if len(values) > lag else {'n_pairs': 0, 'r': None}


def read(name):
    with (DATA / name).open(newline='') as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        return float(value) if value not in ('', None) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def analyze_matrix(dataset, feature_ids, registry):
    rows = read(dataset + '.csv')
    groups = {}
    for row in rows:
        groups.setdefault(row['instrument_id'], []).append(row)
    results = []
    for instrument, group in sorted(groups.items()):
        group.sort(key=lambda row: row['observation_timestamp'])
        for feature in feature_ids:
            definition = registry[feature]
            values = np.array([number(row.get(feature, '')) for row in group])
            finite = np.isfinite(values)
            lookback = int(definition.get('lookback') or 0)
            span = int(definition.get('required_history') or max(lookback, 1))
            if feature.startswith('realized_volatility') or feature.startswith('price_directional') or feature.startswith('price_path'):
                unit = '20 log returns; raw close source span is 21 rows'
            elif feature.startswith('log_range_autocorrelation'):
                unit = '20 adjacent log-range pairs; raw range source span is 21 rows'
            elif dataset == 'macro_indicators':
                unit = '20 native changes; raw level source span is 21 rows'
            else:
                unit = 'OHLC source rows'
            result = {
                'dataset': dataset, 'instrument': instrument, 'feature': feature,
                'source_rows': len(group), 'valid_rows': int(finite.sum()),
                'missing_rows': int((~finite).sum()), 'formula': definition.get('formula'),
                'lookback_feature_inputs': lookback, 'required_history_source_rows': span,
                'feature_input_unit': unit,
                'acf_overlapping': {str(lag): acf(values, lag) for lag in (1, 5, 20, 21, 40, 42)},
            }
            offsets = []
            for offset in range(span):
                positions = np.arange(offset, len(values), span)
                sampled = values[positions]
                offsets.append({
                    'offset_source_rows': offset,
                    'selected_rows': int(len(positions)),
                    'valid': int(np.isfinite(sampled).sum()),
                    'acf_adjacent_disjoint_windows': acf(sampled, 1),
                    'acf_elapsed_source_span_rows': acf(values, span),
                })
            estimates = [entry['acf_adjacent_disjoint_windows']['r'] for entry in offsets
                         if entry['acf_adjacent_disjoint_windows']['r'] is not None]
            result['nonoverlap_by_offset'] = offsets
            result['nonoverlap_offset_summary'] = {
                'offsets': span, 'source_window_span_rows': span,
                'valid_offset_acf_count': len(estimates),
                'median_adjacent_disjoint_acf': float(np.median(estimates)) if estimates else None,
                'range': [float(min(estimates)), float(max(estimates))] if estimates else None,
                'comparison_note': (
                    f'Adjacent sampled endpoints are {span} source rows apart using required_history; '
                    'raw source-row spans do not overlap, but this does not imply statistical independence.'
                ),
            }
            split = len(values) // 2
            result['chronological_halves'] = {
                'first': {'rows': split, 'acf1': acf(values[:split], 1), 'acf_span': acf(values[:split], span)},
                'second': {'rows': len(values) - split, 'acf1': acf(values[split:], 1), 'acf_span': acf(values[split:], span)},
            }
            results.append(result)
    return rows, results


def main():
    phase75_manifest_path = ROOT / 'research/quant/phase75/reproducibility_manifest.json'
    phase75_manifest_bytes = phase75_manifest_path.read_bytes()
    phase75_manifest = json.loads(phase75_manifest_bytes)
    input_paths = [
        'research/features/matrices/2026-11-13_snapshot_783/manifest.json',
        'research/features/matrices/2026-11-13_snapshot_783/market_prices.csv',
        'research/features/matrices/2026-11-13_snapshot_783/macro_indicators.csv',
        'research/features/matrices/2026-11-13_snapshot_783/feature_registry.json',
    ]
    source_verification = {}
    for relative in input_paths:
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        expected = phase75_manifest['inputs_sha256'].get(relative)
        source_verification[relative] = {'expected_sha256': expected, 'actual_sha256': actual, 'match': expected == actual}
    if not all(item['match'] for item in source_verification.values()):
        raise RuntimeError('Phase75 source hash mismatch; refusing overlap analysis')
    registry_records = json.loads((DATA / 'feature_registry.json').read_text())
    registry = {item['feature_id'] + '@' + item['version']: item for item in registry_records}
    all_results = []
    source_hashes = {}
    for dataset, feature_ids in SPECS.items():
        for feature in feature_ids:
            if feature not in registry:
                raise ValueError(f'feature not in frozen registry: {feature}')
        _, results = analyze_matrix(dataset, feature_ids, registry)
        all_results.extend(results)
        source_hashes[dataset + '.csv'] = hashlib.sha256((DATA / (dataset + '.csv')).read_bytes()).hexdigest()
    source_hashes['manifest.json'] = hashlib.sha256((DATA / 'manifest.json').read_bytes()).hexdigest()
    source_hashes['feature_registry.json'] = hashlib.sha256((DATA / 'feature_registry.json').read_bytes()).hexdigest()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    # Raw values are intentionally absent from the frozen feature matrix. Keep the limitation explicit.
    result = {
        'phase': 76,
        'analysis_type': 'descriptive_overlap_diagnostics',
        'data_source': 'authorized Phase75 market and macro feature matrices; no warehouse observations used (separate read-only fingerprint check excluded)',
        'snapshot_id': manifest.get('database_snapshot_id'),
        'input_hashes_sha256': source_hashes,
        'phase75_source_verification': source_verification,
        'phase75_manifest_sha256': hashlib.sha256(phase75_manifest_bytes).hexdigest(),
        'configuration': {
            'features': {dataset: feature_ids for dataset, feature_ids in SPECS.items()},
            'lags_source_rows': [1, 5, 20, 21, 40, 42],
            'nonoverlap_endpoint_spacing': 'registered required_history source rows; all offsets 0..required_history-1',
            'missingness': 'preserved source positions; pairwise finite only; no bridging',
            'segments': 'timestamp-ordered halves within each instrument/series, descriptive only',
            'aggregation': 'none across instruments or datasets',
        },
        'feature_results': all_results,
        'underlying_close_return_results': [
            {'status': 'UNAVAILABLE', 'reason': 'Frozen Phase75 matrix omits raw OHLC close values; all raw close return ACFs undefined.'}
        ],
        'mechanical_reference': {
            'equal_weight_rolling_mean_iid_theoretical_adjacent_correlation': '(W-1)/W',
            'W20_value': 0.95,
            'applicability': 'Conceptual benchmark only for equal-weight rolling means of IID finite-variance inputs. Not applicable as a quantitative benchmark for nonlinear rolling volatility or dependent inputs.',
        },
        'interpretation': (
            'Offset sampling uses required_history, not merely lookback: 20 return inputs commonly span 21 raw source rows. '
            'All offsets and matched source-row lags are reported. Disjoint raw source rows do not guarantee statistical independence. '
            'Feature matrices omit raw market/macro inputs; input-level dependence cannot be estimated from this snapshot. '
            'All results are descriptive, unpooled, and non-predictive.'
        ),
    }
    output = ROOT / 'research/quant/phase76/overlap_analysis.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output), 'feature_series': len(all_results), 'snapshot_id': result['snapshot_id']}))


if __name__ == '__main__':
    main()
