import numpy as np
import pytest
import hashlib
import json
from pathlib import Path

from quant.eda.features.temporal_diagnostics import (
    first_difference,
    lag_correlation,
    nonoverlap_indices,
    relative_difference,
    next_export_basename,
    sha256_file,
    verify_sha256,
    window_overlap_count,
)


def test_nonoverlap_indices_cover_all_offsets_without_shared_windows():
    for offset in range(4):
        ix = nonoverlap_indices(20, 4, offset)
        assert np.all(np.diff(ix) == 4)
        assert ix[0] == 3 + offset
        assert len(set(ix)) == len(ix)


def test_lag_correlation_preserves_missing_row_spacing():
    corr, n = lag_correlation([1.0, np.nan, 3.0, 4.0, 5.0], 1)
    assert n == 2
    assert corr == pytest.approx(1.0)


def test_lag_correlation_undefined_for_constant_pairs():
    assert lag_correlation([2, 2, 2, 2], 1) == (None, 3)


def test_first_difference_does_not_bridge_missing_rows():
    np.testing.assert_allclose(first_difference([1, 3, np.nan, 8, 10]), [np.nan, 2, np.nan, np.nan, 2], equal_nan=True)


def test_relative_difference_masks_zero_and_near_zero_denominators():
    got = relative_difference([0, 2, 2.00001, 4], denominator_floor=1e-4)
    np.testing.assert_allclose(got, [np.nan, np.nan, 0.000005, 1.99999 / 2.00001], equal_nan=True)


def test_invalid_window_alignment_is_rejected():
    with pytest.raises(ValueError):
        nonoverlap_indices(20, 4, 4)


def test_file_hash_validation_and_export_versioning_preserve_existing(tmp_path):
    p = tmp_path / "figure.png"
    p.write_bytes(b"old export")
    digest = sha256_file(p)
    assert verify_sha256(p, digest)
    assert not verify_sha256(p, "0" * 64)
    assert next_export_basename(tmp_path, "figure") == "figure_v2"
    assert p.read_bytes() == b"old export"


def test_export_versioning_accounts_for_partial_format_set(tmp_path):
    (tmp_path / "figure.svg").write_text("prior")
    assert next_export_basename(tmp_path, "figure") == "figure_v2"


def test_window_overlap_count_handles_adjacent_and_disjoint_windows():
    assert window_overlap_count(20, 1) == 19
    assert window_overlap_count(21, 1) == 20
    assert window_overlap_count(20, 20) == 0
    assert window_overlap_count(21, 21) == 0
    with pytest.raises(ValueError):
        window_overlap_count(0, 1)


def test_diagnostic_replay_is_deterministic():
    values = np.array([1.5, 2.0, np.nan, 5.0, 7.0, 9.0])
    run = lambda: {
        "acf": lag_correlation(values, 2),
        "difference": first_difference(values).tolist(),
        "relative": relative_difference(values, 1e-8).tolist(),
        "offsets": nonoverlap_indices(len(values), 2, 1).tolist(),
    }
    first, second = run(), run()
    assert first["acf"] == second["acf"]
    np.testing.assert_allclose(first["difference"], second["difference"], equal_nan=True)
    np.testing.assert_allclose(first["relative"], second["relative"], equal_nan=True)
    assert first["offsets"] == second["offsets"]


def test_phase76_figure_manifest_hashes_all_retained_exports():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "reports/figures/phase76/figure_manifest.json").read_text())
    assert len([f for f in manifest["figures"] if f["superseded_by"] is None]) == 7
    for figure in manifest["figures"]:
        for output in figure["output_files"]:
            content = (root / output["path"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == output["sha256"]
