import unittest
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from quant.eda.features.contracts import (
    FeatureDefinition,
    HISTORICAL_DESCRIPTIVE_ONLY,
    PIT_VERIFIED,
    align_features_asof,
    build_feature_matrix,
    combine_feature_matrices_asof,
    verify_data_use_authorization,
)
from quant.eda.features.dataset_catalog import build_multi_dataset_feature_registry


def _definition(status=HISTORICAL_DESCRIPTIVE_ONLY):
    return FeatureDefinition(
        feature_id="close_change_1",
        dataset_id="public.market_prices",
        source_columns=("close",),
        formula="log(close_t / close_(t-1))",
        lookback=1,
        required_history=2,
        availability_rule="historical source clock unverified",
        missing_value_policy="preserve warmup NaN",
        hypothesis_id="TEST-DESCRIPTIVE",
        version="1.0.0",
        availability_status=status,
    )


def _source():
    return pd.DataFrame({
        "symbol": ["XAUUSD"] * 3,
        "trade_date": pd.date_range("2026-01-01", periods=3),
        "close": [100.0, 110.0, 121.0],
    })


def _authorization_args():
    path = Path("research/features/data_use_authorization.json").resolve()
    return {
        "data_use_authorization_path": str(path),
        "data_use_authorization_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class FeatureMatrixContractTests(unittest.TestCase):
    def test_catalog_spans_market_macro_and_cot_with_descriptive_status(self):
        registry = build_multi_dataset_feature_registry()
        self.assertEqual(len(registry), 16)
        self.assertEqual({item.dataset_id for item in registry.values()}, {
            "public.market_prices", "public.macro_indicators", "public.cot_positioning"
        })
        self.assertTrue(all(item.availability_status == HISTORICAL_DESCRIPTIVE_ONLY
                            for item in registry.values()))
        self.assertTrue({
            "candle_body_range_fraction", "open_to_prior_close_log_change",
            "log_range_autocorrelation_1_20", "macro_change_acceleration",
            "macro_change_directional_balance_20", "macro_change_volatility_20",
            "cot_noncommercial_spread_share",
        }.issubset(registry))

    def test_builds_reproducible_historical_matrix_with_lineage_metadata(self):
        def transform(frame):
            return pd.DataFrame({"close_change_1": np.log(frame["close"]).diff()}, index=frame.index)

        matrix, manifest = build_feature_matrix(
            _source(), [_definition()], transform,
            dataset_id="public.market_prices", timestamp_column="trade_date",
            instrument_column="symbol", source_snapshot_id="783:783:", **_authorization_args(),
        )
        self.assertEqual(len(matrix), 3)
        self.assertTrue(matrix["availability_status"].eq(HISTORICAL_DESCRIPTIVE_ONLY).all())
        self.assertTrue(matrix["available_at"].isna().all())
        self.assertAlmostEqual(matrix.iloc[-1]["close_change_1@1.0.0"], np.log(1.1), places=14)
        self.assertEqual(len(matrix["lineage_ref"].iloc[-1]), 64)
        self.assertEqual(matrix["source_snapshot_id"].unique().tolist(), ["783:783:"])
        self.assertEqual(manifest["matrix_sha256"], build_feature_matrix(
            _source(), [_definition()], transform,
            dataset_id="public.market_prices", timestamp_column="trade_date",
            instrument_column="symbol", source_snapshot_id="783:783:", **_authorization_args(),
        )[1]["matrix_sha256"])

    def test_rejects_bad_order_duplicate_keys_and_pit_without_evidence(self):
        identity = lambda frame: pd.DataFrame({"close_change_1": frame["close"]}, index=frame.index)
        args = dict(dataset_id="public.market_prices", timestamp_column="trade_date",
                    instrument_column="symbol", source_snapshot_id="s", **_authorization_args())
        with self.assertRaisesRegex(ValueError, "chronological"):
            build_feature_matrix(_source().iloc[::-1], [_definition()], identity, **args)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_feature_matrix(pd.concat([_source(), _source().iloc[[0]]]), [_definition()], identity, **args)
        with self.assertRaisesRegex(ValueError, "available_at"):
            build_feature_matrix(_source(), [_definition(PIT_VERIFIED)], identity,
                                 availability_status=PIT_VERIFIED, available_at_column="available_at", **args)

    def test_verified_asof_alignment_never_uses_future_available_rows(self):
        decisions = pd.DataFrame({
            "instrument_id": ["XAUUSD", "XAUUSD"],
            "decision_time": pd.to_datetime(["2026-01-01T12:00Z", "2026-01-02T12:00Z"], utc=True),
        })
        with TemporaryDirectory() as directory:
            evidence_path = Path(directory) / "availability-review.json"
            evidence_path.write_text(json.dumps({
                "status": PIT_VERIFIED,
                "dataset_id": "public.market_prices",
                "reviewed_by": "independent reviewer",
                "availability_semantics": "Fixture release clock verified for software test.",
            }))
            evidence_sha256 = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            source = pd.DataFrame({
                "symbol": ["XAUUSD", "XAUUSD"],
                "trade_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "close": [10.0, 20.0],
                "available_at": pd.to_datetime(["2026-01-01T13:00Z", "2026-01-02T10:00Z"], utc=True),
            })
            features, feature_manifest = build_feature_matrix(
                source, [_definition(PIT_VERIFIED)],
                lambda frame: pd.DataFrame({"close_change_1": frame["close"]}, index=frame.index),
                dataset_id="public.market_prices", timestamp_column="trade_date",
                instrument_column="symbol", source_snapshot_id="fixture-snapshot",
                availability_status=PIT_VERIFIED, available_at_column="available_at",
                availability_evidence_ref=str(evidence_path), availability_evidence_path=str(evidence_path),
                availability_evidence_sha256=evidence_sha256, availability_reviewer="independent reviewer",
                **_authorization_args(),
            )
            aligned = align_features_asof(decisions, features, feature_manifest=feature_manifest)
            self.assertTrue(pd.isna(aligned.loc[0, "close_change_1@1.0.0"]))
            self.assertEqual(aligned.loc[1, "close_change_1@1.0.0"], 20.0)
        with self.assertRaisesRegex(ValueError, "PIT_VERIFIED"):
            align_features_asof(decisions, features.assign(
                availability_status=HISTORICAL_DESCRIPTIVE_ONLY
            ), feature_manifest=feature_manifest)

    def test_multiple_feature_matrices_combine_only_at_verified_availability_cuts(self):
        decisions = pd.DataFrame({
            "instrument_id": ["XAUUSD", "XAUUSD"],
            "decision_time": pd.to_datetime(["2026-01-01T12:00Z", "2026-01-02T12:00Z"], utc=True),
        })
        with TemporaryDirectory() as directory:
            matrices = {}
            matrix_manifests = {}
            for dataset_id, feature_id, values in (
                ("public.market_prices", "market_signal", [10.0, 11.0]),
                ("public.macro_indicators", "macro_signal", [20.0, 21.0]),
            ):
                evidence_path = Path(directory) / f"{feature_id}.json"
                evidence_path.write_text(json.dumps({
                    "status": PIT_VERIFIED,
                    "dataset_id": dataset_id,
                    "reviewed_by": "independent reviewer",
                    "availability_semantics": "Fixture availability reviewed for software test.",
                }))
                evidence_sha = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
                definition = FeatureDefinition(
                    feature_id=feature_id, dataset_id=dataset_id, source_columns=("close",),
                    formula="software test signal", lookback=0, required_history=1,
                    availability_rule="Fixture available_at is explicitly supplied.",
                    missing_value_policy="No missing fixture input.", hypothesis_id="TEST-ALIGNMENT",
                    version="1.0.0", availability_status=PIT_VERIFIED,
                )
                source = pd.DataFrame({
                    "symbol": ["XAUUSD", "XAUUSD"],
                    "trade_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                    "close": values,
                    "available_at": pd.to_datetime(["2026-01-01T13:00Z", "2026-01-02T10:00Z"], utc=True),
                })
                matrix, matrix_manifest = build_feature_matrix(
                    source, [definition],
                    lambda frame, fid=feature_id: pd.DataFrame({fid: frame["close"]}, index=frame.index),
                    dataset_id=dataset_id, timestamp_column="trade_date", instrument_column="symbol",
                    source_snapshot_id="fixture-snapshot", availability_status=PIT_VERIFIED,
                    available_at_column="available_at", availability_evidence_ref=str(evidence_path),
                    availability_evidence_path=str(evidence_path), availability_evidence_sha256=evidence_sha,
                    availability_reviewer="independent reviewer", **_authorization_args(),
                )
                matrices[dataset_id] = matrix
                matrix_manifests[dataset_id] = matrix_manifest
            combined = combine_feature_matrices_asof(decisions, matrices, feature_manifests=matrix_manifests)
            self.assertTrue(pd.isna(combined.loc[0, "market_signal@1.0.0"]))
            self.assertTrue(pd.isna(combined.loc[0, "macro_signal@1.0.0"]))
            self.assertEqual(combined.loc[1, "market_signal@1.0.0"], 11.0)
            self.assertEqual(combined.loc[1, "macro_signal@1.0.0"], 21.0)
            self.assertEqual(combined.loc[1, "public_market_prices__availability_status"], PIT_VERIFIED)

            mismatched_snapshot = {key: dict(value) for key, value in matrix_manifests.items()}
            mismatched_snapshot["public.macro_indicators"]["source_snapshot_id"] = "other-snapshot"
            with self.assertRaisesRegex(ValueError, "share one source snapshot"):
                combine_feature_matrices_asof(decisions, matrices, feature_manifests=mismatched_snapshot)

            incomplete_decisions = pd.concat([decisions, pd.DataFrame({
                "instrument_id": ["XAGUSD"],
                "decision_time": pd.to_datetime(["2026-01-02T12:00Z"], utc=True),
            })], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "instrument identity mismatch"):
                combine_feature_matrices_asof(incomplete_decisions, matrices, feature_manifests=matrix_manifests)

            mismatched_authorization = {key: dict(value) for key, value in matrix_manifests.items()}
            mismatched_authorization["public.macro_indicators"]["data_use_authorization"] = {
                **mismatched_authorization["public.macro_indicators"]["data_use_authorization"],
                "sha256": "different-authorization",
            }
            with self.assertRaisesRegex(ValueError, "share one authorization context"):
                combine_feature_matrices_asof(decisions, matrices, feature_manifests=mismatched_authorization)

    def test_data_use_authorization_is_dataset_scoped(self):
        path = Path("research/features/data_use_authorization.json").resolve()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        record = verify_data_use_authorization(path=str(path), sha256=sha,
                                               dataset_id="public.market_prices")
        self.assertEqual(record["status"], "OWNER_ATTESTED")
        with self.assertRaisesRegex(ValueError, "not listed"):
            verify_data_use_authorization(path=str(path), sha256=sha,
                                          dataset_id="public.unauthorized")


if __name__ == "__main__":
    unittest.main()
