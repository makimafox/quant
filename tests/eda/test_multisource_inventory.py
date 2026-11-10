from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from quant.eda.multisource_inventory import build_project_data_inventory


class MultiSourceInventoryTests(unittest.TestCase):
    def test_empty_or_missing_data_roots_are_safe_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            first = build_project_data_inventory(temp)
            second = build_project_data_inventory(temp)
            self.assertEqual(first, second)
            self.assertEqual(first["schema_version"], "1.0.0")
            self.assertEqual(first["primary_source_datasets"], [])
            self.assertEqual(first["non_source_data_artifacts"], [])
            self.assertEqual(first["derived_observation_level_eda_tables"], [])
            json.dumps(first, sort_keys=True)

    def test_discovers_extra_source_file_hash_coverage_nulls_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "src/quant/data/raw"
            raw.mkdir(parents=True)
            data = raw / "XAUUSD_raw.csv"
            data.write_text(
                "symbol,date,open,high,low,close,volume,source\n"
                "XAUUSD,2024-01-01,10,12,9,11,100,local-provider\n"
                "XAUUSD,2024-01-01,10,12,9,11,,local-provider\n"
                "XAUUSD,2024-01-03,11,13,10,12,110,local-provider\n",
                encoding="utf-8",
            )
            extra = raw / "EXTRA_SERIES_raw.csv"
            extra.write_text("date,value\n2024-01-01,1\n", encoding="utf-8")
            inventory = build_project_data_inventory(root)
            records = {record["path"]: record for record in inventory["primary_source_datasets"]}
            self.assertIn("src/quant/data/raw/EXTRA_SERIES_raw.csv", records)
            record = records["src/quant/data/raw/XAUUSD_raw.csv"]
            self.assertEqual(record["sha256"], hashlib.sha256(data.read_bytes()).hexdigest())
            self.assertEqual(record["rows"], 3)
            self.assertEqual(record["coverage"]["date"]["minimum"], "2024-01-01T00:00:00+00:00")
            self.assertEqual(record["coverage"]["date"]["maximum"], "2024-01-03T00:00:00+00:00")
            self.assertEqual(record["duplicate_key_columns"], ["symbol", "date"])
            self.assertEqual(record["duplicate_key_rows"], 2)
            self.assertEqual(record["missing_by_column"], {"volume": 1})
            self.assertEqual(record["provider"], "local-provider")
            self.assertEqual(record["exploratory_eligibility"], "eligible_under_explicit_exploratory_assumption")
            self.assertEqual(records["src/quant/data/raw/EXTRA_SERIES_raw.csv"]["provider"], "UNKNOWN")
            self.assertEqual(records["src/quant/data/raw/EXTRA_SERIES_raw.csv"]["exploratory_eligibility"], "descriptive_only")

    def test_classifies_sidecars_derived_tables_and_reports_as_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            quality = root / "src/quant/data/cleaned/quality"
            quality.mkdir(parents=True)
            (quality / "audit.csv").write_text("date,status\n2024-01-01,ok\n", encoding="utf-8")
            eda = root / "EDA/Relationships"
            eda.mkdir(parents=True)
            (eda / "Native_Daily_Changes_Panel.csv").write_text(
                "source_label_date,gold_close_utc,gold_log_return_pct\n2024-01-01,2024-01-01T00:00Z,0.1\n",
                encoding="utf-8",
            )
            reports = root / "reports/figures/run"
            reports.mkdir(parents=True)
            (reports / "predictions.csv").write_text("actual,prediction\n1,1\n", encoding="utf-8")
            inventory = build_project_data_inventory(root)
            quality_record = inventory["non_source_data_artifacts"][0]
            self.assertEqual(quality_record["record_class"], "quality_sidecar")
            derived = inventory["derived_observation_level_eda_tables"][0]
            self.assertEqual(derived["record_class"], "derived_observation_table")
            self.assertIn("not an independent feed", derived["source_status"])
            summary = inventory["discovery"]["reports_figures"]
            self.assertEqual(summary["file_count"], 1)
            self.assertEqual(summary["counts_by_format"], {"csv": 1})
            self.assertEqual(summary["unique_content_hash_count"], 1)
            self.assertIn("not independent source feeds", summary["classification"])


if __name__ == "__main__":
    unittest.main()
