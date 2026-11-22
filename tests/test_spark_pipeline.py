"""Exercise distributed validation using valid and corrupted CSV contracts."""

import csv
from pathlib import Path
import tempfile
import unittest

from pyspark.sql import SparkSession

from quant.data.pipeline.clean_pipeline import FRED
from quant.data.pipeline.db_loader import TABLES
from quant.data.pipeline.spark_validate import validate_datasets


class SparkPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (SparkSession.builder.master("local[2]")
                     .appName("quant-validation-tests")
                     .config("spark.ui.enabled", "false")
                     .config("spark.sql.shuffle.partitions", "2")
                     .getOrCreate())
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        for filename, table, columns, _ in TABLES:
            if table == "macro_indicators":
                rows = []
                for series in FRED:
                    row = dict.fromkeys(columns, "1")
                    row.update(
                        obs_date="2026-01-01",
                        series_id=series,
                        value="",
                        value_status="source_missing",
                    )
                    rows.append(row)
            else:
                rows = [dict.fromkeys(columns, "1")]
            self.write(filename, columns, rows)

    def write(self, filename, columns, rows):
        with (self.directory / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_valid_source_null_is_preserved(self):
        validate_datasets(self.spark, self.directory)

    def test_duplicate_key_blocks_publication(self):
        filename, _, columns, _ = TABLES[0]
        row = dict.fromkeys(columns, "1")
        self.write(filename, columns, [row, row])
        with self.assertRaisesRegex(ValueError, "duplicate primary key"):
            validate_datasets(self.spark, self.directory)

    def test_required_null_and_empty_dataset_fail(self):
        filename, _, columns, _ = TABLES[0]
        row = dict.fromkeys(columns, "1")
        row[columns[-1]] = ""
        for rows in ([row], []):
            with self.subTest(rows=rows):
                self.write(filename, columns, rows)
                with self.assertRaisesRegex(ValueError, "empty dataset or invalid null contract"):
                    validate_datasets(self.spark, self.directory)

    def test_macro_status_must_match_null(self):
        filename, _, columns, _ = TABLES[2]
        row = dict.fromkeys(columns, "1")
        row.update(value="", value_status="observed")
        self.write(filename, columns, [row])
        with self.assertRaisesRegex(ValueError, "invalid null contract"):
            validate_datasets(self.spark, self.directory)


if __name__ == "__main__":
    unittest.main()
