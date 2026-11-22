"""Validate the four real CLEAN datasets on Spark before warehouse publication.

Cleaning retains its existing pandas policy. Spark distributes CSV scans,
primary-key checks and null-contract checks across the configured cluster.
"""

import argparse
from functools import reduce
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

from quant.data.pipeline.clean_pipeline import FRED
from quant.data.pipeline.db_loader import TABLES


def validate_datasets(spark, cleaned_dir):
    for filename, table, columns, key in TABLES:
        path = Path(cleaned_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = spark.read.options(header=True, mode="FAILFAST").csv(str(path)).cache()
        try:
            if tuple(frame.columns) != tuple(columns):
                raise ValueError(f"{filename}: mismatched column contract")
            required = [
                column
                for column in columns
                if not (table == "macro_indicators" and column == "value")
            ]
            invalid = reduce(
                lambda a, b: a | b, (F.col(column).isNull() for column in required)
            )
            if table == "macro_indicators":
                invalid = (
                    invalid
                    | ~F.col("value_status").isin("observed", "source_missing")
                    | (
                        F.col("value").isNull()
                        != (F.col("value_status") == "source_missing")
                    )
                )
            summary = frame.agg(
                F.count("*").alias("rows"),
                F.sum(F.when(invalid, 1).otherwise(0)).alias("invalid_rows"),
            ).first()
            if not summary.rows or summary.invalid_rows:
                raise ValueError(f"{filename}: empty dataset or invalid null contract")
            if frame.groupBy(*key).count().where(F.col("count") > 1).limit(1).count():
                raise ValueError(f"{filename}: duplicate primary key")
            if table == "macro_indicators":
                available_series = {
                    row.series_id
                    for row in frame.select("series_id").distinct().collect()
                }
                missing_series = sorted(set(FRED).difference(available_series))
                if missing_series:
                    raise ValueError(
                        f"{filename}: missing required FRED series: {missing_series}"
                    )
            print(f"[Spark] {table}: {summary.rows:,} rows validated", flush=True)
        finally:
            frame.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cleaned-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "cleaned",
    )
    args = parser.parse_args()
    spark = SparkSession.builder.appName("quant-data-validation").getOrCreate()
    try:
        validate_datasets(spark, args.cleaned_dir)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
