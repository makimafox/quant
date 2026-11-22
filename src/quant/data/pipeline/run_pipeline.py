"""End-to-End Quant Data Pipeline (ETL).

Unified pipeline runner that orchestrates:
1. Ingest: Fetch raw data from yfinance, FRED, CFTC -> src/quant/data/raw/
2. Clean:  Validate sources, preserve missing, build exploratory and gold views
3. Load:   Reconcile cleaned snapshots into PostgreSQL Warehouse container

Usage:
    # Run full pipeline (Ingest -> Clean -> Load to DB)
    python src/quant/data/pipeline/run_pipeline.py

    # Skip API download (if raw data already exists), just Clean & Load to DB
    python src/quant/data/pipeline/run_pipeline.py --skip-ingest

    # Just load existing cleaned data to DB
    python src/quant/data/pipeline/run_pipeline.py --load-only

    # Check connection to warehouse DB
    python src/quant/data/pipeline/run_pipeline.py --check-db
"""

import argparse
from pathlib import Path
import sys
import time


# Fix Windows console UTF-8 output if needed
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure 'src' is in sys.path so imports work from any working directory
root_dir = Path(__file__).resolve().parents[4]  # src/quant/data/pipeline -> root
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from quant.data.pipeline.raw_ingestion import RawIngestionPipeline  # noqa: E402
from quant.data.pipeline.clean_pipeline import CleanDataPipeline  # noqa: E402
from quant.data.pipeline.db_loader import WarehouseLoader  # noqa: E402


class EndToEndPipeline:
    """Orchestrates Ingest -> Clean -> Load into PostgreSQL Warehouse."""

    def __init__(self):
        self.raw_pipeline = RawIngestionPipeline()
        self.clean_pipeline = CleanDataPipeline()
        self.warehouse_loader = WarehouseLoader()

    def run(
        self,
        skip_ingest: bool = False,
        skip_clean: bool = False,
        skip_load: bool = False,
        skip_existing_raw: bool = False,
        max_retries: int = 2,
    ) -> None:
        total_start = time.time()
        print("\n" + "=" * 75)
        print(">>> STARTING END-TO-END QUANT DATA PIPELINE (ETL)")
        print("=" * 75)

        # -------------------------------------------------------------
        # STAGE 1: INGEST (Raw API Fetching)
        # -------------------------------------------------------------
        if not skip_ingest:
            print("\n" + "-" * 75)
            print("[STAGE 1/3] INGESTING RAW DATA (yfinance, FRED, CFTC)")
            print("-" * 75)
            stage1_start = time.time()
            results = self.raw_pipeline.ingest_catalog(
                skip_existing=skip_existing_raw,
                max_retries=max_retries,
            )
            success_count = sum(
                1 for r in results if r["status"] in ["SUCCESS", "SKIPPED"]
            )
            print(
                f"-> Ingestion finished: {success_count}/{len(results)} series ready in {time.time() - stage1_start:.2f}s"
            )
        else:
            print("\n[STAGE 1/3] Skipped Ingestion (--skip-ingest)")

        # -------------------------------------------------------------
        # STAGE 2: CLEAN (source validation and derived tables)
        # -------------------------------------------------------------
        if not skip_clean:
            print("\n" + "-" * 75)
            print("[STAGE 2/3] CLEANING & BUILDING MASTER DATASET")
            print("-" * 75)
            stage2_start = time.time()
            self.clean_pipeline.run_all()
            print(f"-> Cleaning finished in {time.time() - stage2_start:.2f}s")
        else:
            print("\n[STAGE 2/3] Skipped Cleaning (--skip-clean)")

        # -------------------------------------------------------------
        # STAGE 3: LOAD (PostgreSQL Warehouse Upsert)
        # -------------------------------------------------------------
        if not skip_load:
            print("\n" + "-" * 75)
            print("[STAGE 3/3] LOADING INTO POSTGRESQL WAREHOUSE CONTAINER")
            print("-" * 75)
            stage3_start = time.time()

            if not self.warehouse_loader.check_connection():
                print("\n[!] Error: Could not connect to PostgreSQL Warehouse.")
                print(
                    "    Please make sure Docker container is running: docker compose up -d postgres-warehouse"
                )
                sys.exit(1)

            self.warehouse_loader.load_all()
            print(f"-> Database loading finished in {time.time() - stage3_start:.2f}s")
        else:
            print("\n[STAGE 3/3] Skipped Database Loading (--skip-load)")

        elapsed = time.time() - total_start
        print("\n" + "=" * 75)
        print(f">>> PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f}s!")
        print("=" * 75 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified End-to-End Quant ETL Pipeline (Ingest -> Clean -> Load to PostgreSQL)"
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip fetching from APIs (use existing raw data)",
    )
    parser.add_argument(
        "--skip-clean", action="store_true", help="Skip cleaning pipeline"
    )
    parser.add_argument(
        "--skip-load", action="store_true", help="Skip database ingestion"
    )
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Only load cleaned CSVs to DB (skip ingest and clean)",
    )
    parser.add_argument(
        "--skip-existing-raw",
        action="store_true",
        help="During ingest, skip series that already exist",
    )
    parser.add_argument(
        "--check-db", action="store_true", help="Check database connection and exit"
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retry attempts for API downloads (default: 2)",
    )

    args = parser.parse_args()

    pipeline = EndToEndPipeline()

    if args.check_db:
        pipeline.warehouse_loader.check_connection()
        return

    if args.load_only:
        pipeline.run(skip_ingest=True, skip_clean=True, skip_load=False)
    else:
        pipeline.run(
            skip_ingest=args.skip_ingest,
            skip_clean=args.skip_clean,
            skip_load=args.skip_load,
            skip_existing_raw=args.skip_existing_raw,
            max_retries=args.max_retries,
        )


if __name__ == "__main__":
    main()
