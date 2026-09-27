"""Data contracts for the checked-in raw snapshot and cleaning policy."""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from quant.data.pipeline.clean_pipeline import (
    CORE_MEASUREMENTS, WIDE_COLUMNS, CleanDataPipeline, FRED, MARKET,
)
from quant.data.pipeline.db_loader import TABLES, WarehouseLoader


RAW = Path(__file__).resolve().parents[1] / "src/quant/data/raw"


class CleanPipelineContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (RAW / "GC_F_raw.csv").exists():
            raise unittest.SkipTest("Local raw snapshot is not installed")
        cls.temp = tempfile.TemporaryDirectory()
        cls.pipeline = CleanDataPipeline(RAW, cls.temp.name)
        cls.data = cls.pipeline.run_all()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def test_all_sources_and_keys(self):
        self.assertEqual(len(MARKET) + len(FRED) + 1, 32)
        for name, frame, key in (
            ("market_prices", self.data["market_prices"], ["symbol", "trade_date"]),
            ("macro_indicators", self.data["macro_indicators"], ["series_id", "obs_date"]),
            ("cot_positioning", self.data["cot_positioning"], ["commodity", "report_date"]),
            ("quant_features", self.data["quant_features"], ["trade_date"]),
        ):
            self.assertFalse(frame.duplicated(key).any(), name)
            self.assertFalse(frame[key].isna().any().any(), name)
        self.assertEqual(len(list(Path(self.temp.name).glob("*.csv"))), 4)

    def test_fred_missing_is_preserved(self):
        macro = self.data["macro_indicators"]
        raw_missing = sum(pd.read_csv(RAW / f"{s}_raw.csv")["value"].isna().sum() for s in FRED)
        self.assertEqual(int(macro["value"].isna().sum()), int(raw_missing))
        missing = macro.loc[macro["value"].isna()]
        self.assertTrue(missing["value_status"].eq("source_missing").all())
        dgs20 = macro.loc[macro["series_id"].eq("DGS20") &
                          macro["obs_date"].between("1987-01-01", "1993-09-30")]
        self.assertGreater(len(dgs20), 1700)
        self.assertTrue(dgs20["value"].isna().all())
        for series in ("CPIAUCSL", "UNRATE"):
            row = macro.loc[macro["series_id"].eq(series) &
                            macro["obs_date"].eq("2025-10-01")]
            self.assertEqual(len(row), 1)
            self.assertTrue(row["value"].isna().all())

    def test_market_values_and_flags(self):
        market = self.data["market_prices"]
        wti = market.loc[market["symbol"].eq("CL=F")]
        self.assertTrue(wti["close"].lt(0).any())
        self.assertTrue(wti.loc[wti["close"].lt(0), "price_status"].eq("observed").all())
        raw_gold = pd.read_csv(RAW / "GC_F_raw.csv")
        gold = market.loc[market["symbol"].eq("GC=F")].set_index("trade_date")
        self.assertEqual(int(gold["volume"].eq(0).sum()), int(raw_gold["volume"].eq(0).sum()))
        flagged = gold.loc[~gold["ohlc_valid"]]
        self.assertFalse(flagged.empty)
        example = flagged.iloc[0]
        original = raw_gold.loc[raw_gold["date"].eq(flagged.index[0])].iloc[0]
        self.assertEqual(example["high"], original["high"])
        self.assertEqual(example["low"], original["low"])
        expected_th = pd.to_datetime(raw_gold["timestamp_utc"], utc=True).dt.tz_convert(
            "Asia/Bangkok").dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.assertEqual(gold.loc[raw_gold.iloc[0]["date"], "source_timestamp_th"], expected_th.iloc[0])
        self.assertTrue(gold["source_timestamp_th"].str.endswith("+0700").all())

    def test_cot_exact_raw_values_and_accounting(self):
        raw = pd.read_csv(RAW / "GOLD_COT_raw.csv").set_index("date")
        clean = self.data["cot_positioning"].set_index("report_date")
        self.assertEqual(len(raw), len(clean))
        numbers = ["open_interest", "noncomm_long", "noncomm_short", "noncomm_spread",
                   "comm_long", "comm_short", "reportable_long", "reportable_short",
                   "nonreportable_long", "nonreportable_short", "net_speculative_position"]
        for col in numbers:
            pd.testing.assert_series_equal(raw[col], clean[col].astype("int64"), check_names=False)
        self.assertTrue((clean["net_speculative_position"] ==
                         clean["noncomm_long"] - clean["noncomm_short"]).all())
        self.assertTrue((clean["open_interest"] ==
                         clean["reportable_long"] + clean["nonreportable_long"]).all())
        self.assertTrue((clean["open_interest"] ==
                         clean["reportable_short"] + clean["nonreportable_short"]).all())

    def test_wide_is_complete_eda_projection(self):
        features = self.data["quant_features"].set_index("trade_date")
        self.assertEqual(len(CORE_MEASUREMENTS), 18)
        self.assertEqual(tuple(self.data["quant_features"].columns), WIDE_COLUMNS)
        self.assertFalse(features.isna().any().any())
        self.assertEqual(len(features), 2522)  # frozen local raw snapshot, not a production target
        self.assertTrue(features["feature_status"].eq(
            "exploratory_observation_date_aligned_not_pit").all())
        for column in ("gold_cot_net_spec", "corp_bond_spread", "gold_volume"):
            self.assertNotIn(column, features)
        excluded = set(self.pipeline.exclusions["trade_date"])
        self.assertEqual(excluded, {"2023-11-23", "2025-01-09", "2025-07-04", "2026-09-18"})
        self.assertTrue(set(features.index).isdisjoint(excluded))
        self.assertTrue(self.pipeline.exclusions["rule_id"].notna().all())

    def test_monthly_null_period_is_skipped_with_provenance(self):
        features = self.data["quant_features"].set_index("trade_date")
        for column in ("cpi", "unemployment_rate"):
            self.assertTrue(pd.notna(features.loc["2025-10-15", column]))
            self.assertEqual(features.loc["2025-10-15", f"{column}_obs_date"], "2025-09-01")
            self.assertEqual(features.loc["2025-10-15", f"{column}_age_days"], 44)
            self.assertTrue(features.loc["2025-10-15", f"{column}_skipped_null_period"])
            self.assertEqual(features.loc["2025-10-15", f"{column}_observation_month_lag"], 1)
        self.assertTrue((features["cpi_observation_month_lag"] <= 2).all())
        self.assertTrue((features["financial_stress_index_age_days"] <= 14).all())
        fred_status = [f"{column}_availability_status" for column in
                       ("fed_funds_rate", "treasury_2y", "treasury_10y", "real_yield_10y",
                        "financial_stress_index", "cpi", "pce_price_index",
                        "unemployment_rate", "m2_money_supply")]
        self.assertTrue(features[fred_status].eq("unverified_release_time").all().all())

    def test_treasury_carry_and_derived_values(self):
        features = self.data["quant_features"].set_index("trade_date")
        for column in ("treasury_2y", "treasury_10y", "real_yield_10y"):
            carried = features.loc[features[f"{column}_is_carried"]]
            self.assertFalse(carried.empty)
            self.assertTrue((carried[f"{column}_age_days"] <= 5).all())
            source = self.data["macro_indicators"].set_index(["series_id", "obs_date"])
            series_id = {"treasury_2y": "DGS2", "treasury_10y": "DGS10",
                         "real_yield_10y": "DFII10"}[column]
            for _, row in carried.iterrows():
                self.assertEqual(row[column], source.loc[(series_id, row[f"{column}_obs_date"]), "value"])
        pd.testing.assert_series_equal(
            features["yield_curve_10y_2y"],
            features["treasury_10y"] - features["treasury_2y"],
            check_names=False,
        )

    def test_bad_raw_key_rejected(self):
        bad = pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "value": [1, 2]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.pipeline._validate_source(bad, "fixture.csv", ("date", "value"), "date")

    def test_published_csv_and_manifest_contract(self):
        loader = WarehouseLoader(cleaned_dir=self.temp.name)
        for filename, _, columns, key in TABLES:
            frame = loader._read_contract(Path(self.temp.name) / filename, columns, key)
            self.assertEqual(len(frame), len(self.data[{
                "cleaned_market_prices.csv": "market_prices",
                "cleaned_macro_indicators.csv": "macro_indicators",
                "cleaned_cot_positioning.csv": "cot_positioning",
                "quant_daily_features.csv": "quant_features",
            }[filename]]))
        manifest = json.loads((Path(self.temp.name) / "quality/clean_run_manifest.json").read_text())
        self.assertEqual(len(manifest["raw_file_sha256"]), 32)
        self.assertEqual(manifest["candidate_gold_sessions"], 2526)
        self.assertEqual(manifest["excluded_gold_dates"], sorted(
            self.pipeline.exclusions["trade_date"].unique()))
        self.assertEqual(manifest["outputs"]["quant_features"]["null_cells"], 0)


if __name__ == "__main__":
    unittest.main()
