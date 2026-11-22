"""Data contracts for the checked-in raw snapshot and cleaning policy."""

import json
from pathlib import Path
import shutil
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
        # The checked-in provider snapshots include TradingView-labeled OHLC.
        # Do not process them in default test runs while data-use rights are
        # unresolved; exercise cleaning contracts with synthetic fixtures.
        raise unittest.SkipTest(
            "raw-provider integration tests disabled until source-use rights are evidenced"
        )
        cls.temp = tempfile.TemporaryDirectory()
        cls.pipeline = CleanDataPipeline(RAW, cls.temp.name)
        cls.data = cls.pipeline.run_all()
        cls.window_end = cls.data["quant_features"]["trade_date"].max()
        cls.window_start = (pd.Timestamp(cls.window_end) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def test_all_sources_and_keys(self):
        self.assertEqual(len(MARKET) + len(FRED) + 1, 12)
        for name, frame, key in (
            ("market_prices", self.data["market_prices"], ["symbol", "trade_date"]),
            ("macro_indicators", self.data["macro_indicators"], ["series_id", "obs_date"]),
            ("cot_positioning", self.data["cot_positioning"], ["commodity", "report_date"]),
            ("quant_features", self.data["quant_features"], ["trade_date"]),
        ):
            self.assertFalse(frame.duplicated(key).any(), name)
            self.assertFalse(frame[key].isna().any().any(), name)
        self.assertEqual(len(list(Path(self.temp.name).glob("*.csv"))), 4)

    def test_fred_source_nulls_are_preserved_and_traced(self):
        macro = self.data["macro_indicators"]
        raw_missing_keys = set()
        raw_observation_keys = set()
        for series in FRED:
            raw = pd.read_csv(RAW / f"{series}_raw.csv")
            dates = pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            in_cleaned_span = dates.between(macro["obs_date"].min(), macro["obs_date"].max())
            raw_observation_keys.update((series, date) for date in dates[in_cleaned_span])
            raw_missing_keys.update((series, date) for date in dates[raw["value"].isna() & in_cleaned_span])
        cleaned_missing_keys = set(map(tuple, macro.loc[macro["value"].isna(), ["series_id", "obs_date"]].to_numpy()))
        cleaned_observation_keys = set(map(tuple, macro[["series_id", "obs_date"]].to_numpy()))
        self.assertEqual(cleaned_observation_keys, raw_observation_keys)
        self.assertEqual(cleaned_missing_keys, raw_missing_keys)
        self.assertEqual(int(macro["value"].isna().sum()), 111)
        self.assertFalse(macro.drop(columns="value").isna().any().any())
        self.assertTrue(macro["value"].isna().eq(
            macro["value_status"].eq("source_missing")).all())
        self.assertTrue(macro["source_obs_date"].eq(macro["obs_date"]).all())
        self.assertEqual(len(macro.columns), 7)
        self.assertNotIn("age_days", macro.columns)
        self.assertEqual(len(macro), len(raw_observation_keys))
        cpi = macro.loc[macro["series_id"].eq("CPIAUCSL") &
                        macro["obs_date"].eq("2025-10-01")]
        self.assertEqual(len(cpi), 1)
        self.assertTrue(pd.isna(cpi.iloc[0]["value"]))
        self.assertEqual(cpi.iloc[0]["value_status"], "source_missing")
        audit = pd.read_csv(Path(self.temp.name) / "quality/macro_source_missing.csv")
        self.assertEqual(audit["series_id"].value_counts().to_dict(),
                         {"DFII10": 110, "CPIAUCSL": 1})
        cpi_missing = audit.loc[audit["series_id"].eq("CPIAUCSL")].iloc[0]
        self.assertEqual(cpi_missing["obs_date"], "2025-10-01")
        self.assertEqual(cpi_missing["previous_obs_date"], "2025-09-01")
        self.assertEqual(cpi_missing["next_obs_date"], "2025-11-01")
        self.assertTrue(audit["source_state"].eq("source_null").all())
        self.assertTrue(audit["gap_run"].eq(1).all())
        missing_keys = set(map(tuple, macro.loc[macro["value"].isna(),
                                          ["series_id", "obs_date"]].to_numpy()))
        audit_keys = set(map(tuple, audit[["series_id", "obs_date"]].to_numpy()))
        self.assertEqual(missing_keys, audit_keys)

    def test_market_values_and_flags(self):
        market = self.data["market_prices"]
        raw_gold = pd.read_csv(RAW / "XAUUSD_raw.csv")
        gold = market.loc[market["symbol"].eq("XAUUSD")].set_index("trade_date")
        raw_gold_window = raw_gold.loc[raw_gold["date"].between(
            gold.index.min(), gold.index.max())]
        self.assertEqual(int(gold["volume"].eq(0).sum()),
                         int(raw_gold_window["volume"].eq(0).sum()))
        self.assertTrue(gold["ohlc_valid"].all())
        expected_th = pd.to_datetime(raw_gold["timestamp_utc"], utc=True).dt.tz_convert(
            "Asia/Bangkok").dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        first_clean_date = gold.index.min()
        first_raw_row = raw_gold.index[raw_gold["date"].eq(first_clean_date)][0]
        self.assertEqual(gold.loc[first_clean_date, "source_timestamp_th"],
                         expected_th.iloc[first_raw_row])
        self.assertTrue(gold["source_timestamp_th"].str.endswith("+0700").all())
        # Preserve provider labels from the source rows; these labels do not
        # authenticate instrument identity or timestamp semantics.
        raw_metadata = raw_gold_window.set_index("date")
        for column in ("provider_timestamp_raw", "provider_symbol", "source_exchange", "source_interval"):
            expected = raw_metadata[column].reindex(gold.index).fillna("not_supplied").astype(str)
            self.assertEqual(gold[column].astype(str).tolist(), expected.tolist(), column)

    def test_market_cleaning_preserves_provider_metadata_when_present(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp) / "raw"
            shutil.copytree(RAW, raw_dir)
            path = raw_dir / "XAUUSD_raw.csv"
            raw = pd.read_csv(path, dtype=str, keep_default_na=False)
            raw.loc[0, "provider_timestamp_raw"] = "provider-wall-time-example"
            raw.loc[0, "provider_symbol"] = "OANDA:XAUUSD"
            raw.loc[0, "source_exchange"] = "OANDA"
            raw.loc[0, "source_interval"] = "1d"
            raw.to_csv(path, index=False)
            pipeline = CleanDataPipeline(raw_dir, Path(temp) / "clean")
            market = pipeline.clean_market_prices()
            first = market.loc[market["symbol"].eq("XAUUSD")].iloc[0]
            self.assertEqual(first["provider_timestamp_raw"], "provider-wall-time-example")
            self.assertEqual(first["provider_symbol"], "OANDA:XAUUSD")
            self.assertEqual(first["source_exchange"], "OANDA")
            self.assertEqual(first["source_interval"], "1d")

    def test_yfinance_request_echoes_are_kept_separate_from_verified_feed_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            raw_dir = Path(temp) / "raw"
            shutil.copytree(RAW, raw_dir)
            path = raw_dir / "GSPC_raw.csv"
            raw = pd.read_csv(path, dtype=str, keep_default_na=False)
            raw["requested_symbol"] = "^GSPC"
            raw["requested_interval"] = "1d"
            raw.to_csv(path, index=False)

            market = CleanDataPipeline(raw_dir, Path(temp) / "clean").clean_market_prices()
            gspc = market.loc[market["symbol"].eq("^GSPC")]
            self.assertTrue(gspc["provider_symbol"].eq("REQUEST_ECHO:^GSPC").all())
            self.assertTrue(gspc["source_interval"].eq("REQUEST_ECHO:1d").all())
            self.assertTrue(gspc["source"].eq("yfinance").all())

    def test_cot_exact_raw_values_and_accounting(self):
        clean = self.data["cot_positioning"].set_index("report_date")
        raw = pd.read_csv(RAW / "GOLD_COT_raw.csv")
        raw = raw.loc[raw["date"].between(clean.index.min(), clean.index.max())]
        raw = raw.set_index("date")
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

    def test_wide_retains_gold_sessions_with_bounded_asof_features(self):
        features = self.data["quant_features"].set_index("trade_date")
        self.assertEqual(len(CORE_MEASUREMENTS), 8)
        self.assertEqual(tuple(self.data["quant_features"].columns), WIDE_COLUMNS)
        self.assertFalse(features.isna().any().any())
        self.assertGreater(len(features), 0)
        self.assertGreaterEqual(features.index.min(), self.window_start)
        self.assertEqual(features.index.max(), self.window_end)
        self.assertTrue(features["feature_status"].eq(
            "exploratory_observation_date_aligned_not_pit").all())
        for column in ("gold_cot_net_spec", "corp_bond_spread", "gold_volume", "yield_curve_10y_2y"):
            self.assertNotIn(column, features)
        excluded = set(self.pipeline.exclusions["trade_date"])
        self.assertTrue(set(features.index).isdisjoint(excluded))
        self.assertTrue(self.pipeline.exclusions["rule_id"].notna().all())
        raw_gold = pd.read_csv(RAW / "XAUUSD_raw.csv")
        expected = set(raw_gold.loc[raw_gold["date"].between(
            self.window_start, self.window_end), "date"])
        self.assertEqual(set(features.index) | excluded, expected)
        market_audit = pd.read_csv(Path(self.temp.name) / "quality/market_asof_uses.csv")
        carried = sum(int(features[f"{feature}_is_carried"].sum())
                      for feature in ("silver_close", "sp500_close", "vix_close", "dxy_close"))
        self.assertEqual(len(market_audit), carried)
        self.assertTrue(market_audit["age_days"].between(1, 3).all())
        self.assertTrue((market_audit["source_obs_date"] < market_audit["trade_date"]).all())
        for record in market_audit.itertuples(index=False):
            row = features.loc[record.trade_date]
            self.assertEqual(row[f"{record.feature}_obs_date"], record.source_obs_date)
            self.assertEqual(row[f"{record.feature}_age_days"], record.age_days)
            self.assertTrue(row[f"{record.feature}_is_carried"])
            source = self.data["market_prices"].set_index(["symbol", "trade_date"])
            self.assertEqual(row[record.feature],
                             source.loc[(record.symbol, record.source_obs_date), "close"])

    def test_monthly_null_period_is_skipped_with_provenance(self):
        features = self.data["quant_features"].set_index("trade_date")
        column = "cpi"
        self.assertTrue(pd.notna(features.loc["2025-10-15", column]))
        self.assertEqual(features.loc["2025-10-15", f"{column}_obs_date"], "2025-09-01")
        self.assertEqual(features.loc["2025-10-15", f"{column}_age_days"], 44)
        self.assertTrue(features.loc["2025-10-15", f"{column}_skipped_null_period"])
        self.assertTrue(features.loc["2025-10-15", f"{column}_is_carried"])
        self.assertNotIn("cpi_observation_month_lag", features.columns)
        self.assertEqual(len(WIDE_COLUMNS), 45)
        trade_month = pd.to_datetime(features.index).year * 12 + pd.to_datetime(features.index).month
        observed = pd.to_datetime(features["cpi_obs_date"])
        observation_month = observed.dt.year.to_numpy() * 12 + observed.dt.month.to_numpy()
        month_lag = trade_month - observation_month
        self.assertEqual(int(month_lag[features.index.get_loc("2025-10-15")]), 1)
        self.assertTrue(((month_lag >= 0) & (month_lag <= 2)).all())
        fred_status = [f"{col}_availability_status" for col in
                       ("fed_funds_rate", "real_yield_10y", "cpi")]
        self.assertTrue(features[fred_status].eq("unverified_release_time").all().all())

    def test_treasury_carry_and_derived_values(self):
        features = self.data["quant_features"].set_index("trade_date")
        column = "real_yield_10y"
        carried = features.loc[features[f"{column}_is_carried"]]
        self.assertFalse(carried.empty)
        self.assertTrue(carried[f"{column}_age_days"].between(1, 3).all())
        source = self.data["macro_indicators"].set_index(["series_id", "obs_date"])
        series_id = "DFII10"
        for _, row in carried.iterrows():
            self.assertEqual(row[column], source.loc[(series_id, row[f"{column}_obs_date"]), "value"])

    def test_bad_raw_key_rejected(self):
        bad = pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "value": [1, 2]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.pipeline._validate_source(bad, "fixture.csv", ("date", "value"), "date")

    def test_stale_raw_file_rejected(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            Path(raw_dir, "OLD_FUTURES_raw.csv").touch()
            with self.assertRaisesRegex(ValueError, "unexpected.*OLD_FUTURES_raw.csv"):
                CleanDataPipeline(raw_dir=raw_dir)._require(())

    def test_outlier_review_matches_native_gold_returns(self):
        wide = self.data["quant_features"].set_index("trade_date")
        raw_gold = pd.read_csv(RAW / "XAUUSD_raw.csv").sort_values("date")
        raw_gold["return_1d"] = raw_gold["close"].pct_change(fill_method=None)
        window = raw_gold.loc[raw_gold["date"].between(
            wide.index.min(), wide.index.max())]
        q1, q3 = window["return_1d"].quantile([0.25, 0.75])
        outlier_dates = set(window.loc[
            window["return_1d"].lt(q1 - 1.5 * (q3 - q1)) |
            window["return_1d"].gt(q3 + 1.5 * (q3 - q1)), "date"])
        self.assertEqual(set(wide.index[wide["outlier_review_status"].eq("unresolved")]),
                         outlier_dates.intersection(wide.index))
        self.assertGreater(len(outlier_dates.intersection(wide.index)), 0)
        self.assertTrue(wide["outlier_review_status"].isin(
            ("not_flagged", "unresolved")).all())

    def test_native_fred_cadence_rejects_absent_rows(self):
        for series, dates in (
            ("DFF", ["2025-01-01", "2025-01-03"]),
            ("DFII10", ["2025-01-06", "2025-01-08"]),
            ("CPIAUCSL", ["2025-01-01", "2025-03-01"]),
        ):
            with self.subTest(series=series):
                with self.assertRaisesRegex(ValueError, "native-cadence"):
                    self.pipeline._validate_fred_cadence(
                        pd.DataFrame({"obs_date": dates}), series)

    def test_missing_cot_report_week_is_rejected(self):
        raw_row = pd.read_csv(RAW / "GOLD_COT_raw.csv", nrows=1).iloc[0].to_dict()
        with tempfile.TemporaryDirectory() as raw_dir:
            first = dict(raw_row, date="2025-01-07")
            second = dict(raw_row, date="2025-01-21")
            pd.DataFrame([first, second]).to_csv(
                Path(raw_dir) / "GOLD_COT_raw.csv", index=False)
            with self.assertRaisesRegex(ValueError, "weekly report gap"):
                CleanDataPipeline(raw_dir=raw_dir).clean_cot_positioning()

    def test_macro_gaps_are_audited_without_inventing_observations(self):
        for treasury_rows in (
            [("2025-01-01", "1.0"), ("2025-01-02", "."),
             ("2025-01-03", "."), ("2025-01-06", "1.1")],
            [("2025-01-01", "1.0"), ("2025-01-02", ".")],
        ):
            with self.subTest(treasury_rows=treasury_rows):
                with tempfile.TemporaryDirectory() as raw_dir:
                    fixtures = {
                        "DFII10": treasury_rows,
                        "DFF": [("2025-01-01", "4.0")],
                        "CPIAUCSL": [("2025-01-01", "300.0")],
                    }
                    for series, observations in fixtures.items():
                        pd.DataFrame({
                            "date": [date for date, _ in observations],
                            "value": [value for _, value in observations],
                            "symbol": series, "source": "fred", "ingested_at": "test",
                        }).to_csv(Path(raw_dir) / f"{series}_raw.csv", index=False)
                    pipeline = CleanDataPipeline(raw_dir=raw_dir)
                    clean = pipeline.clean_macro_indicators()
                    self.assertTrue(clean["value"].isna().eq(
                        clean["value_status"].eq("source_missing")).all())
                    missing = pipeline.macro_source_missing.loc[
                        pipeline.macro_source_missing["series_id"].eq("DFII10")]
                    self.assertEqual(len(missing), len(treasury_rows) -
                                     sum(value != "." for _, value in treasury_rows))
                    self.assertEqual(set(missing["obs_date"]), set(clean.loc[
                        clean["series_id"].eq("DFII10") & clean["value"].isna(),
                        "obs_date"]))

    def test_published_tables_are_inside_window_with_only_macro_value_nulls(self):
        dates = {
            "market_prices": "trade_date",
            "macro_indicators": "obs_date",
            "cot_positioning": "report_date",
            "quant_features": "trade_date",
        }
        for name, column in dates.items():
            frame = self.data[name]
            if name == "macro_indicators":
                self.assertFalse(frame.drop(columns="value").isna().any().any())
                self.assertTrue(frame["value"].isna().eq(
                    frame["value_status"].eq("source_missing")).all())
            else:
                self.assertFalse(frame.isna().any().any(), name)
            self.assertGreaterEqual(frame[column].min(), self.window_start, name)
            self.assertLessEqual(frame[column].max(), self.window_end, name)
        raw_cot = pd.read_csv(RAW / "GOLD_COT_raw.csv")
        expected_cot_start = raw_cot.loc[raw_cot["date"].between(
            self.window_start, self.window_end), "date"].min()
        self.assertEqual(self.data["cot_positioning"]["report_date"].min(), expected_cot_start)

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
        self.assertEqual(len(manifest["raw_file_sha256"]), 9)
        self.assertEqual(manifest["window_start"], self.window_start)
        self.assertEqual(manifest["window_end"], self.window_end)
        raw_gold = pd.read_csv(RAW / "XAUUSD_raw.csv")
        self.assertEqual(manifest["outside_window_gold_dates"], sorted(
            raw_gold.loc[raw_gold["date"].gt(self.window_end), "date"].unique()))
        features = self.data["quant_features"]
        expected_cpi_seeds = sorted(features.loc[
            features["cpi_obs_date"].lt(self.window_start), "cpi_obs_date"].unique())
        self.assertEqual(manifest["pre_window_seed_obs_dates"]["cpi"], expected_cpi_seeds)
        missing = self.data["macro_indicators"].loc[self.data["macro_indicators"]["value"].isna()]
        self.assertEqual(manifest["macro_source_missing_counts"],
                         missing["series_id"].value_counts().to_dict())
        audit = pd.read_csv(Path(self.temp.name) / "quality/market_asof_uses.csv")
        self.assertEqual(manifest["market_asof_counts"], audit["symbol"].value_counts().to_dict())
        for name, frame in self.data.items():
            self.assertEqual(manifest["outputs"][name]["rows"], len(frame))
            self.assertEqual(manifest["outputs"][name]["null_cells"], int(frame.isna().sum().sum()))
        self.assertEqual(manifest["candidate_gold_sessions"], len(self.data["quant_features"]) + self.pipeline.exclusions["trade_date"].nunique())
        self.assertEqual(manifest["excluded_gold_dates"], sorted(
            self.pipeline.exclusions["trade_date"].unique()))
        self.assertEqual(manifest["outputs"]["quant_features"]["null_cells"], 0)
        self.assertEqual(manifest["outputs"]["macro_indicators"]["null_cells"], 111)
        self.assertTrue(all(item["null_cells"] == 0 for name, item in
                            manifest["outputs"].items() if name != "macro_indicators"))

    def test_warehouse_rejects_invalid_macro_null_status(self):
        columns = next(columns for _, table, columns, _ in TABLES
                       if table == "macro_indicators")
        key = ("series_id", "obs_date")
        with tempfile.TemporaryDirectory() as output_dir:
            path = Path(output_dir) / "cleaned_macro_indicators.csv"
            for value, status, source in ((None, "observed", "fred"),
                                          (123.0, "source_missing", "fred"),
                                          (123.0, "observed", None)):
                row = self.data["macro_indicators"].loc[
                    self.data["macro_indicators"]["value"].notna()].head(1).copy()
                row.loc[:, "value"] = float("nan") if value is None else value
                row.loc[:, "value_status"] = status
                row.loc[:, "source"] = source
                row.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "source-null contract"):
                    WarehouseLoader._read_contract(path, columns, key)


if __name__ == "__main__":
    unittest.main()
