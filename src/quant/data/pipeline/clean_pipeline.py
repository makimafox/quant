"""Validate 32 raw sources and publish four exploratory CLEAN datasets.

The daily table uses FRED observation dates. Historical release times and
vintages are unavailable in these files, so this is not a PIT model view.
"""

from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import pandas as pd


MARKET = {
    "GC_F": "GC=F", "GSPC": "^GSPC", "ES_F": "ES=F", "SI_F": "SI=F",
    "HG_F": "HG=F", "CL_F": "CL=F", "BZ_F": "BZ=F", "NG_F": "NG=F",
    "VIX": "^VIX", "DX-Y_NYB": "DX-Y.NYB",
}
FRED = (
    "DFF", "DFEDTARU", "DFEDTARL", "DGS2", "DGS10", "DFII10",
    "DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS5", "DGS20", "DGS30",
    "CPIAUCSL", "PCEPI", "UNRATE", "M2SL", "STLFSI4",
    "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLC0A4CBBB",
)
MARKET_FEATURES = {
    "GC=F": "gold_close", "^GSPC": "sp500_close", "SI=F": "silver_close",
    "HG=F": "copper_close", "CL=F": "crude_oil_close",
    "BZ=F": "brent_oil_close", "NG=F": "natgas_close",
    "^VIX": "vix_close", "DX-Y.NYB": "dxy_close",
}
DAILY_FRED = {
    "DFF": "fed_funds_rate", "DGS2": "treasury_2y", "DGS10": "treasury_10y",
    "DFII10": "real_yield_10y",
}
LOW_FREQUENCY = {
    "STLFSI4": "financial_stress_index", "CPIAUCSL": "cpi",
    "PCEPI": "pce_price_index", "UNRATE": "unemployment_rate",
    "M2SL": "m2_money_supply",
}
TREASURY = ("DGS2", "DGS10", "DFII10")
MONTHLY = ("CPIAUCSL", "PCEPI", "UNRATE", "M2SL")
WEEKLY_MAX_AGE_DAYS = 14
TREASURY_MAX_AGE_DAYS = 5
EDA_START_DATE = "2016-08-31"
FEATURE_STATUS = "exploratory_observation_date_aligned_not_pit"
CLEAN_POLICY_VERSION = "observation_date_eda_v1"
AUDIT_COLUMNS = (
    "trade_date", "failed_columns", "mechanism", "source_series", "source_state",
    "used_obs_date", "age_or_period_lag", "rule_id", "detail",
)
OUTLIER_REVIEW_DATES = {"2026-01-26", "2026-01-30"}


def _wide_columns():
    columns = ["trade_date", *MARKET_FEATURES.values(), *DAILY_FRED.values(),
               *LOW_FREQUENCY.values(), "yield_curve_10y_2y", "gold_return_1d",
               "sp500_return_1d", "gold_volume_status", "gold_ohlc_valid",
               "market_availability_status", "outlier_review_status", "feature_status"]
    for feature in (*DAILY_FRED.values(), *LOW_FREQUENCY.values()):
        columns.extend((f"{feature}_obs_date", f"{feature}_age_days",
                        f"{feature}_is_carried", f"{feature}_availability_status"))
    for feature in LOW_FREQUENCY.values():
        columns.append(f"{feature}_skipped_null_period")
    for series in MONTHLY:
        columns.append(f"{LOW_FREQUENCY[series]}_observation_month_lag")
    columns.extend(("yield_curve_10y_2y_is_carried", "yield_curve_10y_2y_age_days"))
    return tuple(columns)


WIDE_COLUMNS = _wide_columns()
CORE_MEASUREMENTS = tuple((*MARKET_FEATURES.values(), *DAILY_FRED.values(),
                           *LOW_FREQUENCY.values()))


class CleanDataPipeline:
    def __init__(self, raw_dir=None, cleaned_dir=None):
        base = Path(__file__).resolve().parents[1]
        self.raw_dir = Path(raw_dir) if raw_dir else base / "raw"
        self.cleaned_dir = Path(cleaned_dir) if cleaned_dir else base / "cleaned"
        self.market = self.macro = self.cot = self.exclusions = None

    def _require(self, files):
        expected = set(files)
        actual = {path.name for path in self.raw_dir.glob("*_raw.csv")}
        if actual != expected:
            raise ValueError(f"Raw inventory mismatch: missing={sorted(expected - actual)}, "
                             f"unexpected={sorted(actual - expected)}")

    @staticmethod
    def _validate_source(df, filename, required, date_col, symbol=None, source=None):
        absent = set(required) - set(df.columns)
        if absent:
            raise ValueError(f"{filename}: missing columns {sorted(absent)}")
        if df.empty:
            raise ValueError(f"{filename}: empty source")
        dates = pd.to_datetime(df[date_col], errors="coerce")
        if dates.isna().any():
            raise ValueError(f"{filename}: {int(dates.isna().sum())} invalid dates")
        if dates.dt.strftime("%Y-%m-%d").duplicated().any():
            raise ValueError(f"{filename}: duplicate observation dates")
        if symbol is not None and not df["symbol"].eq(symbol).all():
            raise ValueError(f"{filename}: unexpected source symbol")
        if source is not None and not df["source"].eq(source).all():
            raise ValueError(f"{filename}: unexpected source provider")

    @staticmethod
    def _numeric(series, filename, column, integer=False):
        tokens = series.astype("string").str.strip()
        missing = tokens.isna() | tokens.isin(("", "."))
        values = pd.to_numeric(tokens.mask(missing), errors="coerce")
        invalid = ~missing & (values.isna() | ~np.isfinite(
            values.to_numpy(dtype=float, na_value=np.nan)))
        if invalid.any():
            raise ValueError(f"{filename}: invalid {column} value {tokens.loc[invalid].iloc[0]!r}")
        if integer:
            noninteger = values.notna() & values.mod(1).ne(0)
            if noninteger.any():
                raise ValueError(f"{filename}: non-integer {column}")
            return values.astype("Int64")
        return values.astype(float)

    def clean_market_prices(self):
        frames = []
        for name, symbol in MARKET.items():
            filename = f"{name}_raw.csv"
            df = pd.read_csv(self.raw_dir / filename, dtype=str, keep_default_na=False)
            self._validate_source(df, filename,
                                  ("date", "symbol", "source", "timestamp_utc", "open", "high",
                                   "low", "close", "adj_close", "volume"),
                                  "date", symbol, "yfinance")
            df["trade_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            timestamp = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
            if timestamp.isna().any():
                raise ValueError(f"{filename}: invalid UTC session-label timestamp")
            df["source_timestamp_th"] = timestamp.dt.tz_convert("Asia/Bangkok").dt.strftime(
                "%Y-%m-%dT%H:%M:%S%z")
            for col in ("open", "high", "low", "close", "adj_close"):
                df[col] = self._numeric(df[col], filename, col)
            df["volume"] = self._numeric(df["volume"], filename, "volume", integer=True)
            valid_close = np.isfinite(df["close"]) & df["close"].ne(0)
            if symbol != "CL=F":
                valid_close &= df["close"] > 0
            df["price_status"] = np.where(valid_close, "observed", "invalid_close")
            # Flag inconsistent OHLC; never fabricate a new high/low. WTI may be negative.
            df["ohlc_valid"] = (
                np.isfinite(df[["open", "high", "low", "close"]]).all(axis=1)
                & df["high"].ge(df[["open", "low", "close"]].max(axis=1))
                & df["low"].le(df[["open", "high", "close"]].min(axis=1))
            )
            zero_status = ("not_applicable" if symbol in ("^VIX", "DX-Y.NYB") else
                           "index_volume_unreported" if symbol == "^GSPC" else "zero_reported")
            df["volume_status"] = np.select(
                [df["volume"].isna(), df["volume"].lt(0).fillna(False),
                 df["volume"].eq(0).fillna(False)],
                ["missing", "invalid_negative", zero_status], default="observed")
            cols = ["trade_date", "symbol", "open", "high", "low", "close",
                    "adj_close", "volume", "price_status", "ohlc_valid", "volume_status",
                    "source_timestamp_th"]
            frames.append(df[cols])
        result = pd.concat(frames, ignore_index=True).sort_values(
            ["symbol", "trade_date"]).reset_index(drop=True)
        self.market = result
        return result

    def clean_macro_indicators(self):
        frames = []
        for series in FRED:
            filename = f"{series}_raw.csv"
            df = pd.read_csv(self.raw_dir / filename, dtype=str, keep_default_na=False)
            self._validate_source(df, filename, ("date", "value", "symbol", "source"),
                                  "date", series, "fred")
            df["obs_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            df["value"] = self._numeric(df["value"], filename, "value")
            df["series_id"] = series
            df["value_status"] = np.where(df["value"].isna(), "source_missing", "observed")
            frames.append(df[["obs_date", "series_id", "value", "value_status"]])
        result = pd.concat(frames, ignore_index=True).sort_values(
            ["series_id", "obs_date"]).reset_index(drop=True)
        self.macro = result
        return result

    def clean_cot_positioning(self):
        df = pd.read_csv(self.raw_dir / "GOLD_COT_raw.csv", dtype=str, keep_default_na=False)
        self._validate_source(df, "GOLD_COT_raw.csv",
                              ("date", "open_interest", "noncomm_long", "noncomm_short",
                               "noncomm_spread", "comm_long", "comm_short", "reportable_long",
                               "reportable_short", "nonreportable_long", "nonreportable_short",
                               "symbol", "source"), "date", "GOLD_COT", "cftc")
        df["report_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["commodity"] = "GOLD"
        numbers = ["open_interest", "noncomm_long", "noncomm_short", "noncomm_spread",
                   "comm_long", "comm_short", "reportable_long", "reportable_short",
                   "nonreportable_long", "nonreportable_short"]
        for col in numbers:
            df[col] = self._numeric(df[col], "GOLD_COT_raw.csv", col, integer=True)
        df["net_speculative_position"] = df["noncomm_long"] - df["noncomm_short"]
        cols = ["report_date", "commodity", "open_interest", "net_speculative_position"] + numbers[1:]
        result = df[cols].sort_values("report_date").reset_index(drop=True)
        self.cot = result
        return result

    @staticmethod
    def _source_index(macro, series):
        frame = macro.loc[macro["series_id"].eq(series), ["obs_date", "value"]]
        valid = frame.loc[frame["value"].notna()]
        return {
            "by_date": dict(zip(frame["obs_date"], frame["value"])),
            "dates": valid["obs_date"].tolist(), "values": valid["value"].tolist(),
            "null_dates": frame.loc[frame["value"].isna(), "obs_date"].tolist(),
            "last_date": frame["obs_date"].iloc[-1],
        }

    @staticmethod
    def _prior(index, trade_date):
        position = bisect_right(index["dates"], trade_date) - 1
        return ((index["dates"][position], index["values"][position])
                if position >= 0 else (None, None))

    @staticmethod
    def _audit_failure(audit, date, column, mechanism, series, state, rule, detail,
                       used_date=None, lag=None):
        audit.append({"trade_date": date, "failed_columns": column,
                      "mechanism": mechanism, "source_series": series,
                      "source_state": state, "used_obs_date": used_date,
                      "age_or_period_lag": lag, "rule_id": rule, "detail": detail})

    def build_quant_daily_features(self):
        """Complete-case gold-session EDA join with source-date provenance."""
        market = self.market if self.market is not None else self.clean_market_prices()
        macro = self.macro if self.macro is not None else self.clean_macro_indicators()
        market_index = {}
        for symbol in MARKET_FEATURES:
            frame = market.loc[market["symbol"].eq(symbol)].sort_values("trade_date").copy()
            valid = frame.loc[frame["price_status"].eq("observed")].copy()
            valid["return_1d"] = valid["close"].pct_change(fill_method=None)
            market_index[symbol] = {
                "by_date": valid.set_index("trade_date").to_dict("index"),
                "all_dates": set(frame["trade_date"]),
            }
        gold_dates = [date for date in market_index["GC=F"]["by_date"]
                      if date >= EDA_START_DATE]
        if not gold_dates:
            raise ValueError("No valid gold sessions in the configured EDA window")
        macro_index = {series: self._source_index(macro, series)
                       for series in (*DAILY_FRED, *LOW_FREQUENCY)}
        treasury_gap_run = dict.fromkeys(TREASURY, 0)
        rows, audit = [], []

        for date in gold_dates:
            row = {"trade_date": date, "feature_status": FEATURE_STATUS,
                   "market_availability_status": "session_label_only_not_bar_end",
                   "outlier_review_status": ("unresolved" if date in OUTLIER_REVIEW_DATES
                                             else "not_flagged")}
            gold = market_index["GC=F"]["by_date"][date]
            row["gold_volume_status"] = gold["volume_status"]
            row["gold_ohlc_valid"] = bool(gold["ohlc_valid"])
            for symbol, feature in MARKET_FEATURES.items():
                observed = market_index[symbol]["by_date"].get(date)
                row[feature] = observed["close"] if observed else np.nan
                if observed is None:
                    state = ("invalid_market_value" if date in market_index[symbol]["all_dates"]
                             else "missing_market_session")
                    self._audit_failure(audit, date, feature, state, symbol, state,
                                        "MARKET_EXACT", "Required market close unavailable")
            row["gold_return_1d"] = gold["return_1d"]
            sp = market_index["^GSPC"]["by_date"].get(date)
            row["sp500_return_1d"] = sp["return_1d"] if sp else np.nan
            for feature, symbol in (("gold_return_1d", "GC=F"),
                                    ("sp500_return_1d", "^GSPC")):
                if not pd.notna(row[feature]) or not np.isfinite(row[feature]):
                    self._audit_failure(audit, date, feature, "missing_derived_return",
                                        symbol, "no_prior_valid_session", "RETURN_NATIVE_CALENDAR",
                                        "Return unavailable on the source's own session calendar")

            co_missing = sum(pd.isna(macro_index[series]["by_date"].get(date))
                             for series in TREASURY)
            for series, feature in DAILY_FRED.items():
                source = macro_index[series]
                raw_value = source["by_date"].get(date)
                state = ("observed" if pd.notna(raw_value) else
                         "source_null" if date in source["by_date"] else
                         "snapshot_edge" if date > source["last_date"] else "no_source_row")
                used_date, used_value = (date, raw_value) if state == "observed" else (None, None)
                carried = False
                if series in TREASURY:
                    treasury_gap_run[series] = 0 if state == "observed" else treasury_gap_run[series] + 1
                    if state != "observed":
                        prior_date, prior_value = self._prior(source, date)
                        age = ((pd.Timestamp(date) - pd.Timestamp(prior_date)).days
                               if prior_date else None)
                        if (state != "snapshot_edge" and prior_date and
                                treasury_gap_run[series] == 1 and age <= TREASURY_MAX_AGE_DAYS
                                and co_missing >= 2):
                            used_date, used_value, carried = prior_date, prior_value, True
                if used_date is None:
                    mechanism = ("snapshot_edge" if state == "snapshot_edge" else
                                 "missing_daily_macro" if series == "DFF" else
                                 "unqualified_treasury_gap")
                    self._audit_failure(audit, date, feature, mechanism, series, state,
                                        "DAILY_EXACT" if series == "DFF" else "TREASURY_BOUNDED",
                                        "No eligible same-date or bounded prior value")
                row[feature] = used_value
                row[f"{feature}_obs_date"] = used_date
                row[f"{feature}_age_days"] = ((pd.Timestamp(date) - pd.Timestamp(used_date)).days
                                                if used_date else None)
                row[f"{feature}_is_carried"] = carried
                row[f"{feature}_availability_status"] = "unverified_release_time"

            for series, feature in LOW_FREQUENCY.items():
                source = macro_index[series]
                used_date, used_value = self._prior(source, date)
                age = ((pd.Timestamp(date) - pd.Timestamp(used_date)).days
                       if used_date else None)
                skipped = bool(used_date and any(used_date < null_date <= date
                                                 for null_date in source["null_dates"]))
                if series == "STLFSI4":
                    allowed = age is not None and age <= WEEKLY_MAX_AGE_DAYS
                    lag, mechanism, rule = age, "expired_weekly", "WEEKLY_14D"
                else:
                    lag = (12 * (int(date[:4]) - int(used_date[:4])) +
                           int(date[5:7]) - int(used_date[5:7])) if used_date else None
                    allowed = lag is not None and 0 <= lag <= 2
                    mechanism, rule = "expired_monthly", "MONTHLY_2_PERIODS"
                    row[f"{feature}_observation_month_lag"] = lag
                if not allowed:
                    state = "outside_coverage" if used_date is None else "expired_observation"
                    self._audit_failure(audit, date, feature,
                                        "outside_source_coverage" if used_date is None else mechanism,
                                        series, state, rule, "No eligible prior non-null observation",
                                        used_date, lag)
                row[feature] = used_value if allowed else None
                row[f"{feature}_obs_date"] = used_date
                row[f"{feature}_age_days"] = age
                row[f"{feature}_is_carried"] = skipped
                row[f"{feature}_availability_status"] = "unverified_release_time"
                row[f"{feature}_skipped_null_period"] = skipped

            if pd.notna(row["treasury_10y"]) and pd.notna(row["treasury_2y"]):
                row["yield_curve_10y_2y"] = row["treasury_10y"] - row["treasury_2y"]
                row["yield_curve_10y_2y_age_days"] = max(
                    row["treasury_10y_age_days"], row["treasury_2y_age_days"])
            else:
                row["yield_curve_10y_2y"] = None
                row["yield_curve_10y_2y_age_days"] = None
            row["yield_curve_10y_2y_is_carried"] = (
                row["treasury_10y_is_carried"] or row["treasury_2y_is_carried"])
            rows.append(row)

        candidate = pd.DataFrame(rows).reindex(columns=WIDE_COLUMNS)
        numeric = candidate.select_dtypes(include="number")
        nonfinite = pd.Series(False, index=candidate.index)
        for column in numeric:
            bad = numeric[column].notna() & ~np.isfinite(
                numeric[column].to_numpy(dtype=float, na_value=np.nan))
            for index in candidate.index[bad]:
                self._audit_failure(audit, candidate.at[index, "trade_date"], column,
                                    "invalid_numeric_value", column, "non_finite",
                                    "FINITE_VALUE", "Numeric value is not finite")
            nonfinite |= bad
        invalid = candidate.isna().any(axis=1) | nonfinite
        excluded_dates = set(candidate.loc[invalid, "trade_date"])
        audited_dates = {item["trade_date"] for item in audit}
        for date in sorted(excluded_dates - audited_dates):
            failed = candidate.loc[candidate["trade_date"].eq(date)].isna().iloc[0]
            self._audit_failure(audit, date, ",".join(failed.index[failed]),
                                "incomplete_required_field", "wide", "missing_metadata",
                                "WIDE_COMPLETE", "Required wide field is null")
        unexpected = audited_dates - excluded_dates
        if unexpected:
            raise ValueError(f"Audit rejected otherwise complete dates: {sorted(unexpected)}")
        result = candidate.loc[~invalid, WIDE_COLUMNS].reset_index(drop=True)
        self.exclusions = pd.DataFrame(audit, columns=AUDIT_COLUMNS).sort_values(
            ["trade_date", "rule_id", "failed_columns"], kind="stable").reset_index(drop=True)
        if (result.empty or result.isna().any().any() or
                result["trade_date"].duplicated().any() or
                pd.Timestamp(result["trade_date"].max()) <
                pd.Timestamp(result["trade_date"].min()) + pd.DateOffset(years=10) or
                len(candidate) != len(result) + len(excluded_dates)):
            raise ValueError("EDA completeness, ten-year coverage or exclusion reconciliation failed")
        return result

    def run_all(self):
        start = time.time()
        filenames = ("cleaned_market_prices.csv", "cleaned_macro_indicators.csv",
                     "cleaned_cot_positioning.csv", "quant_daily_features.csv")
        self._require([*(f"{name}_raw.csv" for name in MARKET),
                       *(f"{series}_raw.csv" for series in FRED), "GOLD_COT_raw.csv"])
        result = {"market_prices": self.clean_market_prices(),
                  "macro_indicators": self.clean_macro_indicators(),
                  "cot_positioning": self.clean_cot_positioning()}
        result["quant_features"] = self.build_quant_daily_features()
        if self.exclusions["trade_date"].isin(result["quant_features"]["trade_date"]).any():
            raise ValueError("Retained and excluded gold dates overlap")

        raw_hashes = {}
        for path in sorted(self.raw_dir.glob("*_raw.csv")):
            with path.open("rb") as handle:
                raw_hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        snapshot_hash = hashlib.sha256(json.dumps(
            raw_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        wide = result["quant_features"]
        manifest = {
            "policy_version": CLEAN_POLICY_VERSION,
            "raw_snapshot_sha256": snapshot_hash,
            "raw_file_sha256": raw_hashes,
            "outputs": {name: {"rows": len(frame), "null_cells": int(frame.isna().sum().sum())}
                        for name, frame in result.items()},
            "candidate_gold_sessions": len(wide) + self.exclusions["trade_date"].nunique(),
            "excluded_gold_dates": sorted(self.exclusions["trade_date"].unique().tolist()),
            "carry_counts": {column: int(wide[column].sum()) for column in wide
                             if column.endswith("_is_carried")},
            "skipped_null_period_counts": {column: int(wide[column].sum()) for column in wide
                                           if column.endswith("_skipped_null_period")},
            "outlier_review_counts": wide["outlier_review_status"].value_counts().to_dict(),
            "availability_mode": FEATURE_STATUS,
        }

        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
        outputs = dict(zip(filenames, result.values()))
        outputs["quality/quant_daily_features_exclusions.csv"] = self.exclusions
        manifest_name = "quality/clean_run_manifest.json"
        artifact_names = (*outputs, manifest_name)
        with tempfile.TemporaryDirectory(prefix=".clean-build-", dir=self.cleaned_dir) as temp:
            stage = Path(temp)
            for name, frame in outputs.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(path, index=False)
                check = pd.read_csv(path)
                if len(check) != len(frame) or list(check.columns) != list(frame.columns):
                    raise ValueError(f"Staged CSV validation failed: {name}")
                if name == "quant_daily_features.csv" and check.isna().any().any():
                    raise ValueError("Staged EDA CSV contains nulls")
            (stage / manifest_name).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
            if json.loads((stage / manifest_name).read_text(encoding="utf-8")) != manifest:
                raise ValueError("Staged manifest validation failed")
            backup = stage / "backup"
            backup.mkdir()
            for name in artifact_names:
                old = self.cleaned_dir / name
                if old.exists():
                    saved = backup / name
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(old, saved)
            (self.cleaned_dir / "quality").mkdir(exist_ok=True)
            published = []
            try:
                for name in artifact_names:
                    (stage / name).replace(self.cleaned_dir / name)
                    published.append(name)
            except Exception:
                for name in published:
                    saved = backup / name
                    if saved.exists():
                        shutil.copy2(saved, self.cleaned_dir / name)
                    else:
                        (self.cleaned_dir / name).unlink(missing_ok=True)
                raise
        stale = self.cleaned_dir / "gold_model_ready.csv"
        if stale.exists():
            stale.unlink()
        for name, frame in result.items():
            print(f"{name}: {len(frame):,} rows, {int(frame.isna().sum().sum()):,} null cells")
        print(f"excluded gold dates: {self.exclusions['trade_date'].nunique():,}")
        print(f"Cleaned 32 sources into 4 datasets in {time.time() - start:.1f}s: {self.cleaned_dir}")
        return result


if __name__ == "__main__":
    CleanDataPipeline().run_all()
