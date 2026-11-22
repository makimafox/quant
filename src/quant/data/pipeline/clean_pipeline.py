"""Validate twelve raw sources and publish four ten-year exploratory datasets.

Source-clean macro rows retain source-null observations. The gold-session table
uses bounded last-known features with provenance, not fabricated observations.
Historical release times and vintages are unavailable: this is not PIT-safe.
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
    "XAUUSD": "XAUUSD",
    "XAGUSD": "XAGUSD",
    "GSPC": "^GSPC",
    "VIX": "^VIX",
    "DX-Y_NYB": "DX-Y.NYB",
}
FRED = ("DFII10", "DGS10", "DFF", "DFEDTARU", "DFEDTARL", "CPIAUCSL")
MARKET_FEATURES = {
    "XAUUSD": "gold_close",
    "XAGUSD": "silver_close",
    "^GSPC": "sp500_close",
    "^VIX": "vix_close",
    "DX-Y.NYB": "dxy_close",
}
DAILY_FRED = {
    "DFF": "fed_funds_rate",
    "DFII10": "real_yield_10y",
}
LOW_FREQUENCY = {
    "CPIAUCSL": "cpi",
}
TREASURY = ("DFII10",)
TREASURY_MAX_AGE_DAYS = 3
MARKET_MAX_AGE_DAYS = 3
DFF_MAX_AGE_DAYS = 3
FEATURE_STATUS = "exploratory_observation_date_aligned_not_pit"
CLEAN_POLICY_VERSION = "observation_date_eda_v9_six_fred_sources"
REQUEST_ECHO_PREFIX = "REQUEST_ECHO:"
AUDIT_COLUMNS = (
    "trade_date",
    "failed_columns",
    "mechanism",
    "source_series",
    "source_state",
    "used_obs_date",
    "age_or_period_lag",
    "rule_id",
    "detail",
)


def _wide_columns():
    columns = [
        "trade_date",
        *MARKET_FEATURES.values(),
        *DAILY_FRED.values(),
        *LOW_FREQUENCY.values(),
        "gold_return_1d",
        "sp500_return_1d",
        "gold_volume_status",
        "gold_ohlc_valid",
        "market_availability_status",
        "outlier_review_status",
        "feature_status",
    ]
    for symbol, feature in MARKET_FEATURES.items():
        if symbol != "XAUUSD":
            columns.extend(
                (
                    f"{feature}_obs_date",
                    f"{feature}_age_days",
                    f"{feature}_is_carried",
                    f"{feature}_availability_status",
                )
            )
    for feature in (*DAILY_FRED.values(), *LOW_FREQUENCY.values()):
        columns.extend(
            (
                f"{feature}_obs_date",
                f"{feature}_age_days",
                f"{feature}_is_carried",
                f"{feature}_availability_status",
            )
        )
    for feature in LOW_FREQUENCY.values():
        columns.append(f"{feature}_skipped_null_period")
    return tuple(columns)


def _market_source_windows(market, *, years=10):
    """Keep each market source's own recent window instead of anchoring to gold.

    The derived wide feature table is intentionally gold-session aligned. The
    source-level market table must preserve each instrument's own latest rows.
    """
    windows = {}
    frames = []
    for symbol, frame in market.groupby("symbol", sort=True):
        end = str(frame["trade_date"].max())
        start = (pd.Timestamp(end) - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
        selected = frame.loc[frame["trade_date"].between(start, end)].copy()
        if selected.empty:
            raise ValueError(
                f"{symbol}: no market observations in its {years}-year source window"
            )
        windows[str(symbol)] = {
            "window_start": start,
            "window_end": end,
            "rows": int(len(selected)),
            "latest_source_label": end,
        }
        frames.append(selected)
    if not frames:
        raise ValueError("market source window input is empty")
    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["symbol", "trade_date"], kind="stable")
        .reset_index(drop=True)
    )
    return result, windows


WIDE_COLUMNS = _wide_columns()
CORE_MEASUREMENTS = tuple(
    (*MARKET_FEATURES.values(), *DAILY_FRED.values(), *LOW_FREQUENCY.values())
)


class CleanDataPipeline:
    def __init__(self, raw_dir=None, cleaned_dir=None):
        base = Path(__file__).resolve().parents[1]
        self.raw_dir = Path(raw_dir) if raw_dir else base / "raw"
        self.cleaned_dir = Path(cleaned_dir) if cleaned_dir else base / "cleaned"
        self.market = self.macro = self.cot = self.exclusions = None
        self.macro_source_missing = self.market_asof_uses = None
        self.macro_last_dates = {}

    def _require(self, files):
        expected = set(files)
        actual = {path.name for path in self.raw_dir.glob("*_raw.csv")}
        missing = expected - actual
        unexpected = actual - expected
        if missing or unexpected:
            raise ValueError(
                f"Raw inventory mismatch: missing {sorted(missing)}; "
                f"unexpected {sorted(unexpected)}"
            )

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
        invalid = ~missing & (
            values.isna() | ~np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        )
        if invalid.any():
            raise ValueError(
                f"{filename}: invalid {column} value {tokens.loc[invalid].iloc[0]!r}"
            )
        if integer:
            noninteger = values.notna() & values.mod(1).ne(0)
            if noninteger.any():
                raise ValueError(f"{filename}: non-integer {column}")
            return values.astype("Int64")
        return values.astype(float)

    @staticmethod
    def _validate_fred_cadence(df, series):
        dates = pd.to_datetime(df["obs_date"])
        if series in {"DFF", "DFEDTARU", "DFEDTARL"}:
            expected = pd.date_range(dates.min(), dates.max(), freq="D")
            actual = pd.DatetimeIndex(dates)
        elif series in {"DFII10", "DGS10"}:
            expected = pd.bdate_range(dates.min(), dates.max())
            actual = pd.DatetimeIndex(dates)
        else:
            expected = pd.period_range(dates.min(), dates.max(), freq="M")
            actual = pd.PeriodIndex(dates, freq="M")
            if not dates.dt.is_month_start.all():
                raise ValueError(
                    f"{series}: monthly observation dates must start the month"
                )
        if not actual.equals(expected):
            raise ValueError(f"{series}: missing or unexpected native-cadence dates")

    def clean_market_prices(self):
        frames = []
        for name, symbol in MARKET.items():
            filename = f"{name}_raw.csv"
            df = pd.read_csv(self.raw_dir / filename, dtype=str, keep_default_na=False)
            self._validate_source(
                df,
                filename,
                (
                    "date",
                    "symbol",
                    "source",
                    "timestamp_utc",
                    "open",
                    "high",
                    "low",
                    "close",
                    "adj_close",
                    "volume",
                    "ingested_at",
                ),
                "date",
                symbol,
                "tradingview" if symbol in ("XAUUSD", "XAGUSD") else "yfinance",
            )
            df["trade_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime(
                "%Y-%m-%d"
            )
            # Optional provider metadata is preserved when available. Legacy snapshots
            # remain readable and explicitly record absent values as not_supplied.
            for metadata_column in (
                "provider_timestamp_raw",
                "provider_symbol",
                "source_exchange",
                "source_interval",
            ):
                if metadata_column not in df.columns:
                    df[metadata_column] = "not_supplied"
                else:
                    df[metadata_column] = (
                        df[metadata_column].fillna("not_supplied").astype(str)
                    )
                    df.loc[df[metadata_column].str.strip().eq(""), metadata_column] = (
                        "not_supplied"
                    )
            if df["source"].iloc[0] == "yfinance":
                request_fields = ("requested_symbol", "requested_interval")
                if all(column in df.columns for column in request_fields):
                    requests = {}
                    for column in request_fields:
                        values = df[column].astype(str).str.strip()
                        unique = set(values)
                        if len(unique) != 1 or not next(iter(unique)):
                            raise ValueError(
                                f"{filename}: conflicting or empty {column} request echo"
                            )
                        requests[column] = next(iter(unique))
                    if requests["requested_symbol"] != symbol:
                        raise ValueError(
                            f"{filename}: requested symbol does not match canonical market key"
                        )
                    if requests["requested_interval"].casefold() in {
                        "not_supplied",
                        "not supplied",
                        "unknown",
                        "none",
                        "null",
                    }:
                        raise ValueError(f"{filename}: requested interval is missing")
                    for column in ("provider_symbol", "source_interval"):
                        current = df[column].astype(str).str.strip()
                        allowed = {
                            "",
                            "not_supplied",
                            "not supplied",
                            "unknown",
                            "none",
                            "null",
                        }
                        if not current.str.casefold().isin(allowed).all():
                            raise ValueError(
                                f"{filename}: unverified yfinance {column} must remain a request echo"
                            )
                    df["provider_symbol"] = (
                        REQUEST_ECHO_PREFIX + requests["requested_symbol"]
                    )
                    df["source_interval"] = (
                        REQUEST_ECHO_PREFIX + requests["requested_interval"]
                    )
            timestamp = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
            if timestamp.isna().any():
                raise ValueError(f"{filename}: invalid UTC session-label timestamp")
            df["source_timestamp_th"] = timestamp.dt.tz_convert(
                "Asia/Bangkok"
            ).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
            for col in ("open", "high", "low", "close", "adj_close"):
                df[col] = self._numeric(df[col], filename, col)
            df["volume"] = self._numeric(df["volume"], filename, "volume", integer=True)
            valid_close = np.isfinite(df["close"]) & df["close"].gt(0)
            df["price_status"] = np.where(valid_close, "observed", "invalid_close")
            # Flag inconsistent OHLC; never fabricate a new high/low.
            df["ohlc_valid"] = (
                np.isfinite(df[["open", "high", "low", "close"]]).all(axis=1)
                & df["high"].ge(df[["open", "low", "close"]].max(axis=1))
                & df["low"].le(df[["open", "high", "close"]].min(axis=1))
            )
            zero_status = (
                "not_applicable"
                if symbol in ("^VIX", "DX-Y.NYB")
                else "index_volume_unreported"
                if symbol == "^GSPC"
                else "zero_reported"
            )
            df["volume_status"] = np.select(
                [
                    df["volume"].isna().to_numpy(dtype=bool),
                    df["volume"].lt(0).fillna(False).to_numpy(dtype=bool),
                    df["volume"].eq(0).fillna(False).to_numpy(dtype=bool),
                ],
                ["missing", "invalid_negative", zero_status],
                default="observed",
            )
            cols = [
                "trade_date",
                "symbol",
                "open",
                "high",
                "low",
                "close",
                "adj_close",
                "volume",
                "price_status",
                "ohlc_valid",
                "volume_status",
                "source",
                "source_timestamp_th",
                "ingested_at",
                "provider_timestamp_raw",
                "provider_symbol",
                "source_exchange",
                "source_interval",
            ]
            frames.append(df[cols])
        result = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["symbol", "trade_date"])
            .reset_index(drop=True)
        )
        self.market = result
        return result

    def clean_macro_indicators(self):
        frames, source_missing = [], []
        for series in FRED:
            filename = f"{series}_raw.csv"
            df = pd.read_csv(self.raw_dir / filename, dtype=str, keep_default_na=False)
            self._validate_source(
                df,
                filename,
                ("date", "value", "symbol", "source", "ingested_at"),
                "date",
                series,
                "fred",
            )
            df["obs_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime(
                "%Y-%m-%d"
            )
            df = df.sort_values("obs_date").reset_index(drop=True)
            self._validate_fred_cadence(df, series)
            df["value"] = self._numeric(df["value"], filename, "value")
            missing = df["value"].isna()
            self.macro_last_dates[series] = df["obs_date"].max()
            previous_date = df["obs_date"].where(~missing).ffill().shift(1)
            next_date = df["obs_date"].where(~missing).bfill().shift(-1)
            missing_run = missing.groupby((~missing).cumsum()).cumsum()
            for index in df.index[missing]:
                prior = previous_date.loc[index]
                source_missing.append(
                    {
                        "obs_date": df.at[index, "obs_date"],
                        "series_id": series,
                        "source_state": "source_null",
                        "previous_obs_date": prior,
                        "next_obs_date": next_date.loc[index],
                        "age_days": (
                            (
                                pd.Timestamp(df.at[index, "obs_date"])
                                - pd.Timestamp(prior)
                            ).days
                            if pd.notna(prior)
                            else None
                        ),
                        "gap_run": int(missing_run.loc[index]),
                    }
                )
            df["series_id"] = series
            df["value_status"] = np.where(missing, "source_missing", "observed")
            df["source_obs_date"] = df["obs_date"]
            frames.append(
                df[
                    [
                        "obs_date",
                        "series_id",
                        "value",
                        "value_status",
                        "source",
                        "ingested_at",
                        "source_obs_date",
                    ]
                ]
            )
        result = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["series_id", "obs_date"])
            .reset_index(drop=True)
        )
        if (
            result.drop(columns="value").isna().any().any()
            or not result["value"]
            .isna()
            .eq(result["value_status"].eq("source_missing"))
            .all()
        ):
            raise ValueError("Macro source-null values and status are inconsistent")
        self.macro = result
        self.macro_source_missing = pd.DataFrame(
            source_missing,
            columns=(
                "obs_date",
                "series_id",
                "source_state",
                "previous_obs_date",
                "next_obs_date",
                "age_days",
                "gap_run",
            ),
        )
        return result

    def clean_cot_positioning(self):
        df = pd.read_csv(
            self.raw_dir / "GOLD_COT_raw.csv", dtype=str, keep_default_na=False
        )
        self._validate_source(
            df,
            "GOLD_COT_raw.csv",
            (
                "date",
                "open_interest",
                "noncomm_long",
                "noncomm_short",
                "noncomm_spread",
                "comm_long",
                "comm_short",
                "reportable_long",
                "reportable_short",
                "nonreportable_long",
                "nonreportable_short",
                "net_speculative_position",
                "market_name",
                "symbol",
                "source",
                "ingested_at",
            ),
            "date",
            "GOLD_COT",
            "cftc",
        )
        df["report_date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        weekly_gaps = (
            pd.to_datetime(df["report_date"]).sort_values().diff().dt.days.dropna()
        )
        if not weekly_gaps.between(6, 8).all():
            raise ValueError(
                "GOLD_COT_raw.csv: missing or unexpected weekly report gap"
            )
        df["commodity"] = "GOLD"
        numbers = [
            "open_interest",
            "noncomm_long",
            "noncomm_short",
            "noncomm_spread",
            "comm_long",
            "comm_short",
            "reportable_long",
            "reportable_short",
            "nonreportable_long",
            "nonreportable_short",
        ]
        for col in (*numbers, "net_speculative_position"):
            df[col] = self._numeric(df[col], "GOLD_COT_raw.csv", col, integer=True)
        if df[[*numbers, "net_speculative_position"]].isna().any().any():
            raise ValueError("GOLD_COT_raw.csv: missing contract counts")
        if (df[numbers] < 0).any().any():
            raise ValueError("GOLD_COT_raw.csv: negative unsigned contract count")
        accounting_ok = (
            df["net_speculative_position"].eq(df["noncomm_long"] - df["noncomm_short"])
            & df["open_interest"].eq(df["reportable_long"] + df["nonreportable_long"])
            & df["open_interest"].eq(df["reportable_short"] + df["nonreportable_short"])
        )
        if not accounting_ok.all():
            raise ValueError("GOLD_COT_raw.csv: COT accounting balance mismatch")
        df["net_speculative_position"] = df["noncomm_long"] - df["noncomm_short"]
        df["market_name"] = df["market_name"].astype("string")
        cols = (
            [
                "report_date",
                "commodity",
                "market_name",
                "open_interest",
                "net_speculative_position",
            ]
            + numbers[1:]
            + ["source", "ingested_at"]
        )
        result = df[cols].sort_values("report_date").reset_index(drop=True)
        self.cot = result
        return result

    @staticmethod
    def _source_index(macro, series):
        frame = macro.loc[
            macro["series_id"].eq(series) & macro["value_status"].eq("observed"),
            ["obs_date", "value", "value_status", "source_obs_date"],
        ]
        return {
            "by_date": frame.set_index("obs_date")[
                ["value", "value_status", "source_obs_date"]
            ].to_dict("index"),
            "dates": frame["obs_date"].tolist(),
        }

    @staticmethod
    def _prior(index, trade_date):
        position = bisect_right(index["dates"], trade_date) - 1
        date = index["dates"][position] if position >= 0 else None
        return (date, index["by_date"][date] if date else None)

    @staticmethod
    def _audit_failure(
        audit,
        date,
        column,
        mechanism,
        series,
        state,
        rule,
        detail,
        used_date=None,
        lag=None,
    ):
        audit.append(
            {
                "trade_date": date,
                "failed_columns": column,
                "mechanism": mechanism,
                "source_series": series,
                "source_state": state,
                "used_obs_date": used_date,
                "age_or_period_lag": lag,
                "rule_id": rule,
                "detail": detail,
            }
        )

    def build_quant_daily_features(self):
        """Null-free gold-session EDA join with bounded last-known features."""
        market = self.market if self.market is not None else self.clean_market_prices()
        macro = self.macro if self.macro is not None else self.clean_macro_indicators()
        market_index = {}
        for symbol in MARKET_FEATURES:
            frame = (
                market.loc[market["symbol"].eq(symbol)].sort_values("trade_date").copy()
            )
            valid = frame.loc[frame["price_status"].eq("observed")].copy()
            valid["return_1d"] = valid["close"].pct_change(fill_method=None)
            market_index[symbol] = {
                "by_date": valid.set_index("trade_date").to_dict("index"),
                "dates": valid["trade_date"].tolist(),
                "all_dates": set(frame["trade_date"]),
            }
        gold_dates = list(market_index["XAUUSD"]["by_date"])
        if not gold_dates:
            raise ValueError("No valid gold sessions in the configured EDA window")
        macro_index = {}
        for series in (*DAILY_FRED, *LOW_FREQUENCY):
            source = self._source_index(macro, series)
            missing = self.macro_source_missing.loc[
                self.macro_source_missing["series_id"].eq(series)
            ]
            source["null_dates"] = missing["obs_date"].tolist()
            source["missing_by_date"] = missing.set_index("obs_date").to_dict("index")
            source["last_date"] = self.macro_last_dates[series]
            macro_index[series] = source
        rows, audit, market_uses = [], [], []

        for date in gold_dates:
            row = {
                "trade_date": date,
                "feature_status": FEATURE_STATUS,
                "market_availability_status": "session_label_only_not_bar_end",
                "outlier_review_status": "not_flagged",
            }
            gold = market_index["XAUUSD"]["by_date"][date]
            row["gold_volume_status"] = gold["volume_status"]
            row["gold_ohlc_valid"] = bool(gold["ohlc_valid"])
            row["gold_close"] = gold["close"]
            selected_market = {"XAUUSD": gold}
            for symbol, feature in MARKET_FEATURES.items():
                if symbol == "XAUUSD":
                    continue
                source = market_index[symbol]
                observed = source["by_date"].get(date)
                used_date, used = (
                    (date, observed)
                    if observed is not None
                    else self._prior(source, date)
                )
                age = (
                    (pd.Timestamp(date) - pd.Timestamp(used_date)).days
                    if used_date
                    else None
                )
                interior = bisect_right(source["dates"], date) < len(source["dates"])
                carried = (
                    observed is None
                    and date not in source["all_dates"]
                    and interior
                    and age is not None
                    and 0 < age <= MARKET_MAX_AGE_DAYS
                )
                allowed = observed is not None or carried
                if not allowed:
                    state = (
                        "invalid_market_value"
                        if date in source["all_dates"]
                        else "snapshot_edge"
                        if not interior
                        else "no_same_date_source_row"
                    )
                    self._audit_failure(
                        audit,
                        date,
                        feature,
                        state,
                        symbol,
                        state,
                        "MARKET_ASOF_BOUNDED",
                        "No eligible observed or bounded prior close",
                        used_date,
                        age,
                    )
                row[feature] = used["close"] if allowed else None
                row[f"{feature}_obs_date"] = used_date if allowed else None
                row[f"{feature}_age_days"] = age if allowed else None
                row[f"{feature}_is_carried"] = carried
                row[f"{feature}_availability_status"] = "unverified_bar_end"
                selected_market[symbol] = used if allowed else None
                if carried:
                    market_uses.append(
                        {
                            "trade_date": date,
                            "symbol": symbol,
                            "feature": feature,
                            "source_obs_date": used_date,
                            "age_days": age,
                            "source_state": "no_same_date_source_row",
                            "rule_id": "MARKET_ASOF_BOUNDED",
                        }
                    )
            row["gold_return_1d"] = gold["return_1d"]
            sp = selected_market["^GSPC"]
            row["sp500_return_1d"] = sp["return_1d"] if sp else np.nan
            for feature, symbol in (
                ("gold_return_1d", "XAUUSD"),
                ("sp500_return_1d", "^GSPC"),
            ):
                if not pd.notna(row[feature]) or not np.isfinite(row[feature]):
                    self._audit_failure(
                        audit,
                        date,
                        feature,
                        "missing_derived_return",
                        symbol,
                        "no_prior_valid_session",
                        "RETURN_NATIVE_CALENDAR",
                        "Return unavailable on the source's own session calendar",
                    )

            for series, feature in DAILY_FRED.items():
                source = macro_index[series]
                entry = source["by_date"].get(date)
                state = (
                    "observed"
                    if entry
                    else "snapshot_edge"
                    if date > source["last_date"]
                    else "no_source_row"
                )
                if date in source["missing_by_date"]:
                    state = "source_null"
                used_date, used_value = (
                    (date, entry["value"]) if state == "observed" else (None, None)
                )
                carried = False
                if state == "source_null":
                    prior_date, prior = self._prior(source, date)
                    age = (
                        (pd.Timestamp(date) - pd.Timestamp(prior_date)).days
                        if prior_date
                        else None
                    )
                    limit = (
                        TREASURY_MAX_AGE_DAYS
                        if series in TREASURY
                        else DFF_MAX_AGE_DAYS
                    )
                    if (
                        prior is not None
                        and source["missing_by_date"][date]["gap_run"] == 1
                        and age is not None
                        and age <= limit
                        and date < source["last_date"]
                    ):
                        used_date, used_value, carried = (
                            prior_date,
                            prior["value"],
                            True,
                        )
                if used_date is None:
                    mechanism = (
                        "snapshot_edge"
                        if state == "snapshot_edge"
                        else "unqualified_daily_macro_gap"
                    )
                    self._audit_failure(
                        audit,
                        date,
                        feature,
                        mechanism,
                        series,
                        state,
                        "DAILY_BOUNDED" if series == "DFF" else "TREASURY_BOUNDED",
                        "No eligible same-date or bounded prior value",
                    )
                row[feature] = used_value
                row[f"{feature}_obs_date"] = used_date
                row[f"{feature}_age_days"] = (
                    (pd.Timestamp(date) - pd.Timestamp(used_date)).days
                    if used_date
                    else None
                )
                row[f"{feature}_is_carried"] = carried
                row[f"{feature}_availability_status"] = "unverified_release_time"

            for series, feature in LOW_FREQUENCY.items():
                source = macro_index[series]
                _, prior = self._prior(source, date)
                used_date = prior["source_obs_date"] if prior else None
                used_value = prior["value"] if prior else None
                age = (
                    (pd.Timestamp(date) - pd.Timestamp(used_date)).days
                    if used_date
                    else None
                )
                skipped = bool(
                    used_date
                    and any(
                        used_date < null_date <= date
                        for null_date in source["null_dates"]
                    )
                )
                lag = (
                    (
                        12 * (int(date[:4]) - int(used_date[:4]))
                        + int(date[5:7])
                        - int(used_date[5:7])
                    )
                    if used_date
                    else None
                )
                allowed = lag is not None and 0 <= lag <= 2
                mechanism, rule = "expired_monthly", "MONTHLY_2_PERIODS"
                if not allowed:
                    state = (
                        "outside_coverage"
                        if used_date is None
                        else "expired_observation"
                    )
                    self._audit_failure(
                        audit,
                        date,
                        feature,
                        "outside_source_coverage" if used_date is None else mechanism,
                        series,
                        state,
                        rule,
                        "No eligible prior non-null observation",
                        used_date,
                        lag,
                    )
                row[feature] = used_value if allowed else None
                row[f"{feature}_obs_date"] = used_date
                row[f"{feature}_age_days"] = age
                row[f"{feature}_is_carried"] = skipped
                row[f"{feature}_availability_status"] = "unverified_release_time"
                row[f"{feature}_skipped_null_period"] = skipped

            rows.append(row)

        candidate = pd.DataFrame(rows).reindex(columns=WIDE_COLUMNS)
        numeric = candidate.select_dtypes(include="number")
        nonfinite = pd.Series(False, index=candidate.index)
        for column in numeric:
            bad = numeric[column].notna() & ~np.isfinite(
                numeric[column].to_numpy(dtype=float, na_value=np.nan)
            )
            for index in candidate.index[bad]:
                self._audit_failure(
                    audit,
                    candidate.at[index, "trade_date"],
                    column,
                    "invalid_numeric_value",
                    column,
                    "non_finite",
                    "FINITE_VALUE",
                    "Numeric value is not finite",
                )
            nonfinite |= bad
        invalid = candidate.isna().any(axis=1) | nonfinite
        excluded_dates = set(candidate.loc[invalid, "trade_date"])
        audited_dates = {item["trade_date"] for item in audit}
        for date in sorted(excluded_dates - audited_dates):
            failed = candidate.loc[candidate["trade_date"].eq(date)].isna().iloc[0]
            self._audit_failure(
                audit,
                date,
                ",".join(failed.index[failed]),
                "incomplete_required_field",
                "wide",
                "missing_metadata",
                "WIDE_COMPLETE",
                "Required wide field is null",
            )
        unexpected = audited_dates - excluded_dates
        if unexpected:
            raise ValueError(
                f"Audit rejected otherwise complete dates: {sorted(unexpected)}"
            )
        result = candidate.loc[~invalid, WIDE_COLUMNS].reset_index(drop=True)
        self.exclusions = (
            pd.DataFrame(audit, columns=AUDIT_COLUMNS)
            .sort_values(["trade_date", "rule_id", "failed_columns"], kind="stable")
            .reset_index(drop=True)
        )
        self.market_asof_uses = pd.DataFrame(
            market_uses,
            columns=(
                "trade_date",
                "symbol",
                "feature",
                "source_obs_date",
                "age_days",
                "source_state",
                "rule_id",
            ),
        )
        if (
            result.empty
            or result.isna().any().any()
            or result["trade_date"].duplicated().any()
            or pd.Timestamp(result["trade_date"].max())
            < pd.Timestamp(result["trade_date"].min()) + pd.DateOffset(years=10)
            or len(candidate) != len(result) + len(excluded_dates)
        ):
            raise ValueError(
                "EDA completeness, ten-year coverage or exclusion reconciliation failed"
            )
        return result

    def run_all(self):
        start = time.time()
        filenames = (
            "cleaned_market_prices.csv",
            "cleaned_macro_indicators.csv",
            "cleaned_cot_positioning.csv",
            "quant_daily_features.csv",
        )
        self._require(
            [
                *(f"{name}_raw.csv" for name in MARKET),
                *(f"{series}_raw.csv" for series in FRED),
                "GOLD_COT_raw.csv",
            ]
        )
        full = {
            "market_prices": self.clean_market_prices(),
            "macro_indicators": self.clean_macro_indicators(),
            "cot_positioning": self.clean_cot_positioning(),
        }
        full["quant_features"] = self.build_quant_daily_features()
        window_end = full["quant_features"]["trade_date"].max()
        window_start = (pd.Timestamp(window_end) - pd.DateOffset(years=10)).strftime(
            "%Y-%m-%d"
        )
        if full["quant_features"]["trade_date"].min() > window_start:
            raise ValueError("No complete ten-year EDA lookback in this raw snapshot")
        date_columns = {
            "macro_indicators": "obs_date",
            "cot_positioning": "report_date",
            "quant_features": "trade_date",
        }
        market_prices, market_windows = _market_source_windows(full["market_prices"])
        result = {
            "market_prices": market_prices,
            "macro_indicators": full["macro_indicators"]
            .loc[
                full["macro_indicators"][date_columns["macro_indicators"]].between(
                    window_start, window_end
                )
            ]
            .reset_index(drop=True),
            "cot_positioning": full["cot_positioning"]
            .loc[
                full["cot_positioning"][date_columns["cot_positioning"]].between(
                    window_start, window_end
                )
            ]
            .reset_index(drop=True),
            "quant_features": full["quant_features"]
            .loc[
                full["quant_features"][date_columns["quant_features"]].between(
                    window_start, window_end
                )
            ]
            .reset_index(drop=True),
        }
        # Descriptive review queue on native gold sessions, never an auto-replacement rule.
        gold = (
            full["market_prices"]
            .loc[
                full["market_prices"]["symbol"].eq("XAUUSD")
                & full["market_prices"]["price_status"].eq("observed"),
                ["trade_date", "close"],
            ]
            .sort_values("trade_date")
            .copy()
        )
        gold["return_1d"] = gold["close"].pct_change(fill_method=None)
        window_returns = gold.loc[
            gold["trade_date"].between(window_start, window_end), "return_1d"
        ].dropna()
        q1, q3 = window_returns.quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged = gold.loc[
            gold["trade_date"].between(window_start, window_end)
            & (
                gold["return_1d"].lt(q1 - 1.5 * iqr)
                | gold["return_1d"].gt(q3 + 1.5 * iqr)
            ),
            "trade_date",
        ]
        result["quant_features"].loc[
            result["quant_features"]["trade_date"].isin(flagged),
            "outlier_review_status",
        ] = "unresolved"
        outside_window_gold_dates = sorted(
            self.exclusions.loc[
                self.exclusions["trade_date"].gt(window_end), "trade_date"
            ]
            .unique()
            .tolist()
        )
        self.exclusions = self.exclusions.loc[
            self.exclusions["trade_date"].between(window_start, window_end)
        ].reset_index(drop=True)
        self.macro_source_missing = self.macro_source_missing.loc[
            self.macro_source_missing["obs_date"].between(window_start, window_end)
        ].reset_index(drop=True)
        self.market_asof_uses = self.market_asof_uses.loc[
            self.market_asof_uses["trade_date"].isin(
                result["quant_features"]["trade_date"]
            )
        ].reset_index(drop=True)
        if (
            self.exclusions["trade_date"]
            .isin(result["quant_features"]["trade_date"])
            .any()
        ):
            raise ValueError("Retained and excluded gold dates overlap")
        if any(frame.empty for frame in result.values()):
            raise ValueError("Ten-year CLEAN outputs must be nonempty")
        macro = result["macro_indicators"]
        if (
            macro.drop(columns="value").isna().any().any()
            or not macro["value"]
            .isna()
            .eq(macro["value_status"].eq("source_missing"))
            .all()
            or any(
                frame.isna().any().any()
                for name, frame in result.items()
                if name != "macro_indicators"
            )
        ):
            raise ValueError("CLEAN outputs violate the source-null contract")

        required_raw_files = [
            *(f"{name}_raw.csv" for name in MARKET),
            *(f"{series}_raw.csv" for series in FRED),
            "GOLD_COT_raw.csv",
        ]
        raw_hashes = {}
        for fname in sorted(required_raw_files):
            path = self.raw_dir / fname
            with path.open("rb") as handle:
                raw_hashes[fname] = hashlib.file_digest(handle, "sha256").hexdigest()
        snapshot_hash = hashlib.sha256(
            json.dumps(raw_hashes, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        wide = result["quant_features"]
        pre_window_seed_obs_dates = {
            feature: sorted(
                wide.loc[
                    wide[f"{feature}_obs_date"].lt(window_start), f"{feature}_obs_date"
                ]
                .unique()
                .tolist()
            )
            for feature in (*DAILY_FRED.values(), *LOW_FREQUENCY.values())
        }
        manifest = {
            "policy_version": CLEAN_POLICY_VERSION,
            "window_start": window_start,
            "window_end": window_end,
            "market_windows_by_symbol": market_windows,
            "raw_snapshot_sha256": snapshot_hash,
            "raw_file_sha256": raw_hashes,
            "outputs": {
                name: {"rows": len(frame), "null_cells": int(frame.isna().sum().sum())}
                for name, frame in result.items()
            },
            "candidate_gold_sessions": len(wide)
            + self.exclusions["trade_date"].nunique(),
            "excluded_gold_dates": sorted(
                self.exclusions["trade_date"].unique().tolist()
            ),
            "outside_window_gold_dates": outside_window_gold_dates,
            "pre_window_seed_obs_dates": pre_window_seed_obs_dates,
            "macro_source_missing_counts": self.macro_source_missing["series_id"]
            .value_counts()
            .to_dict(),
            "market_asof_counts": self.market_asof_uses["symbol"]
            .value_counts()
            .to_dict(),
            "carry_counts": {
                column: int(wide[column].sum())
                for column in wide
                if column.endswith("_is_carried")
            },
            "skipped_null_period_counts": {
                column: int(wide[column].sum())
                for column in wide
                if column.endswith("_skipped_null_period")
            },
            "outlier_review_counts": wide["outlier_review_status"]
            .value_counts()
            .to_dict(),
            "availability_mode": FEATURE_STATUS,
        }

        self.cleaned_dir.mkdir(parents=True, exist_ok=True)
        outputs = dict(zip(filenames, result.values()))
        outputs["quality/quant_daily_features_exclusions.csv"] = self.exclusions
        outputs["quality/macro_source_missing.csv"] = self.macro_source_missing
        outputs["quality/market_asof_uses.csv"] = self.market_asof_uses
        manifest_name = "quality/clean_run_manifest.json"
        artifact_names = (*outputs, manifest_name)
        with tempfile.TemporaryDirectory(
            prefix=".clean-build-", dir=self.cleaned_dir
        ) as temp:
            stage = Path(temp)
            for name, frame in outputs.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(path, index=False)
                check = pd.read_csv(path)
                if len(check) != len(frame) or list(check.columns) != list(
                    frame.columns
                ):
                    raise ValueError(f"Staged CSV validation failed: {name}")
                if name == "cleaned_macro_indicators.csv":
                    if (
                        check.drop(columns="value").isna().any().any()
                        or not check["value"]
                        .isna()
                        .eq(check["value_status"].eq("source_missing"))
                        .all()
                    ):
                        raise ValueError(
                            "Staged macro CSV violates source-null contract"
                        )
                elif name in filenames and check.isna().any().any():
                    raise ValueError(
                        f"Staged CLEAN CSV contains unexpected nulls: {name}"
                    )
            (stage / manifest_name).write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if (
                json.loads((stage / manifest_name).read_text(encoding="utf-8"))
                != manifest
            ):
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
        for name in ("gold_model_ready.csv", "quality/macro_imputations.csv"):
            stale = self.cleaned_dir / name
            if stale.exists():
                stale.unlink()
        for name, frame in result.items():
            print(
                f"{name}: {len(frame):,} rows, {int(frame.isna().sum().sum()):,} null cells"
            )
        print(f"excluded gold dates: {self.exclusions['trade_date'].nunique():,}")
        print(f"ten-year window: {window_start} to {window_end}")
        print(
            f"Cleaned {len(MARKET) + len(FRED) + 1} sources into 4 datasets "
            f"in {time.time() - start:.1f}s: {self.cleaned_dir}"
        )
        return result


if __name__ == "__main__":
    CleanDataPipeline().run_all()
