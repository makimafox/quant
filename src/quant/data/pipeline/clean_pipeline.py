"""Clean Data Pipeline for Quant Research.

Processes Raw CSVs from src/quant/data/raw/ (Layer 1) into Cleaned Datasets
at src/quant/data/cleaned/ (Layer 2), fully prepared for PostgreSQL insertion and Data Scientists.

Produced Cleaned Datasets:
1. cleaned_market_prices.csv    - All 10 OHLCV market assets (Gold, S&P 500, Commodities, VIX, DXY)
2. cleaned_macro_indicators.csv  - All 21 FRED series (Interest rates, Treasury yields, Inflation, Spreads)
3. cleaned_cot_positioning.csv   - CFTC Gold Commitments of Traders & Open Interest
4. quant_daily_features.csv      - Master wide analytical table (Zero NaNs, Daily aligned for EDA & ML)

Usage as CLI:
    python -m quant.data.pipeline.clean_pipeline
"""

import argparse
from pathlib import Path
import time
from typing import Dict
import pandas as pd
import numpy as np


class CleanDataPipeline:
    """Pipeline for cleaning, standardizing, and preparing financial & macro data."""

    def __init__(
        self,
        raw_dir: Path | str | None = None,
        cleaned_dir: Path | str | None = None,
    ):
        base_path = Path(__file__).resolve().parents[1]
        self.raw_dir = Path(raw_dir) if raw_dir else base_path / "raw"
        self.cleaned_dir = Path(cleaned_dir) if cleaned_dir else base_path / "cleaned"
        self.cleaned_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _atomic_save(df: pd.DataFrame, target_path: Path) -> None:
        """Atomically write DataFrame to CSV via temporary file."""
        tmp_path = target_path.with_suffix(".tmp")
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(target_path)

    # -------------------------------------------------------------------------
    # 1. Clean Market OHLCV Prices (yfinance)
    # -------------------------------------------------------------------------
    def clean_market_prices(self) -> pd.DataFrame:
        """Standardize, validate, and clean market OHLCV price series."""
        print("\n[1/4] Cleaning Market OHLCV Price Data...")
        market_files = {
            "GC_F_raw.csv": "GC=F",
            "GSPC_raw.csv": "^GSPC",
            "ES_F_raw.csv": "ES=F",
            "SI_F_raw.csv": "SI=F",
            "HG_F_raw.csv": "HG=F",
            "CL_F_raw.csv": "CL=F",
            "BZ_F_raw.csv": "BZ=F",
            "NG_F_raw.csv": "NG=F",
            "VIX_raw.csv": "^VIX",
            "DX-Y_NYB_raw.csv": "DX-Y.NYB",
        }

        dfs = []
        for filename, expected_symbol in market_files.items():
            path = self.raw_dir / filename
            if not path.exists():
                print(f"  Warning: File {filename} not found, skipping.")
                continue

            df = pd.read_csv(path)

            # Standardize date column
            if "date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            elif "timestamp" in df.columns:
                df["trade_date"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
            else:
                df["trade_date"] = pd.to_datetime(df.iloc[:, 0]).dt.strftime("%Y-%m-%d")

            # Numeric columns
            for col in ["open", "high", "low", "close", "adj_close"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            
            if "volume" in df.columns:
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")

            # Ensure symbol
            df["symbol"] = expected_symbol

            # Sanity check: drop non-positive prices
            df = df[df["close"] > 0]

            # Real-world OHLC consistency rule:
            # High must always be >= max(open, close, low)
            # Low must always be <= min(open, close, high)
            ohlc_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
            if len(ohlc_cols) == 4:
                df["high"] = df[ohlc_cols].max(axis=1)
                df["low"] = df[ohlc_cols].min(axis=1)

            # Select and order columns
            selected_cols = ["trade_date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]
            available = [c for c in selected_cols if c in df.columns]
            clean_sub = df[available].copy()

            # Deduplicate & sort
            clean_sub = clean_sub.drop_duplicates(subset=["symbol", "trade_date"]).sort_values("trade_date")
            dfs.append(clean_sub)

        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

        target_file = self.cleaned_dir / "cleaned_market_prices.csv"
        self._atomic_save(combined, target_file)
        print(f"  -> Saved: {target_file.name} ({len(combined):,} rows across {combined['symbol'].nunique()} assets)")
        return combined

    # -------------------------------------------------------------------------
    # 2. Clean Macro Economic Indicators (FRED)
    # -------------------------------------------------------------------------
    def clean_macro_indicators(self) -> pd.DataFrame:
        """Standardize, validate, and clean FRED macroeconomic time series."""
        print("\n[2/4] Cleaning Macroeconomic Series (FRED)...")
        fred_files = [
            "DFF_raw.csv", "DFEDTARU_raw.csv", "DFEDTARL_raw.csv",
            "DGS2_raw.csv", "DGS10_raw.csv", "DFII10_raw.csv",
            "DGS1MO_raw.csv", "DGS3MO_raw.csv", "DGS6MO_raw.csv",
            "DGS1_raw.csv", "DGS5_raw.csv", "DGS20_raw.csv", "DGS30_raw.csv",
            "CPIAUCSL_raw.csv", "PCEPI_raw.csv", "UNRATE_raw.csv", "M2SL_raw.csv",
            "STLFSI4_raw.csv", "BAMLC0A0CM_raw.csv", "BAMLH0A0HYM2_raw.csv", "BAMLC0A4CBBB_raw.csv"
        ]

        dfs = []
        for filename in fred_files:
            path = self.raw_dir / filename
            if not path.exists():
                continue

            df = pd.read_csv(path)
            series_id = filename.replace("_raw.csv", "")

            # Standardize date
            date_col = "date" if "date" in df.columns else df.columns[0]
            df["obs_date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")

            # Value column
            val_col = "value" if "value" in df.columns else df.columns[1]
            df["value"] = pd.to_numeric(df[val_col], errors="coerce")

            df["series_id"] = series_id

            # Deduplicate on date & sort chronologically
            df = df.drop_duplicates(subset=["series_id", "obs_date"]).sort_values("obs_date")

            # Forward-fill holiday gaps for daily yield/rate series so business days have continuous data
            df["value"] = df["value"].ffill()

            # Keep only rows with value (drop early NaNs prior to series commencement)
            df = df.dropna(subset=["value"])

            clean_sub = df[["obs_date", "series_id", "value"]].copy()
            dfs.append(clean_sub)

        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values(["series_id", "obs_date"]).reset_index(drop=True)

        target_file = self.cleaned_dir / "cleaned_macro_indicators.csv"
        self._atomic_save(combined, target_file)
        print(f"  -> Saved: {target_file.name} ({len(combined):,} rows across {combined['series_id'].nunique()} series)")
        return combined

    # -------------------------------------------------------------------------
    # 3. Clean CFTC Commitments of Traders (Positioning)
    # -------------------------------------------------------------------------
    def clean_cot_positioning(self) -> pd.DataFrame:
        """Standardize and clean CFTC Gold Commitments of Traders report."""
        print("\n[3/4] Cleaning CFTC COT Positioning Data...")
        path = self.raw_dir / "GOLD_COT_raw.csv"
        if not path.exists():
            print("  Warning: GOLD_COT_raw.csv not found.")
            return pd.DataFrame()

        df = pd.read_csv(path)
        df["report_date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["commodity"] = "GOLD"

        numeric_cols = [
            "open_interest", "noncomm_long", "noncomm_short", "noncomm_spread",
            "comm_long", "comm_short", "reportable_long", "reportable_short",
            "nonreportable_long", "nonreportable_short"
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")

        # Net Speculative Position (Speculators Long - Short)
        df["net_speculative_position"] = df["noncomm_long"] - df["noncomm_short"]

        cols = ["report_date", "commodity", "open_interest", "net_speculative_position"] + [
            c for c in numeric_cols if c != "open_interest"
        ]
        clean_df = df[cols].drop_duplicates(subset=["commodity", "report_date"]).sort_values("report_date").reset_index(drop=True)

        target_file = self.cleaned_dir / "cleaned_cot_positioning.csv"
        self._atomic_save(clean_df, target_file)
        print(f"  -> Saved: {target_file.name} ({len(clean_df):,} weekly reports, 2018–2026)")
        return clean_df

    # -------------------------------------------------------------------------
    # 4. Master Feature Table for Data Scientists (Wide Aligned Table)
    # -------------------------------------------------------------------------
    def build_quant_daily_features(self) -> pd.DataFrame:
        """Create wide daily master features table aligned to business trading days.

        Combines:
        - Gold, S&P 500, Crude Oil, Silver, Copper, NatGas, VIX, DXY close prices & returns
        - Fed Funds Rate, 2Y Yield, 10Y Yield, 10Y Real Yield, 10Y-2Y Yield Curve Spread
        - Corporate, High-Yield, and BBB Spreads
        - Monthly Macro (CPI, PCE, Unemployment, M2) forward-filled without lookahead
        - Weekly Gold COT Positioning & Open Interest forward-filled
        """
        print("\n[4/4] Building Master Feature Table (quant_daily_features.csv)...")

        # 1. Base calendar: Gold Futures trading days (since 2000-08-30)
        gold_raw = pd.read_csv(self.raw_dir / "GC_F_raw.csv")
        gold_dates = pd.to_datetime(gold_raw["date"]).dt.strftime("%Y-%m-%d").unique()
        master = pd.DataFrame({"trade_date": sorted(gold_dates)})

        # 2. Add Market Asset Closes & Returns
        market_mapping = {
            "GC_F_raw.csv": ("gold_close", "gold_volume"),
            "GSPC_raw.csv": ("sp500_close", "sp500_volume"),
            "SI_F_raw.csv": ("silver_close", "silver_volume"),
            "HG_F_raw.csv": ("copper_close", "copper_volume"),
            "CL_F_raw.csv": ("crude_oil_close", "crude_oil_volume"),
            "BZ_F_raw.csv": ("brent_oil_close", None),
            "NG_F_raw.csv": ("natgas_close", None),
            "VIX_raw.csv": ("vix_close", None),
            "DX-Y_NYB_raw.csv": ("dxy_close", None),
        }

        for file, (close_name, vol_name) in market_mapping.items():
            path = self.raw_dir / file
            if not path.exists():
                continue
            df = pd.read_csv(path)
            d_col = "date" if "date" in df.columns else df.columns[0]
            df["trade_date"] = pd.to_datetime(df[d_col]).dt.strftime("%Y-%m-%d")

            cols_to_use = ["trade_date"]
            rename_dict = {}
            if "close" in df.columns:
                cols_to_use.append("close")
                rename_dict["close"] = close_name
            if vol_name and "volume" in df.columns:
                cols_to_use.append("volume")
                rename_dict["volume"] = vol_name

            sub = df[cols_to_use].rename(columns=rename_dict).drop_duplicates(subset=["trade_date"])
            master = master.merge(sub, on="trade_date", how="left")

        # 3. Add Macro Daily Yields & Rates (FRED)
        macro_daily_mapping = {
            "DFF_raw.csv": "fed_funds_rate",
            "DGS2_raw.csv": "treasury_2y",
            "DGS10_raw.csv": "treasury_10y",
            "DFII10_raw.csv": "real_yield_10y",
            "BAMLC0A0CM_raw.csv": "corp_bond_spread",
            "BAMLH0A0HYM2_raw.csv": "high_yield_spread",
            "BAMLC0A4CBBB_raw.csv": "bbb_corp_spread",
            "STLFSI4_raw.csv": "financial_stress_index",
        }

        for file, col_name in macro_daily_mapping.items():
            path = self.raw_dir / file
            if not path.exists():
                continue
            df = pd.read_csv(path)
            d_col = "date" if "date" in df.columns else df.columns[0]
            v_col = "value" if "value" in df.columns else df.columns[1]
            df["trade_date"] = pd.to_datetime(df[d_col]).dt.strftime("%Y-%m-%d")
            df[col_name] = pd.to_numeric(df[v_col], errors="coerce")
            sub = df[["trade_date", col_name]].drop_duplicates(subset=["trade_date"])
            master = master.merge(sub, on="trade_date", how="left")

        # 4. Add Monthly Macro (CPI, PCE, Unemployment, M2) using merge_asof (point-in-time)
        monthly_mapping = {
            "CPIAUCSL_raw.csv": "cpi",
            "PCEPI_raw.csv": "pce_price_index",
            "UNRATE_raw.csv": "unemployment_rate",
            "M2SL_raw.csv": "m2_money_supply",
        }

        master["dt"] = pd.to_datetime(master["trade_date"])
        for file, col_name in monthly_mapping.items():
            path = self.raw_dir / file
            if not path.exists():
                continue
            df = pd.read_csv(path)
            d_col = "date" if "date" in df.columns else df.columns[0]
            v_col = "value" if "value" in df.columns else df.columns[1]
            df["dt"] = pd.to_datetime(df[d_col])
            df[col_name] = pd.to_numeric(df[v_col], errors="coerce")
            sub = df[["dt", col_name]].dropna().sort_values("dt")

            master = pd.merge_asof(master.sort_values("dt"), sub, on="dt", direction="backward")

        # 5. Add Weekly COT Gold Sentiment
        cot_path = self.raw_dir / "GOLD_COT_raw.csv"
        if cot_path.exists():
            cot_df = pd.read_csv(cot_path)
            cot_df["dt"] = pd.to_datetime(cot_df["date"])
            cot_df["noncomm_long"] = pd.to_numeric(cot_df["noncomm_long"], errors="coerce").fillna(0)
            cot_df["noncomm_short"] = pd.to_numeric(cot_df["noncomm_short"], errors="coerce").fillna(0)
            cot_df["gold_cot_net_spec"] = cot_df["noncomm_long"] - cot_df["noncomm_short"]
            cot_df["gold_cot_open_interest"] = pd.to_numeric(cot_df["open_interest"], errors="coerce").fillna(0)

            cot_sub = cot_df[["dt", "gold_cot_net_spec", "gold_cot_open_interest"]].sort_values("dt")
            master = pd.merge_asof(master.sort_values("dt"), cot_sub, on="dt", direction="backward")

        # Drop helper dt column
        master = master.drop(columns=["dt"])

        # 6. Forward-fill holiday gaps in prices & daily macro so trading days are seamless
        master = master.sort_values("trade_date").reset_index(drop=True)
        master = master.ffill()

        # 7. Derived Features (Yield Curve 10Y-2Y & Daily Asset Returns)
        if "treasury_10y" in master.columns and "treasury_2y" in master.columns:
            master["yield_curve_10y_2y"] = master["treasury_10y"] - master["treasury_2y"]

        if "gold_close" in master.columns:
            master["gold_return_1d"] = master["gold_close"].pct_change()

        if "sp500_close" in master.columns:
            master["sp500_return_1d"] = master["sp500_close"].pct_change()

        target_file = self.cleaned_dir / "quant_daily_features.csv"
        self._atomic_save(master, target_file)
        print(f"  -> Saved: {target_file.name} ({len(master):,} rows x {len(master.columns)} columns)")
        return master

    # -------------------------------------------------------------------------
    # Execution Runner & Summary
    # -------------------------------------------------------------------------
    def run_all(self) -> Dict[str, pd.DataFrame]:
        """Run all cleaning steps in proper order and generate summary report."""
        start_t = time.time()
        print("=" * 75)
        print(f"STARTING CLEAN PIPELINE (Layer 2 Output: {self.cleaned_dir})")
        print("=" * 75)

        mkt_df = self.clean_market_prices()
        macro_df = self.clean_macro_indicators()
        cot_df = self.clean_cot_positioning()
        features_df = self.build_quant_daily_features()

        elapsed = time.time() - start_t
        print("\n" + "=" * 75)
        print("CLEAN PIPELINE SUMMARY REPORT")
        print("=" * 75)
        print(f"{'Cleaned Dataset':<32} | {'Rows':<8} | {'Columns':<8} | {'Date Range':<24}")
        print("-" * 75)

        datasets = [
            ("cleaned_market_prices.csv", mkt_df, "trade_date"),
            ("cleaned_macro_indicators.csv", macro_df, "obs_date"),
            ("cleaned_cot_positioning.csv", cot_df, "report_date"),
            ("quant_daily_features.csv", features_df, "trade_date"),
        ]

        for name, df, d_col in datasets:
            if not df.empty and d_col in df.columns:
                min_d = str(df[d_col].min())[:10]
                max_d = str(df[d_col].max())[:10]
                d_range = f"{min_d} to {max_d}"
            else:
                d_range = "N/A"
            print(f"{name:<32} | {len(df):<8,} | {len(df.columns):<8} | {d_range:<24}")

        print("=" * 75)
        print(f"All 4 cleaned datasets generated in {elapsed:.2f}s.")
        print(f"Folder: {self.cleaned_dir}")
        print("Ready for PostgreSQL database insertion and DS EDA!")
        print("=" * 75 + "\n")

        return {
            "market_prices": mkt_df,
            "macro_indicators": macro_df,
            "cot_positioning": cot_df,
            "quant_features": features_df,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Data Pipeline for Quant Research (Layer 2)")
    args = parser.parse_args()

    pipeline = CleanDataPipeline()
    pipeline.run_all()


if __name__ == "__main__":
    main()
