"""Phase 80 descriptive analysis of price directional balance.

Reads the Phase 77 fingerprinted cohort in a repeatable read-only transaction.
Raw observations are never persisted. All reported correlations are descriptive.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from quant.eda.features.dataset_catalog import build_multi_dataset_feature_registry
from quant.eda.features.price_structure import build_price_structure_features
from quant.eda.features.volatility_features import build_volatility_features


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase80"
FIG = ROOT / "reports/figures/phase80"
MANIFEST = ROOT / "research/quant/phase77/raw_cohort_manifest.json"
SYMBOLS = ["XAUUSD", "XAGUSD", "^GSPC", "^VIX", "DX-Y.NYB"]
WINDOWS = [10, 20, 40]


def finite(value):
    return None if not np.isfinite(value) else float(value)


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return {"pearson_r": None, "n": n}
    return {"pearson_r": float(np.corrcoef(a[ok], b[ok])[0, 1]), "n": n}


def lag1(values):
    values = np.asarray(values, float)
    return correlation(values[:-1], values[1:])


def block_bootstrap_correlation(a, b, block_length, seed, replicates=300):
    """Circular moving-block percentile sensitivity interval, retaining missing slots."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < block_length * 2:
        return {"status": "NOT_ESTIMATED", "reason": "insufficient aligned rows for two blocks"}
    rng = np.random.default_rng(seed)
    estimates = []
    block_count = int(np.ceil(len(a) / block_length))
    offsets = np.arange(block_length)
    for _ in range(replicates):
        starts = rng.integers(0, len(a), size=block_count)
        idx = np.concatenate([(start + offsets) % len(a) for start in starts])[:len(a)]
        estimate = correlation(a[idx], b[idx])["pearson_r"]
        if estimate is not None:
            estimates.append(estimate)
    return {"method": "circular_moving_block_percentile_sensitivity", "block_length_rows": block_length,
            "replicates_requested": replicates, "valid_replicates": len(estimates),
            "lower_2_5": float(np.quantile(estimates, .025)) if estimates else None,
            "median": float(np.quantile(estimates, .5)) if estimates else None,
            "upper_97_5": float(np.quantile(estimates, .975)) if estimates else None,
            "interpretation": "Conditional sensitivity interval; not guaranteed coverage under nonstationarity."}


def verified_read():
    manifest = json.loads(MANIFEST.read_text())
    registry = build_multi_dataset_feature_registry()
    columns = sorted({c for d in registry.values()
                      if d.dataset_id == "public.market_prices" for c in d.source_columns})
    query = "SELECT " + ", ".join(f'"{c}"' for c in columns)
    query += " FROM public.market_prices ORDER BY symbol, trade_date"
    with get_engine().connect() as connection:
        connection.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        read_only = connection.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        snapshot = connection.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        started = connection.execute(text("SELECT transaction_timestamp()")).scalar_one()
        bars = pd.read_sql(text(query), connection)
        fingerprint = _frame_digest(bars.loc[:, columns])
        connection.rollback()
    observed = {"transaction_read_only": read_only == "on", "snapshot_id": snapshot,
                "row_count": len(bars), "fingerprint_sha256": fingerprint,
                "snapshot_started_at_utc": pd.Timestamp(started).isoformat()}
    if (read_only != "on" or snapshot != manifest["snapshot_id"]
            or len(bars) != manifest["row_count"]
            or fingerprint != manifest["registered_source_fingerprint_sha256"]):
        raise RuntimeError(f"Verified cohort mismatch; no estimates produced: {observed}")
    observed["matches_phase77_manifest"] = True
    return bars, observed


def independent_directional(close, window):
    """Independent direct implementation: rolling mean of return signs."""
    values = pd.to_numeric(close, errors="coerce").astype(float)
    values = values.where(values > 0)
    returns = np.log(values).diff()
    return np.sign(returns).rolling(window, min_periods=window).mean()


def summarize(bars):
    output = {}
    formula_checks = {}
    market_returns = {}
    for symbol, raw in bars.groupby("symbol", sort=True):
        frame = raw.sort_values("trade_date", kind="stable").reset_index(drop=True).copy()
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        valid = frame["price_status"].eq("observed") & frame["close"].gt(0)
        frame.loc[~valid, "close"] = np.nan
        market_returns[str(symbol)] = pd.Series(
            np.log(frame["close"]).diff().to_numpy(float),
            index=pd.to_datetime(frame["trade_date"], errors="coerce"), name=str(symbol))
        inst, formula_checks[str(symbol)] = {}, {}
        for window in WINDOWS:
            lib = build_price_structure_features(frame, window)
            direct = independent_directional(frame["close"], window)
            actual = lib[f"price_directional_balance_{window}"].to_numpy(float)
            expected = direct.to_numpy(float)
            shared = np.isfinite(actual) & np.isfinite(expected)
            max_error = float(np.max(np.abs(actual[shared] - expected[shared]))) if shared.any() else None
            formula_checks[str(symbol)][str(window)] = {
                "finite_values_compared": int(shared.sum()), "max_absolute_error": max_error,
                "pass_tolerance_1e_12": bool(shared.any() and max_error <= 1e-12
                                                and np.array_equal(np.isfinite(actual), np.isfinite(expected)))}
            vol = build_volatility_features(frame, 20)["realized_volatility_20"]
            direction = pd.Series(actual)
            path = lib[f"price_path_efficiency_{window}"]
            midpoint = len(frame) // 2
            inst[str(window)] = {
                "source_rows": len(frame),
                "directional_balance": {
                    "observed": int(np.isfinite(actual).sum()),
                    "missing": int(len(actual) - np.isfinite(actual).sum()),
                    "coverage": float(np.isfinite(actual).mean()),
                    "mean": finite(np.nanmean(actual)), "std_ddof1": finite(np.nanstd(actual, ddof=1)),
                    "quantiles_01_25_50_75_99": {str(q): finite(np.nanquantile(actual, q))
                                                 for q in (.01, .25, .5, .75, .99)},
                    "lag1_acf": lag1(actual),
                    "chronological_halves_lag1": [lag1(actual[:midpoint]), lag1(actual[midpoint:])],
                },
                "redundancy": {
                    "directional_balance_vs_path_efficiency": correlation(direction, path),
                    "directional_balance_vs_realized_volatility_20": correlation(direction, vol),
                    "path_efficiency_vs_realized_volatility_20": correlation(path, vol),
                },
            }
            if window == 20:
                inst[str(window)]["redundancy"]["block_bootstrap_sensitivity"] = {
                    "directional_balance_vs_path_efficiency": {
                        str(block): block_bootstrap_correlation(direction, path, block,
                            80000 + len(str(symbol)) * 100 + block) for block in (20, 40, 80)},
                    "directional_balance_vs_realized_volatility_20": {
                        str(block): block_bootstrap_correlation(direction, vol, block,
                            81000 + len(str(symbol)) * 100 + block) for block in (20, 40, 80)},
                }
        output[str(symbol)] = inst
    aligned = pd.concat(market_returns.values(), axis=1, join="inner").sort_index()
    market_pairs = {}
    for i, left in enumerate(aligned.columns):
        for right in aligned.columns[i + 1:]:
            pair = f"{left}__vs__{right}"
            estimate = correlation(aligned[left], aligned[right])
            market_pairs[pair] = {**estimate,
                "date_alignment": "exact common trade_date; endpoint log returns use each instrument's prior native row",
                "moving_block_sensitivity": {str(block): block_bootstrap_correlation(
                    aligned[left], aligned[right], block, 82000 + i * 100 + block) for block in (20, 40, 80)}}
    return output, formula_checks, {"classification": "EMPIRICAL_DESCRIPTIVE",
        "hypothesis_id": "P80-MARKET-MARKET-RETURN-CO-MOVEMENT",
        "hypothesis": "XAUUSD and XAGUSD same-date daily log returns are positively associated in the verified observed cohort.",
        "estimand": "Pairwise Pearson correlation of log returns at exact shared trade_date endpoints; 10 separate pairs; no pooled observations.",
        "aligned_date_rows": len(aligned), "pairs": market_pairs,
        "limitations": ["Stored trade_date is not a verified publication or first-availability time.",
                        "Contemporaneous descriptive association is not a forecast or causal estimate.",
                        "Moving-block intervals are sensitivity summaries, not guaranteed coverage under nonstationarity."]}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_figure(results, generated_at):
    symbols = SYMBOLS
    colors = {10: "#72B7B2", 20: "#4C78A8", 40: "#F58518"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    x = np.arange(len(symbols))
    width = .23
    for j, window in enumerate(WINDOWS):
        vals = [results[s][str(window)]["redundancy"]["directional_balance_vs_path_efficiency"]["pearson_r"]
                for s in symbols]
        axes[0].bar(x + (j - 1) * width, vals, width, color=colors[window], label=f"window {window}")
    axes[0].axhline(0, color="#333", lw=.7)
    axes[0].set_title("Balance vs path efficiency", loc="left")
    axes[0].set_ylabel("Pearson correlation")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=.2)
    for window in WINDOWS:
        first = [results[s][str(window)]["directional_balance"]["chronological_halves_lag1"][0]["pearson_r"] for s in symbols]
        second = [results[s][str(window)]["directional_balance"]["chronological_halves_lag1"][1]["pearson_r"] for s in symbols]
        axes[1].plot(x, first, marker="o", color=colors[window], alpha=.75, label=f"{window}: first half")
        axes[1].plot(x, second, marker="s", color=colors[window], linestyle="--", alpha=.75, label=f"{window}: second half")
    axes[1].set_title("Directional-balance lag-one ACF", loc="left")
    axes[1].set_ylabel("Pearson ACF")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    axes[1].grid(axis="y", alpha=.2)
    for window in WINDOWS:
        obs = [results[s][str(window)]["directional_balance"]["observed"] /
               results[s][str(window)]["source_rows"] for s in symbols]
        axes[2].plot(x, obs, marker="o", color=colors[window], label=f"window {window}")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Observed-value coverage", loc="left")
    axes[2].set_ylabel("Observed / source rows")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=.2)
    for ax in axes:
        ax.set_xticks(x, symbols, rotation=20)
        ax.set_xlabel("Instrument (separate series)")
    fig.suptitle("Directional balance: redundancy, stability, and coverage", x=.07, ha="left", fontsize=15, fontweight="bold")
    fig.text(.07, .91, f"EMPIRICAL_DESCRIPTIVE · Phase 77 cohort 787:787: · generated {generated_at[:10]} UTC · no target or model used",
             ha="left", fontsize=8.5, color="#555")
    fig.subplots_adjust(top=.83, bottom=.20, left=.07, right=.99, wspace=.28)
    return fig


def make_market_pair_figure(market_market, generated_at):
    pairs = market_market["pairs"]
    names = list(pairs)
    vals = [pairs[name]["pearson_r"] for name in names]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(names))
    ax.bar(x, vals, color=["#4C78A8" if n == "XAGUSD__vs__XAUUSD" else "#9AA0A6" for n in names])
    for j, name in enumerate(names):
        boots = pairs[name]["moving_block_sensitivity"]
        intervals = [v for v in boots.values() if v.get("lower_2_5") is not None]
        if intervals:
            low = min(v["lower_2_5"] for v in intervals)
            high = max(v["upper_97_5"] for v in intervals)
            ax.vlines(j, low, high, color="#222", lw=1.3)
            ax.hlines([low, high], j-.08, j+.08, color="#222", lw=1)
    ax.axhline(0, color="#333", lw=.8)
    ax.set_xticks(x, [n.replace("__vs__", " × ") for n in names], rotation=35, ha="right")
    ax.set_ylabel("Pearson correlation of same-date daily log returns")
    ax.set_title("Market × market observed return co-movement", loc="left", fontsize=14, fontweight="bold")
    fig.text(.08, .93, f"EMPIRICAL_DESCRIPTIVE · snapshot 787:787: · {generated_at[:10]} UTC · no prediction-time claim",
             fontsize=8.5, color="#555")
    fig.text(.08, .885, "Bars: point estimates. Whiskers: envelope across 20/40/80-row block-bootstrap sensitivity intervals.",
             fontsize=8.2, color="#555")
    fig.subplots_adjust(left=.09, right=.98, top=.82, bottom=.35)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    bars, cohort = verified_read()
    results, formula_checks, market_market = summarize(bars)
    generated_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "phase": 80, "classification": "EMPIRICAL_DESCRIPTIVE",
        "hypothesis_id": "P80-DIRECTIONAL-BALANCE-DISTINCT-01",
        "hypothesis": "Across each instrument, 20-row price directional balance is not near-duplicate of 20-row path efficiency or realized volatility; its descriptive distinctness is directionally stable across chronological halves and windows 10/20/40.",
        "decision_rule": "Candidate descriptively distinct if absolute balance/path-efficiency correlation is below 0.90 in at least 4/5 instruments at window 20; stability is reported as half-sample ACF differences and parameter sensitivity, without inferential thresholds.",
        "generated_at_utc": generated_at, "cohort": cohort,
        "market_market_co_movement": market_market,
        "formula_verification": formula_checks, "per_instrument": results,
        "limitations": ["Post hoc descriptive hypothesis using a previously fingerprinted cohort; no inferential p-values.",
                        "Correlation and temporal persistence do not establish predictive value.",
                        "Historical bar availability/PIT and source/vendor terms remain unverified.",
                        "Moving-window overlap mechanically induces dependence; half-sample ACFs are descriptive."]}
    analysis = OUT / "descriptive_results.json"
    analysis.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    basename = f"2026-11-13_phase80_directional_balance_descriptive_v3"
    fig = make_figure(results, generated_at)
    paths = [FIG / f"{basename}.png", FIG / f"{basename}.svg", FIG / f"{basename}.pdf"]
    pair_basename = "2026-11-13_phase80_market_market_return_comovement_v3"
    pair_paths = [FIG / f"{pair_basename}.png", FIG / f"{pair_basename}.svg", FIG / f"{pair_basename}.pdf"]
    if any(path.exists() for path in paths + pair_paths + [OUT / "descriptive_results_v3.json", FIG / "figure_manifest_v3.json"]):
        raise FileExistsError("Phase 80 v3 outputs already exist; refusing to overwrite")
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    fig.savefig(paths[2], bbox_inches="tight")
    plt.close(fig)
    pair_fig = make_market_pair_figure(market_market, generated_at)
    pair_fig.savefig(pair_paths[0], dpi=300, bbox_inches="tight")
    pair_fig.savefig(pair_paths[1], bbox_inches="tight")
    pair_fig.savefig(pair_paths[2], bbox_inches="tight")
    plt.close(pair_fig)
    analysis_copy = OUT / "descriptive_results_v3.json"
    shutil.copyfile(analysis, analysis_copy)
    manifest = {"phase": 80, "classification": "EMPIRICAL_DESCRIPTIVE",
                "generated_at_utc": generated_at,
                "sources": {str(analysis_copy.relative_to(ROOT)): sha256(analysis_copy),
                            "research/quant/phase77/raw_cohort_manifest.json": sha256(MANIFEST),
                            "research/quant/phase80/analyze_directional_balance.py": sha256(Path(__file__))},
                "figures": {str(p.relative_to(ROOT)): {"sha256": sha256(p), "dpi": 300 if p.suffix == ".png" else None}
                            for p in paths + pair_paths}}
    manifest_path = FIG / "figure_manifest_v3.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"analysis": str(analysis.relative_to(ROOT)), "manifest": str(manifest_path.relative_to(ROOT)),
                      "cohort": cohort, "formula_checks_all_pass": all(x["pass_tolerance_1e_12"] for inst in formula_checks.values() for x in inst.values())}, indent=2))


if __name__ == "__main__":
    main()
