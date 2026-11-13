"""Formula, parameter, redundancy, and uncertainty checks for macro/COT."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from quant.data.warehouse import get_engine
from quant.eda.features.contracts import _frame_digest
from quant.eda.features.macro_dynamics import build_macro_dynamics_features
from quant.eda.features.cot_dynamics import build_cot_dynamics_features

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/quant/phase80"


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return {"pearson_r": None, "n": n}
    return {"pearson_r": float(np.corrcoef(a[ok], b[ok])[0, 1]), "n": n}


def lag1(x):
    x = np.asarray(x, float)
    return corr(x[:-1], x[1:])


def block_bootstrap_lag1(x, block, seed, reps=300):
    x = np.asarray(x, float)
    if len(x) < 2 * block:
        return {"status": "NOT_ESTIMATED", "reason": "fewer than two blocks"}
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(len(x) / block))
    offsets = np.arange(block)
    estimates = []
    for _ in range(reps):
        starts = rng.integers(0, len(x), size=nblocks)
        ix = np.concatenate([(s + offsets) % len(x) for s in starts])[:len(x)]
        value = lag1(x[ix])["pearson_r"]
        if value is not None:
            estimates.append(value)
    return {"method": "circular_moving_block_percentile_sensitivity", "block_length_native_rows": block,
            "replicates_requested": reps, "valid_replicates": len(estimates),
            "lower_2_5": float(np.quantile(estimates, .025)) if estimates else None,
            "median": float(np.quantile(estimates, .5)) if estimates else None,
            "upper_97_5": float(np.quantile(estimates, .975)) if estimates else None,
            "interpretation": "Conditional sensitivity interval; not guaranteed coverage under nonstationarity."}


def block_bootstrap_corr(a, b, block, seed, reps=300):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 2 * block:
        return {"status": "NOT_ESTIMATED", "reason": "insufficient aligned rows"}
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(len(a) / block))
    offsets = np.arange(block)
    estimates = []
    for _ in range(reps):
        starts = rng.integers(0, len(a), size=nblocks)
        ix = np.concatenate([(s + offsets) % len(a) for s in starts])[:len(a)]
        value = corr(a[ix], b[ix])["pearson_r"]
        if value is not None:
            estimates.append(value)
    return {"method": "circular_moving_block_percentile_sensitivity", "block_length_native_rows": block,
            "replicates_requested": reps, "valid_replicates": len(estimates),
            "lower_2_5": float(np.quantile(estimates, .025)) if estimates else None,
            "median": float(np.quantile(estimates, .5)) if estimates else None,
            "upper_97_5": float(np.quantile(estimates, .975)) if estimates else None,
            "interpretation": "Conditional sensitivity interval; not guaranteed coverage under nonstationarity."}


def fetch():
    worker = json.loads((OUT / "worker_macro_cot.json").read_text())
    expected = worker["warehouse_snapshot"]
    frames = {}
    evidence = {"snapshot_id": None, "transaction_read_only": False, "worker_snapshot_id": expected["snapshot_id"],
                "source_rows_persisted": False}
    with get_engine().connect() as c:
        c.exec_driver_sql("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        evidence["snapshot_id"] = c.execute(text("SELECT txid_current_snapshot()::text")).scalar_one()
        ro = c.execute(text("SELECT current_setting('transaction_read_only')")).scalar_one()
        evidence["transaction_read_only"] = ro == "on"
        for table, order, fingerprint_key in [
            ("macro_indicators", "series_id, obs_date", "macro_ordered_input_sha256"),
            ("cot_positioning", "commodity, report_date", "cot_ordered_input_sha256"),
        ]:
            frame = pd.read_sql(text(f"SELECT * FROM public.{table} ORDER BY {order}"), c)
            digest = _frame_digest(frame)
            evidence[f"{table}_row_count"] = len(frame)
            evidence[f"{table}_ordered_input_sha256"] = digest
            if digest != expected[fingerprint_key]:
                c.rollback()
                raise RuntimeError(f"{table} fingerprint mismatch; aborting analysis")
            frames[table] = frame
        c.rollback()
    if not evidence["transaction_read_only"] or evidence["snapshot_id"] != expected["snapshot_id"]:
        raise RuntimeError(f"Snapshot mismatch; aborting: {evidence}")
    evidence["matches_worker_macro_cot_snapshot_and_hashes"] = True
    return frames["macro_indicators"], frames["cot_positioning"], evidence


def macro_analysis(frame):
    results, formula = {}, {}
    for series_id, part in frame.groupby("series_id", sort=True):
        part = part.sort_values("obs_date", kind="stable").reset_index(drop=True)
        vals = pd.to_numeric(part["value"], errors="coerce").to_numpy(float)
        dates = pd.to_datetime(part["obs_date"])
        changes = np.full(len(vals), np.nan)
        for i in range(1, len(vals)):
            if not np.isfinite(vals[i]) or not np.isfinite(vals[i-1]):
                continue
            if series_id == "CPIAUCSL":
                month_gap = (dates.iloc[i].year * 12 + dates.iloc[i].month) - (dates.iloc[i-1].year * 12 + dates.iloc[i-1].month)
                if month_gap == 1 and vals[i-1] != 0:
                    changes[i] = vals[i] / vals[i-1] - 1
            else:
                changes[i] = vals[i] - vals[i-1]
        formula[series_id] = {"native_change_finite": int(np.isfinite(changes).sum()),
                              "missing_mask_preserved": bool(np.array_equal(np.isfinite(changes),
                                  np.isfinite(pd.to_numeric(part["value"], errors="coerce").diff().to_numpy(float))
                                  if series_id != "CPIAUCSL" else np.isfinite(changes)))}
        definition = "adjacent-month percent change" if series_id == "CPIAUCSL" else "adjacent native observation difference"
        direct_corr = lag1(changes)
        blocks = (2, 4, 8) if series_id == "CPIAUCSL" else (20, 40, 80)
        formula[series_id]["direct_formula"] = definition
        params = {}
        lag_values = {}
        features_by_window = {}
        for w in (10, 20, 40):
            features = build_macro_dynamics_features(part, w)
            direction = features[f"macro_change_directional_balance_{w}"].to_numpy(float)
            volatility = features[f"macro_change_volatility_{w}"].to_numpy(float)
            # Independent formula of sign-window mean and population standard deviation.
            direct_direction = pd.Series(np.sign(changes)).rolling(w, min_periods=w).mean().to_numpy(float)
            direct_volatility = pd.Series(changes).rolling(w, min_periods=w).std(ddof=0).to_numpy(float)
            d_ok = np.isfinite(direction) & np.isfinite(direct_direction)
            v_ok = np.isfinite(volatility) & np.isfinite(direct_volatility)
            d_err = float(np.max(np.abs(direction[d_ok] - direct_direction[d_ok]))) if d_ok.any() else None
            v_err = float(np.max(np.abs(volatility[v_ok] - direct_volatility[v_ok]))) if v_ok.any() else None
            formula[series_id][str(w)] = {
                "direction_finite_compared": int(d_ok.sum()), "direction_max_abs_error": d_err,
                "direction_missing_mask_equal": bool(np.array_equal(np.isfinite(direction), np.isfinite(direct_direction))),
                "volatility_finite_compared": int(v_ok.sum()), "volatility_max_abs_error": v_err,
                "volatility_missing_mask_equal": bool(np.array_equal(np.isfinite(volatility), np.isfinite(direct_volatility))),
                "pass_tolerance_1e_12": bool(d_err is not None and v_err is not None and d_err <= 1e-12 and v_err <= 1e-12
                    and np.array_equal(np.isfinite(direction), np.isfinite(direct_direction))
                    and np.array_equal(np.isfinite(volatility), np.isfinite(direct_volatility)))}
            features_by_window[w] = (direction, volatility)
            params[str(w)] = {"direction_observed": int(np.isfinite(direction).sum()),
                              "direction_coverage": float(np.isfinite(direction).mean()),
                              "direction_lag1": lag1(direction),
                              "volatility_observed": int(np.isfinite(volatility).sum()),
                              "volatility_coverage": float(np.isfinite(volatility).mean()),
                              "volatility_lag1": lag1(volatility),
                              "direction_vs_volatility": corr(direction, volatility),
                              "direction_vs_native_change": corr(direction, changes)}
            if w == 20:
                half = len(direction) // 2
                lag_values["direction_half_lag1"] = [lag1(direction[:half]), lag1(direction[half:])]
                lag_values["volatility_half_lag1"] = [lag1(volatility[:half]), lag1(volatility[half:])]
        direction20, volatility20 = features_by_window[20]
        features_uncertainty = {
            "native_change_lag1": {str(block): block_bootstrap_lag1(changes, block, 9000 + block + len(series_id)) for block in blocks},
            "directional_balance_20_lag1": {str(block): block_bootstrap_lag1(direction20, block, 9100 + block + len(series_id)) for block in (20, 40, 80)},
            "volatility_20_lag1": {str(block): block_bootstrap_lag1(volatility20, block, 9200 + block + len(series_id)) for block in (20, 40, 80)},
            "directional_balance_vs_volatility_20": {str(block): block_bootstrap_corr(direction20, volatility20, block, 9300 + block + len(series_id)) for block in (20, 40, 80)},
        }
        results[str(series_id)] = {"rows": len(part), "native_change": {"observed": int(np.isfinite(changes).sum()),
                "lag1_acf": direct_corr, "chronological_half_lag1": [lag1(changes[:len(changes)//2]), lag1(changes[len(changes)//2:])]},
                "feature_parameters": params, "window20_chronological_half_lag1": lag_values,
                "uncertainty_sensitivity": features_uncertainty}
    return results, formula


def cot_analysis(frame):
    part = frame.sort_values(["commodity", "report_date"], kind="stable").reset_index(drop=True)
    output = build_cot_dynamics_features(part)["cot_noncommercial_spread_share"].to_numpy(float)
    direct_components = part[["noncomm_spread", "noncomm_long", "noncomm_short"]].to_numpy(float)
    denominator = direct_components[:, 0] + direct_components[:, 1] + direct_components[:, 2]
    direct = np.divide(direct_components[:, 0], denominator, out=np.full(len(part), np.nan), where=denominator > 0)
    share_change = np.r_[np.nan, np.diff(output)]
    net_position = pd.to_numeric(part["net_speculative_position"], errors="coerce").to_numpy(float)
    net_change = np.r_[np.nan, np.diff(net_position)]
    ok = np.isfinite(output) & np.isfinite(direct)
    max_error = float(np.max(np.abs(output[ok] - direct[ok]))) if ok.any() else None
    result = {"formula_verification": {"finite_values_compared": int(ok.sum()), "max_absolute_error": max_error,
                "missing_mask_equal": bool(np.array_equal(np.isfinite(output), np.isfinite(direct))),
                "pass_tolerance_1e_12": bool(ok.any() and max_error <= 1e-12 and np.array_equal(np.isfinite(output), np.isfinite(direct)))},
            "feature_parameter_sensitivity": "NOT_APPLICABLE: same-report-row ratio; no lookback/window parameter",
            "spread_share": {"observed": int(np.isfinite(output).sum()), "coverage": float(np.isfinite(output).mean()),
                "lag1_acf": lag1(output), "chronological_half_lag1": [lag1(output[:len(output)//2]), lag1(output[len(output)//2:])],
                "lag1_uncertainty": {str(block): block_bootstrap_lag1(output, block, 9400 + block) for block in (4, 8, 16)}},
            "native_net_position_change": {"observed": int(np.isfinite(net_change).sum()), "lag1_acf": lag1(net_change)},
            "redundancy": {"share_vs_native_net_position_change": corr(output, net_change),
                "share_change_vs_net_position_change": corr(share_change, net_change),
                "share_vs_net_change_block_sensitivity": {str(block): block_bootstrap_corr(output, net_change, block, 9500 + block) for block in (4, 8, 16)}}}
    return result


def main():
    macro, cot, snapshot = fetch()
    macro_results, macro_formula = macro_analysis(macro)
    cot_results = cot_analysis(cot)
    payload = {"phase": 80, "classification": "EMPIRICAL_DESCRIPTIVE",
               "generated_at_utc": datetime.now(timezone.utc).isoformat(), "snapshot": snapshot,
               "macro": {"feature_formula_verification": macro_formula, "per_series": macro_results},
               "cot": {"per_series": {"GOLD": cot_results}},
               "statistical_method": {"replicates": 300, "macro_native_change_blocks": "20/40/80 daily rows; 2/4/8 monthly rows for CPIAUCSL",
                    "macro_20_row_feature_blocks": "20/40/80 rows", "cot_blocks": "4/8/16 weekly report rows",
                    "seed_rule": "Fixed deterministic seeds per series, metric, and block length.",
                    "limitation": "Circular moving-block percentile intervals are conditional sensitivity summaries and do not guarantee coverage under nonstationarity."},
               "limitations": ["No pooling across source series or cadences.", "No p-values or model performance estimates.",
                    "Observation/report dates do not establish publication or first availability.",
                    "COT ratio is a same-row composition; its parameter sensitivity is not applicable."]}
    path = OUT / "macro_cot_extended_analysis.json"
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(path.relative_to(ROOT)), "snapshot": snapshot["snapshot_id"],
                      "formula_checks_pass": all(v.get("pass_tolerance_1e_12", True)
                          for s in macro_formula.values() for w,v in s.items() if isinstance(v,dict))
                          and cot_results["formula_verification"]["pass_tolerance_1e_12"],
                      "macro_series": len(macro_results), "cot_rows": snapshot["cot_positioning_row_count"]}, indent=2))


if __name__ == "__main__":
    main()
