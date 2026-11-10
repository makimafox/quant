"""Post-hoc descriptive Phase 29 diagnostics over frozen Phase 28.2 OOF artifacts.

This module never fits a model, queries a data source, or writes row-level input data.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUN_DIR = Path(__file__).resolve().parent
P28_DIR = ROOT / "reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution"
PROTOCOL_PATH = RUN_DIR / "diagnostic_protocol.json"
INVENTORY_PATH = RUN_DIR / "input_artifact_inventory.json"
KEYS = ["horizon", "outer_fold", "origin_date", "target_end_date"]
REQUIRED = KEYS + ["actual_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike",
                   "ewma_qlike", "delta_ridge_minus_ewma"]
QUANTILE_P = [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]
PHASE15_DIR = ROOT / "reports/figures/2026-11-07_10-26-13_xauusd_phase15_3_fair_cutoff_repro"


def _load_frozen_model(path: Path):
    spec = importlib.util.spec_from_file_location("phase28_frozen_model_execution", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _canonical_hash_without_field(obj: dict, field: str) -> str:
    clean = dict(obj)
    clean.pop(field, None)
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_artifact_contract() -> dict:
    """Verify frozen Phase29/28 inputs against hashes recorded before score-value inspection."""
    protocol = json.loads(PROTOCOL_PATH.read_text())
    inventory = json.loads(INVENTORY_PATH.read_text())
    if sha256_file(INVENTORY_PATH) != "802f4a7064d301519f77da0f05fff0225f9fb3dbbbef8d6793927840a98ad6d5":
        raise ValueError("Phase29 Gate A input inventory SHA mismatch")
    if _canonical_hash_without_field(protocol, "protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("Phase29 frozen protocol canonical self-hash mismatch")
    if protocol["protocol_sha256"] != "fb92768330e65b1298ff8f71bc082d066b2943a8173d5398f61d394bc30d704b":
        raise ValueError("Phase29 protocol digest differs from Chief-frozen value")
    p28 = inventory["phase28_2"]
    if p28["decision"] != "BOUNDED_OFFLINE_NEGATIVE_RESULT" or p28["fit_calls"] != 63:
        raise ValueError("frozen Phase28.2 identity/decision mismatch")
    manifest_path = P28_DIR / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if _canonical_hash_without_field(manifest, "manifest_sha256") != manifest["manifest_sha256"]:
        raise ValueError("Phase28.2 run manifest self-hash mismatch")
    checked = []
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Phase28.2 run manifest mismatch: {entry['path']}")
        checked.append(entry["path"])
    for spec in (p28["paired_forecasts_schema"], p28["fold_metrics_schema"]):
        path = ROOT / spec["path"]
        if not path.is_file() or path.stat().st_size != spec["bytes"] or sha256_file(path) != spec["sha256"]:
            raise ValueError(f"Phase28.2 Gate A input mismatch: {path}")
    frozen_protocol = json.loads((P28_DIR / "frozen_protocol.json").read_text())
    if frozen_protocol["protocol_sha256"] != inventory["phase28_1_protocol"]["internal_protocol_sha256_excluding_self_field"]:
        raise ValueError("Phase28 frozen protocol internal SHA mismatch")
    model_path = P28_DIR / "model_execution.py"
    model_hash = sha256_file(model_path)
    if model_hash != next(x["sha256"] for x in manifest["files"] if x["path"].endswith("/model_execution.py")):
        raise ValueError("Phase28.2 frozen scoring code hash mismatch")
    if sha256_file(RUN_DIR / "diagnostic_protocol.json") != Path(RUN_DIR / "diagnostic_protocol.sha256").read_text().split()[0]:
        raise ValueError("Phase29 protocol file SHA sidecar mismatch")
    return {"gate_a_status": inventory["gate_a_status"], "protocol_sha256": protocol["protocol_sha256"],
            "phase28_run_manifest_sha256": manifest["manifest_sha256"], "phase28_manifest_entries_verified": len(checked),
            "phase28_model_execution_sha256": model_hash, "phase28_protocol_sha256": frozen_protocol["protocol_sha256"],
            "phase28_decision_preserved": p28["decision"]}


def qlike(actual: np.ndarray, forecast: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    y, f = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if y.ndim != 1 or y.shape != f.shape or not len(y):
        raise ValueError("actual/forecast must be nonempty aligned vectors")
    if not np.isfinite(y).all() or (y < 0).any() or not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("QLIKE requires finite nonnegative actuals and positive forecasts")
    sf = np.maximum(f, floor)
    return np.log(sf) + y / sf


def validate_paired_frame(frame: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"missing paired columns: {missing}")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError("duplicate or missing paired keys")
    values = frame[["actual_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike", "ewma_qlike", "delta_ridge_minus_ewma"]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite paired forecast, target, score or delta")
    if (frame.actual_rv < 0).any() or (frame[["ridge_forecast", "ewma_forecast"]] <= 0).any().any():
        raise ValueError("target/forecast support violates frozen score contract")
    if not frame.horizon.isin([1, 5, 20]).all() or not frame.outer_fold.isin([1, 2, 3]).all():
        raise ValueError("unexpected horizon or fold")
    expected = frame.sort_values(KEYS, kind="stable").reset_index(drop=True)
    if not frame.reset_index(drop=True).equals(expected):
        raise ValueError("paired rows are not in frozen horizon/fold/origin order")


def _quantile_summary(values: np.ndarray) -> dict:
    q = np.quantile(values, QUANTILE_P)
    return {f"p{int(round(p*100)):02d}": float(v) for p, v in zip(QUANTILE_P, q)}


def _delta_stats(d: np.ndarray) -> dict:
    return {"n": int(len(d)), "sum": float(d.sum()), "mean": float(d.mean()),
            "median": float(np.median(d)), "sample_sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "positive_count": int(np.sum(d > 0)), "negative_count": int(np.sum(d < 0)),
            "zero_count": int(np.sum(d == 0))}


def _key_string(row: pd.Series) -> tuple[str, int]:
    return str(row.origin_date), int(row.outer_fold)


def tail_attribution(frame: pd.DataFrame) -> dict:
    result = {"definition": "Ridge QLIKE minus EWMA QLIKE; positive is Ridge deterioration", "by_horizon": {}}
    for h, g in frame.groupby("horizon", sort=True):
        g = g.copy()
        d = g.delta_ridge_minus_ewma.to_numpy(float)
        stats = _delta_stats(d)
        abs_order = g.assign(_abs=np.abs(d)).sort_values(["_abs", "origin_date", "outer_fold"], ascending=[False, True, True], kind="stable")
        pos_order = g.loc[g.delta_ridge_minus_ewma > 0].sort_values(["delta_ridge_minus_ewma", "origin_date", "outer_fold"], ascending=[False, True, True], kind="stable")
        total_abs, total_pos, net = float(np.abs(d).sum()), float(np.maximum(d, 0).sum()), float(d.sum())
        abs_conc, pos_conc = {}, {}
        for k in (1, 5, 10):
            rows = abs_order.head(k)
            signed = float(rows.delta_ridge_minus_ewma.sum())
            abs_c = float(np.abs(rows.delta_ridge_minus_ewma).sum())
            pos_c = float(np.maximum(rows.delta_ridge_minus_ewma, 0).sum())
            abs_conc[str(k)] = {"signed_contribution": signed, "absolute_contribution": abs_c,
                                "share_total_absolute": abs_c / total_abs if total_abs else None,
                                "positive_part": pos_c, "share_total_positive": pos_c / total_pos if total_pos else None,
                                "tie_break_origin_date": str(rows.iloc[0].origin_date) if len(rows) else None,
                                "tie_break_outer_fold": int(rows.iloc[0].outer_fold) if len(rows) else None}
            prows = pos_order.head(k)
            psum = float(prows.delta_ridge_minus_ewma.sum())
            pos_conc[str(k)] = {"contribution": psum, "share_total_positive": psum / total_pos if total_pos else None}
        abs_rank = np.abs(d)
        top_shock = abs_order.head(min(10, len(abs_order)))
        positive_origin = pos_order.iloc[0] if len(pos_order) else None
        largest_abs = abs_order.iloc[0]
        leave_fold = {}
        for fold in sorted(g.outer_fold.unique()):
            keep = g.outer_fold.ne(fold)
            leave_fold[str(int(fold))] = {"n": int(keep.sum()), "mean": float(g.loc[keep, "delta_ridge_minus_ewma"].mean()) if keep.any() else None}
        trim = {}
        ordered = np.sort(d)
        for pct in (.01, .05):
            ktrim = int(math.floor(pct * len(d)))
            kept = ordered[ktrim:len(d)-ktrim] if ktrim else ordered
            trim[f"{int(pct*100)}pct_each_tail"] = {"trimmed_each_side": ktrim, "n": int(len(kept)), "mean": float(kept.mean())}
        unstable = abs(net) / total_abs < .01 if total_abs else True
        result["by_horizon"][str(int(h))] = {
            **stats,
            "net_to_absolute_ratio": abs(net) / total_abs if total_abs else None,
            "net_ratio_stability": "UNSTABLE" if unstable else "STABLE_DESCRIPTIVELY",
            "net_absolute_numerator": abs(net), "absolute_denominator": total_abs,
            "top_absolute": abs_conc, "top_positive": pos_conc,
            "CR5": pos_conc["5"]["share_total_positive"], "CR10": pos_conc["10"]["share_total_positive"],
            "mean_excluding_largest_absolute": float(g.drop(index=largest_abs.name).delta_ridge_minus_ewma.mean()) if len(g) > 1 else None,
            "removed_largest_absolute_origin_fold": {"origin_date": str(largest_abs.origin_date), "outer_fold": int(largest_abs.outer_fold)},
            "mean_excluding_largest_positive": float(g.drop(index=positive_origin.name).delta_ridge_minus_ewma.mean()) if positive_origin is not None and len(g) > 1 else None,
            "removed_largest_positive_origin_fold": ({"origin_date": str(positive_origin.origin_date), "outer_fold": int(positive_origin.outer_fold)} if positive_origin is not None else None),
            "leave_one_fold_out_pooled_means": leave_fold, "trimmed_means": trim,
            "top_shock_cohort": {"rows_inspected": int(len(top_shock)), "mean_actual_rv": float(top_shock.actual_rv.mean()),
                                 "mean_ridge_forecast": float(top_shock.ridge_forecast.mean()),
                                 "mean_ewma_forecast": float(top_shock.ewma_forecast.mean()),
                                 "mean_paired_delta": float(top_shock.delta_ridge_minus_ewma.mean()),
                                 "zero_target_count": int((top_shock.actual_rv == 0).sum()),
                                 "min_origin_date": str(top_shock.origin_date.min()), "max_origin_date": str(top_shock.origin_date.max())},
        }
    return result


def magnitude_diagnostics(frame: pd.DataFrame, floor: float) -> dict:
    out = {}
    for h, g in frame.groupby("horizon", sort=True):
        models = {}
        y = g.actual_rv.to_numpy(float)
        for model, fc_col, loss_col in (("ridge", "ridge_forecast", "ridge_qlike"), ("ewma", "ewma_forecast", "ewma_qlike")):
            f = g[fc_col].to_numpy(float)
            loss = g[loss_col].to_numpy(float)
            pos = y > 0
            ratio = f[pos] / y[pos]
            logratio = np.log(ratio)
            categories = np.where(f < y, "under", np.where(f > y, "over", "equal"))
            catstats = {}
            paired_delta = g.delta_ridge_minus_ewma.to_numpy(float)
            for cat in ("under", "over", "equal"):
                m = categories == cat
                catstats[cat] = {"n": int(m.sum()), "model_mean_qlike": float(loss[m].mean()) if m.any() else None,
                                 "paired_mean_delta": float(paired_delta[m].mean()) if m.any() else None,
                                 "paired_median_delta": float(np.median(paired_delta[m])) if m.any() else None}
            models[model] = {
                "target_support": {"n": int(len(y)), "zero_target_count": int((y == 0).sum()), "positive_target_count": int(pos.sum()),
                                   "target_quantiles": _quantile_summary(y)},
                "forecast_quantiles": _quantile_summary(f),
                "forecast_to_target_positive_only": {"n": int(pos.sum()), "ratio_quantiles": _quantile_summary(ratio),
                                                     "log_ratio_quantiles": _quantile_summary(logratio)} if pos.any() else {"n": 0},
                "zero_target_forecast_summary": {"n": int((~pos).sum()), "forecast_mean": float(f[~pos].mean()) if (~pos).any() else None,
                                                 "forecast_quantiles": _quantile_summary(f[~pos]) if (~pos).any() else None,
                                                 "mean_qlike": float(loss[~pos].mean()) if (~pos).any() else None},
                "under_over_equal_vs_actual": {k: int(np.sum(categories == k)) for k in ("under", "over", "equal")},
                "exact_floor_hit_count": int(np.sum(f == floor)),
                "near_floor_count_le_10x": int(np.sum(f <= 10 * floor)),
                "qlike_by_forecast_target_category": catstats,
            }
        out[str(int(h))] = models
    return out


def magnitude_frame_diagnostics(frame: pd.DataFrame, floor: float) -> dict:
    """Model-specific category counts and both loss means/delta within each model category."""
    out = magnitude_diagnostics(frame, floor)
    for h, g in frame.groupby("horizon", sort=True):
        for model, fc_col in (("ridge", "ridge_forecast"), ("ewma", "ewma_forecast")):
            f, y = g[fc_col].to_numpy(float), g.actual_rv.to_numpy(float)
            cats = np.where(f < y, "under", np.where(f > y, "over", "equal"))
            for cat in ("under", "over", "equal"):
                m = cats == cat
                if m.any():
                    d = g.delta_ridge_minus_ewma.to_numpy(float)[m]
                    out[str(int(h))][model]["qlike_by_forecast_target_category"][cat]["candidate_minus_reference_mean"] = float(d.mean())
    return out


def _draw_pooled_bootstrap(deltas_by_fold: list[np.ndarray], rng: np.random.Generator, h: int,
                           replicates: int = 10_000) -> tuple[np.ndarray, list[int]]:
    sizes = np.asarray([len(d) for d in deltas_by_fold], dtype=float)
    if (sizes <= 0).any():
        raise ValueError("every outer fold must contain paired rows")
    fold_draws, blocks = [], []
    for d in deltas_by_fold:
        n = len(d)
        block = min(n, max(h, int(math.ceil(n ** (1.0 / 3.0)))))
        blocks.append(block)
        nblocks = int(math.ceil(n / block))
        starts = rng.integers(0, n, size=(replicates, nblocks), dtype=np.int32)
        indices = (starts[:, :, None] + np.arange(block, dtype=np.int32)[None, None, :]) % n
        indices = indices.reshape(replicates, -1)[:, :n]
        fold_draws.append(d[indices].mean(axis=1))
    pooled = np.average(np.vstack(fold_draws), axis=0, weights=sizes)
    return pooled, blocks


def bootstrap_bounds(deltas_by_fold: list[np.ndarray], h: int, replicates: int = 10_000,
                     seed: int = 2701, frozen_model=None, rng: np.random.Generator | None = None) -> dict:
    """Get same-draw Bonferroni lower/upper; compare upper to hashed frozen implementation."""
    rng = rng or np.random.default_rng(seed)
    pooled, blocks = _draw_pooled_bootstrap(deltas_by_fold, rng, h, replicates)
    alpha = .05 / 3
    upper = float(np.quantile(pooled, 1 - alpha))
    lower = float(np.quantile(pooled, alpha))
    official = None
    if frozen_model is not None:
        # Recreate the frozen function from the same initial seed and same prior-horizon draw consumption.
        # Caller supplies an already synchronized official RNG when multiple horizons are processed.
        official = frozen_model._bootstrap_upper(deltas_by_fold, frozen_model_rng_for_compare(deltas_by_fold, h, seed, replicates), h)
        if not math.isclose(official["one_sided_bonferroni_98_333333_percent_upper"], upper, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"bootstrap upper mismatch at h={h}")
    return {"lower": lower, "upper": upper, "frozen_upper": official["one_sided_bonferroni_98_333333_percent_upper"] if official else upper,
            "replicates": replicates, "seed": seed, "block_lengths_by_fold": blocks,
            "bootstrap_mean": float(pooled.mean()), "same_draw_lower_is_post_hoc": True}


def frozen_model_rng_for_compare(deltas_by_fold, h, seed, replicates):
    """A helper is replaced by a stream-aware comparator in the run path; isolated unit-test comparator."""
    return np.random.default_rng(seed)


def fold_diagnostics(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for h in sorted(frame.horizon.unique()):
        g_h = frame[frame.horizon == h]
        for fold in (1, 2, 3):
            g = g_h[g_h.outer_fold == fold]
            d = g.delta_ridge_minus_ewma.to_numpy(float)
            kept = g_h[g_h.outer_fold != fold].delta_ridge_minus_ewma
            rows.append({"horizon": int(h), "outer_fold": int(fold), "matched_n": int(len(g)),
                         "ridge_qlike": float(g.ridge_qlike.mean()), "ewma_qlike": float(g.ewma_qlike.mean()),
                         "mean_delta": float(d.mean()), "median_delta": float(np.median(d)),
                         "sample_sd_delta": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                         "positive_count": int(np.sum(d > 0)), "negative_count": int(np.sum(d < 0)), "zero_count": int(np.sum(d == 0)),
                         "positive_share": float(np.mean(d > 0)), "negative_share": float(np.mean(d < 0)), "zero_share": float(np.mean(d == 0)),
                         "leave_one_fold_out_pooled_mean": float(kept.mean())})
    return rows


def numerical_audit(frame: pd.DataFrame, frozen_model, floor: float, integrity: dict) -> dict:
    y = frame.actual_rv.to_numpy(float)
    rid = frame.ridge_forecast.to_numpy(float)
    ew = frame.ewma_forecast.to_numpy(float)
    rql = frozen_model.qlike(y, rid)
    eql = frozen_model.qlike(y, ew)
    delta = rql - eql
    saved_rql = frame.ridge_qlike.to_numpy(float)
    saved_eql = frame.ewma_qlike.to_numpy(float)
    saved_delta = frame.delta_ridge_minus_ewma.to_numpy(float)
    def classification(ok): return "CONFIRMED" if ok else "SUSPECTED"
    checks = {
        "finite_targets_predictions_losses_deltas": classification(np.isfinite(frame[REQUIRED[4:]].to_numpy(float)).all()),
        "nonnegative_targets_and_zero_support": classification(bool((y >= 0).all())),
        "positive_forecasts": classification(bool((rid > 0).all() and (ew > 0).all())),
        "exact_row_qlike_identity": classification(bool(np.max(np.abs(rql-saved_rql)) <= 1e-12 and np.max(np.abs(eql-saved_eql)) <= 1e-12)),
        "exact_row_delta_identity": classification(bool(np.max(np.abs(delta-saved_delta)) <= 1e-12)),
        "unique_complete_pair_keys": classification(not frame.duplicated(KEYS).any() and not frame[KEYS].isna().any().any()),
        "ordered_horizon_fold_origin_keys": classification(frame[KEYS].reset_index(drop=True).equals(frame.sort_values(KEYS, kind="stable")[KEYS].reset_index(drop=True))),
        "code_config_hashes_match_verified_bundle": "CONFIRMED" if integrity else "SUSPECTED",
        "close_based_target_rederivation": "NOT_ESTIMABLE_FROM_PRESERVED_ARTIFACTS",
        "per_row_model_config_hash": "NOT_ESTIMABLE_FROM_PRESERVED_ARTIFACTS",
        "feature_availability_cutoff": "NOT_ESTIMABLE_FROM_PRESERVED_ARTIFACTS",
    }
    ranges = {}
    for name, values in (("target", y), ("ridge_forecast", rid), ("ewma_forecast", ew)):
        ranges[name] = {"min": float(np.min(values)), "max": float(np.max(values)),
                        "max_over_min": float(np.max(values)/np.min(values)) if np.min(values) > 0 else None}
    pos = y > 0
    ratios = {"ridge": rid[pos]/y[pos], "ewma": ew[pos]/y[pos]}
    return {"checks": checks, "all_required_checks_confirmed": all(v == "CONFIRMED" for k,v in checks.items() if "NOT_ESTIMABLE" not in v),
            "rows": int(len(frame)), "duplicate_key_count": int(frame.duplicated(KEYS).sum()),
            "missing_key_count": int(frame[KEYS].isna().any(axis=1).sum()), "target_zero_count": int((y==0).sum()),
            "forecast_exact_floor_hits": {"ridge": int((rid==floor).sum()), "ewma": int((ew==floor).sum())},
            "near_floor_counts": {"ridge": int((rid<=10*floor).sum()), "ewma": int((ew<=10*floor).sum())},
            "max_abs_row_score_error": {"ridge": float(np.max(np.abs(rql-saved_rql))), "ewma": float(np.max(np.abs(eql-saved_eql)))},
            "max_abs_row_delta_error": float(np.max(np.abs(delta-saved_delta))), "dynamic_ranges": ranges,
            "positive_target_forecast_to_target_extrema": {m: {"min": float(np.min(v)), "max": float(np.max(v))} for m,v in ratios.items()},
            "verified_bundle_integrity": integrity}


def _phase15_context(inventory: dict) -> dict:
    """Extract within-XAU descriptive context only; never pools cross-asset raw QLIKE."""
    manifest_path = PHASE15_DIR / "manifest.json"
    man = json.loads(manifest_path.read_text())
    verified = []
    for relative, entry in man.get("artifacts", {}).items():
        f = PHASE15_DIR / relative
        if not f.is_file() or f.stat().st_size != entry["bytes"] or sha256_file(f) != entry["sha256"]:
            raise ValueError(f"Phase15.3 manifest mismatch: {relative}")
        verified.append(relative)
    metrics = json.loads((PHASE15_DIR/"model_metrics.json").read_text())
    intervals = json.loads((PHASE15_DIR/"paired_loss_intervals.json").read_text())
    summary = json.loads((PHASE15_DIR/"run_summary.json").read_text())
    tails_path = PHASE15_DIR/"h1_shock_sensitivity.csv"
    tails = pd.read_csv(tails_path).to_dict(orient="records")
    return {"source_bundle": str(PHASE15_DIR.relative_to(ROOT)), "manifest_entries_verified": len(verified),
            "within_asset_metrics": metrics, "within_asset_paired_uncertainty": intervals,
            "run_summary": summary, "h1_tail_sensitivity_rows": tails,
            "cross_asset_pooling_performed": False,
            "limitations": ["Different asset/target protocol and volatility scale; no pooled raw scores.",
                            "Phase15 and Phase28 development data; PIT and independent holdout remain unverified."]}


def _plot_tail(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, h in zip(axes, (1,5,20)):
        g = frame[frame.horizon == h].copy()
        ad = np.sort(np.abs(g.delta_ridge_minus_ewma.to_numpy(float)))[::-1]
        pdv = np.sort(np.maximum(g.delta_ridge_minus_ewma.to_numpy(float), 0))[::-1]
        for values, label, denom in ((ad, "absolute contribution", np.abs(g.delta_ridge_minus_ewma).sum()),
                                     (pdv, "positive deterioration", np.maximum(g.delta_ridge_minus_ewma,0).sum())):
            y = np.cumsum(values)/denom if denom else np.zeros_like(values)
            ax.plot(np.arange(1,len(y)+1),y,label=label)
        ax.set_title(f"h={h}; n={len(g)}"); ax.set_xlabel("ranked rows")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("cumulative within-horizon share")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Phase 28.2 Ridge vs EWMA: descriptive tail concentration")
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)


def _plot_magnitude(frame: pd.DataFrame, floor: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, h in zip(axes, (1,5,20)):
        g = frame[frame.horizon == h]; y = g.actual_rv.to_numpy(float)
        for col,label,color in (("ridge_forecast","Ridge","tab:blue"),("ewma_forecast","EWMA(0.94)","tab:orange")):
            f=g[col].to_numpy(float)
            ax.scatter(np.log10(np.maximum(f,floor)),np.log10(np.maximum(y,floor)),s=7,alpha=.32,label=label,color=color)
        lo=min(np.log10(max(floor,float(g.actual_rv.min()))),np.log10(floor))
        hi=max(np.log10(max(floor,float(g.actual_rv.max()))),np.log10(float(g.ridge_forecast.max())),np.log10(float(g.ewma_forecast.max())))
        ax.plot([lo,hi],[lo,hi],"k--",lw=1)
        ax.set_title(f"h={h}; zero targets={(y==0).sum()}"); ax.set_xlabel("log10 forecast"); ax.grid(alpha=.2)
    axes[0].set_ylabel("log10 actual RV"); axes[-1].legend()
    fig.suptitle("Forecast magnitude vs realized variance (log axes; frozen floor)")
    fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)


def _plot_folds(rows: list[dict], path: Path) -> None:
    df=pd.DataFrame(rows); fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=False)
    for ax,h in zip(axes,(1,5,20)):
        g=df[df.horizon==h]; x=np.arange(1,4)
        ax.errorbar(x,g.mean_delta,yerr=g.sample_sd_delta,fmt="o",capsize=4,label="fold mean ± 1 within-fold SD")
        pooled=float(g.matched_n.dot(g.mean_delta)/g.matched_n.sum())
        ax.axhline(pooled,color="black",linestyle="--",label=f"pooled mean {pooled:.3g}")
        ax.axhline(0,color="gray",linewidth=.8); ax.set_xticks(x);ax.set_xlabel("outer fold");ax.set_title(f"h={h}");ax.grid(alpha=.2)
    axes[0].set_ylabel("Ridge − EWMA QLIKE; descriptive spread")
    axes[-1].legend(fontsize=8);fig.suptitle("Fold effects (error bars are ±1 SD, not confidence intervals)")
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def _reconcile(frame: pd.DataFrame, fold_saved: pd.DataFrame, result: dict, frozen_model, phase28_protocol: dict,
               integrity: dict) -> tuple[dict, dict]:
    floor = frozen_model.FLOOR
    if floor != 1e-12 or floor != float(phase28_protocol["score"]["formula"].split(",")[1].split(")")[0]):
        raise ValueError("could not confirm exact frozen Phase28 score floor")
    validate_paired_frame(frame)
    actual, ridge, ewma = (frame[c].to_numpy(float) for c in ("actual_rv","ridge_forecast","ewma_forecast"))
    rec = {}
    for model, forecast_col, score_col in (("ridge","ridge_forecast","ridge_qlike"),("ewma","ewma_forecast","ewma_qlike")):
        score=frozen_model.qlike(actual,frame[forecast_col].to_numpy(float))
        saved=frame[score_col].to_numpy(float)
        rec[model] = {"max_abs_row_score_error":float(np.max(np.abs(score-saved))),"mean_recomputed_qlike":float(score.mean()),"mean_saved_qlike":float(saved.mean())}
        if rec[model]["max_abs_row_score_error"]>1e-12:
            raise ValueError(f"row score mismatch ({model})")
    d=frame.ridge_qlike.to_numpy(float)-frame.ewma_qlike.to_numpy(float)
    stored=frame.delta_ridge_minus_ewma.to_numpy(float)
    if np.max(np.abs(d-stored))>1e-12: raise ValueError("row delta mismatch")
    rng_official=np.random.default_rng(frozen_model.BOOTSTRAP_SEED)
    rng_draws=np.random.default_rng(frozen_model.BOOTSTRAP_SEED)
    horizon_results={}
    for h in (1,5,20):
        gh=frame[frame.horizon==h]
        fold_d=[gh[gh.outer_fold==k].delta_ridge_minus_ewma.to_numpy(float) for k in (1,2,3)]
        official=frozen_model._bootstrap_upper(fold_d,rng_official,h)
        pooled,blocks=_draw_pooled_bootstrap(fold_d,rng_draws,h,frozen_model.BOOTSTRAP_REPLICATES)
        alpha=frozen_model.FAMILY_ALPHA
        upper=float(np.quantile(pooled,1-alpha));lower=float(np.quantile(pooled,alpha))
        if abs(upper-official["one_sided_bonferroni_98_333333_percent_upper"])>1e-9:
            raise ValueError(f"frozen bootstrap upper mismatch h={h}")
        official_h=result["horizons"][str(h)]["bootstrap"]["one_sided_bonferroni_98_333333_percent_upper"]
        if abs(upper-official_h)>1e-9: raise ValueError(f"saved official upper mismatch h={h}")
        pooled_mean=float(d[frame.horizon.to_numpy()==h].mean())
        stored_mean=float(result["horizons"][str(h)]["mean_paired_delta"])
        if abs(pooled_mean-stored_mean)>1e-9: raise ValueError(f"saved pooled mean mismatch h={h}")
        horizon_results[str(h)]={"n":int(len(gh)),"ridge_qlike":float(gh.ridge_qlike.mean()),"ewma_qlike":float(gh.ewma_qlike.mean()),
            "mean_delta":pooled_mean,"saved_phase28_mean_delta":stored_mean,"median_delta":float(np.median(gh.delta_ridge_minus_ewma)),
            "fold_rows":{str(k):int(len(fold_d[k-1])) for k in (1,2,3)},"block_lengths_by_fold":blocks,
            "bootstrap_replicates":frozen_model.BOOTSTRAP_REPLICATES,"seed":frozen_model.BOOTSTRAP_SEED,
            "official_upper_recomputed":upper,"official_upper_saved":official_h,"same_draw_lower_post_hoc":lower,
            "bootstrap_upper_abs_error":abs(upper-official_h)}
        for fold in (1,2,3):
            saved_row=fold_saved[(fold_saved.horizon==h)&(fold_saved.outer_fold==fold)]
            if len(saved_row)!=1: raise ValueError(f"saved fold row missing/duplicate h{h} f{fold}")
            gf=gh[gh.outer_fold==fold]
            for col,key in (("ridge_qlike","ridge_qlike"),("ewma_qlike","ewma_qlike"),("delta_ridge_minus_ewma","mean_paired_delta_ridge_minus_ewma")):
                v=float(gf[col].mean()); s=float(saved_row.iloc[0][key])
                if abs(v-s)>1e-9: raise ValueError(f"saved fold mismatch h{h} f{fold} {key}")
    return {"phase28_decision_preserved":result["decision"],"floor":floor,"row_score_reconciliation":rec,
            "max_abs_row_delta_error":float(np.max(np.abs(d-stored))),"by_horizon":horizon_results,
            "matched_key_count":int(len(frame)),"matched_key_duplicates":int(frame.duplicated(KEYS).sum()),
            "phase28_input_hashes":integrity}, {"floor":floor,"horizons":horizon_results}


def run(output_dir: Path = RUN_DIR) -> dict:
    """One empirical pass after unit tests. Writes aggregates and plots only."""
    integrity=validate_artifact_contract()
    frozen_model=_load_frozen_model(P28_DIR/"model_execution.py")
    phase28_protocol=json.loads((P28_DIR/"frozen_protocol.json").read_text())
    frame=pd.read_csv(P28_DIR/"paired_forecasts.csv",parse_dates=["origin_date","target_end_date"])
    frame["origin_date"]=frame.origin_date.dt.strftime("%Y-%m-%d")
    frame["target_end_date"]=frame.target_end_date.dt.strftime("%Y-%m-%d")
    fold_saved=pd.read_csv(P28_DIR/"fold_metrics.csv")
    result=json.loads((P28_DIR/"model_results.json").read_text())
    score, replay = _reconcile(frame,fold_saved,result,frozen_model,phase28_protocol,integrity)
    # No tail/magnitude interpretation occurs until score identity and the official bounds are verified.
    tail=tail_attribution(frame)
    magnitude=magnitude_frame_diagnostics(frame,replay["floor"])
    folds=fold_diagnostics(frame)
    num=numerical_audit(frame,frozen_model,replay["floor"],integrity)
    score["cross_asset_context_phase15_3"]=_phase15_context(json.loads(INVENTORY_PATH.read_text()))
    score["evidence_classification"]="POST_HOC_DESCRIPTIVE_DEVELOPMENT_SAMPLE_ONLY"
    score["decision_implication"]="Preserve Phase28.2 BOUNDED_OFFLINE_NEGATIVE_RESULT; no promotion or new protocol inferred."
    score["magnitude_diagnostics_by_horizon"]=magnitude
    score["fold_diagnostics_by_horizon"]=folds
    # Only aggregate rows are written; input per-origin observations are not copied into outputs.
    (output_dir/"score_reconciliation.json").write_text(json.dumps(score,indent=2,sort_keys=True)+"\n")
    (output_dir/"tail_sensitivity.json").write_text(json.dumps(tail,indent=2,sort_keys=True)+"\n")
    pd.DataFrame(folds).to_csv(output_dir/"fold_horizon_diagnostics.csv",index=False,lineterminator="\n",float_format="%.17g")
    (output_dir/"numerical_audit.json").write_text(json.dumps(num,indent=2,sort_keys=True)+"\n")
    attribution_rows=[]
    for h, info in tail["by_horizon"].items():
        attribution_rows.append({"horizon":int(h),"n":info["n"],"sum_delta":info["sum"],"mean_delta":info["mean"],"median_delta":info["median"],
            "sample_sd_delta":info["sample_sd"],"positive_count":info["positive_count"],"negative_count":info["negative_count"],"zero_count":info["zero_count"],
            "net_to_absolute_ratio":info["net_to_absolute_ratio"],"net_ratio_stability":info["net_ratio_stability"],
            "CR5":info["CR5"],"CR10":info["CR10"],"top1_abs_share":info["top_absolute"]["1"]["share_total_absolute"],
            "top5_abs_share":info["top_absolute"]["5"]["share_total_absolute"],"top10_abs_share":info["top_absolute"]["10"]["share_total_absolute"],
            "mean_without_largest_abs":info["mean_excluding_largest_absolute"],"mean_without_largest_positive":info["mean_excluding_largest_positive"]})
    pd.DataFrame(attribution_rows).to_csv(output_dir/"paired_loss_attribution_by_horizon.csv",index=False,lineterminator="\n",float_format="%.17g")
    _plot_tail(frame,output_dir/"tail_concentration.png")
    _plot_magnitude(frame,replay["floor"],output_dir/"forecast_magnitude.png")
    _plot_folds(folds,output_dir/"fold_effects.png")
    return {"output_dir":str(output_dir),"horizons":score["by_horizon"],"decision":score["phase28_decision_preserved"]}


if __name__ == "__main__":
    print(json.dumps(run(),indent=2,sort_keys=True))
