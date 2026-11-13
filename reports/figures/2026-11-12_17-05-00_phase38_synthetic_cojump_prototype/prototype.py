#!/usr/bin/env python3
"""Deterministic synthetic-only co-jump feature/model pipeline demonstration."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, mean, stdev

ROOT = Path(__file__).resolve().parent
CONTRACT_PATH = ROOT / "contract.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def robust_scale(values: list[float]) -> float:
    center = median(values)
    return 1.4826 * median([abs(v - center) for v in values])


def qlike(target: float, forecast: float) -> float:
    if not math.isfinite(target) or target < 0.0:
        raise ValueError("INVALID_TARGET")
    if not math.isfinite(forecast) or forecast <= 0.0:
        raise ValueError("INVALID_FORECAST")
    return math.log(forecast) + target / forecast


def generate_fixture(contract: dict) -> tuple[list[dict], list[dict]]:
    rng = random.Random(contract["seed"])
    days = contract["days"]
    bars_per_day = contract["bars_per_day"]
    base = contract["base_scale"]
    probabilities = contract["latent_cojump_count_probabilities"]
    jump_multiple = contract["jump_magnitude_multiple_of_day_scale"]
    probs = [(int(k), float(v)) for k, v in probabilities.items()]
    streams: list[dict] = []
    for day in range(days):
        u = rng.random()
        latent = 0 if u < probs[0][1] else (1 if u < probs[0][1] + probs[1][1] else 2)
        # This day’s scale was set by the previous day’s latent co-jump count.
        prev_count = streams[-1]["latent_count"] if streams else 0
        day_scale = base * (1.0 + 2.0 * prev_count)
        xau = [rng.gauss(0.0, day_scale) for _ in range(bars_per_day)]
        vol = [rng.gauss(0.0, day_scale * 1.4) for _ in range(bars_per_day)]
        jump_bars = rng.sample(range(bars_per_day), latent)
        for bar in jump_bars:
            x_sign = -1.0 if rng.random() < 0.5 else 1.0
            vol_aligned = rng.random() < 0.75
            v_sign = x_sign if vol_aligned else -x_sign
            xau[bar] += x_sign * jump_multiple * day_scale
            vol[bar] += v_sign * jump_multiple * day_scale * 1.4
        streams.append({"day": day, "latent_count": latent, "xau": xau, "vol": vol})

    rows: list[dict] = []
    for day, item in enumerate(streams):
        xs, vs = item["xau"], item["vol"]
        sx, sv = robust_scale(xs), robust_scale(vs)
        if not all(math.isfinite(v) for v in xs + vs + [sx, sv]):
            raise ValueError(f"NONFINITE_INPUT_OR_SCALE day={day}")
        if sx <= 0 or sv <= 0:
            raise ValueError(f"NONPOSITIVE_ROBUST_SCALE day={day} scale_xau={sx} scale_vol={sv}")
        count = sum(abs(x) > 4.0 * sx and abs(v) > 4.0 * sv for x, v in zip(xs, vs))
        rv = sum(x * x for x in xs)
        if not math.isfinite(count) or not math.isfinite(rv) or rv < 0:
            raise ValueError(f"INVALID_DERIVED_VALUE day={day} feature={count} rv={rv}")
        rows.append({"day": day, "feature": count, "daily_rv": rv, "latent_count": item["latent_count"]})

    pairs = []
    for origin in range(days - 1):
        pairs.append({"origin_day": origin, "target_day": origin + 1,
                      "feature": float(rows[origin]["feature"]), "target_rv": rows[origin + 1]["daily_rv"],
                      "origin_rv": rows[origin]["daily_rv"]})
    return rows, pairs


def main() -> int:
    try:
        contract = json.loads(CONTRACT_PATH.read_text())
        if contract.get("status") != "FROZEN_BEFORE_EXECUTION":
            raise ValueError("CONTRACT_NOT_FROZEN")
        source_hash = sha256(Path(__file__))
        contract_hash = sha256(CONTRACT_PATH)
        daily_rows, pairs = generate_fixture(contract)
        n_train = contract["split"]["train_pairs"]
        train, test = pairs[:n_train], pairs[n_train:]
        if len(train) != 560 or len(test) != 239 or len(pairs) != 799:
            raise ValueError(f"UNEXPECTED_SPLIT_COUNTS pairs={len(pairs)} train={len(train)} test={len(test)}")
        train_x = [r["feature"] for r in train]
        train_y = [r["target_rv"] for r in train]
        x_mean, x_sd = mean(train_x), stdev(train_x)
        if not math.isfinite(x_sd) or x_sd <= 0.0:
            raise ValueError(f"DEGENERATE_FEATURE train_sd={x_sd}")
        y_mean = mean(train_y)
        z_train = [(x - x_mean) / x_sd for x in train_x]
        denominator = sum(z * z for z in z_train) + contract["model"]["alpha"]
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError(f"INVALID_RIDGE_DENOMINATOR value={denominator}")
        slope = sum(z * (y - y_mean) for z, y in zip(z_train, train_y)) / denominator
        intercept = y_mean

        # Compute fixed EWMA forecasts sequentially; update with observed RV at each origin.
        lam = contract["baseline"]["lambda"]
        state = daily_rows[0]["daily_rv"]
        ewma_by_origin = {}
        for origin in range(len(daily_rows) - 1):
            if origin > 0:
                state = lam * state + (1.0 - lam) * daily_rows[origin]["daily_rv"]
            ewma_by_origin[origin] = state

        scored = []
        for row in test:
            z = (row["feature"] - x_mean) / x_sd
            model_forecast = intercept + slope * z
            ewma_forecast = ewma_by_origin[row["origin_day"]]
            if not math.isfinite(model_forecast) or model_forecast <= 0.0:
                raise ValueError(f"INVALID_RIDGE_FORECAST origin={row['origin_day']} forecast={model_forecast}")
            if not math.isfinite(ewma_forecast) or ewma_forecast <= 0.0:
                raise ValueError(f"INVALID_EWMA_FORECAST origin={row['origin_day']} forecast={ewma_forecast}")
            model_loss = qlike(row["target_rv"], model_forecast)
            ewma_loss = qlike(row["target_rv"], ewma_forecast)
            scored.append({**row, "ridge_forecast": model_forecast, "ewma_forecast": ewma_forecast,
                           "ridge_qlike": model_loss, "ewma_qlike": ewma_loss,
                           "paired_ridge_minus_ewma": model_loss - ewma_loss})

        if len({r["feature"] for r in pairs}) <= 1:
            raise ValueError("DEGENERATE_FEATURE_ALL_PAIRS")
        result_path = ROOT / "keyed_test_results.csv"
        fields = list(scored[0].keys())
        with result_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(scored)
        feature_path = ROOT / "feature_target_pairs.csv"
        with feature_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
            writer.writeheader()
            writer.writerows(pairs)

        summary = {
            "schema": "phase38-synthetic-cojump-results.v1",
            "status": "COMPLETED_SYNTHETIC_PIPELINE_DEMONSTRATION",
            "classification": "NOT_EMPIRICAL_NOT_A_NOVEL_FEATURE_CLAIM_NOT_A_MARKET_HOLDOUT",
            "seed": contract["seed"], "days": len(daily_rows), "bars_per_day": contract["bars_per_day"],
            "all_pairs": len(pairs), "train_pairs": len(train), "test_pairs": len(test),
            "feature": {"name": "cojump_intensity", "train_mean": x_mean, "train_sd": x_sd,
                        "all_pair_distinct_values": sorted(set(r["feature"] for r in pairs))},
            "model": {"family": "one_feature_ridge", "alpha": contract["model"]["alpha"],
                      "intercept": intercept, "standardized_feature_slope": slope,
                      "feature_mean_train_only": x_mean, "feature_sd_train_only": x_sd},
            "test": {"ridge_mean_qlike": mean(r["ridge_qlike"] for r in scored),
                     "ewma_094_mean_qlike": mean(r["ewma_qlike"] for r in scored),
                     "mean_paired_ridge_minus_ewma": mean(r["paired_ridge_minus_ewma"] for r in scored),
                     "ridge_positive_forecast_count": sum(r["ridge_forecast"] > 0 for r in scored),
                     "ewma_positive_forecast_count": sum(r["ewma_forecast"] > 0 for r in scored)},
            "runtime": {"python": sys.version, "implementation": platform.python_implementation(),
                        "platform": platform.platform(), "utc_completed_at": datetime.now(timezone.utc).isoformat()},
            "provenance": {"script": Path(__file__).name, "script_sha256": source_hash,
                           "contract": CONTRACT_PATH.name, "contract_sha256": contract_hash,
                           "random_generator": "random.Random MT19937; explicit seed; Python standard library only"},
            "outputs": ["feature_target_pairs.csv", "keyed_test_results.csv"],
            "interpretation": "The planted synthetic relationship is designed to exercise feature construction, chronological fit, forecast scoring and EWMA comparison. Its output cannot support empirical or market claims."
        }
        summary_path = ROOT / "results.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        deliverables = []
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and path.name != "run_manifest.json":
                deliverables.append({"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size,
                                     "sha256": sha256(path)})
        manifest = {"schema": "phase38-run-manifest.v1", "coverage": "all regular files under run directory except this manifest",
                    "files": deliverables}
        (ROOT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": summary["status"], "test": summary["test"],
                          "manifest_entries": len(deliverables), "script_sha256": source_hash}, sort_keys=True))
        return 0
    except Exception as exc:
        diagnostic = {"schema": "phase38-failure-diagnostics.v1", "status": "FAILED_CLOSED",
                      "exception_type": type(exc).__name__, "message": str(exc),
                      "utc_failed_at": datetime.now(timezone.utc).isoformat(),
                      "contract_sha256": sha256(CONTRACT_PATH) if CONTRACT_PATH.exists() else None,
                      "script_sha256": sha256(Path(__file__))}
        (ROOT / "failure_diagnostics.json").write_text(json.dumps(diagnostic, indent=2, sort_keys=True) + "\n")
        print(json.dumps(diagnostic, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
