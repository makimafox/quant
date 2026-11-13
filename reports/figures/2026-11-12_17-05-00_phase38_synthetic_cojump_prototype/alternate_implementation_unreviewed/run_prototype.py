"""Synthetic-only co-jump feature/model pipeline demonstration.

This script generates its own values. It must never load market data.
The planted lead relationship only demonstrates pipeline mechanics.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 38001
DAYS = 800
BARS_PER_DAY = 96
TRAIN_PAIRS = 560
EWMA_LAMBDA = 0.94


def median(values: list[float]) -> float:
    return statistics.median(values)


def robust_scale(values: list[float]) -> float:
    center = median(values)
    return 1.4826 * median([abs(value - center) for value in values])


def qlike(actual: float, forecast: float) -> float:
    if not (math.isfinite(actual) and actual >= 0 and math.isfinite(forecast) and forecast > 0):
        raise ValueError("QLIKE inputs must be finite, with nonnegative target and positive forecast")
    return math.log(forecast) + actual / forecast


def make_fixture() -> tuple[list[int], list[float], list[float]]:
    rng = random.Random(SEED)
    latent = [rng.choices((0, 1, 2), weights=(0.72, 0.23, 0.05), k=1)[0] for _ in range(DAYS)]
    xau_days: list[list[float]] = []
    vol_days: list[list[float]] = []
    for day in range(DAYS):
        # Current co-jumps are the feature; the previous day's count scales
        # today's background variance, planting the documented one-step link.
        previous_signal = latent[day - 1] if day else 0
        day_scale = 0.001 * (1.0 + 2.0 * previous_signal)
        xau = [rng.gauss(0.0, day_scale) for _ in range(BARS_PER_DAY)]
        vol = [rng.gauss(0.0, 0.001) for _ in range(BARS_PER_DAY)]
        jump_positions = rng.sample(range(BARS_PER_DAY), latent[day])
        for position in jump_positions:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            xau[position] += sign * 0.006
            vol_sign = sign if rng.random() < 0.75 else -sign
            vol[position] += vol_sign * 0.006
        xau_days.append(xau)
        vol_days.append(vol)

    features: list[int] = []
    realized_variance: list[float] = []
    for xau, vol in zip(xau_days, vol_days, strict=True):
        xau_scale, vol_scale = robust_scale(xau), robust_scale(vol)
        if not (math.isfinite(xau_scale) and xau_scale > 0 and math.isfinite(vol_scale) and vol_scale > 0):
            raise ValueError("degenerate within-day robust scale")
        count = sum(
            abs(xau_return) > 4.0 * xau_scale and abs(vol_return) > 4.0 * vol_scale
            for xau_return, vol_return in zip(xau, vol, strict=True)
        )
        if not math.isfinite(float(count)):
            raise ValueError("nonfinite co-jump feature")
        features.append(count)
        realized_variance.append(math.fsum(value * value for value in xau))
    if len(set(features)) < 2:
        raise ValueError("co-jump feature has zero variance")
    return features, realized_variance, latent


def fit_ridge_log_variance(x: list[int], y: list[float]) -> tuple[float, float, float, float]:
    mean_x = statistics.fmean(x)
    std_x = statistics.pstdev(x)
    if std_x <= 0:
        raise ValueError("training feature has zero variance")
    z = [(value - mean_x) / std_x for value in x]
    log_y = [math.log(value) for value in y]
    mean_y = statistics.fmean(log_y)
    numerator = math.fsum(a * (b - mean_y) for a, b in zip(z, log_y, strict=True))
    denominator = math.fsum(value * value for value in z) + 1.0  # fixed alpha=1
    coefficient = numerator / denominator
    intercept = mean_y  # standardized feature has zero training mean
    return mean_x, std_x, coefficient, intercept


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    feature, daily_rv, latent = make_fixture()
    # Origin t predicts target day t+1. All data are synthetic consecutive days.
    x = feature[:-1]
    y = daily_rv[1:]
    if len(x) != DAYS - 1 or len(x) <= TRAIN_PAIRS:
        raise ValueError("unexpected synthetic origin/target alignment")

    x_train, y_train = x[:TRAIN_PAIRS], y[:TRAIN_PAIRS]
    mean_x, std_x, coefficient, intercept = fit_ridge_log_variance(x_train, y_train)
    ridge_predictions = [
        math.exp(intercept + coefficient * ((value - mean_x) / std_x))
        for value in x[TRAIN_PAIRS:]
    ]

    # Fixed EWMA(0.94), updated with observed synthetic RV through each origin.
    ewma_state = daily_rv[0]
    ewma_predictions: list[float] = []
    for origin in range(1, DAYS - 1):
        ewma_state = EWMA_LAMBDA * ewma_state + (1.0 - EWMA_LAMBDA) * daily_rv[origin]
        if origin >= TRAIN_PAIRS:
            ewma_predictions.append(ewma_state)
    targets = y[TRAIN_PAIRS:]
    if len(targets) != len(ridge_predictions) or len(targets) != len(ewma_predictions):
        raise ValueError("keyed test rows do not align")
    ridge_losses = [qlike(a, f) for a, f in zip(targets, ridge_predictions, strict=True)]
    ewma_losses = [qlike(a, f) for a, f in zip(targets, ewma_predictions, strict=True)]

    score_path = ROOT / "synthetic_test_scores.csv"
    with score_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("synthetic_origin_day", "synthetic_target_day", "cojump_intensity", "latent_count_for_debug_only", "target_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike", "ewma_qlike"))
        for offset, (target, ridge, ewma, ridge_loss, ewma_loss) in enumerate(zip(
            targets, ridge_predictions, ewma_predictions, ridge_losses, ewma_losses, strict=True
        )):
            origin = TRAIN_PAIRS + offset
            writer.writerow((origin, origin + 1, x[origin], latent[origin], target, ridge, ewma, ridge_loss, ewma_loss))

    summary = {
        "status": "SYNTHETIC_SOFTWARE_VALIDATION",
        "claim_scope": "pipeline demonstration on a deliberately planted synthetic relationship; no market evidence",
        "seed": SEED,
        "synthetic_days": DAYS,
        "bars_per_day": BARS_PER_DAY,
        "eligible_origin_target_pairs": len(x),
        "train_pairs": TRAIN_PAIRS,
        "test_pairs": len(targets),
        "feature": "cojump_intensity_t",
        "model": {"family": "one_feature_ridge_on_log_RV", "alpha": 1.0, "intercept": intercept, "standardized_coefficient": coefficient, "training_feature_mean": mean_x, "training_feature_population_sd": std_x},
        "baseline": {"family": "EWMA", "lambda": EWMA_LAMBDA},
        "metric": "QLIKE = log(f) + y/f; lower is better",
        "mean_test_qlike": {"ridge": statistics.fmean(ridge_losses), "ewma": statistics.fmean(ewma_losses), "ridge_minus_ewma": statistics.fmean([a - b for a, b in zip(ridge_losses, ewma_losses, strict=True)])},
        "interpretation": "The feature-target relationship was planted by the generator. Scores cannot establish real-market predictiveness, novelty, PIT, trading value, or model superiority.",
        "latent_count_column_note": "Included in the synthetic score file only for generator diagnostics; it is not a model input.",
    }
    summary_path = ROOT / "prototype_result.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme = """# Phase 38 synthetic co-jump prototype result\n\nThis artifact executes one fixed feature/model path on generated data only. The simulation deliberately plants a relationship between current-day co-jump intensity and next-day synthetic realized variance. This does not validate a Quant signal or a market model.\n\nSee `contract.md` for the frozen definition, split, model and baseline. `synthetic_test_scores.csv` contains only generated values and keyed synthetic results. `prototype_result.json` records the summary and explicit interpretation limits.\n\nNo database, provider, market observation, protected label, or forecast ledger was accessed. No empirical authorization or model-superiority decision is implied.\n"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    provenance = {
        "command": "python run_prototype.py",
        "exit_status": 0,
        "python": sys.version,
        "platform": platform.platform(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": sha256(Path(__file__)),
        "synthetic_only": True,
    }
    (ROOT / "runtime_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_paths = sorted(path for path in ROOT.rglob("*") if path.is_file() and path.name != "run_manifest.json")
    manifest = {"schema": "phase38-synthetic-prototype-manifest.v1", "files": [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in manifest_paths]}
    (ROOT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
