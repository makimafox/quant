"""Single-run Phase 42 synthetic-only software validation; do not execute before review."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from quant.eda.features.intraday_cojump import intraday_cojump_feature
from quant.models.cojump_variance import CojumpVarianceRidge, score_qlike

OUT = Path(__file__).resolve().parent
N, BINS, TRAIN, SEED = 800, 80, 560, 4012


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    latent_jumps = rng.integers(1, 9, size=N)
    rv, features = np.empty(N), np.empty(N)
    raw_rows: list[dict[str, object]] = []

    for session in range(N):
        gc = rng.normal(0.0, 0.00035, BINS)
        vx = rng.normal(0.0, 0.00035, BINS)

        # J_session creates this session's paired jumps and hence feature_session.
        paired_locs = rng.choice(BINS, int(latent_jumps[session]), replace=False)
        paired_signs = rng.choice(np.array([-1.0, 1.0]), len(paired_locs))
        gc[paired_locs] += paired_signs * 0.015
        vx[paired_locs] += paired_signs * 0.012

        # The SAME prior origin state J_(session-1) creates target-only GC jumps
        # in this session. These contribute to RV_session but not co-jumps.
        prior_count = int(latent_jumps[session - 1]) if session > 0 else 0
        available = np.setdiff1d(np.arange(BINS), paired_locs, assume_unique=True)
        target_locs = rng.choice(available, prior_count, replace=False) if prior_count else np.array([], dtype=int)
        target_signs = rng.choice(np.array([-1.0, 1.0]), len(target_locs))
        gc[target_locs] += target_signs * 0.025

        feature = intraday_cojump_feature(
            gc, vx, expected_bins=BINS, clock_validated=True,
            contract_session_validated=True, quote_age_validated=True,
        )
        features[session] = float(feature["cojump_fraction"])
        rv[session] = float(gc @ gc)
        for bin_id, (g, v) in enumerate(zip(gc, vx, strict=True)):
            raw_rows.append({"classification": "SYNTHETIC", "session_index": session,
                             "bin_index": bin_id, "gc_return": format(float(g), ".17g"),
                             "vx_return": format(float(v), ".17g")})

    # Persist the generated inputs before the pre-scoring invariant so a
    # failure remains independently auditable and cannot invite a silent retry.
    write_csv(OUT / "synthetic_paired_returns.csv", raw_rows)
    write_csv(OUT / "synthetic_session_dgp.csv", [
        {"classification": "SYNTHETIC", "session_index": session,
         "latent_J": int(latent_jumps[session]),
         "cojump_fraction": format(float(features[session]), ".17g"),
         "session_gc_rv": format(float(rv[session]), ".17g")}
        for session in range(N)
    ])

    # Check the temporal DGP before fitting/scoring anything. Target RV at t+1
    # includes J_t-driven GC-only jumps, while feature_t comes from paired J_t.
    x, y, origin_state = features[:-1], rv[1:], latent_jumps[:-1].astype(float)
    latent_corr = float(np.corrcoef(origin_state, y)[0, 1])
    feature_corr = float(np.corrcoef(x, y)[0, 1])
    invariant = {"corr_latent_J_t_target_RV_t_plus_1": latent_corr,
                 "corr_feature_t_target_RV_t_plus_1": feature_corr,
                 "minimum_required": 0.70, "checked_before_model_scoring": True}
    if not np.isfinite([latent_corr, feature_corr]).all() or min(latent_corr, feature_corr) < 0.70:
        raise ValueError("pre-scoring temporal DGP invariant failed: " + json.dumps(invariant, sort_keys=True))

    train_idx, test_idx = np.arange(TRAIN), np.arange(TRAIN, len(x))
    model = CojumpVarianceRidge.fit(x[train_idx], y[train_idx])
    ridge = model.predict(x[test_idx])

    # Sequential EWMA state includes only targets matured by each origin.
    state = float(y[0])
    for observed in y[1:TRAIN]:
        state = 0.94 * state + 0.06 * float(observed)
    ewma = np.empty(test_idx.size)
    for j, origin in enumerate(test_idx):
        ewma[j] = state
        if j + 1 < test_idx.size:
            state = 0.94 * state + 0.06 * float(y[origin])

    actual = y[test_idx]
    ridge_loss, ewma_loss = score_qlike(actual, ridge), score_qlike(actual, ewma)
    score_rows = []
    for j, origin in enumerate(test_idx):
        score_rows.append({
            "classification": "SYNTHETIC", "origin_session": int(origin),
            "target_session": int(origin + 1), "feature_contract_id": "SYNTHETIC_GC_VX",
            "target_contract_id": "SYNTHETIC_GC", "cojump_fraction": format(float(x[origin]), ".17g"),
            "actual_rv": format(float(actual[j]), ".17g"), "ridge_forecast": format(float(ridge[j]), ".17g"),
            "ewma_094_forecast": format(float(ewma[j]), ".17g"),
            "ridge_qlike": format(float(ridge_loss[j]), ".17g"),
            "ewma_qlike": format(float(ewma_loss[j]), ".17g"),
            "paired_delta": format(float(ridge_loss[j] - ewma_loss[j]), ".17g"),
        })

    write_csv(OUT / "synthetic_keyed_scores.csv", score_rows)
    result = {
        "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
        "label": "SYNTHETIC — NOT PREDICTIVE EVIDENCE",
        "pre_scoring_temporal_invariant": invariant,
        "rows": {"train": int(TRAIN), "test": int(test_idx.size)},
        "ridge_parameters": {"feature_mean_train": model.feature_mean,
                             "feature_sd_train_ddof1": model.feature_sd,
                             "intercept": model.intercept, "slope": model.slope, "alpha": 1.0},
        "test_mean_qlike": {"ridge": float(np.mean(ridge_loss)), "ewma_094": float(np.mean(ewma_loss)),
                            "ridge_minus_ewma": float(np.mean(ridge_loss - ewma_loss))},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "platform": platform.platform(), "utc": datetime.now(timezone.utc).isoformat()},
    }
    (OUT / "synthetic_result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sources = [Path(__file__), ROOT / "src/quant/eda/features/intraday_cojump.py",
               ROOT / "src/quant/models/cojump_variance.py",
               ROOT / "src/quant/models/offline_volatility_training.py", OUT / "contract.json"]
    manifest = {"classification": "SYNTHETIC_SOFTWARE_VALIDATION",
                "warning": "All rows and scores are synthetic and are not predictive evidence.",
                "execution_count": 1, "files": {p.relative_to(ROOT).as_posix():
                    {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted(
                        [*sources, OUT / "synthetic_paired_returns.csv", OUT / "synthetic_keyed_scores.csv",
                         OUT / "synthetic_session_dgp.csv", OUT / "synthetic_result.json"])} }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {"classification": "SYNTHETIC_SOFTWARE_VALIDATION", "status": "FAILED",
                   "exception_type": type(exc).__name__, "message": str(exc)}
        (OUT / "exact_failure.json").write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
        raise
