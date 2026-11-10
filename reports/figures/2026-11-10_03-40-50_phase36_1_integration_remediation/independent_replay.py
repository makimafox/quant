"""Reviewer-owned QLIKE arithmetic over the frozen raw synthetic fixture.

Uses only the Python standard library. It intentionally imports no quant code,
production scorer, expected-value table, or replay function.
"""
import json
import math
from pathlib import Path

SOURCE = Path("reports/figures/2026-11-09_10-52-09_phase35_ml_research_infrastructure/synthetic_example/runs/922c8becb796a778fe3e0fdbea6a0b7060069d3ee348c034c1793d1bbf3c8d9c")
OUT = Path("reports/figures/2026-11-10_02-49-42_phase36_1_integration_remediation/independent_replay.json")
TOLERANCE = 1e-12

fixture = json.loads((SOURCE / "fixture.json").read_text(encoding="utf-8"))
saved = json.loads((SOURCE / "row_scores.json").read_text(encoding="utf-8"))
assert fixture["classification"] == "SYNTHETIC_SOFTWARE_TEST"
key_fields = ("forecast_origin", "horizon", "model_id")

def key_of(row):
    return (row["key"]["forecast_origin"], row["key"]["horizon"], row["model_id"])

saved_by_key = {key_of(row): row for row in saved}
assert len(saved_by_key) == len(saved) == 6
recomputed = []
for raw in fixture["rows"]:
    origin, horizon = raw["key"]["forecast_origin"], raw["key"]["horizon"]
    target = float(raw["target"])
    assert target > 0 and math.isfinite(target)
    for model_id, raw_prediction in sorted(raw["predictions"].items()):
        prediction = float(raw_prediction)
        assert prediction > 0 and math.isfinite(prediction)
        score = math.log(prediction) + target / prediction
        key = (origin, horizon, model_id)
        observed = saved_by_key[key]
        error = abs(score - float(observed["qlike"]))
        assert error <= TOLERANCE, (key, score, observed["qlike"], error)
        recomputed.append({"key": list(key), "target": target, "prediction": prediction,
                           "recomputed_qlike": score, "saved_qlike": observed["qlike"],
                           "absolute_error": error, "relative_error": error / max(abs(score), 1e-300),
                           "threshold": TOLERANCE})
assert set(saved_by_key) == {tuple(row["key"]) for row in recomputed}

by_origin = {}
for row in recomputed:
    by_origin.setdefault(tuple(row["key"][:2]), {})[row["key"][2]] = row["recomputed_qlike"]
deltas = [pair["candidate_fixture"] - pair["ewma_fixture"] for pair in by_origin.values()]
means = {model: math.fsum(row["recomputed_qlike"] for row in recomputed
                         if row["key"][2] == model) / 3
         for model in ("candidate_fixture", "ewma_fixture")}
perturbed = list(recomputed)
perturbed[0] = {**perturbed[0], "saved_qlike": perturbed[0]["saved_qlike"] + 0.01}
perturbation = {"detected": abs(perturbed[0]["recomputed_qlike"] - perturbed[0]["saved_qlike"]) > TOLERANCE,
               "key": perturbed[0]["key"], "expected": perturbed[0]["recomputed_qlike"],
               "actual": perturbed[0]["saved_qlike"],
               "absolute_error": abs(perturbed[0]["recomputed_qlike"] - perturbed[0]["saved_qlike"]),
               "threshold": TOLERANCE}
OUT.write_text(json.dumps({
    "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
    "method": "IEEE-754 binary64; row score math.log(prediction)+target/prediction; no floor branch is reached because all predictions exceed 1e-12; source order is fixture order then model_id lexical order; paired join by (forecast_origin,horizon); math.fsum aggregate in row order; no target-only constant; no uncertainty inference.",
    "source_fixture": str(SOURCE / "fixture.json"),
    "saved_score_source": str(SOURCE / "row_scores.json"),
    "row_count": len(recomputed), "unique_key_count": len(saved_by_key),
    "all_keyed_scores_match": True, "tolerance": TOLERANCE,
    "rows": recomputed, "model_means": means,
    "paired_candidate_minus_ewma": deltas,
    "mean_paired_delta": math.fsum(deltas) / len(deltas),
    "one_row_perturbation": perturbation,
    "limitations": ["Checks supplied predictions and scores only; does not independently refit Ridge.",
                    "Synthetic software arithmetic is not empirical evidence."],
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
