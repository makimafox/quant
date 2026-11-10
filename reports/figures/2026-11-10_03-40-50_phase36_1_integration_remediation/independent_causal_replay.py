"""Independent standard-library replay of the saved fixed Ridge/EWMA run."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "e2e_causal_success_final" / "run"
TOLERANCE = 1e-12
raw = json.loads((RUN / "raw_fixture.json").read_text())
trace = json.loads((RUN / "causality_trace.json").read_text())
saved = json.loads((RUN / "results.json").read_text())["fit_result"]
rows = {int(row["key"]["observation_index"]): row for row in raw}
train = trace["outer_train_origins"]
eval_origins = trace["outer_validation_origins"]

def feature(origin):
    return math.fsum(float(rows[i]["return"]) ** 2
                     for i in range(origin - 2, origin + 1)) / 3.0

def target(origin):
    return float(rows[origin + 1]["return"]) ** 2

x_train = [feature(i) for i in train]
log_y = [math.log(max(target(i), 1e-12)) for i in train]
x_mean = math.fsum(x_train) / len(x_train)
x_sd = math.sqrt(math.fsum((x - x_mean) ** 2 for x in x_train) / len(x_train))
y_mean = math.fsum(log_y) / len(log_y)
z = [(x - x_mean) / x_sd for x in x_train]
coef = math.fsum(a * (b - y_mean) for a, b in zip(z, log_y)) / (math.fsum(a*a for a in z) + 1.0)

def qlike(y, f):
    f = max(f, 1e-12)
    return math.log(f) + y / f

saved_ridge = {int(r["key"]["observation_index"]): r for r in saved["row_scores"]}
saved_ewma = {int(r["key"]["observation_index"]): r for r in saved["baseline"]["row_scores"]}
out = []
for origin in eval_origins:
    y = target(origin)
    prediction = math.exp(min(max(y_mean + coef * ((feature(origin)-x_mean)/x_sd), math.log(1e-12)), 10.0))
    variance = float(rows[min(rows)]["return"]) ** 2
    for i in range(min(rows) + 1, origin + 1):
        r = float(rows[i]["return"])
        variance = .94 * variance + .06 * r*r
    ridge = saved_ridge[origin]
    ewma = saved_ewma[origin]
    values = {"ridge_prediction": prediction, "ridge_qlike": qlike(y, prediction),
              "ewma_prediction": variance, "ewma_qlike": qlike(y, variance)}
    errors = {name: abs(value - float(ridge["prediction" if name == "ridge_prediction" else "qlike"])
                        if name.startswith("ridge") else
                        value - float(ewma["prediction" if name == "ewma_prediction" else "qlike"]))
              for name, value in values.items()}
    assert max(errors.values()) <= TOLERANCE, (origin, errors)
    out.append({"origin": origin, **values, "absolute_errors": errors,
                "paired_delta": values["ridge_qlike"] - values["ewma_qlike"]})
saved_deltas = {int(r["key"]["observation_index"]): float(r["candidate_minus_ewma_qlike"])
                for r in saved["paired_deltas"]}
assert len(out) == len(saved_ridge) == len(saved_ewma) == 10
assert all(abs(r["paired_delta"] - saved_deltas[r["origin"]]) <= TOLERANCE for r in out)
probe = out[0]
perturbed_saved = probe["ridge_qlike"] + 0.01
perturbation = {"detected": abs(probe["ridge_qlike"] - perturbed_saved) > TOLERANCE,
                "origin_key": probe["origin"], "expected": probe["ridge_qlike"],
                "actual": perturbed_saved, "absolute_error": abs(probe["ridge_qlike"] - perturbed_saved),
                "threshold": TOLERANCE}
assert perturbation["detected"]
(ROOT / "independent_causal_replay.json").write_text(json.dumps({
    "classification": "SYNTHETIC_SOFTWARE_VALIDATION",
    "method": "Reviewer-owned Python standard library only; feature and target reconstructed from raw returns; population standard deviation; univariate Ridge closed form with alpha=1 and unpenalized intercept; binary64 QLIKE=log(max(f,1e-12))+y/max(f,1e-12), allowing finite nonnegative realized variance including zero; joined by observation_index; math.fsum in chronological origin order for means; tolerance 1e-12; uncertainty/inference none.",
    "independent_refit": "PASS", "row_count": len(out), "tolerance": TOLERANCE,
    "one_row_perturbation": perturbation,
    "model_mean_qlike": {"ridge": math.fsum(r["ridge_qlike"] for r in out) / len(out),
                         "ewma": math.fsum(r["ewma_qlike"] for r in out) / len(out)},
    "mean_paired_ridge_minus_ewma": math.fsum(r["paired_delta"] for r in out) / len(out),
    "rows": out, "max_absolute_error": max(max(r["absolute_errors"].values()) for r in out),
    "limitations": ["Synthetic fixture only; arithmetic replay is not empirical validation.",
                    "Local reviewer attribution is not cryptographically authenticated."]
}, indent=2, sort_keys=True)+"\n")
