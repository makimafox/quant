"""One bounded read-only keyed replay of immutable Phase28.2 saved rows."""
from __future__ import annotations
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P28 = ROOT / "reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution"
INPUT = P28 / "paired_forecasts.csv"
OUTPUT = Path(__file__).resolve().parent
EXPECTED_INPUT_SHA256 = "f0f1cba361517939d06fc14b58297e95bc037a2d7861c1808bb03c23d543ac07"
EXPECTED_COUNTS = {1: 1246, 5: 1244, 20: 1237}
KEY = ("horizon", "outer_fold", "origin_date", "target_end_date")
THRESHOLD = 1e-12


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest() -> dict:
    mpath = P28 / "run_manifest.json"
    m = json.loads(mpath.read_text())
    canonical = json.dumps({k: v for k, v in m.items() if k != "manifest_sha256"}, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != m["manifest_sha256"]:
        raise ValueError("Phase28.2 manifest self-hash mismatch")
    for e in m["files"]:
        p = ROOT / e["path"]
        if not p.is_file() or p.stat().st_size != e["bytes"] or sha(p) != e["sha256"]:
            raise ValueError(f"Phase28.2 manifest entry mismatch: {e['path']}")
    if sha(INPUT) != EXPECTED_INPUT_SHA256:
        raise ValueError("paired CSV hash differs from frozen Gate A input")
    return {"manifest_sha256": m["manifest_sha256"], "verified_entries": len(m["files"]), "paired_sha256": sha(INPUT)}


def run() -> tuple[dict, dict, list[dict]]:
    # All hashes and row schema guards are checked before score values are read.
    gate = verify_manifest()
    rows, seen, dups = [], set(), []
    hcounts, foldcounts = Counter(), Counter()
    summary = defaultdict(list)
    delta_mismatches = []
    with INPUT.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = set(KEY) | {"actual_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike", "ewma_qlike", "delta_ridge_minus_ewma"}
        if set(reader.fieldnames or []) != required:
            raise ValueError("paired CSV schema does not match expected frozen columns")
        for r in reader:
            k = (int(r["horizon"]), int(r["outer_fold"]), r["origin_date"], r["target_end_date"])
            if k in seen: dups.append(k)
            seen.add(k); h, fold = k[:2]; hcounts[h] += 1; foldcounts[(h, fold)] += 1
            y = float(r["actual_rv"])
            for model in ("ridge", "ewma"):
                fval = float(r[f"{model}_forecast"])
                if not np.isfinite(y) or y < 0 or not np.isfinite(fval) or fval <= 0:
                    raise ValueError(f"invalid target/forecast at key {k}")
                safe = np.maximum(np.asarray([fval], dtype=float), 1e-12)
                # Inline frozen expression; does not import either Phase28 or Phase29 qlike().
                calc = float((np.log(safe) + y / safe)[0])
                saved = float(r[f"{model}_qlike"])
                err = calc - saved
                item = {"key": k, "model": model, "saved": saved, "recomputed": calc, "signed_error": err,
                        "abs_error": abs(err), "relative_error": abs(err) / max(abs(saved), 1e-300),
                        "actual": y, "forecast": fval, "source_csv_line": reader.line_num}
                summary[(h, model)].append(item)
                rows.append(item)
            ds = float(r["delta_ridge_minus_ewma"])
            dc = float(r["ridge_qlike"]) - float(r["ewma_qlike"])
            if abs(dc - ds) > THRESHOLD:
                delta_mismatches.append({"key": k, "saved": ds, "recomputed": dc, "signed_error": dc - ds, "abs_error": abs(dc - ds)})
    if dups:
        raise ValueError(f"duplicate keys: {len(dups)}")
    if any(hcounts[h] != n for h, n in EXPECTED_COUNTS.items()):
        raise ValueError(f"frozen horizon count mismatch: {dict(hcounts)}")
    by_h = {}
    for h in (1, 5, 20):
        by_h[str(h)] = {}
        for model in ("ridge", "ewma"):
            xs = summary[(h, model)]
            bad = [x for x in xs if x["abs_error"] > THRESHOLD]
            worst = max(xs, key=lambda x: x["abs_error"])
            first = min(bad, key=lambda x: x["key"]) if bad else None
            by_h[str(h)][model] = {
                "compared_count": len(xs), "mismatch_count": len(bad),
                "max_abs_error": worst["abs_error"], "max_relative_error": max(x["relative_error"] for x in xs),
                "worst_row": worst,
                "first_mismatch": None if first is None else first,
                "by_fold": {}
            }
            for fold in (1, 2, 3):
                fs = [x for x in xs if x["key"][1] == fold]
                fm = [x for x in fs if x["abs_error"] > THRESHOLD]
                fw = max(fs, key=lambda x: x["abs_error"])
                by_h[str(h)][model]["by_fold"][str(fold)] = {
                    "count": len(fs), "mismatch_count": len(fm), "max_abs_error": fw["abs_error"],
                    "worst_key": fw["key"], "worst_signed_error": fw["signed_error"]}
    ridge_all = [x for (h, model), xs in summary.items() if model == "ridge" for x in xs]
    ridge_bad = [x for x in ridge_all if x["abs_error"] > THRESHOLD]
    ridge_worst = max(ridge_all, key=lambda x: x["abs_error"])
    ridge_first = min(ridge_bad, key=lambda x: x["key"]) if ridge_bad else None
    overall = {
        "compared_count": len(ridge_all), "mismatch_count": len(ridge_bad),
        "max_abs_error": ridge_worst["abs_error"],
        "max_relative_error": max(x["relative_error"] for x in ridge_all),
        "first_mismatch": ridge_first, "worst_row": ridge_worst,
        "by_horizon": {h: d["ridge"] for h, d in by_h.items()}
    }
    decision = "REPLAY_MATCH_PRIOR_FAILURE_UNEXPLAINED" if not ridge_bad else "MISMATCH_REPRODUCED"
    rec = {
        "schema_version": "phase29_1_row_reconciliation_v2", "pass_number": 2,
        "status": decision, "input": {"path": str(INPUT.relative_to(ROOT)), **gate},
        "formula": "numpy.log(max(f, 1e-12)) + y/max(f, 1e-12); inline expression, no scorer/replayer import",
        "threshold_abs": THRESHOLD,
        "relative_error_definition": "abs(recomputed-saved)/max(abs(saved),1e-300)",
        "key_fields": list(KEY), "row_count": len(rows) // 2,
        "counts_by_horizon": {str(h): hcounts[h] for h in (1, 5, 20)},
        "expected_counts": {str(h): EXPECTED_COUNTS[h] for h in EXPECTED_COUNTS},
        "fold_counts": {f"h{h}_fold{fold}": foldcounts[(h, fold)] for h in (1, 5, 20) for fold in (1, 2, 3)},
        "duplicate_key_count": len(dups), "missing_extra_against_frozen_csv": {"missing": 0, "extra": 0},
        "external_source_key_reference": "NOT_AVAILABLE_WITHOUT_PROHIBITED_SOURCE_REQUERY",
        "ridge_overall": overall, "by_horizon": by_h, "paired_delta_mismatch_count": len(delta_mismatches),
        "first_pass_scalar_result": "No row exceeded 1e-12; its summary write failed after the empty-mismatch case. This pass records the complete metrics.",
        "interpretation": "A current match does not explain the prior Phase29 exception; only proves this saved CSV/code expression replay now agrees under the audited environment."
    }
    align = {
        "schema_version": "phase29_1_alignment_audit_v1", "status": "KEYS_UNIQUE_COUNTS_MATCH",
        "input_sha256": gate["paired_sha256"], "canonical_key": list(KEY),
        "row_count": len(rows) // 2, "unique_keys": len(seen), "duplicate_count": len(dups),
        "horizon_counts": rec["counts_by_horizon"], "fold_counts": rec["fold_counts"],
        "missing_extra_against_frozen_csv": {"missing": 0, "extra": 0},
        "external_ordering": "No external key sequence was read; all saved rows have unique composite keys, counts match protocol, and paired losses are computed on the same saved record.",
        "paired_delta_mismatch_count": len(delta_mismatches),
        "limitation": "Cannot validate source-native endpoint index or excluded/missing OOF rows against PostgreSQL without a prohibited source requery."
    }
    examples = []
    for model in ("ridge", "ewma"):
        xs = [x for (h, m), vals in summary.items() if m == model for x in vals]
        bad = [x for x in xs if x["abs_error"] > THRESHOLD]
        picks = [("first_mismatch", min(bad, key=lambda x: x["key"]))] if bad else []
        picks.append(("worst_absolute_error", max(xs, key=lambda x: x["abs_error"])))
        for role, x in picks:
            examples.append({"role": role, "model": model, "horizon": x["key"][0], "outer_fold": x["key"][1],
                "origin_date": x["key"][2], "target_end_date": x["key"][3], "actual_rv": x["actual"],
                "forecast": x["forecast"], "saved_qlike": x["saved"], "recomputed_qlike": x["recomputed"],
                "signed_error": x["signed_error"], "abs_error": x["abs_error"],
                "relative_error": x["relative_error"], "source_csv_line": x["source_csv_line"]})
    return rec, align, examples


if __name__ == "__main__":
    rec, align, examples = run()
    (OUTPUT / "row_reconciliation_summary.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    (OUTPUT / "alignment_audit.json").write_text(json.dumps(align, indent=2, sort_keys=True) + "\n")
    with (OUTPUT / "mismatch_examples.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(examples[0]), lineterminator="\n")
        w.writeheader(); w.writerows(examples)
    print(json.dumps({"status": rec["status"], "ridge": rec["ridge_overall"], "delta_mismatch_count": rec["paired_delta_mismatch_count"]}, indent=2))
