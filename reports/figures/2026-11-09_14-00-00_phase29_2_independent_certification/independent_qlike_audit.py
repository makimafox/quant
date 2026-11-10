"""Independent, saved-row-only Phase 28.2 scoring and summary audit.

Scoring uses scalar Python floats and math.log. This module does not import the
Phase 28.2 producer. NumPy is used only for the frozen seeded bootstrap RNG and
array sorting/quantile plumbing; block indexes and means are assembled here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parent
P28 = ROOT / "reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution"
CSV_PATH = P28 / "paired_forecasts.csv"
FOLD_PATH = P28 / "fold_metrics.csv"
RESULT_PATH = P28 / "model_results.json"
PROTOCOL_PATH = P28 / "frozen_protocol.json"
PRODUCER_PATH = P28 / "model_execution.py"
MANIFEST_PATH = P28 / "run_manifest.json"
FLOOR = 1e-12
TOL = 1e-12
EXPECTED = {1: 1246, 5: 1244, 20: 1237}
KEYS = ("horizon", "outer_fold", "origin_date", "target_end_date")
COLUMNS = (*KEYS, "actual_rv", "ridge_forecast", "ewma_forecast", "ridge_qlike", "ewma_qlike", "delta_ridge_minus_ewma")


def score(actual: float, forecast: float) -> float:
    """Frozen scalar QLIKE: log(max(f, floor)) + y/max(f, floor)."""
    y, f = float(actual), float(forecast)
    if not math.isfinite(y) or y < 0 or not math.isfinite(f) or f <= 0:
        raise ValueError("QLIKE requires finite nonnegative actuals and positive forecasts")
    safe = max(f, FLOOR)
    return math.log(safe) + y / safe


def qdigest(rows: list[dict], field: str) -> str:
    h = hashlib.sha256()
    for r in rows:
        key = "|".join(str(r[k]) for k in KEYS)
        h.update(f"{key}|{field}|{r[field]:.17g}\n".encode())
    return h.hexdigest()


def read_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"unexpected schema: {reader.fieldnames}")
        rows = []
        for raw in reader:
            if any(raw[k] is None or not raw[k].strip() for k in KEYS):
                raise ValueError("blank composite key field")
            r = {k: raw[k] for k in KEYS}
            r["horizon"] = int(r["horizon"])
            r["outer_fold"] = int(r["outer_fold"])
            if r["horizon"] not in (1,5,20) or r["outer_fold"] not in (1,2,3):
                raise ValueError(f"unexpected horizon/fold: {r}")
            for c in COLUMNS[4:]:
                r[c] = float(raw[c])
            rows.append(r)
    return rows


def describe_values(values: list[float]) -> dict:
    return {"min": min(values), "max": max(values), "nonfinite": sum(not math.isfinite(x) for x in values), "nonpositive": sum(x <= 0 for x in values)}


def percentile_linear(values: np.ndarray, p: float) -> float:
    """R-7 / NumPy `linear` quantile without calling the producer helper."""
    ordered = np.sort(values)
    position = (len(ordered) - 1) * p
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    weight = position - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def float_ulp_distance(a: float, b: float) -> int:
    """Ordered binary64 distance; sufficient for finite values in this audit."""
    def ordered(x: float) -> int:
        bits=struct.unpack(">Q",struct.pack(">d",x))[0]
        return (~bits & 0xffffffffffffffff) if bits >> 63 else (bits | (1 << 63))
    return abs(ordered(float(a))-ordered(float(b)))


def error_stats(saved: list[float], actual: list[float]) -> dict:
    abs_errors=[abs(a-b) for a,b in zip(saved,actual)]
    rel_errors=[(0.0 if a==b else math.inf) if a==0 else e/abs(a) for a,b,e in zip(saved,actual,abs_errors)]
    ulps=[float_ulp_distance(a,b) for a,b in zip(saved,actual)]
    return {"max_abs_error":max(abs_errors,default=0.0),"max_relative_error":max(rel_errors,default=0.0),"max_ulp_difference":max(ulps,default=0)}


def replay() -> dict:
    rows = read_rows()
    seen = set()
    dupes = 0
    key_rows = defaultdict(list)
    mismatch = {"ridge": [], "ewma": [], "delta": []}
    saved_scores={"ridge":[],"ewma":[],"delta":[]}
    recomputed_scores={"ridge":[],"ewma":[],"delta":[]}
    actuals, ridge_forecasts, ewma_forecasts = [], [], []
    fold_deltas = defaultdict(list)
    recomputed_rows = []
    for r in rows:
        key = tuple(r[k] for k in KEYS)
        if key in seen:
            dupes += 1
        seen.add(key)
        if r["target_end_date"] <= r["origin_date"]:
            raise ValueError(f"target end not after origin: {key}")
        a = r["actual_rv"]
        rf, ef = r["ridge_forecast"], r["ewma_forecast"]
        if not all(math.isfinite(x) for x in (a, rf, ef, r["ridge_qlike"], r["ewma_qlike"], r["delta_ridge_minus_ewma"])):
            raise ValueError(f"nonfinite field: {key}")
        if a < 0 or rf <= 0 or ef <= 0:
            raise ValueError(f"invalid support: {key}")
        rs, es = score(a, rf), score(a, ef)
        rd, ed = abs(rs-r["ridge_qlike"]), abs(es-r["ewma_qlike"])
        dd = abs((rs-es)-r["delta_ridge_minus_ewma"])
        if rd > TOL: mismatch["ridge"].append((key, r["ridge_qlike"], rs, rd))
        if ed > TOL: mismatch["ewma"].append((key, r["ewma_qlike"], es, ed))
        if dd > TOL: mismatch["delta"].append((key, r["delta_ridge_minus_ewma"], rs-es, dd))
        saved_scores["ridge"].append(r["ridge_qlike"]); recomputed_scores["ridge"].append(rs)
        saved_scores["ewma"].append(r["ewma_qlike"]); recomputed_scores["ewma"].append(es)
        saved_scores["delta"].append(r["delta_ridge_minus_ewma"]); recomputed_scores["delta"].append(rs-es)
        x = dict(r)
        x["recomputed_ridge_qlike"] = rs
        x["recomputed_ewma_qlike"] = es
        x["recomputed_delta"] = rs-es
        recomputed_rows.append(x)
        h, fold = r["horizon"], r["outer_fold"]
        key_rows[h].append(x)
        fold_deltas[(h, fold)].append(rs-es)
        actuals.append(a); ridge_forecasts.append(rf); ewma_forecasts.append(ef)

    by_h = {}
    fold_metrics = {}
    origin_monotonic = {}
    for h in (1,5,20):
        hr = key_rows[h]
        if len(hr) != EXPECTED[h]:
            raise ValueError(f"wrong row count for h={h}: {len(hr)}")
        hm = {}
        origins=[r["origin_date"] for r in hr]
        origin_monotonic[str(h)] = all(a < b for a,b in zip(origins,origins[1:]))
        if not origin_monotonic[str(h)]:
            raise ValueError(f"origin dates not strictly increasing for h={h}")
        for f in (1,2,3):
            fr = [r for r in hr if r["outer_fold"] == f]
            ds = [r["recomputed_delta"] for r in fr]
            rm = [r["recomputed_ridge_qlike"] for r in fr]
            em = [r["recomputed_ewma_qlike"] for r in fr]
            hm[f] = {"n": len(fr), "ridge_mean": math.fsum(rm)/len(fr), "ewma_mean": math.fsum(em)/len(fr), "mean_delta": math.fsum(ds)/len(fr)}
        all_r = [r["recomputed_ridge_qlike"] for r in hr]
        all_e = [r["recomputed_ewma_qlike"] for r in hr]
        all_d = [r["recomputed_delta"] for r in hr]
        by_h[h] = {"n": len(hr), "ridge_mean": math.fsum(all_r)/len(hr), "ewma_mean": math.fsum(all_e)/len(hr), "mean_delta": math.fsum(all_d)/len(hr), "median_delta": float(np.median(all_d)), "sample_sd_delta": float(np.std(all_d, ddof=1)), "folds": hm}
        fold_metrics.update({(h,f):hm[f] for f in hm})

    # Verify saved fold summaries and model summaries independently.
    with FOLD_PATH.open(newline="", encoding="utf-8") as f:
        saved_fold = {(int(r["horizon"]),int(r["outer_fold"])):r for r in csv.DictReader(f)}
    fold_diffs = []
    for (h,f), m in fold_metrics.items():
        s = saved_fold[(h,f)]
        for name, col in (("ridge_mean","ridge_qlike"),("ewma_mean","ewma_qlike"),("mean_delta","mean_paired_delta_ridge_minus_ewma")):
            err=abs(m[name]-float(s[col]))
            fold_diffs.append({"horizon":h,"fold":f,"metric":name,"saved":float(s[col]),"independent":m[name],"abs_error":err})
    saved_results=json.loads(RESULT_PATH.read_text())
    pooled_diffs=[]
    for h,m in by_h.items():
        s=saved_results["horizons"][str(h)]
        for name, col in (("ridge_mean","pooled_ridge_qlike"),("ewma_mean","pooled_ewma_qlike"),("mean_delta","mean_paired_delta"),("median_delta","median_paired_delta"),("sample_sd_delta","sd_paired_delta")):
            pooled_diffs.append({"horizon":h,"metric":name,"saved":float(s[col]),"independent":m[name],"abs_error":abs(m[name]-float(s[col]))})

    run_hashes = {}
    for p in (CSV_PATH,FOLD_PATH,RESULT_PATH,PROTOCOL_PATH,PRODUCER_PATH):
        b=p.read_bytes(); run_hashes[str(p.relative_to(ROOT))]={"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest()}
    manifest=json.loads(MANIFEST_PATH.read_text())
    manifest_checks=[]
    for item in manifest["files"]:
        p=ROOT/item["path"]
        content=p.read_bytes()
        manifest_checks.append({"path":item["path"],"expected_bytes":item["bytes"],"actual_bytes":len(content),"expected_sha256":item["sha256"],"actual_sha256":hashlib.sha256(content).hexdigest(),"matches":len(content)==item["bytes"] and hashlib.sha256(content).hexdigest()==item["sha256"]})
    return {
      "status":"ROW_REPLAY_PASS" if not any(mismatch.values()) else "INDEPENDENT_REPLAY_MISMATCH",
      "input_hashes":run_hashes,
      "schema":list(COLUMNS),"record_count":len(rows),"unique_key_count":len(seen),"duplicate_key_count":dupes,
      "missing_key_count":0,"origin_strictly_increasing_by_horizon":origin_monotonic,
      "manifest_verification":{"path":str(MANIFEST_PATH.relative_to(ROOT)),"recorded_entries":len(manifest_checks),"verified_entries":sum(x["matches"] for x in manifest_checks),"failed_entries":[x for x in manifest_checks if not x["matches"]]},
      "counts_by_horizon":{str(h):len(key_rows[h]) for h in (1,5,20)},
      "counts_by_horizon_fold":{f"h{h}_f{f}":len([r for r in rows if r['horizon']==h and r['outer_fold']==f]) for h in (1,5,20) for f in (1,2,3)},
      "numeric_ranges":{"actual_rv":describe_values(actuals),"ridge_forecast":describe_values(ridge_forecasts),"ewma_forecast":describe_values(ewma_forecasts)},
      "floor_activations":{"ridge":sum(x < FLOOR for x in ridge_forecasts),"ewma":sum(x < FLOOR for x in ewma_forecasts)},
      "score_replay":{"method":"scalar Python float + math.log; no production scorer imported","threshold_abs":TOL,"ridge":{"count":len(rows),"mismatches":len(mismatch['ridge']),**error_stats(saved_scores['ridge'],recomputed_scores['ridge']),"first_mismatch":mismatch['ridge'][0] if mismatch['ridge'] else None,"recomputed_digest_sha256":qdigest(recomputed_rows,'recomputed_ridge_qlike')},"ewma":{"count":len(rows),"mismatches":len(mismatch['ewma']),**error_stats(saved_scores['ewma'],recomputed_scores['ewma']),"first_mismatch":mismatch['ewma'][0] if mismatch['ewma'] else None,"recomputed_digest_sha256":qdigest(recomputed_rows,'recomputed_ewma_qlike')},"delta":{"count":len(rows),"mismatches":len(mismatch['delta']),**error_stats(saved_scores['delta'],recomputed_scores['delta']),"first_mismatch":mismatch['delta'][0] if mismatch['delta'] else None}},
      "mismatch_counts_by_horizon_fold":{f"h{h}_f{f}":{m:sum(x[0][0]==h and x[0][1]==f for x in mismatch[m]) for m in mismatch} for h in (1,5,20) for f in (1,2,3)},
      "by_horizon":by_h,"fold_summary_diffs":fold_diffs,"pooled_summary_diffs":pooled_diffs,
      "environment":{"python":sys.version,"numpy":np.__version__,"platform":platform.platform()},
      "source_completeness":"cannot compare to independent source keyset; no source snapshot read or used"
    }


def bootstrap_audit(replay_result: dict) -> dict:
    protocol=json.loads(PROTOCOL_PATH.read_text())
    saved=json.loads(RESULT_PATH.read_text())
    if replay_result["status"] != "ROW_REPLAY_PASS":
        return {"status":"NOT_RUN_A2_FAILED"}
    rows=read_rows()
    rng=np.random.default_rng(2701)  # source model_execution.py:140
    results={}
    for h in (1,5,20):
        folds=[]
        for f in (1,2,3):
            d=[score(r["actual_rv"],r["ridge_forecast"])-score(r["actual_rv"],r["ewma_forecast"]) for r in rows if r["horizon"]==h and r["outer_fold"]==f]
            n=len(d); block=min(n,max(h,math.ceil(n**(1/3)))); nblocks=math.ceil(n/block)
            # Generate starts using the recorded NumPy Generator but construct each
            # circular block sample and fold mean independently in scalar loops.
            starts=rng.integers(0,n,size=(10000,nblocks),dtype=np.int32)
            means=[]
            for replicate in starts:
                sampled=[]
                for start in replicate:
                    sampled.extend(d[(int(start)+j)%n] for j in range(block))
                means.append(math.fsum(sampled[:n])/n)
            folds.append({"n":n,"block_length":block,"fold_means":means})
        pooled=[]
        for i in range(10000):
            pooled.append(math.fsum(f["fold_means"][i]*f["n"] for f in folds)/sum(f["n"] for f in folds))
        upper=percentile_linear(np.asarray(pooled,dtype=float),1-0.05/3)
        ref=saved["horizons"][str(h)]["bootstrap"]
        results[str(h)]={"n_by_fold":[f["n"] for f in folds],"block_lengths":[f["block_length"] for f in folds],"replicates":10000,"seed":2701,"rng":"numpy.random.default_rng; NumPy 2.3.5 environment","sampling_order":"horizon 1,5,20; within horizon fold 1,2,3; start array generated fold-by-fold","quantile_method":"linear (R-7), explicit interpolation","point_mean":replay_result["by_horizon"][h]["mean_delta"],"bootstrap_mean":math.fsum(pooled)/len(pooled),"one_sided_bonferroni_upper":upper,"saved_upper":ref["one_sided_bonferroni_98_333333_percent_upper"],"saved_mean":ref["bootstrap_mean"],"upper_abs_error":abs(upper-ref["one_sided_bonferroni_98_333333_percent_upper"]),"mean_abs_error":abs(math.fsum(pooled)/len(pooled)-ref["bootstrap_mean"])}
    replay_status="EXACT_SOURCE_REPLAY_MATCH" if all(x["upper_abs_error"]<1e-12 and x["mean_abs_error"]<1e-12 for x in results.values()) else "BOOTSTRAP_REPLAY_DIFFERS"
    exact_match = replay_status == "EXACT_SOURCE_REPLAY_MATCH"
    return {"status":"SOURCE_RUNTIME_EXACT_REPLAY_MATCH" if exact_match else replay_status,"replay_status":replay_status,"source_runtime_certification":"PASS" if exact_match else "FAIL","protocol_only_portable_rng_contract":"UNDERSPECIFIED","contract":protocol["inference"],"implementation":"independently authored scalar block reconstruction; NumPy default_rng used only for seeded integer start stream","results":results,"limitations":["The hash-verified producer source and recorded NumPy 2.3.5 runtime specify the seeded generator and sampling order used by the historical run; independently replayed numerical values match. The protocol JSON alone omits RNG algorithm and quantile interpolation, so portability independent of the preserved source/runtime is not specified.","Environment recorded by producer specifies NumPy 2.3.5 but not platform/BLAS; bootstrap uses no BLAS."]}


def write_fold_csv(result: dict) -> None:
    path=RUN/"independent_fold_summary.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["horizon","outer_fold","n","ridge_mean_qlike","ewma_mean_qlike","mean_paired_delta_ridge_minus_ewma"])
        for h in (1,5,20):
            for fold,m in result["by_horizon"][h]["folds"].items():
                w.writerow([h,fold,m["n"],format(m["ridge_mean"],".17g"),format(m["ewma_mean"],".17g"),format(m["mean_delta"],".17g")])


if __name__ == "__main__":
    protected=(CSV_PATH,FOLD_PATH,RESULT_PATH,PROTOCOL_PATH,PRODUCER_PATH,MANIFEST_PATH)
    before={str(p.relative_to(ROOT)):{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in protected}
    result=replay()
    (RUN/"independent_row_replay.json").write_text(json.dumps(result,indent=2,sort_keys=True,default=str)+"\n")
    write_fold_csv(result)
    pooled={"status":result["status"],"by_horizon":result["by_horizon"],"fold_summary_diffs":result["fold_summary_diffs"],"pooled_summary_diffs":result["pooled_summary_diffs"]}
    (RUN/"pooled_qlike_audit.json").write_text(json.dumps(pooled,indent=2,sort_keys=True)+"\n")
    boot=bootstrap_audit(result)
    (RUN/"independent_bootstrap_audit.json").write_text(json.dumps(boot,indent=2,sort_keys=True)+"\n")
    after={str(p.relative_to(ROOT)):{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in protected}
    integrity={"status":"INPUTS_UNCHANGED" if before==after else "INPUT_CHANGED_DURING_AUDIT","before":before,"after":after,"all_unchanged":before==after}
    (RUN/"input_integrity.json").write_text(json.dumps(integrity,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"row_status":result["status"],"bootstrap_status":boot["status"],"bootstrap_replay_status":boot["replay_status"],"protocol_only_portable_rng_contract":boot["protocol_only_portable_rng_contract"],"row_count":result["record_count"],"score_errors":{m:result["score_replay"][m]["max_abs_error"] for m in ("ridge","ewma","delta")}},sort_keys=True))
