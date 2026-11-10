"""Phase 30 descriptive loss attribution from certified Phase 28.2 rows only.

Uses saved score/delta columns. No fit, target construction, data query, or scorer import.
"""
from __future__ import annotations
import csv, hashlib, json, math, platform, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = Path(__file__).resolve().parent
GATE = RUN / "gate_a_reconciliation.json"
CSV_PATH = ROOT / "reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/paired_forecasts.csv"
EXPECTED_SHA = "f0f1cba361517939d06fc14b58297e95bc037a2d7861c1808bb03c23d543ac07"
KEYS = ("horizon", "outer_fold", "origin_date", "target_end_date")

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def quantile(values, q):
    x=sorted(values); pos=(len(x)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
    return x[lo] + (x[hi]-x[lo])*(pos-lo)

def rows_read():
    gate=json.loads(GATE.read_text())
    if gate.get("gate_status") != "PASS": raise RuntimeError("Gate A not PASS")
    actual_hash=sha256(CSV_PATH)
    if actual_hash != EXPECTED_SHA: raise RuntimeError(f"paired CSV hash mismatch: {actual_hash}")
    rows=[]
    with CSV_PATH.open(newline="",encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            r={k:raw[k] for k in KEYS}
            r["horizon"]=int(r["horizon"]); r["outer_fold"]=int(r["outer_fold"])
            for c in ("actual_rv","ridge_forecast","ewma_forecast","ridge_qlike","ewma_qlike","delta_ridge_minus_ewma"): r[c]=float(raw[c])
            rows.append(r)
    return rows,actual_hash

def dump_csv(path, header, records):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=header,lineterminator="\n",extrasaction="ignore")
        w.writeheader(); w.writerows(records)

def main():
    rows,csv_hash=rows_read()
    byh=defaultdict(list)
    for r in rows: byh[r["horizon"]].append(r)
    dist=[]; tails=[]; sens=[]; components=[]
    for h in (1,5,20):
        rs=byh[h]; n=len(rs); ds=[r["delta_ridge_minus_ewma"] for r in rs]
        pos=[x for x in ds if x>0]; neg=[x for x in ds if x<0]
        signed_total=math.fsum(ds); abs_total=math.fsum(abs(x) for x in ds)
        ordered_pos=sorted((r for r in rs if r["delta_ridge_minus_ewma"]>0),key=lambda r:(-r["delta_ridge_minus_ewma"],tuple(r[k] for k in KEYS)))
        ordered_abs=sorted(rs,key=lambda r:(-abs(r["delta_ridge_minus_ewma"]),tuple(r[k] for k in KEYS)))
        k1=max(1,math.ceil(.01*n)); k5=max(1,math.ceil(.05*n)); k10=min(10,n)
        def cumulative(records):
            s=0.; a=0.; out=[]
            for i,r in enumerate(records,1):
                d=r["delta_ridge_minus_ewma"]; s=math.fsum((s,d)); a=math.fsum((a,abs(d)))
                out.append((i,s,a,s/signed_total if signed_total else None,a/abs_total if abs_total else None))
            return out
        cp=cumulative(ordered_pos); ca=cumulative(ordered_abs)
        for tag,ordered,cums,kmax in (("top_positive",ordered_pos,cp,max(k5,k10)),("top_absolute",ordered_abs,ca,max(k5,k10))):
            for rank,(_,s,a,netshare,absshare) in enumerate(cums[:kmax],1):
                r=ordered[rank-1]; d=r["delta_ridge_minus_ewma"]
                tails.append({"horizon":h,"selection":tag,"rank":rank,"rank_population_count":len(ordered),"origin_date":r["origin_date"],"target_end_date":r["target_end_date"],"outer_fold":r["outer_fold"],"actual_rv":r["actual_rv"],"ridge_forecast":r["ridge_forecast"],"ewma_forecast":r["ewma_forecast"],"ridge_qlike":r["ridge_qlike"],"ewma_qlike":r["ewma_qlike"],"delta_ridge_minus_ewma":d,"cumulative_signed_contribution":s,"cumulative_absolute_contribution":a,"cumulative_share_of_net_signed_total":netshare,"cumulative_share_of_total_absolute_delta":absshare,"within_top_1_row":rank<=1,"within_top_5_rows":rank<=5,"within_top_10_rows":rank<=10,"within_top_1_percent_rows":rank<=k1,"within_top_5_percent_rows":rank<=k5,"top_1_percent_count":k1,"top_5_percent_count":k5})
        drec={"horizon":h,"n":n,"mean_delta":math.fsum(ds)/n,"median_delta":quantile(ds,.5),"sample_sd_delta":math.sqrt(math.fsum((x-math.fsum(ds)/n)**2 for x in ds)/(n-1)),"positive_count":len(pos),"positive_share":len(pos)/n,"zero_count":sum(x==0 for x in ds),"zero_share":sum(x==0 for x in ds)/n,"negative_count":len(neg),"negative_share":len(neg)/n,"positive_subtotal":math.fsum(pos),"negative_subtotal":math.fsum(neg),"signed_total":signed_total,"absolute_total":abs_total,"net_to_absolute_ratio":signed_total/abs_total if abs_total else None,"top_positive_1_count":1,"top_positive_1_signed_share_of_net":cp[0][3] if cp else None,"top_positive_5_signed_share_of_net":cp[min(5,len(cp))-1][3] if cp else None,"top_positive_10_signed_share_of_net":cp[min(10,len(cp))-1][3] if cp else None,"top_positive_1pct_count":k1,"top_positive_1pct_signed_share_of_net":cp[k1-1][3] if cp else None,"top_positive_5pct_count":k5,"top_positive_5pct_signed_share_of_net":cp[k5-1][3] if cp else None,"top_abs_1_count":1,"top_abs_1_abs_share":ca[0][3],"top_abs_5_abs_share":ca[min(5,len(ca))-1][3],"top_abs_10_abs_share":ca[min(10,len(ca))-1][3],"top_abs_1pct_count":k1,"top_abs_1pct_abs_share":ca[k1-1][3],"top_abs_5pct_count":k5,"top_abs_5pct_abs_share":ca[k5-1][3]}
        for q in (.01,.05,.25,.5,.75,.95,.99): drec[f"delta_q{int(q*100):02d}"]=quantile(ds,q)
        dist.append(drec)
        # Post-hoc counterfactual: zero top positive row contributions at fixed denominator,
        # and separately exclude those rows and divide by remaining row count.
        for k in (1,5):
            masked=set(tuple(r[x] for x in KEYS) for r in ordered_pos[:k])
            remaining=[r["delta_ridge_minus_ewma"] for r in rs if tuple(r[x] for x in KEYS) not in masked]
            fixed=(signed_total-math.fsum(r["delta_ridge_minus_ewma"] for r in ordered_pos[:k]))/n
            sens.append({"horizon":h,"masked_top_positive_rows":k,"baseline_n":n,"baseline_mean_delta":math.fsum(ds)/n,"fixed_denominator_mean_after_zeroing_selected_contributions":fixed,"remaining_row_count_after_exclusion":len(remaining),"mean_after_excluding_selected_rows":math.fsum(remaining)/len(remaining),"interpretation":"POST_HOC sensitivity only; frozen full-sample result remains primary"})
        for r in rs:
            lr=math.log(r["ridge_forecast"]/r["ewma_forecast"])
            inv=r["actual_rv"]*(1.0/r["ridge_forecast"]-1.0/r["ewma_forecast"])
            decomp=lr+inv; saved=r["delta_ridge_minus_ewma"]
            components.append({"horizon":h,"outer_fold":r["outer_fold"],"origin_date":r["origin_date"],"target_end_date":r["target_end_date"],"actual_rv":r["actual_rv"],"ridge_forecast":r["ridge_forecast"],"ewma_forecast":r["ewma_forecast"],"log_forecast_ratio_component":lr,"realized_variance_inverse_forecast_component":inv,"component_sum":decomp,"saved_delta_ridge_minus_ewma":saved,"decomposition_residual":decomp-saved})
    dump_csv(RUN/"paired_loss_distribution_by_horizon.csv",list(dist[0]),dist)
    dump_csv(RUN/"tail_contributions_by_horizon.csv",list(tails[0]),tails)
    dump_csv(RUN/"qlike_component_decomposition.csv",list(components[0]),components)
    dump_csv(RUN/"posthoc_sensitivity.csv",list(sens[0]),sens)
    print(json.dumps({"input_csv_sha256":csv_hash,"rows":len(rows),"horizons":{str(x['horizon']):{"n":x['n'],"mean":x['mean_delta'],"median":x['median_delta'],"positive_share":x['positive_share'],"max_decomp_residual":max(abs(z['decomposition_residual']) for z in components if z['horizon']==x['horizon'])} for x in dist},"artifacts":[str(p.name) for p in (RUN/"paired_loss_distribution_by_horizon.csv",RUN/"tail_contributions_by_horizon.csv",RUN/"qlike_component_decomposition.csv",RUN/"posthoc_sensitivity.csv")]},sort_keys=True))

if __name__=="__main__": main()
