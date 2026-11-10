import unittest
import json
import tempfile
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant.eda import phase19_6_failure_attribution as p196


def _saved_inner(*, mean_parent=0.1, mean_ewma=0.2, upper_parent=0.3, upper_ewma=0.4,
                 fold_parent=(0.1, 0.1), fold_ewma=(0.2, 0.2), coverage=1.0):
    return {"coverage": coverage, "max_abs_train_correlation": 0.5,
            "mean_delta_parent": mean_parent, "mean_delta_ewma": mean_ewma,
            "familywise_upper": {"parent": upper_parent, "ewma": upper_ewma},
            "fold_deltas": [{"parent": a, "ewma": b} for a, b in zip(fold_parent, fold_ewma)]}


class Phase196FailureAttributionTests(unittest.TestCase):
    def test_pair_diagnostics_keep_undefined_status_and_finite_overlap(self):
        x = np.column_stack([np.ones(8), np.arange(8.), np.full(8, np.nan),
                             np.arange(8.) * 1e200, np.arange(8.)])
        candidate = np.ones(8)
        rows = p196._gate_pair_diagnostics(x, candidate, 1)
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["pair_status"], "CONSTANT_OR_NEAR_CONSTANT_BOTH")
        self.assertEqual(rows[1]["pair_status"], "CONSTANT_OR_NEAR_CONSTANT_Y")
        self.assertEqual(rows[2]["pair_status"], "NO_OVERLAP")
        self.assertIsNone(rows[2]["pearson_r"])
        self.assertEqual(rows[2]["n_joint_finite"], 0)
        self.assertTrue(all(row["pearson_r"] is None or np.isfinite(row["pearson_r"]) for row in rows))

    def test_variance_overflow_is_explicitly_undefined_not_nonfinite_json(self):
        summary = p196._finite_summary(np.asarray([-1e308, 1e308]))
        self.assertIsNone(summary["variance_ddof1"])
        self.assertEqual(summary["variance_status"], "NUMERICALLY_UNDEFINED_OVERFLOW")

    def test_saved_gate_pair_counts_and_maximum_must_match(self):
        recomputed = {"status":"NOT_COMPARABLE","comparable_pair_count":0,
                      "undefined_pair_count":10,"max_abs_train_correlation":None,
                      "pair_status_counts":{"CONSTANT_OR_NEAR_CONSTANT_Y":10},
                      "pair_checks_total":10}
        p196.verify_gate_parity(recomputed,dict(recomputed),("gap",1,1,"ridge"))
        broken=dict(recomputed,pair_status_counts={"CONSTANT_OR_NEAR_CONSTANT_Y":9})
        with self.assertRaisesRegex(ValueError,"pair counts/statuses"):
            p196.verify_gate_parity(recomputed,broken,("gap",1,1,"ridge"))

    def test_date_spacing_reports_calendar_days_without_session_inference(self):
        dates=np.asarray(["2024-01-05","2024-01-08","2024-01-09"],dtype="datetime64[D]")
        result=p196.date_spacing_summary(dates,expected_rows=3)
        self.assertEqual(result["gap_days_histogram"],{"1":1,"3":1})
        self.assertIn("no claim",result["interpretation"])
        with self.assertRaisesRegex(ValueError,"row count"):
            p196.date_spacing_summary(dates,expected_rows=4)

    def test_development_target_audit_rejects_shift_and_excludes_outer_eval(self):
        from types import SimpleNamespace
        n=30; close=np.exp(np.cumsum(np.linspace(-.01,.02,n)))
        dates=np.arange("2024-01-01","2024-01-31",dtype="datetime64[D]").astype("datetime64[ns]")
        prepared={"close":close,"dates":dates,"target":{},"eligible":{},"nested":{}}
        for h in p196.HORIZONS:
            target=np.full(n,np.nan)
            for i in range(n-h):
                r=np.log(close[i+1:i+h+1]/close[i:i+h])
                target[i]=sum(float(x*x) for x in r)
            prepared["target"][h]=target
            prepared["eligible"][h]=np.arange(n-h)
            outer=[]; inner_groups=[]
            for f in range(3):
                outer.append(SimpleNamespace(train_indices=np.arange(0,12),evaluation_indices=np.arange(12,16)))
                inner_groups.append([
                    SimpleNamespace(train_indices=np.arange(0,5),evaluation_indices=np.arange(5,7)),
                    SimpleNamespace(train_indices=np.arange(0,7),evaluation_indices=np.arange(7,9)),
                ])
            prepared["nested"][h]=SimpleNamespace(outer_folds=outer,inner_folds=inner_groups)
        result=p196.audit_development_targets(prepared)
        self.assertTrue(result["status"]=="PASS")
        self.assertTrue(result["outer_validation_labels_used"] is False)
        shifted={**prepared,"target":{h:a.copy() for h,a in prepared["target"].items()}}
        shifted["target"][1][5]+=0.01
        with self.assertRaisesRegex(ValueError,"origin/end mismatch"):
            p196.audit_development_targets(shifted)

    def test_identity_reason_flags_allow_multiple_causes(self):
        pair_rows = [
            {"pair_status": "CONSTANT_OR_NEAR_CONSTANT_Y", "root_cause_flags": ["CANDIDATE_CONSTANT"],
             "parent": {"n_finite": 12}},
            {"pair_status": "INSUFFICIENT_N", "root_cause_flags": [], "parent": {"n_finite": 12}},
            {"pair_status": "NO_OVERLAP", "root_cause_flags": [], "parent": {"n_finite": 0}},
        ]
        flags, primary = p196._identity_reason(pair_rows, [{"n_finite": 12}])
        self.assertIn("CANDIDATE_CONSTANT", flags)
        self.assertIn("INSUFFICIENT_FINITE_OVERLAP", flags)
        self.assertIn("ZERO_COMPARABLE_OVERLAP", flags)
        self.assertIn("PARENT_ALL_MISSING_INNER_FOLD", flags)
        self.assertNotIn("ALL_MISSING_PARENT", flags)
        self.assertEqual(primary, "ZERO_COMPARABLE_OVERLAP")

    def test_all_missing_parent_and_candidate_flags_require_identity_wide_missingness(self):
        candidate_all_missing=[{"n_finite":0},{"n_finite":0}]
        pair_rows=[]
        for _ in range(10):
            pair_rows.append({"pair_status":"NO_OVERLAP","root_cause_flags":[],
                              "parent":{"n_finite":0}})
        flags,primary=p196._identity_reason(pair_rows,candidate_all_missing)
        self.assertIn("ALL_MISSING_CANDIDATE",flags)
        self.assertIn("ALL_MISSING_PARENT",flags)
        self.assertIn("ZERO_COMPARABLE_OVERLAP",flags)
        self.assertIn("NO_VALID_PAIR",flags)
        self.assertNotIn("CANDIDATE_ALL_MISSING_INNER_FOLD",flags)
        self.assertNotIn("PARENT_ALL_MISSING_INNER_FOLD",flags)
        self.assertEqual(primary,"ALL_MISSING_CANDIDATE")

    def test_candidate_missing_in_one_fold_uses_narrow_root_flag(self):
        pair_rows=[{"pair_status":"NO_OVERLAP","root_cause_flags":[],"parent":{"n_finite":4}}]
        flags,primary=p196._identity_reason(pair_rows,[{"n_finite":0},{"n_finite":4}])
        self.assertIn("CANDIDATE_ALL_MISSING_INNER_FOLD",flags)
        self.assertNotIn("ALL_MISSING_CANDIDATE",flags)
        self.assertNotIn("ALL_MISSING_PARENT",flags)

    def test_waterfall_reconciles_all_54_and_uses_frozen_order(self):
        saved, gate = [], []
        for h in p196.HORIZONS:
            for feature in p196.G1_IDS:
                for fold in (1, 2, 3):
                    status = "NOT_COMPARABLE" if feature in p196.G1_IDS[:2] and fold < 3 else "COMPARABLE"
                    for family in p196.FAMILIES:
                        identity = {"candidate_id": feature, "horizon": h,
                                    "outer_fold": fold, "model_family": family}
                        inner = _saved_inner()
                        saved.append({**identity, "inner_result": inner,
                                      "inner_criteria_pass": False})
                        gate.append({"identity": identity, "gate_status": status})
        waterfall = p196.build_waterfall(saved, gate)
        self.assertEqual(waterfall["all_54_identity_count"], 54)
        self.assertEqual(waterfall["comparable_count"], 30)
        self.assertEqual(waterfall["not_comparable_count"], 24)
        self.assertEqual(waterfall["redundant_count"], 0)
        self.assertEqual(waterfall["selected_count"], 0)
        self.assertEqual(waterfall["nonexclusive_marginal_counts"][0]["cumulative_survivors"], 30)
        self.assertEqual(waterfall["nonexclusive_marginal_counts"][-1]["cumulative_survivors"], 0)
        self.assertEqual(waterfall["first_failure_counts"]["mean_delta_parent_lt_0"], 30)
        comparable_row = next(r for r in waterfall["identity_decisions"]
                              if r["status"] == "COMPARABLE_INNER_EVALUATED")
        self.assertIn("mean_delta_parent", comparable_row["measurements"])
        self.assertIn("familywise_upper_parent", comparable_row["measurements"])
        self.assertEqual(len(comparable_row["measurements"]["fold_mean_deltas"]), 2)
        skipped_row = next(r for r in waterfall["identity_decisions"] if r["status"] == "NOT_COMPARABLE")
        self.assertIsNone(skipped_row["measurements"]["mean_delta_parent"])
        self.assertEqual(skipped_row["measurements"]["status"], "NOT_EVALUATED_GATE_SKIPPED")

    def test_waterfall_rejects_duplicate_or_missing_identity(self):
        with self.assertRaisesRegex(ValueError, "identity keys"):
            p196.build_waterfall([], [])

    def test_delta_distribution_is_signed_and_tail_diagnostic_is_deterministic(self):
        values = np.asarray([-2., -1., 0., 1., 10.])
        result = p196._distribution(values)
        self.assertGreater(result["mean"], 0)
        self.assertEqual(result["positive_fraction"], 0.4)
        self.assertEqual(result["tail_rows_removed"], 1)
        self.assertEqual(result["absolute_top_5pct_removed_mean"], -0.5)
        self.assertEqual(result, p196._distribution(values.copy()))

    def test_training_transform_stats_never_persist_input_rows(self):
        matrix = np.column_stack([np.arange(7.), np.full(7, np.nan), np.ones(7)])
        result = p196._transformed_feature_stats(matrix, ["varying", "all_missing", "constant"])
        by_name = {r["feature"]: r for r in result}
        self.assertEqual(by_name["all_missing"]["imputer_status"], "DROPPED_ALL_MISSING")
        self.assertEqual(by_name["constant"]["post_transform_unique"], 1)
        self.assertIn("post_transform_variance_ddof1", by_name["varying"])
        self.assertNotIn("rows", by_name["varying"])

    def test_continuation_predicates_preserve_strict_gate_and_both_fold_rule(self):
        inner = _saved_inner(mean_parent=-.1, mean_ewma=-.1, upper_parent=-.01, upper_ewma=-.02,
                             fold_parent=(-.1, -.1), fold_ewma=(-.1, -.1))
        self.assertTrue(all(p196.continuation_predicates(inner).values()))
        inner["max_abs_train_correlation"] = .95
        self.assertFalse(p196.continuation_predicates(inner)["max_correlation_lt_0_95"])
        inner["max_abs_train_correlation"] = .2
        inner["fold_deltas"][1]["ewma"] = 1e-15
        self.assertFalse(p196.continuation_predicates(inner)["both_inner_folds_improve_vs_both"])

    def test_read_protocol_requires_correct_digest_and_fingerprints(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            path.write_text("{}\n")
            path.with_suffix(".sha256").write_text("bad  protocol.json\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                p196.load_protocol(path)

    def test_valid_sidecars_with_wrong_a3_runner_fingerprint_fail_before_loader(self):
        source=p196.DEFAULT_PROTOCOL
        a1=source.parent/"protocol_amendment_A1.json"
        a2_source=source.parent/"protocol_amendment_A2.json"
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            proto=root/"protocol.json";proto.write_bytes(source.read_bytes())
            proto.with_suffix(".sha256").write_text(hashlib.sha256(proto.read_bytes()).hexdigest()+"  protocol.json\n")
            a1_copy=root/"protocol_amendment_A1.json";a1_copy.write_bytes(a1.read_bytes())
            a1_copy.with_suffix(".sha256").write_text(hashlib.sha256(a1_copy.read_bytes()).hexdigest()+"  protocol_amendment_A1.json\n")
            a2_path=root/"protocol_amendment_A2.json";a2_path.write_bytes(a2_source.read_bytes())
            a2_path.with_suffix(".sha256").write_text(hashlib.sha256(a2_path.read_bytes()).hexdigest()+"  protocol_amendment_A2.json\n")
            a2=json.loads(a2_path.read_text())
            a3={"amendment":"A3","status":"FROZEN_BEFORE_REDIAGNOSTIC",
                "parent_protocol_sha256":hashlib.sha256(proto.read_bytes()).hexdigest(),
                "a1_sha256":hashlib.sha256(a1_copy.read_bytes()).hexdigest(),
                "a2_sha256":hashlib.sha256(a2_path.read_bytes()).hexdigest(),
                "previous_runner_sha256":a2["phase19_6_runner_sha256"],
                "phase19_6_runner_sha256":"0"*64}
            a3_path=root/"protocol_amendment_A3.json";a3_path.write_text(json.dumps(a3,sort_keys=True)+"\n")
            a3_path.with_suffix(".sha256").write_text(hashlib.sha256(a3_path.read_bytes()).hexdigest()+"  protocol_amendment_A3.json\n")
            with patch.object(p196.p193,"load_postgres_snapshot",side_effect=AssertionError("loader must not be reached")) as loader:
                with self.assertRaisesRegex(ValueError,"A3 amendment protocol/A1/A2/runner binding mismatch"):
                    p196.load_protocol(proto)
            loader.assert_not_called()

    def test_saved_ledger_rejects_duplicate_or_extra_rows_before_indexing(self):
        rows=[{"candidate_id":feature,"horizon":h,"outer_fold":fold,"model_family":family}
              for feature in p196.G1_IDS for h in p196.HORIZONS for fold in (1,2,3) for family in p196.FAMILIES]
        self.assertEqual(len(p196.index_saved_ledger(rows)),54)
        with self.assertRaisesRegex(ValueError,"expected exactly 54"):
            p196.index_saved_ledger(rows+[rows[0]])
        with self.assertRaisesRegex(ValueError,"duplicate frozen P19.5 identity"):
            p196.index_saved_ledger(rows[:-1]+[rows[0]])

    def test_synthetic_artifacts_manifest_hashes_privacy_and_tamper_detection(self):
        artifacts = {
            "gate_failure_ledger": [{"identity":{"candidate_id":"fixture","horizon":1,"outer_fold":1,"model_family":"ridge"}}],
            "failure_waterfall": {"nonexclusive_marginal_counts":[{"gate":"fixture_gate","cumulative_survivors":1}],
                                  "identity_decisions":[]},
            "noncomparability_diagnostics": {"root_cause_flag_counts":{"CANDIDATE_CONSTANT":1},"identities":[]},
            "conditional_loss_diagnostics": {"status":"ESTIMATED_FROM_FROZEN_INNER_DEVELOPMENT_SCOPE",
                                              "identities":[{"folds":[{"delta_vs_parent":{"mean":0.1},"delta_vs_ewma":{"mean":-0.2}}]}]},
            "audit_summary": {"source_snapshot_sha256":"fixture-hash","raw_rows_persisted":False},
            "deterministic_diagnostic_sha256":"fixture-digest",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            protocol=root/"protocol.json"; protocol.write_text('{"fixture":true}\n')
            amendment=protocol.parent/"protocol_amendment_A1.json"; amendment.write_text('{"fixture":true}\n')
            amendment_a2=protocol.parent/"protocol_amendment_A2.json"; amendment_a2.write_text('{"fixture":true}\n')
            amendment_a3=protocol.parent/"protocol_amendment_A3.json"; amendment_a3.write_text('{"fixture":true}\n')
            run=p196.write_artifacts(artifacts,protocol,root/"runs")
            manifest=json.loads((run/"manifest.json").read_text())
            self.assertFalse(manifest["raw_rows_persisted"])
            self.assertFalse(manifest["per_origin_predictions_or_losses_persisted"])
            self.assertFalse(manifest["credentials_persisted"])
            self.assertIn("phase19_6_failure_attribution.py",manifest["source_and_model_fingerprints"])
            self.assertEqual(p196.verify_manifest(run)["errors"],[])
            names=set(manifest["artifacts"])
            self.assertFalse(any(any(term in name.lower() for term in ("raw_row","prediction_row","origin_row")) for name in names))
            for name in names:
                data=(run/name).read_bytes()
                self.assertNotIn(b"postgresql://",data.lower())
                self.assertNotIn(b"password",data.lower())
            ledger=json.loads((run/"gate_failure_ledger.json").read_text())
            self.assertNotIn("actual",json.dumps(ledger).lower())
            victim=run/next(name for name in names if name.endswith(".json"))
            victim.write_text(victim.read_text()+"tamper\n")
            with self.assertRaisesRegex(ValueError,"manifest verification failed"):
                p196.verify_manifest(run)

    def test_existing_phase193_loader_contract_uses_read_only_repeatable_read_select(self):
        class Ctx:
            def __init__(self, conn): self.conn=conn
            def __enter__(self): return self.conn
            def __exit__(self,*args): return False
        class Conn:
            def __init__(self): self.calls=[]
            def execution_options(self,**kwargs): self.calls.append(("execution_options",kwargs)); return self
            def begin(self): return Ctx(self)
            def exec_driver_sql(self,sql): self.calls.append(("driver_sql",sql))
            def __enter__(self): return self
            def __exit__(self,*args): return False
        class Engine:
            def __init__(self): self.conn=Conn()
            def connect(self): return self.conn
        engine=Engine()
        rows=object()
        with patch("quant.data.warehouse.get_engine",return_value=engine), \
             patch("pandas.read_sql",return_value=rows) as read_sql:
            result=p196.p193.load_postgres_snapshot()
        self.assertIs(result,rows)
        self.assertEqual(engine.conn.calls[0],("execution_options",{"isolation_level":"REPEATABLE READ"}))
        self.assertIn(("driver_sql","SET TRANSACTION READ ONLY"),engine.conn.calls)
        query=str(read_sql.call_args.args[0]).upper()
        self.assertIn("SELECT",query)
        self.assertIn("FROM MARKET_PRICES",query)
        self.assertNotRegex(query,r"\b(UPDATE|INSERT|DELETE|ALTER|DROP)\b")

    def test_replay_entrypoint_delegates_to_existing_loader_and_keeps_raw_rows_out_of_artifacts(self):
        protocol_path=p196.DEFAULT_PROTOCOL
        prepared={"synthetic":True}
        artifacts={"audit_summary":{},"deterministic_diagnostic_sha256":"fixed"}
        snapshot=json.loads(Path("reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real/data_snapshot.json").read_text())
        expected_raw=object(); validated=pd.DataFrame({"trade_date":["2024-01-01"]*snapshot["rows"]})
        protocol={"parent_phase19_5":{"snapshot_sha256":snapshot["sha256_canonical_rows"],"snapshot_rows":snapshot["rows"]},
                  "source_policy":{"expected_snapshot_sha256":snapshot["sha256_canonical_rows"]}}
        events=[]
        with patch.object(p196,"load_protocol",side_effect=lambda path:(events.append("protocol_verified"),protocol)[1]), \
             patch.object(p196.p193,"load_postgres_snapshot",side_effect=lambda:(events.append("existing_readonly_loader"),expected_raw)[1]) as loader, \
             patch.object(p196.p193,"validate_snapshot",return_value=validated) as validator, \
             patch.object(p196.p193,"prepare",return_value=prepared) as prepare, \
             patch.object(p196,"date_spacing_summary",return_value={"status":"DESCRIPTIVE_ONLY"}), \
             patch.object(p196,"compute_diagnostics",return_value=artifacts), \
             patch.object(p196,"write_artifacts",return_value=Path("synthetic-output")) as writer:
            result=p196.run_cli(protocol_path,Path("ignored"))
        self.assertEqual(result,Path("synthetic-output"))
        self.assertEqual(events,["protocol_verified","existing_readonly_loader"])
        loader.assert_called_once_with()
        validator.assert_called_once()
        self.assertIs(validator.call_args.args[0],expected_raw)
        prepare.assert_called_once()
        self.assertIs(prepare.call_args.args[0],validated)
        serialized=json.dumps(writer.call_args.args[0],default=str).lower()
        self.assertNotIn("synthetic raw row",serialized)
        self.assertNotIn("actual_prices",serialized)


if __name__ == "__main__":
    unittest.main()
