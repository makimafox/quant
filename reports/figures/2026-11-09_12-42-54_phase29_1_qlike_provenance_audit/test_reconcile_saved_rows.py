import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import reconcile_saved_rows as audit

def row(h=1, fold=1, origin="2020-01-01", end="2020-01-02", y=0.25, ridge=0.2, ewma=0.3):
    return {"horizon": h, "outer_fold": fold, "origin_date": origin, "target_end_date": end,
            "actual_rv": y, "ridge_forecast": ridge, "ewma_forecast": ewma}

class FrozenQLikeTests(unittest.TestCase):
    def test_golden_and_alternate_formula_relation(self):
        y, f = 0.25, 0.2
        got = audit.qlike_values([y], [f])[0]
        self.assertEqual(got, np.log(f) + y / f)
        alternate = y / f - np.log(y / f) - 1
        self.assertAlmostEqual(got - alternate, np.log(y) + 1.0, places=14)
    def test_zero_target_floor_and_variance_units(self):
        self.assertEqual(audit.qlike_values([0.0], [0.5])[0], np.log(0.5))
        self.assertEqual(audit.qlike_values([2.0], [1e-15])[0], np.log(1e-12) + 2.0 / 1e-12)
    def test_nonfinite_negative_and_nonpositive_rejected(self):
        cases=[([np.nan],[1.]),([np.inf],[1.]),([-1.],[1.]),([1.],[np.nan]),([1.],[np.inf]),([1.],[0.]),([1.],[-1.])]
        for y,f in cases:
            with self.subTest(y=y,f=f), self.assertRaises(ValueError): audit.qlike_values(y,f)
    def test_float32_drift_is_detectable(self):
        y=np.array([0.123456789012345],dtype=np.float64); f=np.array([0.098765432109876],dtype=np.float64)
        q64=audit.qlike_values(y,f)[0]; q32=audit.qlike_values(y,f.astype(np.float32))[0]
        self.assertGreater(abs(q64-q32),1e-12)
    def test_target_mutation_and_decimal_roundtrip_are_detectable(self):
        y, f = 0.000012345678901234, 0.000009876543210987
        saved = audit.qlike_values([y], [f])[0]
        serialized = float(format(float(saved), ".17g"))
        self.assertEqual(audit.score_error(serialized, y, f), 0.0)
        self.assertNotEqual(audit.score_error(serialized, y + 1e-8, f), 0.0)
        with self.assertRaisesRegex(ValueError,"saved score"):
            audit.score_error(float("nan"), y, f)
        self.assertEqual(audit.validate_paired_delta(1.5, 1.0, 0.5), 0.0)
        with self.assertRaisesRegex(ValueError,"paired delta"):
            audit.validate_paired_delta(1.5, 1.0, 0.4)

class KeyAndContractTests(unittest.TestCase):
    def test_valid_rows_shuffle_by_key(self):
        rows=[row(origin="2020-01-01",end="2020-01-02"),row(origin="2020-01-03",end="2020-01-04")]
        self.assertEqual(audit.validate_rows(rows,{1:2}),audit.validate_rows(rows[::-1],{1:2}))
        expected={(1,1,"2020-01-01","2020-01-02"),(1,1,"2020-01-03","2020-01-04")}
        self.assertEqual(audit.validate_rows(rows,{1:2},expected),expected)
        for altered in [
            {(1,1,"2020-01-02","2020-01-03"),(1,1,"2020-01-03","2020-01-04")},
            {(1,2,"2020-01-01","2020-01-02"),(1,1,"2020-01-03","2020-01-04")},
            {(5,1,"2020-01-01","2020-01-02"),(1,1,"2020-01-03","2020-01-04")},
            {(1,1,"2020-01-01","2020-01-02")},
        ]:
            with self.subTest(expected_keys=altered), self.assertRaisesRegex(ValueError,"canonical keys"):
                audit.validate_rows(rows,{1:2},altered)
    def test_duplicate_missing_horizon_and_bad_fold_rejected(self):
        rows=[row(origin="2020-01-01",end="2020-01-02"),row(origin="2020-01-03",end="2020-01-04")]
        self.assertEqual(len(audit.validate_rows(rows,{1:2})),2)
        with self.assertRaisesRegex(ValueError,"duplicate"): audit.validate_rows([rows[0],rows[0]],{1:2})
        with self.assertRaisesRegex(ValueError,"count"): audit.validate_rows(rows[:1],{1:2})
        with self.assertRaisesRegex(ValueError,"horizon or fold"): audit.validate_rows([row(h=5)],{1:1})
        with self.assertRaisesRegex(ValueError,"horizon or fold"): audit.validate_rows([row(fold=4)],{1:1})
    def test_timezone_shift_and_bad_target_rejected(self):
        with self.assertRaisesRegex(ValueError,"YYYY-MM-DD"): audit.validate_rows([row(origin="2020-01-01T00:00:00Z")],{1:1})
        with self.assertRaisesRegex(ValueError,"support"): audit.validate_rows([row(y=-0.1)],{1:1})
    def test_unit_and_swapped_model_contract_rejected(self):
        expected={"target":"cumulative log-return variance","forecast":"same horizon variance"}
        audit.verify_unit_contract(expected.copy(),expected)
        with self.assertRaisesRegex(ValueError,"unit"): audit.verify_unit_contract({"target":"sqrt volatility","forecast":"daily variance"},expected)
        audit.verify_model_identity(("ridge","ewma"))
        with self.assertRaisesRegex(ValueError,"identity"): audit.verify_model_identity(("ewma","ridge"))

class ByteAndPublicationTests(unittest.TestCase):
    def test_corrupt_or_truncated_hash_rejected(self):
        data=b"horizon,forecast\n1,0.12345678901234567\n"; digest=hashlib.sha256(data).hexdigest()
        audit.verify_input_bytes(data,digest)
        with self.assertRaisesRegex(ValueError,"hash"): audit.verify_input_bytes(data[:-4],digest)
        with self.assertRaisesRegex(ValueError,"hash"): audit.verify_input_bytes(data.replace(b"0.123",b"0.124"),digest)
    def test_crash_during_staging_publishes_no_partial_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)/"bundle"
            with self.assertRaisesRegex(RuntimeError,"injected crash"): audit.publish_bundle_atomic(dest,{"a.json":b"{}","b.json":b"[]"},crash_after=1)
            self.assertFalse(dest.exists()); self.assertEqual(list(Path(td).glob(".bundle.stage-*")),[])
            audit.publish_bundle_atomic(dest,{"a.json":b"{}","b.json":b"[]"})
            self.assertEqual((dest/"a.json").read_bytes(),b"{}")
            with self.assertRaises(FileExistsError): audit.publish_bundle_atomic(dest,{"other":b"x"})

if __name__=="__main__": unittest.main()
