import importlib.util
import math
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("independent_qlike_audit", HERE / "independent_qlike_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class IndependentScoreTests(unittest.TestCase):
    def test_hand_calculated_cases(self):
        self.assertEqual(audit.score(0.0, 1.0), 0.0)
        self.assertAlmostEqual(audit.score(2.0, 2.0), math.log(2.0) + 1.0, places=15)
        self.assertAlmostEqual(audit.score(0.0, 5e-13), math.log(1e-12), places=14)
        self.assertAlmostEqual(audit.score(1e-12, 1e-12), math.log(1e-12) + 1.0, places=14)
        self.assertTrue(math.isfinite(audit.score(1e100, 1e-12)))

    def test_invalid_inputs_raise(self):
        for y, f in ((-1.0, 1.0), (math.nan,1.0), (math.inf,1.0), (1.0,0.0), (1.0,-1.0), (1.0,math.nan), (1.0,math.inf)):
            with self.subTest(y=y,f=f), self.assertRaises(ValueError):
                audit.score(y,f)

    def test_binary64_csv_roundtrip(self):
        value=audit.score(0.01931773213102075, 9.87399188368279e-06)
        saved=float(format(value,".17g"))
        self.assertEqual(value,saved)


if __name__ == "__main__":
    unittest.main()
