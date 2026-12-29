"""Offline checks for published arrays and verification logic."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify import check, load_archive
from analyze import changes
from diagnostics import timing_checks, unique_corrections, weighted
from study import read_json


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds, cls.info, cls.q, cls.keep = load_archive(ROOT / "results")
        cls.expected = read_json(ROOT / "results" / "expected.json")

    def test_strata_and_threshold(self):
        totals = sum(np.bincount(y, minlength=4) for y, _ in self.folds)
        np.testing.assert_array_equal(totals, [303] * 4)
        self.assertEqual(sum((~mask).sum() for mask in self.keep), 12)
        self.assertTrue(all((y[~mask] == 0).all() for (y, _), mask in zip(self.folds, self.keep)))

    def test_decode_and_alignment(self):
        np.testing.assert_allclose(weighted(self.folds),
                                   self.expected["diagnostics"]["weighted_f1_pct"])
        np.testing.assert_array_equal(changes(self.folds), self.expected["primary"]["changes"])

    def test_unique_correction(self):
        raw = [(y, np.concatenate([q, q.mean(2, keepdims=True)], 2))
               for (y, _), q in zip(self.folds, self.q)]
        found = unique_corrections(raw)
        self.assertEqual([len(found[k]) for k in ("bert", "distil", "ct")], [0, 1, 3])
        self.assertEqual(found["distil"][0]["predictions"], [2, 3, 2, 1])

    def test_timing_pairs(self):
        for r in timing_checks(self.info).values():
            self.assertEqual(r["non_tied_folds"], 5)
            self.assertEqual(r["folds_mean3_slower"], 5)
            self.assertEqual(r["two_sided_sign_p_if_independent"], 0.0625)
            self.assertEqual(r["bonferroni_p_three_encoders"], 0.1875)

    def test_verifier_rejects_drift(self):
        with self.assertRaises(ValueError):
            check({"gain": [0.0]}, {"gain": [0.01]})


if __name__ == "__main__":
    unittest.main()
