"""Synthetic checks only. Fixtures and generated tables stay in a temporary folder."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyze import (analyze, bootstrap, changes, confusion, decisions, load_runs, main, metrics)
from study import (EMOTIONS, FOLDS, METHODS, MODELS, TEMPLATES, check_manifest, clean, decode,
                   digest, read_json, read_source, sample, write_json)
from train import encode, training_groups
from run_all import pending


class Tokenizer:
    """Minimal BERT input convention to check truncation and pair order offline."""
    pad_token_id = 0
    model_input_names = ["input_ids", "token_type_ids", "attention_mask"]

    def encode(self, text, add_special_tokens):
        return [len(word) for word in text.split()]

    def build_inputs_with_special_tokens(self, a, b):
        return [101] + a + [102] + ([] if b is None else b + [102])

    def create_token_type_ids_from_sequences(self, a, b):
        return [0] * (len(a) + 2) + ([] if b is None else [1] * (len(b) + 1))


def fixture(root):
    ids = list(range(1, 41))
    spec = {"labels": {str(i): (i-1) % 4 for i in ids}, "folds": {},
            "templates": list(TEMPLATES), "emotions": list(EMOTIONS),
            "cleaning": {"raw": 50, "eligible": 44}}
    for f in FOLDS:
        test = ids[8*(f-1):8*f]
        dev = [i for i in ids if i not in test]
        spec["folds"][str(f)] = {"train": dev[4:], "validation": dev[:4], "test": test}
    path = root / "manifest.json"
    write_json(path, spec)
    rng = np.random.default_rng(123)
    for key, checkpoint in MODELS.items():
        for f in FOLDS:
            for obj in ("direct", "pair"):
                folder = root / f"{key}-{f}-{obj}"
                folder.mkdir()
                direct = obj == "direct"
                timing = {m: {"ms": [1, 2, 3, 4, 5], "peak_mib": None}
                          for m in (METHODS[:1] if direct else METHODS[1:])}
                scores = rng.integers(4, size=8) if direct else rng.random((8, 3, 4))
                write_json(folder / "heldout.json", {
                    "manifest": digest(path), "model": checkpoint, "revision": "fixture", "fold": f,
                    "objective": obj, "ids": spec["folds"][str(f)]["test"], "outputs": scores.tolist(),
                    "hardware": {}, "versions": {}, "training_s": 12, "timing": timing})
    return spec


class StudyTests(unittest.TestCase):
    def test_cleaning(self):
        self.assertEqual(clean("  @Alice_7   Ã© #tag ðŸ˜Š https://x.org/abc"), "USER Ã© #tag ðŸ˜Š URL")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            with p.open("w", encoding="utf-8-sig", newline="") as stream:
                csv.writer(stream).writerows([["text", "sentiment"], ["a", " Sad "], ["A", "sadness"],
                                              ["b", "anger"], ["B", "fear"], ["", "joy"],
                                              ["c", "unclear"], ["Hi, there", "JOY"]])
            rows, counts = read_source(p)
            self.assertEqual(rows, {1: ("a", 0), 7: ("Hi, there", 1)})
            self.assertEqual(counts["duplicate_rows"], 1)
            self.assertEqual(counts["conflicting_rows"], 2)

    def test_sampling(self):
        rows = {i: (str(i), i % 4) for i in range(1300)}
        chosen = sample(rows)
        self.assertEqual(chosen, sample(dict(reversed(list(rows.items())))))
        self.assertEqual(len(set(chosen)), 1212)
        self.assertEqual([sum(i % 4 == e for i in chosen) for e in range(4)], [303]*4)

    def test_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            spec = fixture(Path(d))
            check_manifest(spec)
            spec["folds"]["1"]["train"][0] = 1
            with self.assertRaises(ValueError):
                check_manifest(spec)

    def test_input_prefix_and_targets(self):
        rows = {5: ("test " * 300, 2)}
        tok = Tokenizer()
        direct, y = encode(tok, rows, [5], "direct")
        self.assertEqual(y, [2])
        a, y = encode(tok, rows, [5], "train")
        self.assertEqual(y, [0, 0, 1, 0])
        all_data, y = encode(tok, rows, [5], "all")
        self.assertEqual(y, [0, 0, 1, 0]*3)
        self.assertEqual(a["input_ids"], all_data["input_ids"][:4])
        prefix_len = direct["input_ids"][0].index(102) + 1
        for seq in all_data["input_ids"]:
            self.assertEqual(len(seq), 128)
            self.assertEqual(seq[:prefix_len], direct["input_ids"][0][:prefix_len])
        tok.model_input_names = ["input_ids", "attention_mask"]
        self.assertNotIn("token_type_ids", encode(tok, rows, [5], "train")[0])
        self.assertEqual([len(g) for g in training_groups(range(35))], [16, 16, 3])

    def test_hospital_example_and_ties(self):
        q = np.array([[.60, .30, .36], [.03, .06, .03], [.54, .78, .72], [.12, .09, .15]])
        np.testing.assert_allclose(q.mean(1), [.42, .04, .68, .12])
        np.testing.assert_array_equal(decode([q.T]), [[0, 2, 2, 2]])
        np.testing.assert_array_equal(decode(np.full((1, 3, 4), .25)), [[0, 0, 0, 0]])
        for bad in (np.nan, np.inf, 1.2, -0.1):
            with self.assertRaises(ValueError):
                decode(np.full((1, 3, 4), bad))

    def test_metrics(self):
        # Always choose sadness. Five tweets, two correct. F1(sadness) = 4/7.
        y = np.array([0, 0, 1, 2, 3])
        cm = confusion(y, np.zeros((5, 1, 1), dtype=int))
        np.testing.assert_allclose(metrics(cm)[0, 0], [.4, 1/7, 8/35])
        self.assertEqual(metrics(np.diag([1, 0, 0, 0]))[1], .25)

    def test_hypothesis_boundaries(self):
        gain = np.array([[1., .3, .5], [.8, .5, .1], [2., 0., 1.]])
        d = decisions(gain, np.array([[1., .1, .3], [.1, .2, -.3], [1.3, -.1, .3]]))
        self.assertEqual(d["H1_observed"].tolist(), [True, False, True])
        self.assertEqual(d["H1_supported"].tolist(), [False, False, True])
        self.assertEqual(d["H2_observed"].tolist(), [True, True, False])
        self.assertEqual(d["H2_supported"].tolist(), [True, False, False])

    def test_paired_strata_against_slow_reference(self):
        rng = np.random.default_rng(2026)
        y = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3])
        p = np.random.default_rng(90).integers(4, size=(len(y), 3, 5))
        actual = bootstrap([(y, p)], repeats=9)
        indices = [np.flatnonzero(y == e) for e in range(4)]
        draws = np.hstack([a[rng.integers(len(a), size=(9, len(a)))] for a in indices])
        for i, ix in enumerate(draws):
            scores = metrics(confusion(y[ix], p[ix]))[..., 2]
            np.testing.assert_allclose(actual[i], 100*(scores[:, 4:] - scores[:, 1:4]))

    def test_all_agree(self):
        y = np.arange(12) % 4
        p = np.tile(y[:, None, None], (1, 3, 5))
        result = analyze([(y, p)] * 5, repeats=20)
        np.testing.assert_array_equal(result["adjusted_lower_pp"], np.zeros((3, 3)))
        self.assertFalse(any(result["all_encoders"].values()))

    def test_changes(self):
        y = np.array([0, 1, 3])
        p = np.array([[0, 1, 0, 0, 0], [1, 1, 2, 2, 2], [2, 0, 1, 1, 1]])[:, None, :]
        self.assertEqual(changes([(y, p)]).tolist(), [[3, 3, 1, 1, 1]])

    def test_full_analysis_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):
                main(root)
            summary = read_json(root / "summary.json")
            self.assertEqual(summary["repeats"], 10000)
            np.testing.assert_allclose(np.mean(summary["fold_gains_pp"], axis=0),
                                       summary["gains_pp"], atol=1e-12)
            tex = (root / "measured.tex").read_text(encoding="utf-8")
            self.assertEqual(tex.count(r"\begin{table}"), 5)
            self.assertEqual(tex.count("{"), tex.count("}"))
            self.assertNotIn("fixture", tex)
            path = root / "ct-5-pair" / "heldout.json"
            data = read_json(path)
            data["ids"].reverse()
            write_json(path, data)
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                load_runs(root)

    def test_resume_uses_same_model_revision(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            self.assertEqual(pending(root, "bert"), ("fixture", []))
            (root / "bert-3-pair" / "heldout.json").unlink()
            self.assertEqual(pending(root, "bert"), ("fixture", [(3, "pair")]))
            with self.assertRaises(FileNotFoundError):
                load_runs(root)


if __name__ == "__main__":
    unittest.main()
