"""Audit the frozen study sample without fitting a model. Python and NumPy only."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze import confusion, metrics
from study import (EMOTIONS, FOLDS, TEMPLATES, check_manifest, clean, decode, digest,
                   read_json, read_source, sample, write_json)


def frequencies(labels):
    counts = Counter(labels)
    return [counts[k] for k in range(4)]


def shingles(text):
    words = text.casefold().split()
    return set(zip(words, words[1:], words[2:]))


def overlap(query, reference, grams, labels):
    # Count a test tweet at most once at each threshold.
    hits = Counter()
    links = []
    for i in query:
        a = grams[i]
        if not a:
            hits["short"] += 1
            continue
        best = 0.
        for j in reference:
            b = grams[j]
            if not b:
                continue
            common = len(a & b)
            score = common / (len(a) + len(b) - common)
            if score >= 0.50:
                links.append({"test_id": i, "reference_id": j, "jaccard": score,
                              "test_label": labels[i], "reference_label": labels[j]})
            best = max(best, score)
        hits["zero"] += int(best == 0)
        hits["at_least_50"] += int(best >= 0.5)
        hits["at_least_80"] += int(best >= 0.8)
    return dict(hits, links=links)


def audit(path, root):
    spec = read_json(root / "manifest.json")
    labels = check_manifest(spec)
    assert spec["sha256"] == digest(path)
    assert spec["templates"] == list(TEMPLATES) and spec["emotions"] == list(EMOTIONS)
    rows, counts = read_source(path)
    assert counts == spec["cleaning"] and sorted(labels) == sample(rows)
    assert all(rows[i][1] == y for i, y in labels.items())
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f), 1):
            label = r["sentiment"].lower().strip()
            if label == "sad":
                label = "sadness"
            text = clean(r["text"]).casefold()
            if text and label in EMOTIONS:
                groups[text].append((idx, EMOTIONS.index(label)))
    same, conflict, raw = [], [], []
    for group in groups.values():
        cat = [y for _, y in group]
        raw.extend(cat)
        if len(set(cat)) == 1:
            same.extend(cat[1:])
            assert group[0][0] in rows
        else:
            conflict.extend(cat)
            assert not any(i in rows for i, _ in group)
    assert len(raw) == len(same) + len(conflict) + len(rows)
    grams = {i: shingles(rows[i][0]) for i in labels}
    canon = {i: rows[i][0].casefold() for i in labels}
    assert len(set(canon.values())) == len(labels)
    summary = {"class_order": list(EMOTIONS), "source": frequencies(raw),
               "unique_normalized_texts": len(groups),
               "group_sizes": dict(sorted(Counter(map(len,groups.values())).items())),
               "conflict_groups": sum(len({y for _,y in g}) > 1 for g in groups.values()),
               "duplicate_rows": frequencies(same), "conflicting_rows": frequencies(conflict),
               "retained": frequencies(y for _, y in rows.values()),
               "selected": frequencies(labels.values()), "folds": []}
    assert np.array_equal(np.array(summary["source"]) - summary["duplicate_rows"]
                          - np.array(summary["conflicting_rows"]), summary["retained"])
    for f in FOLDS:
        split = spec["folds"][str(f)]
        train, val, test = (split[k] for k in ("train", "validation", "test"))
        sets = [set(canon[i] for i in part) for part in (train, val, test)]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        # Reconstruct all canonical training pairs, without writing tweet text to the report.
        targets = []
        for i in train:
            pairs = [(TEMPLATES[0].format(e), int(labels[i] == j)) for j, e in enumerate(EMOTIONS)]
            assert len(set(s for s, _ in pairs)) == 4 and sum(t for _, t in pairs) == 1
            targets.extend(t for _, t in pairs)
        test_counts = frequencies(labels[i] for i in test)
        weights = np.array(test_counts) / len(test)
        # This is a deterministic check of the first-label tie rule, not a fitted baseline.
        all_tied = decode(np.zeros((len(test),3,4)))
        assert np.all(all_tied == 0)
        truth = np.array([labels[i] for i in test])
        tied_scores = metrics(confusion(truth, all_tied[:,None,:]))[0]
        assert np.allclose(tied_scores, tied_scores[0])
        fraction = test_counts[0] / len(test)
        assert np.allclose(tied_scores[0], [fraction, fraction/(2*(1+fraction)),
                                            2*fraction**2/(1+fraction)])
        pair_truth = (truth[:,None] == np.arange(4)).astype(int).ravel()
        negative_scores = metrics(np.array([[int(sum(pair_truth==0)), 0],
                                            [int(sum(pair_truth==1)), 0]]))
        assert np.allclose(negative_scores, [0.75, 3/7, 9/14])
        summary["folds"].append({
            "fold": f, "train": len(train), "validation": len(val), "test": len(test),
            "train_by_class": frequencies(labels[i] for i in train),
            "validation_by_class": frequencies(labels[i] for i in val),
            "test_by_class": test_counts, "positive_pairs": sum(targets),
            "negative_pairs": len(targets)-sum(targets), "exact_overlap": 0,
            "tie_tweet_accuracy_macro_weighted": tied_scores[0].tolist(),
            "all_negative_pair_accuracy_macro_weighted": negative_scores.tolist(),
            "test_vs_train": overlap(test, train, grams, labels),
            "test_vs_validation": overlap(test, val, grams, labels),
            "macro_weighted_upper_pp": 50 * float(np.abs(weights - 0.25).sum())})
    summary["test_appearances"] = sum(s["test"] for s in summary["folds"])
    diag = np.array([s["tie_tweet_accuracy_macro_weighted"] for s in summary["folds"]])
    summary["tie_mean"] = diag.mean(0).tolist()
    summary["tie_sample_sd"] = diag.std(0, ddof=1).tolist()
    summary["pair_training_appearances"] = sum(s["train"]*4 for s in summary["folds"])
    summary["length_words"] = {}
    for e, name in enumerate(EMOTIONS):
        lengths = np.array([len(canon[i].split()) for i in labels if labels[i] == e])
        summary["length_words"][name] = {
            "quartiles": np.percentile(lengths, [25, 50, 75]).tolist(),
            "min": int(lengths.min()), "max": int(lengths.max()), "under_3": int(sum(lengths<3))}
    write_json(root / "audit.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(audit(args.csv, args.root))
