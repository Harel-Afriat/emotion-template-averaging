"""Shared data and decision rules. No model or dataset is downloaded on import."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
import re
import unicodedata

import numpy as np

EMOTIONS = ("sadness", "joy", "fear", "anger")
TEMPLATES = (
    "This tweet expresses {}.",
    "In this tweet, the author is expressing {}.",
    "The emotion expressed in this tweet is {}.",
)
MODELS = {
    "bert": "google-bert/bert-base-uncased",
    "distil": "distilbert/distilbert-base-uncased",
    "ct": "digitalepidemiologylab/covid-twitter-bert-v2",
}
METHODS = ("Direct-4", "Single-1", "Single-2", "Single-3", "Mean-3")
FOLDS = range(1, 6)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(?:https?://|www\.)\S+", "URL", text, flags=re.I)
    text = re.sub(r"(?<!\w)@\w+", "USER", text)
    return " ".join(text.split())


def read_source(path):
    groups = defaultdict(list)
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "sentiment"} <= set(reader.fieldnames or ()):
            raise ValueError(f"Expected text and sentiment. Found {reader.fieldnames}")
        for row_id, record in enumerate(reader, start=1):
            counts["raw"] += 1
            label = (record["sentiment"] or "").strip().lower()
            text = record["text"] or ""
            if not label or not text:
                counts["missing"] += 1
                continue
            if label == "sad":
                label = "sadness"
            if label not in EMOTIONS:
                counts["other_label"] += 1
                continue
            text = clean(text)
            if not text:
                counts["empty"] += 1
                continue
            groups[text.casefold()].append((row_id, text, EMOTIONS.index(label)))
    kept = {}
    for group in groups.values():
        if len({item[2] for item in group}) > 1:
            counts["conflicting_rows"] += len(group)
            continue
        counts["duplicate_rows"] += len(group) - 1
        row_id, text, label = group[0]
        kept[row_id] = (text, label)
    counts["eligible"] = len(kept)
    return kept, dict(counts)


def sample(rows):
    pools = [[i for i in sorted(rows) if rows[i][1] == e] for e in range(4)]
    m = min(303, *map(len, pools))
    if m < 10:
        raise ValueError("Too few unique tweets for four-class validation in every fold.")
    rng = np.random.default_rng(42)
    return sorted(int(i) for pool in pools for i in rng.choice(pool, m, replace=False))


def check_manifest(manifest):
    labels = {int(i): y for i, y in manifest["labels"].items()}
    n = len(labels)
    if (n < 40 or n > 1212 or len(labels) != len(manifest["labels"])
            or Counter(labels.values()) != Counter({e: n // 4 for e in range(4)})):
        raise ValueError("Invalid balanced sample.")
    if set(manifest["folds"]) != set(map(str, FOLDS)):
        raise ValueError("Expected five outer folds.")
    test_ids = []
    for split in manifest["folds"].values():
        all_ids = []
        for role in ("train", "validation", "test"):
            rows = split[role]
            all_ids.extend(rows)
            if {labels[i] for i in rows} != set(range(4)):
                raise ValueError(f"Missing class in {role}.")
        if sorted(all_ids) != sorted(labels):
            raise ValueError("Incomplete or overlapping partitions.")
        test_ids.extend(split["test"])
    if sorted(test_ids) != sorted(labels):
        raise ValueError("Every tweet must be tested exactly once.")
    return labels


def prepare(path, root, dataset_version):
    from sklearn.model_selection import StratifiedKFold, train_test_split

    rows, counts = read_source(path)
    ids = np.array(sample(rows))
    y = np.array([rows[i][1] for i in ids])
    spec = {"sha256": digest(path), "dataset_version": dataset_version, "cleaning": counts,
            "labels": {str(i): int(label) for i, label in zip(ids, y)}, "folds": {},
            "numpy": np.__version__, "sklearn": version("scikit-learn"),
            "emotions": list(EMOTIONS), "templates": list(TEMPLATES)}
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for f, (rest, test) in enumerate(outer.split(ids, y), 1):
        train, val = train_test_split(rest, test_size=0.1, random_state=42 + f,
                                      stratify=y[rest])
        spec["folds"][str(f)] = {"train": ids[train].tolist(),
                                 "validation": ids[val].tolist(), "test": ids[test].tolist()}
    check_manifest(spec)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty output directory for a new sample.")
    write_json(root / "manifest.json", spec)
    print(counts, "Selected", len(ids), "tweets.")


def decode(scores):
    """scores[tweet, template, emotion]. argmax resolves ties in EMOTIONS order."""
    q = np.asarray(scores, dtype=np.float64)
    if (q.ndim != 3 or q.shape[1:] != (3, 4) or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any()):
        raise ValueError("Expected three sets of four finite match probabilities per tweet.")
    return np.column_stack((q.argmax(2), q.mean(1).argmax(1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze tweet-level partitions before training.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset-version", required=True)
    args = parser.parse_args()
    prepare(args.csv, args.output, args.dataset_version)
