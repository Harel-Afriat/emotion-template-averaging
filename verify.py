"""Recompute the paper's comparisons offline with Python and NumPy."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from analyze import analyze, resources
from diagnostics import supplementary
from export_scores import fingerprint
from study import EMOTIONS, FOLDS, METHODS, MODELS, check_manifest, decode, read_json, write_json


def load_archive(folder):
    protocol = read_json(folder / "protocol.json")
    if (protocol["models"] != list(MODELS.values()) or protocol["emotions"] != list(EMOTIONS)
            or protocol["methods"] != list(METHODS)):
        raise ValueError("Encoder, class or rule order differs from the study.")
    counts = np.asarray(protocol["class_counts_by_fold"])
    if counts.shape != (5, 4) or not np.all(counts.sum(0) == 303):
        raise ValueError("Expected five folds and 303 test tweets per class.")
    folds, probabilities, keep = [], [], []
    with np.load(folder / "scores.npz", allow_pickle=False) as data:
        for f in FOLDS:
            y = np.repeat(np.arange(4), counts[f-1])
            direct = data[f"direct_{f}"]
            q = data[f"pair_{f}"]
            overlap = data[f"overlap_{f}"]
            if (direct.shape != (len(y), 3) or direct.dtype.kind not in "iu"
                    or not np.isin(direct, np.arange(4)).all()
                    or q.shape != (len(y), 3, 3, 4)
                    or overlap.shape != y.shape or overlap.dtype.kind != "b"):
                raise ValueError(f"Invalid fold {f} arrays.")
            decoded = np.stack([decode(q[:, i]) for i in range(3)], axis=1)
            folds.append((y, np.concatenate((direct[..., None], decoded), axis=2)))
            probabilities.append(q)
            keep.append(~overlap)
    info = read_json(folder / "measurements.json")
    jobs = {(m, f, o) for m in MODELS.values() for f in FOLDS for o in ("direct", "pair")}
    if len(info) != len(jobs) or {(r["model"], r["fold"], r["objective"]) for r in info} != jobs:
        raise ValueError("Incomplete measurement log.")
    for r in info:
        for key in METHODS[:1] if r["objective"] == "direct" else METHODS[1:]:
            ms = np.asarray(r["timing"][key]["ms"])
            if ms.shape != (5,) or not np.isfinite(ms).all() or not (ms > 0).all():
                raise ValueError("Each timing requires five positive passes.")
    return folds, info, probabilities, keep


def check(expected, actual, name="results"):
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            raise ValueError(f"{name} fields differ.")
        for key, value in expected.items():
            check(value, actual[key], f"{name}.{key}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(f"{name} has an unexpected length.")
        for i, value in enumerate(expected):
            check(value, actual[i], f"{name}[{i}]")
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, rtol=1e-10, atol=1e-10):
            raise ValueError(f"{name}: expected {expected}, got {actual}")
    elif expected != actual:
        raise ValueError(f"{name}: expected {expected}, got {actual}")


def without_positions(diagnostics):
    # The public archive groups observations by class, so within-fold row numbers change.
    for cases in diagnostics["corrections_missed_by_all_templates"].values():
        for example in cases:
            example.pop("test_position_one_based", None)
        cases.sort(key=lambda c: (c["fold"], c["probabilities_by_emotion"]))
    return diagnostics


def reproduce(folder):
    folds, info, probabilities, keep = load_archive(folder)
    primary = analyze(folds)
    primary["resources"] = resources(info)
    extra = supplementary(folds, info, probabilities, keep, primary)
    return {"primary": primary, "diagnostics": without_positions(extra)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path, help="Write recomputed results to a new JSON file")
    cli.add_argument("--manifest", type=Path, help="Also check a locally regenerated split")
    args = cli.parse_args()
    data = ROOT / "results"
    if args.manifest:
        spec = read_json(args.manifest)
        check_manifest(spec)
        protocol = read_json(data / "protocol.json")
        if fingerprint(spec) != protocol["partitions_sha256"]:
            raise ValueError("Sample or fold membership/order differs from the paper.")
        print("Selected labels and partitions match.")
        if spec["sha256"] != protocol["source_csv_sha256"]:
            print("Warning: source bytes differ. Check tweet content independently.")
    actual = reproduce(data)
    check(read_json(data / "expected.json"), actual)
    print("Verified 1,212 held-out predictions per encoder and rule, 10,000 paired resamples.")
    print("Mean weighted F1 (%)")
    print(f"{'Encoder':<12}" + "".join(f"{name:>11}" for name in METHODS))
    scores = actual["diagnostics"]["weighted_f1_pct"]
    for model, row in zip(MODELS, scores):
        print(f"{model:<12}" + "".join(f"{v:11.2f}" for v in row))
    for key in ("H1", "H2"):
        supported = actual["primary"]["all_encoders"][key + "_supported"]
        print(key, "supported" if supported else "unsupported")
    if args.save:
        if args.save.exists():
            cli.error("Choose a new output path.")
        write_json(args.save, actual)


if __name__ == "__main__":
    main()
