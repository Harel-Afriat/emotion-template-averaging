"""Export numerical inputs for verification from an audited, complete run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import load_runs
from study import EMOTIONS, METHODS, MODELS, read_json, write_json


def fingerprint(spec):
    selected = {key: spec[key] for key in ("folds", "labels")}
    canonical = json.dumps(selected, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def export(root, destination):
    spec, info, folds = load_runs(root)
    audit = read_json(root / "audit.json")
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    arrays, counts = {}, []
    for f, (y, pred) in enumerate(folds, 1):
        ids = spec["folds"][str(f)]["test"]
        links = audit["folds"][f-1]["test_vs_train"]["links"]
        flagged = {x["test_id"] for x in links if x["jaccard"] >= 0.50}
        if not flagged.issubset(ids):
            raise ValueError("The text audit and test fold differ.")
        q = np.stack([read_json(root / f"{key}-{f}-pair" / "heldout.json")["outputs"]
                      for key in MODELS], axis=1)
        # Stratification preserves the recorded within-class order for the paired RNG.
        order = np.argsort(y, kind="stable")
        counts.append(np.bincount(y, minlength=4).tolist())
        arrays[f"direct_{f}"] = pred[order, :, 0].astype(np.uint8)
        arrays[f"pair_{f}"] = q[order]
        arrays[f"overlap_{f}"] = np.array([i in flagged for i in ids])[order]
    np.savez_compressed(dest / "scores.npz", **arrays)
    protocol = {
        "models": list(MODELS.values()), "emotions": list(EMOTIONS), "methods": list(METHODS),
        "class_counts_by_fold": counts, "source_csv_sha256": spec["sha256"],
        "partitions_sha256": fingerprint(spec),
        "preparation": {"numpy": spec["numpy"], "scikit-learn": spec["sklearn"]},
        "revisions": {r["model"]: r["revision"] for r in info},
        "environment": {k: info[0][k] for k in ("hardware", "versions")},
    }
    write_json(dest / "protocol.json", protocol)
    # Explicit allowlist. Exclude every original record ID and source path.
    keys = ("model", "fold", "objective", "best_epoch", "validation_f1", "training_s", "timing")
    write_json(dest / "measurements.json", [{k: r[k] for k in keys} for r in info])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("new_folder", type=Path)
    args = parser.parse_args()
    export(args.runs, args.new_folder)
