"""Paired analysis of 30 complete, aligned runs. No model dependencies."""
import argparse
from pathlib import Path
import statistics

import numpy as np

from study import (EMOTIONS, FOLDS, METHODS, MODELS, TEMPLATES, check_manifest, decode,
                   digest, read_json, write_json)
from tables import report

ALPHA = 0.05 / 9


def metrics(cm):
    """Last two axes are [true, predicted]. Return accuracy, macro and weighted F1."""
    support = cm.sum(-1)
    total = support.sum(-1)
    correct = cm.diagonal(axis1=-2, axis2=-1)
    den = support + cm.sum(-2)
    f1 = np.divide(2.0 * correct, den, out=np.zeros_like(correct, dtype=float), where=den != 0)
    return np.stack([correct.sum(-1) / total, f1.mean(-1),
                     (support * f1).sum(-1) / total], axis=-1)


def confusion(y, preds):
    # preds shape: tweets x backbones x methods
    bins = 4 * y[:, None, None] + preds
    counts = np.eye(16, dtype=np.int64)[bins].sum(axis=0)
    return counts.reshape(*preds.shape[1:], 4, 4)


def load_runs(root):
    path = root / "manifest.json"
    spec = read_json(path)
    labels = check_manifest(spec)
    if spec["emotions"] != list(EMOTIONS) or spec["templates"] != list(TEMPLATES):
        raise ValueError("Rules differ from the experiment manifest.")
    signature = digest(path)
    revisions, info, folds = {}, [], []
    for f in FOLDS:
        ids = spec["folds"][str(f)]["test"]
        y = np.array([labels[i] for i in ids])
        fold_preds = []
        for model, checkpoint in MODELS.items():
            runs = []
            for obj in ("direct", "pair"):
                data = read_json(root / f"{model}-{f}-{obj}" / "heldout.json")
                if (data["manifest"], data["model"], data["fold"], data["objective"],
                    data["ids"]) != (signature, checkpoint, f, obj, ids):
                    raise ValueError(f"Unpaired predictions for {model}, fold {f}, {obj}")
                if revisions.setdefault(model, data["revision"]) != data["revision"]:
                    raise ValueError(f"Mixed revisions for {model}")
                if info and (data["hardware"] != info[0]["hardware"]
                             or data["versions"] != info[0]["versions"]):
                    raise ValueError("Check timing comparability. Runs differ in hardware or software.")
                for method in METHODS[:1] if obj == "direct" else METHODS[1:]:
                    passes = np.asarray(data["timing"][method]["ms"])
                    if passes.shape != (5,) or not np.isfinite(passes).all() or (passes <= 0).any():
                        raise ValueError("Five positive finite time measurements are required.")
                runs.append(data.pop("outputs"))
                info.append(data)
            direct = np.asarray(runs[0])
            if (direct.shape != y.shape or direct.dtype.kind not in "iu"
                    or not np.isin(direct, range(4)).all()):
                raise ValueError("Invalid Direct-4 labels.")
            fold_preds.append(np.column_stack([direct, decode(runs[1])]))
        folds.append((y, np.stack(fold_preds, axis=1)))
    return spec, info, folds


def bootstrap(folds, repeats=10000, seed=2026, batch=200):
    """Resample in each true class and fold. Share indices across all 12 pair rules."""
    rng = np.random.default_rng(seed)
    output = np.empty((repeats, 3, 3))
    for start in range(0, repeats, batch):
        n = min(batch, repeats - start)
        sums = np.zeros((n, 3, 4))
        offsets = np.arange(n)[:, None] * 4
        for y, pred in folds:
            cm = np.zeros((n, 12, 4, 4), dtype=np.int64)
            for e in range(4):
                group = pred[y == e, :, 1:].reshape(-1, 12)
                ix = rng.integers(len(group), size=(n, len(group)))
                for j in range(12):
                    bins = offsets + group[ix, j]
                    cm[:, j, e, :] = np.bincount(bins.ravel(), minlength=4*n).reshape(n, 4)
            sums += metrics(cm)[..., 2].reshape(n, 3, 4)
        output[start:start+n] = 100 * (sums[:, :, 3:] - sums[:, :, :3]) / len(folds)
    return output


def decisions(gain, lower):
    return {"H1_observed": gain[:, 0] >= 1.0, "H1_supported": lower[:, 0] > 1.0,
            "H2_observed": gain.min(1) > 0, "H2_supported": lower.min(1) > 0}


def changes(folds):
    y = np.concatenate([g[0] for g in folds])[:, None]
    p = np.concatenate([g[1] for g in folds])
    first, mean = p[:, :, 1], p[:, :, 4]
    disagreement = (p[:, :, 1:4] != first[:, :, None]).any(2)
    changed = first != mean
    if np.any(changed & ~disagreement):
        raise ValueError("A unanimous prediction changed.")
    return np.stack([disagreement, changed, changed & (mean == y),
                     changed & (first == y), changed & (mean != y) & (first != y)], axis=-1).sum(0)


def analyze(folds, repeats=10000):
    matrices = np.stack([confusion(y, preds) for y, preds in folds])
    scores = metrics(matrices)
    means = scores.mean(0)
    gains = 100 * (means[:, 4:, 2] - means[:, 1:4, 2])
    per_fold = 100 * (scores[:, :, 4:, 2] - scores[:, :, 1:4, 2])
    draws = bootstrap(folds, repeats)
    lower = np.quantile(draws, ALPHA, axis=0, method="linear")
    flags = decisions(gains, lower)
    return {"metrics": ["accuracy", "macro_f1", "weighted_f1"],
            "models": list(MODELS), "methods": list(METHODS), "emotions": list(EMOTIONS),
            "confusion_by_fold": matrices.tolist(), "fold_scores": scores.tolist(),
            "mean": means.tolist(), "sample_sd": scores.std(0, ddof=1).tolist(),
            "gains_pp": gains.tolist(), "fold_gains_pp": per_fold.tolist(),
            "repeats": repeats, "adjusted_lower_pp": lower.tolist(),
            "decisions": {k: v.tolist() for k, v in flags.items()},
            "all_encoders": {k: bool(v.all()) for k, v in flags.items()},
            "change_columns": ["disagree", "changed", "corrected", "introduced", "wrong_to_wrong"],
            "changes": changes(folds).tolist()}


def resources(info):
    cost = []
    for model in MODELS.values():
        runs = [r for r in info if r["model"] == model]
        records = []
        for method in METHODS:
            observations = [r["timing"][method] for r in runs if method in r["timing"]]
            times = [statistics.median(v["ms"]) for v in observations]
            peaks = [v["peak_mib"] for v in observations if v["peak_mib"] is not None]
            records.append([statistics.median(times), max(peaks, default=None)])
        training = [sum(r["training_s"] for r in runs if r["objective"] == obj)
                    for obj in ("direct", "pair")]
        cost.append({"latency_ms_and_peak_mib": records, "training_seconds": training})
    return cost


def main(root):
    spec, info, folds = load_runs(root)
    summary = analyze(folds)
    summary["resources"] = resources(info)
    summary["environment"] = {k: info[0][k] for k in ("versions", "hardware")}
    summary["revisions"] = {r["model"]: r["revision"] for r in info}
    tex = report(summary, spec)
    write_json(root / "summary.json", summary)
    (root / "measured.tex").write_text(tex, encoding="utf-8")
    print(summary["all_encoders"])
    print("Wrote summary.json and measured.tex. Run diagnostics.py for the supplementary checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
