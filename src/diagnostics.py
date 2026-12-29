"""Exploratory checks for the final report. Reads the original run folder without editing it."""
import argparse
import json
from itertools import permutations
from math import comb
from pathlib import Path

import numpy as np

from analyze import analyze, bootstrap, confusion, load_runs, metrics, resources
from study import METHODS, MODELS, read_json


def weighted(folds):
    return 100 * np.mean([metrics(confusion(y, pred))[..., 2] for y, pred in folds], 0)


def differences(scores):
    return scores[:, 4:5] - scores[:, 1:4]


def baseline_intervals(folds, repeats=10000):
    """Bonferroni percentile intervals, six two-sided post hoc comparisons.
    The same stratified draws are shared across encoders and methods. Each row
    uses the original fold sizes. Training uncertainty is outside this check.
    """
    rng = np.random.default_rng(2026)
    draws = np.empty((repeats, 3, 2))
    for start in range(0, repeats, 200):
        n = min(200, repeats - start)
        total = np.zeros((n, 3, 3))
        for y, p in folds:
            cm = np.zeros((n, 3, 3, 4, 4), dtype=int)
            for emotion in range(4):
                group = p[y == emotion][:, :, [0, 1, 4]]
                # Every draw samples a given tweet with the same multiplicity
                # under all nine conditions.
                sampled = group[rng.integers(len(group), size=(n, len(group)))]
                for predicted in range(4):
                    cm[..., emotion, predicted] = (sampled == predicted).sum(1)
            total += metrics(cm)[..., 2]
        draws[start:start+n] = 100 * (total[:, :, 1:] - total[:, :, :1]) / len(folds)
    tail = .05 / (2 * 6)
    return np.quantile(draws, [tail, 1-tail], axis=0, method="linear")


def timing_checks(info):
    """Pair rules by encoder and fold. Use the five model-level medians,
    never the 25 repeated passes as separate independent observations.
    The sign test is a sensitivity calculation under independent fair signs.
    """
    result = {}
    for name, model in MODELS.items():
        runs = sorted((r for r in info if r["model"] == model and r["objective"] == "pair"),
                      key=lambda r: r["fold"])
        times = np.array([[np.median(r["timing"][rule]["ms"]) for rule in ("Single-1", "Mean-3")]
                          for r in runs])
        if times.shape != (5, 2) or not np.all(np.isfinite(times) & (times > 0)):
            raise ValueError("Expected five pairs of positive fold medians.")
        ratios = times[:, 1] / times[:, 0]
        wins = int((times[:, 1] > times[:, 0]).sum())
        losses = int((times[:, 1] < times[:, 0]).sum())
        n = wins + losses
        small = min(wins, losses)
        p = min(1., 2. * sum(comb(n, j) for j in range(small + 1)) / 2**n)
        result[name] = {
            "median_ms_single1_mean3_by_fold": times.tolist(),
            "fold_ratio_mean3_to_single1": ratios.tolist(),
            "fold_ratio_range": [float(ratios.min()), float(ratios.max())],
            "ratio_of_medians": float(np.median(times[:, 1]) / np.median(times[:, 0])),
            "folds_mean3_slower": wins,
            "non_tied_folds": n,
            "two_sided_sign_p_if_independent": p,
            "bonferroni_p_three_encoders": min(1., p * len(MODELS)),
        }
    return result


def precision_checks(folds, original):
    """Supplement the prespecified test without changing its decision rule."""
    draws = bootstrap(folds, repeats=10000, seed=2026)
    lower = np.quantile(draws, 0.05/9, axis=0, method="linear")
    np.testing.assert_allclose(lower, original["adjusted_lower_pp"], atol=1e-10, rtol=0)
    tail = .05/(2*9)
    lo, hi = np.quantile(draws, [tail, 1-tail], axis=0, method="linear")
    per_fold = np.array(original["fold_gains_pp"])
    gains = np.array(original["gains_pp"])
    # Drop one test fold at a time and average the other four fold scores.
    # No models are selected or refitted. The five original folds are primary.
    omitted = np.stack([differences(weighted(folds[:i] + folds[i+1:]))
                        for i in range(len(folds))])
    contributions = per_fold / len(folds)
    np.testing.assert_allclose(contributions.sum(0), gains, atol=1e-10, rtol=0)
    np.testing.assert_allclose(omitted, (len(folds)*gains - per_fold)/(len(folds)-1),
                               atol=1e-10, rtol=0)
    return {
        "two_sided_nine_tail": tail,
        "two_sided_nine_lower_pp": lo.tolist(),
        "two_sided_nine_upper_pp": hi.tolist(),
        "fold_contribution_pp": contributions.tolist(),
        "gain_omitting_one_test_fold_pp": omitted.tolist(),
        "gain_omitting_one_min_pp": omitted.min(0).tolist(),
        "gain_omitting_one_max_pp": omitted.max(0).tolist(),
    }


def unique_corrections(raw):
    """Locate correct means missed by all three individual argmax decisions.
    Only fold positions and match scores are retained, never tweet texts.
    """
    output = {name: [] for name in MODELS}
    for f, (y, q) in enumerate(raw, start=1):
        pred = q.argmax(-1)
        selected = ((pred[:, :, :3] != y[:, None, None]).all(-1)
                    & (pred[:, :, 3] == y[:, None]))
        for idx, m in zip(*np.nonzero(selected)):
            vals = q[idx, m]
            tied = (vals == vals.max(axis=-1, keepdims=True)).sum(axis=-1) > 1
            output[list(MODELS)[m]].append({
                "fold": f, "test_position_one_based": int(idx)+1,
                "truth": int(y[idx]), "predictions": pred[idx, m].tolist(),
                "has_top_tie": tied.tolist(),
                "probabilities_by_emotion": vals.T.tolist(),
            })
    return output


def diagnostics(root):
    spec, info, folds = load_runs(root)
    original = read_json(root / "summary.json")
    # Recreate all primary comparisons before the exploratory checks.
    rebuilt = analyze(folds)
    rebuilt["resources"] = resources(info)
    rebuilt["revisions"] = {r["model"]: r["revision"] for r in info}
    rebuilt["environment"] = {k: info[0][k] for k in ("hardware", "versions")}
    if rebuilt != original:
        raise ValueError("The recorded summary differs from the reconstructed analysis.")
    audit = read_json(root / "audit.json")
    probabilities, keep = [], []
    for f, (y, _) in enumerate(folds, 1):
        ids = spec["folds"][str(f)]["test"]
        links = audit["folds"][f-1]["test_vs_train"]["links"]
        flagged = {r["test_id"] for r in links if r["jaccard"] >= .50}
        if not flagged.issubset(ids):
            raise ValueError("Misaligned audit links.")
        keep.append(np.array([i not in flagged for i in ids]))
        probabilities.append(np.stack([
            read_json(root / f"{name}-{f}-pair" / "heldout.json")["outputs"]
            for name in MODELS], axis=1))
    return supplementary(folds, info, probabilities, keep, rebuilt)


def supplementary(folds, info, probabilities, keep, original):
    """Common computations for original run folders and the public score archive."""
    scores = weighted(folds)
    filtered, raw, ties, spreads = [], [], [], []
    for (y, pred), q, mask in zip(folds, probabilities, keep, strict=True):
        filtered.append((y[mask], pred[mask]))
        q = np.concatenate([q, q.mean(axis=2, keepdims=True)], axis=2)
        if not np.array_equal(q.argmax(-1), pred[:, :, 1:]):
            raise ValueError("Stored scores did not reproduce the predicted labels.")
        raw.append((y, q))
        ties.append(((q == q.max(-1, keepdims=True)).sum(-1) > 1).sum(0))
        spreads.append(np.median(np.ptp(q, axis=-1), axis=0))
    variants = []
    for order in permutations(range(4)):
        priority = np.array(order)
        p = [(y, priority[q[..., priority].argmax(-1)]) for y, q in raw]
        w = weighted(p)
        variants.append(w[:, 3:4] - w[:, :3])
    variants = np.stack(variants)
    if not np.allclose(variants[0], differences(scores)):
        raise ValueError("Canonical order did not reproduce the primary gains.")
    canonical = np.concatenate([p[:, :, 1] for y, p in folds])
    all_p = np.concatenate([p for y, p in folds])
    truth = np.concatenate([y for y, p in folds])[:, None]
    wrong = canonical != truth
    alternative_correct = (all_p[:, :, 2:4] == truth[:, :, None]).any(-1)
    mean_correct = all_p[:, :, 4] == truth
    if any(np.argmax(r["validation_f1"]) + 1 != r["best_epoch"] for r in info):
        raise ValueError("Checkpoint selection differs from the protocol.")
    ci = baseline_intervals(folds)
    return {
        "corrections_missed_by_all_templates": unique_corrections(raw),
        "supplementary_precision": precision_checks(folds, original),
        "supplementary_timing": timing_checks(info),
        "model_order": list(MODELS), "method_order": list(METHODS),
        "weighted_f1_pct": scores.tolist(),
        "excluded_per_fold": [int(len(y)-len(z)) for (y, _), (z, _) in zip(folds, filtered)],
        "excluded_total": sum(int((~mask).sum()) for mask in keep),
        "excluding_overlaps_gains_pp": differences(weighted(filtered)).tolist(),
        "direct_reference_order": ["Single-1", "Mean-3"],
        "vs_direct_pp": (scores[:, [1, 4]] - scores[:, :1]).tolist(),
        "post_hoc_6_baseline_lower_pp": ci[0].tolist(),
        "post_hoc_6_baseline_upper_pp": ci[1].tolist(),
        "pair_method_order": list(METHODS[1:]),
        "max_ties_by_fold": np.array(ties).tolist(),
        "median_max_minus_min_by_fold": np.array(spreads).tolist(),
        "all_order_D_min_pp": variants.min(0).tolist(),
        "all_order_D_max_pp": variants.max(0).tolist(),
        "all_order_gain_vs_best_range_pp": np.stack([variants.min(2).min(0),
                                                      variants.min(2).max(0)]).tolist(),
        "orders_with_H1_observed": (variants[:, :, 0] >= 1).sum(0).tolist(),
        "orders_with_H2_observed": (variants.min(2) > 0).sum(0).tolist(),
        "single1_errors": wrong.sum(0).tolist(),
        "alternative_correct_among_errors": (wrong & alternative_correct).sum(0).tolist(),
        "mean_only_corrections": (wrong & ~alternative_correct & mean_correct).sum(0).tolist(),
        "train_minutes": sum(r["training_s"] for r in info) / 60,
        "latency_ratio_mean_over_first": [
            c["latency_ms_and_peak_mib"][4][0]/c["latency_ms_and_peak_mib"][1][0]
            for c in original["resources"]]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    print(json.dumps(diagnostics(parser.parse_args().runs), indent=2, allow_nan=False))
