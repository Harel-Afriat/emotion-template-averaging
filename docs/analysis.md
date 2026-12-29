# Verification guide

Run `python verify.py --save reproduced.json` once from the root. The output has two sections, `primary` and `diagnostics`. The program computes them from the numerical archive before loading the recorded answers. It checks every result field using exact agreement for categories and a tolerance of 1e-10 for floating point values.

## Inputs

- [protocol.json](../results/protocol.json) defines the model, method and emotion order. Class order is sadness, joy, fear, anger. Each row of class counts describes one fold.
- [scores.npz](../results/scores.npz) contains three NumPy arrays for each of five folds. For fold f, `direct_f` has shape (tweets, 3 encoders), `pair_f` has shape (tweets, 3 encoders, 3 phrasings, 4 emotions), and `overlap_f` is a Boolean flag per tweet. Load with `allow_pickle=False`. The arrays contain predicted labels, binary match probabilities and training-text overlap flags, respectively.
- Examples are grouped by true class within each fold. The verifier reconstructs the reference labels from class counts. The stable within-class order preserves the paired bootstrap draws. Array positions differ from the original mixed-class test order.
- [measurements.json](../results/measurements.json) contains validation histories, best epochs, training seconds and five timing passes per rule for each fitted classifier.
- [expected.json](../results/expected.json) is the numerical reference used only to check the recomputed results. It contains no model weights.

## How to read the paper's tables

| Table | Quantity | Code or output |
| --- | --- | --- |
| 1 | Constructed example | `tests/test_study.py`, hospital example |
| 2 | Optimization settings | `src/train.py` |
| 3 | Accuracy, macro-F1 and weighted F1 | `primary.mean` and `primary.sample_sd`, multiplied by 100 |
| 4 | Mean-3 gains and uncertainty | `primary.gains_pp`, `primary.adjusted_lower_pp`, `diagnostics.supplementary_precision` |
| 5 | Individual fold gains | `primary.fold_gains_pp` |
| 6 | Changed predictions | `primary.changes` and `primary.change_columns` |
| 7 | CT-BERT v2 variation and ties | `primary.fold_scores` and `diagnostics.max_ties_by_fold` |
| 8 | Comparisons with Direct-4 | `diagnostics.vs_direct_pp` and `post_hoc_6_baseline_*` |
| 9 | A case where averaging alone recovered joy | `diagnostics.corrections_missed_by_all_templates.distil` |
| 10 | Training time, memory and inference cost | `primary.resources` and `diagnostics.supplementary_timing` |

## Statistical interpretation

The unit of evaluation is a held-out tweet. Each tweet occurs once in the test partitions. The five fold scores receive equal weight. The suffix `_pp` marks percentage points. Confusion matrices use actual classes as rows and predicted classes as columns.

The prespecified bootstrap uses 10,000 draws from NumPy seed 2026. Within each fold and true class, the same sampled indices apply to every model and decision rule. Each one-sided lower bound uses the 0.05/9 quantile. H1 requires the lower bound against Single-1 to exceed one point. H2 requires every bound against the single templates to exceed zero. Each hypothesis must hold for all encoders. These tests condition on the saved weights.

The two-sided intervals were added after observing the results. Each tail uses 0.05/18 for the nine template contrasts and 0.05/12 for the separate six direct-baseline contrasts. Further checks vary the tie order, omit one test fold at a time and exclude tweets with at least 0.50 Jaccard similarity to a training tweet in word trigrams. Rebuilding the overlap flags themselves requires the source data.

The timing comparison uses one median for each rule in each fold. A two-sided sign test uses five pairs per encoder and applies a three-encoder Bonferroni adjustment. The fixed measurement order and shared GPU limit interpretation. Verification reanalyzes timing logs. It does not benchmark the reader's computer.
