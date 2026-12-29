# Emotion template averaging

**Does asking about an emotion three different ways improve the final prediction?** This repository accompanies *COVID-19 Tweet Emotion Classification Using Emotion-Present K-Template Auxiliary Sentences*.

We evaluated 1,212 tweets in five shared folds. For each encoder we trained a four-class classifier and a binary classifier that matches a tweet to an emotion statement. The binary classifier learned one phrasing. At test time it scored three phrasings for each of sadness, joy, fear and anger. All four pair-based rules used the same checkpoint within each fold.

## Verify the results on a CPU

Use Python 3.10 with NumPy. The verification step works offline after installation. It needs no original tweets, model downloads or GPU.

```sh
git clone https://github.com/Harel-Afriat/emotion-template-averaging.git
cd emotion-template-averaging
python -m pip install -r requirements.txt
python verify.py
python -m unittest discover -s tests -v
```

Use `python verify.py --save reproduced.json` to write all recomputed comparisons to a new file. The program recomputes metrics from the stored model outputs and compares them with the recorded results. It exits with an error on disagreement.

## Results

Mean tweet-level weighted F1 (%) across five folds. Bold indicates the best observed score within each encoder.

| Encoder | Direct-4 | Single-1 | Single-2 | Single-3 | Mean-3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT-base | 67.73 | **74.96** | 74.67 | 74.80 | 74.55 |
| DistilBERT | **69.72** | 68.58 | 65.11 | 64.47 | 67.77 |
| COVID-Twitter-BERT v2 | **65.27** | 51.16 | 52.38 | 47.76 | 52.05 |

**H1** asked whether averaging improves on the training phrasing by at least one weighted F1 point for every encoder. The gains were −0.41, −0.81 and +0.89 points, respectively.

**H2** asked whether averaging beats the strongest individual phrasing for every encoder. The gains over that reference were −0.41, −0.81 and −0.33 points.

Neither hypothesis received support. The positive gain over Single-1 for COVID-Twitter-BERT v2 was sensitive to exact ties. In fold 2, 239 of 243 tweets had a tied maximum under Single-1. All five folds remain in the primary evaluation.

## How the decision works

For the candidate *fear*, the three inputs use these auxiliary sentences.

1. This tweet expresses fear.
2. In this tweet, the author is expressing fear.
3. The emotion expressed in this tweet is fear.

Single-1, Single-2 and Single-3 each select the emotion with the largest match probability under one phrasing. Mean-3 averages the three probabilities **for each emotion** before selecting a label. It can therefore choose an emotion that never came first under any single phrasing. Direct-4 reads only the tweet.

## Reproduce or extend the study

- [Full training instructions](docs/training.md) cover data preparation, split checks, model revisions, evaluation and resuming training.
- [Analysis guide](docs/analysis.md) maps the source files and verification outputs to the paper's tables. It separates the original hypothesis tests from the later checks.
- [Recorded environment](results/protocol.json) lists checkpoint revisions, software versions, class counts and data fingerprints.
- [Source code](src/) includes preparation, model training, decoding, the bootstrap, timing calculations and export utilities.
- [Tests](tests/) include synthetic cases for leakage, score aggregation, ties, metrics and resampling.

## Data and scope

The study used a local spreadsheet export of [S. Kumar's COVID-19 Indian sentiments dataset](https://www.kaggle.com/datasets/surajkum1198/twitterdata). The exact upstream release is unknown. This repository includes derived model scores, aggregate class counts, measurement logs and overlap flags. It excludes tweet text, user handles, source row identifiers, checkpoints and raw data files. To train, obtain a permitted copy of the dataset independently.

The analysis describes the fitted checkpoints and these folds. Fresh training can vary with hardware, precision, software, example order and initialization. The three encoder families were each trained with a single seed.

## Research context

The study builds on [Lin and Moh (2021)](https://doi.org/10.1145/3409334.3452074). We score a single prediction per tweet. Binary pair classification scores in prior work use a different evaluation unit. The [paired resampling procedure](https://aclanthology.org/P18-1128/) is implemented in [analyze.py](src/analyze.py).
