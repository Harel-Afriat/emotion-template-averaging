# From an authorized CSV to a fresh run

The [offline verifier](../README.md#verify-the-results-on-a-cpu) is the shortest route to the published comparisons. The instructions here fit new models. Run all commands from the repository root.

## 1. Prepare the source

Obtain the [Kaggle dataset](https://www.kaggle.com/datasets/surajkum1198/twitterdata) under the source's applicable terms. Save a UTF-8 CSV with a header and fields named `sentiment` and `text`. Extra columns are ignored. Preserve row order, quoting and Unicode. Each CSV record counts once, even if it spans physical lines. The study used the *Sentiment data* sheet of a local spreadsheet. Its export included an extra source identifier.

Record the version of your own input. The reference copy contained 3,090 records, including 795 sad, 727 joy, 801 fear and 767 anger. Cleaning left 3,044 records. A match on these totals alone cannot confirm sample identity.

## 2. Freeze partitions before generating pairs

For closest agreement, use a separate preparation environment with Python 3.9.13, NumPy 1.24.3 and scikit-learn 1.1.3. The frozen manifest can then be used by the Python 3.10 training environment. The output directory must be empty on the first command that writes to it.

```sh
python -m pip install -r requirements-preparation.txt
python src/study.py data/tweets.csv runs --dataset-version "local export, specify your release here"
python src/audit.py data/tweets.csv runs
```

[study.py](../src/study.py) normalizes labels, URLs, mentions and whitespace. It removes duplicate texts and discards conflicting groups. It samples 303 per class without replacement with seed 42, creates five shuffled stratified outer folds and draws 10% of the remaining tweets for validation with seed 42 plus the fold number. The audit measures exact overlap and word-trigram overlap and checks one positive target per group of four pairs.

Switch to the Python 3.10 environment. Check the selected labels, one-based record positions and partition order against the paper. This command also verifies the archived predictions.

```sh
python -m pip install -r requirements.txt
python verify.py --manifest runs/manifest.json
```

The protocol stores SHA-256 digests of the input bytes and canonical partition data. If the positions or labels differ, the verifier stops. A different CSV digest can reflect serialization or text changes. Inspect those changes before claiming replication. For a new corpus or split, report it as a separate experiment. The training script validates your CSV against your own frozen manifest.

## 3. Train the models

The recorded environment used Python 3.10.22, PyTorch 2.11.0+cu128, Transformers 4.57.1, scikit-learn 1.7.2 and NumPy 2.2.6. Use a compatible PyTorch build for your device. The original GPU was an NVIDIA GeForce RTX 3090 with bfloat16 mixed precision. The version of psutil, used for host memory reporting, was not recorded.

```sh
python -m pip install -r requirements-training.txt
python src/run_all.py data/tweets.csv runs
```

The runner pins the [recorded Hugging Face revisions](../results/protocol.json). A first run needs model access or an existing local cache. It launches 30 jobs, covering three encoders, five folds and two objectives. Allow space for 30 best checkpoints plus the model cache. A completed job is identified by its held-out output file. Rerunning the command resumes missing jobs. Use a new directory for a different precision, model or protocol. Pass `--device cpu` for CPU execution or `--fp32` to disable mixed precision. Hardware and precision changes affect comparability.

Training uses seed 42, 128 tokens, eight sequences per microbatch, two gradient accumulation steps, AdamW at 2e-5, linear decay and a five-epoch cap. After two epochs without improvement, training stops. The earliest best validation weighted F1 selects the checkpoint. The pair objective uses only template 1 for both training and validation. The three other pair rules share that checkpoint.

## 4. Inspect your run

The runner calls the primary analyzer automatically. To regenerate your local summary or compute the extra checks, use the commands below in the same environment. The audit from step 2 is required by the diagnostics.

```sh
python src/analyze.py runs
python src/diagnostics.py runs
```

The analyzer writes `summary.json` and a starting set of LaTeX tables in `measured.tex`. The latter covers the primary analysis, while the paper adds the supplementary checks. To export the numerical inputs for a fresh study to an empty destination, use `python src/export_scores.py runs exports/new-study`. Review the contents before sharing. The supplied verifier expects the original sample size and compares against the study's recorded outputs.
