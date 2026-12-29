"""Fine-tune one fold and objective per invocation. Use a single device."""
import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np

from study import (EMOTIONS, FOLDS, METHODS, MODELS, TEMPLATES, check_manifest,
                   decode, digest, read_json, read_source, write_json)


def encode(tokenizer, rows, ids, mode):
    """Modes: direct, train (or Single-1), all, Single-2, Single-3."""
    aux = [[tokenizer.encode(t.format(e), add_special_tokens=False) for e in EMOTIONS]
           for t in TEMPLATES]
    budget = 128 - 3 - max(len(seq) for group in aux for seq in group)
    if budget <= 0:
        raise ValueError("Auxiliary sentence exceeds token budget.")
    indices = {"direct": (), "train": (0,), "all": (0, 1, 2),
               "Single-1": (0,), "Single-2": (1,), "Single-3": (2,)}[mode]
    seqs, targets = [], []
    for row_id in ids:
        text, gold = rows[row_id]
        prefix = tokenizer.encode(text, add_special_tokens=False)[:budget]
        if not indices:
            seqs.append((prefix, None))
            targets.append(gold)
        for k in indices:
            for e, sentence in enumerate(aux[k]):
                seqs.append((prefix, sentence))
                targets.append(int(e == gold))
    arrays = {"input_ids": [], "attention_mask": []}
    if "token_type_ids" in tokenizer.model_input_names:
        arrays["token_type_ids"] = []
    for prefix, second in seqs:
        tokens = tokenizer.build_inputs_with_special_tokens(prefix, second)
        pad = 128 - len(tokens)
        if pad < 0:
            raise ValueError("Unexpected tokenizer special tokens.")
        arrays["input_ids"].append(tokens + [tokenizer.pad_token_id] * pad)
        arrays["attention_mask"].append([1] * len(tokens) + [0] * pad)
        if "token_type_ids" in arrays:
            types = tokenizer.create_token_type_ids_from_sequences(prefix, second)
            arrays["token_type_ids"].append(types + [0] * pad)
    return arrays, targets


def training_groups(order):
    """Each optimizer step covers 16 inputs, including any shorter final step."""
    for i in range(0, len(order), 16):
        yield order[i:i + 16]


def run(args):
    import psutil
    import torch
    from sklearn.metrics import f1_score
    from transformers import (AutoConfig, AutoModelForSequenceClassification,
                              AutoTokenizer, get_linear_schedule_with_warmup)

    manifest_path = args.output / "manifest.json"
    manifest = read_json(manifest_path)
    labels = check_manifest(manifest)
    if (manifest["sha256"] != digest(args.csv)
            or manifest["emotions"] != list(EMOTIONS) or manifest["templates"] != list(TEMPLATES)):
        raise ValueError("Dataset or rules have changed since preparation.")
    rows, _ = read_source(args.csv)
    if any(rows[i][1] != y for i, y in labels.items()):
        raise ValueError("Label mismatch with frozen sample.")
    if len({rows[i][0].casefold() for i in labels}) != len(labels):
        raise ValueError("Duplicate normalized tweet in the sample.")
    split = manifest["folds"][str(args.fold)]
    direct = args.objective == "direct"
    out = args.output / f"{args.model}-{args.fold}-{args.objective}"
    if (out / "heldout.json").exists():
        raise FileExistsError(f"Run already complete: {out}")
    out.mkdir(exist_ok=True)

    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. For a CPU run explicitly use --device cpu.")
    if gpu:
        torch.cuda.set_device(device.index or 0)
    amp = gpu and not args.fp32
    precision = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and precision == torch.float16)

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    checkpoint = MODELS[args.model]
    config = AutoConfig.from_pretrained(checkpoint, revision=args.revision)
    rev = getattr(config, "_commit_hash", None) or args.revision
    if not rev or len(rev) != 40:
        raise ValueError("Supply the full model commit ID as --revision.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=rev, use_fast=False)
    config.num_labels = 4 if direct else 2
    for key in ("hidden_dropout_prob", "attention_probs_dropout_prob", "classifier_dropout",
                "dropout", "attention_dropout", "seq_classif_dropout"):
        if hasattr(config, key):
            setattr(config, key, 0.1)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, config=config, revision=rev).to(device)
    # Only save trainable model parameters and buffers for the best epoch.
    def dataset(role, mode):
        data, target = encode(tokenizer, rows, split[role], mode)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in data.items()}, torch.tensor(target)

    def batch(data, ix):
        return {name: values[ix].to(device) for name, values in data.items()}

    @torch.inference_mode()
    def infer(data, method, raw=False, warmup=False):
        model.eval()
        size = len(data["input_ids"])
        starts = list(range(0, size, 8))
        if warmup:
            starts = [starts[i % len(starts)] for i in range(10)]
        chunks = []
        with torch.autocast(device_type=device.type, enabled=amp, dtype=precision):
            for i in starts:
                logits = model(**batch(data, slice(i, i + 8))).logits.float()
                chunks.append(logits if direct else logits.softmax(-1)[:, 1])
        if warmup:
            return None
        values = torch.cat(chunks).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite model output.")
        if direct:
            return values.argmax(1)
        if method == "Mean-3":
            q = values.reshape(-1, 3, 4)
            return q if raw else q.astype(np.float64).mean(1).argmax(1)
        return values.reshape(-1, 4).argmax(1)

    validation_rule = "Direct-4" if direct else "Single-1"
    train, y = dataset("train", "direct" if direct else "train")
    valid, _ = dataset("validation", "direct" if direct else "Single-1")
    truth = [labels[i] for i in split["validation"]]
    groups = {0.0: [], 0.01: []}
    for name, weight in model.named_parameters():
        no_decay = name.endswith(".bias") or "layernorm" in name.lower().replace("_", "")
        groups[0.0 if no_decay else 0.01].append(weight)
    optimizer = torch.optim.AdamW(
        [{"params": v, "weight_decay": k} for k, v in groups.items()],
        lr=2e-5, betas=(0.9, 0.999), eps=1e-8)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, 5 * math.ceil(len(y) / 16))
    best, best_epoch, scores = -1.0, 0, []
    shuffle = torch.Generator().manual_seed(42)
    sync()
    start = time.perf_counter()
    for epoch in range(1, 6):
        model.train()
        for step in training_groups(torch.randperm(len(y), generator=shuffle)):
            optimizer.zero_grad(set_to_none=True)
            for ix in step.split(8):
                with torch.autocast(device_type=device.type, enabled=amp, dtype=precision):
                    loss = model(**batch(train, ix), labels=y[ix].to(device)).loss
                scaler.scale(loss * (len(ix) / len(step))).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                schedule.step()
        predicted = infer(valid, validation_rule)
        score = float(f1_score(truth, predicted, labels=range(4), average="weighted", zero_division=0))
        scores.append(score)
        print(f"Epoch {epoch} validation weighted F1 {score:.6f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / "best.pt")
        elif epoch - best_epoch >= 2:
            break
    sync()
    training_s = time.perf_counter() - start
    optimizer.zero_grad(set_to_none=True)
    del optimizer, schedule, loss
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location="cpu"))
    ids = split["test"]
    test, _ = dataset("test", "direct" if direct else "all")
    outputs = infer(test, "Direct-4" if direct else "Mean-3", raw=True)
    predicted = outputs[:, None] if direct else decode(outputs)
    timing = {}
    for j, method in enumerate(METHODS[:1] if direct else METHODS[1:]):
        mode = {"Direct-4": "direct", "Mean-3": "all"}.get(method, method)
        data, _ = dataset("test", mode)
        infer(data, method, warmup=True)
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        passes = []
        for _ in range(5):
            sync()
            tick = time.perf_counter()
            seen = infer(data, method)
            sync()
            passes.append((time.perf_counter() - tick) * 1000 / len(ids))
            if not np.array_equal(seen, predicted[:, j]):
                raise ValueError("Timed and cached labels differ. Check precision and determinism.")
        timing[method] = {"ms": passes, "median": statistics.median(passes),
                          "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20 if gpu else None}
    hardware = {"gpu": torch.cuda.get_device_name(device) if gpu else None,
                "gpu_bytes": torch.cuda.get_device_properties(device).total_memory if gpu else None,
                "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
                "ram_bytes": psutil.virtual_memory().total, "cuda": torch.version.cuda,
                "precision": str(precision) if amp else "float32"}
    versions = {k: version(k) for k in ("numpy", "torch", "transformers", "scikit-learn")}
    versions["python"] = platform.python_version()
    write_json(out / "heldout.json", {
        "manifest": digest(manifest_path), "model": checkpoint, "revision": rev,
        "fold": args.fold, "objective": args.objective, "ids": ids,
        "outputs": outputs.tolist(), "training_s": training_s, "validation_f1": scores,
        "best_epoch": best_epoch, "hardware": hardware, "versions": versions, "timing": timing,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("model", choices=MODELS)
    p.add_argument("fold", type=int, choices=FOLDS)
    p.add_argument("objective", choices=["direct", "pair"])
    p.add_argument("--revision", help="Optional full Hugging Face commit ID.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fp32", action="store_true", help="Disable mixed precision for the whole study.")
    run(p.parse_args())
