"""Run unfinished folds in separate processes, then analyze the complete study."""
import argparse
from pathlib import Path
import subprocess
import sys

from analyze import main as analyze
from study import FOLDS, MODELS, check_manifest, digest, read_json


def pending(root, model):
    revision = None
    jobs = []
    manifest_hash = digest(root / "manifest.json")
    for f in FOLDS:
        for obj in ("direct", "pair"):
            result = root / f"{model}-{f}-{obj}" / "heldout.json"
            if result.exists():
                data = read_json(result)
                if data["manifest"] != manifest_hash or data["model"] != MODELS[model]:
                    raise ValueError(f"Existing run has incompatible inputs: {result}")
                if revision is not None and revision != data["revision"]:
                    raise ValueError(f"Mixed revisions for {model}")
                revision = data["revision"]
            else:
                jobs.append((f, obj))
    return revision, jobs


def run_all(args):
    spec = read_json(args.output / "manifest.json")
    check_manifest(spec)
    if spec["sha256"] != digest(args.csv):
        raise ValueError("Input file differs from the frozen sample.")
    pins = read_json(Path(__file__).resolve().parents[1] / "results" / "protocol.json")["revisions"]
    for model in MODELS:
        revision, jobs = pending(args.output, model)
        expected = pins[MODELS[model]]
        if revision is not None and revision != expected:
            raise ValueError(f"Existing {model} run differs from the pinned paper revision.")
        revision = expected
        for fold, obj in jobs:
            print(f"Starting {model}, fold {fold}, {obj}", flush=True)
            cmd = [sys.executable, str(Path(__file__).with_name("train.py")), str(args.csv),
                   str(args.output), model, str(fold), obj, "--device", args.device]
            if revision:
                cmd.extend(["--revision", revision])
            if args.fp32:
                cmd.append("--fp32")
            subprocess.run(cmd, check=True)
            output = args.output / f"{model}-{fold}-{obj}" / "heldout.json"
            revision = read_json(output)["revision"]
    analyze(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fp32", action="store_true")
    run_all(p.parse_args())
