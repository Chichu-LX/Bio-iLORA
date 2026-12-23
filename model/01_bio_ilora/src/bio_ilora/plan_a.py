"""Run paired, fixed-budget DTI development comparisons. Never evaluate the test fold."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from . import evaluate_step7, train_step7
from .edge_routing import VARIANT
from .dataset import CommunityFeatureProvider, FrozenFeatureProvider

ARMS = {
    "A": "none", "B": "static", "C": "stats", "D": "marginal",
    "E": "paired", "F": "swap", "G": "paired", "H": "marginal",
}
SPLITS = ("cold-drug", "cold-protein")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preflight(args):
    """Check all training and development IDs, even when limiting training steps."""
    features = CommunityFeatureProvider(args.summary, 10, strict=True)
    prefix = FrozenFeatureProvider(args.drug, args.target, allow_hash_fallback=False)
    audits = {}
    for split in SPLITS:
        path = args.splits / split
        manifest = json.loads((path / "manifest.json").read_text())
        overlaps = manifest["overlap_groups"]
        if manifest["mode"] != split or overlaps["pair"] or overlaps[split.split("-")[1]]:
            raise ValueError(f"inconsistent split or leakage in {split}")
        if manifest["policy"] != "canonical-isomeric-exact-v1":
            raise ValueError("unsupported split manifest")
        audits[split] = manifest
        for part in ("train", "valid"):
            h = hashlib.sha256()
            labels = set()
            with gzip.open(path / f"{part}.jsonl.gz", "rb") as src:
                for line in src:
                    h.update(line)
                    row = json.loads(line)
                    if row["dti_weight"]:
                        labels.add(row["dti_label"])
                    for kind, key, lookup in [("drug", row["drug_id"], prefix.drug),
                                              ("protein", row["target_id"], prefix.target)]:
                        if key not in lookup.ids:
                            raise ValueError(f"missing {kind} embedding: {key}")
                        summary = features.features.get((kind, key), {})
                        for scale in ("small", "macro"):
                            n = row[f"{kind}_{scale}_count"]
                            if n <= 0 or len(summary.get(scale, [])) != n:
                                raise ValueError(f"invalid {scale} coverage: {key}")
            if h.hexdigest() != manifest["folds"][part]["uncompressed_sha256"]:
                raise ValueError(f"modified {split}/{part}")
            if labels != {0, 1}:
                raise ValueError(f"need both classes in {split}/{part}")
    if any(audits[SPLITS[0]][key] != audits[SPLITS[1]][key] for key in ("inputs", "seed")):
        raise ValueError("inconsistent supervision pools")
    return audits


def summarize(predictions, valid):
    """AP stratified by source and canonical protein, excluding single-class groups."""
    sources, targets = defaultdict(list), defaultdict(list)
    with np.load(predictions) as data, gzip.open(valid, "rt") as src:
        ids, labels, scores = data["unified_pair_id"], data["dti_label"], data["dti_probability"]
        n = 0
        for n, line in enumerate(src, 1):
            row = json.loads(line)
            if row["unified_pair_id"] != ids[n - 1]:
                raise ValueError("prediction order drift")
            if row["dti_weight"]:
                sources[row["source"]].append(n - 1)
                targets[row["canonical_protein"]].append(n - 1)
        if n != len(ids):
            raise ValueError("prediction length drift")

    def group(indices):
        ys = labels[indices].tolist()
        ap = evaluate_step7.auprc(ys, scores[indices].tolist()) if len(set(ys)) == 2 else None
        return {"n": len(ys), "positive": sum(ys), "ap": ap}

    aps = [group(idx)["ap"] for idx in targets.values()]
    valid_aps = [ap for ap in aps if ap is not None]
    return {"by_source": {key: group(idx) for key, idx in sources.items()},
            "target_macro_ap": float(np.mean(valid_aps)) if valid_aps else None,
            "eligible_targets": len(valid_aps), "single_class_targets": len(aps) - len(valid_aps)}


def run(args):
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    audits = preflight(args)
    args.output.mkdir(parents=True)
    version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             text=True, capture_output=True).stdout.strip()
    record = dict(settings=vars(args), split_manifests=audits, git=version,
                  assets={str(p): checksum(p) for p in (args.summary, args.drug, args.target)})
    (args.output / "protocol.json").write_text(json.dumps(record, indent=2, default=str))
    common = ["--device", args.device, "--batch-size", str(args.batch_size),
              "--community-summary-path", str(args.summary), "--community-feature-dim", "10",
              "--drug-embedding-npz", str(args.drug), "--target-embedding-npz", str(args.target)]
    comparisons = []
    for split in SPLITS:
        folder = args.splits / split
        valid = folder / "valid.jsonl.gz"
        for seed in args.seeds:
            scores = {}
            for arm in args.arms:
                out = args.output / split / str(seed) / arm
                train = [*common, "--mode", "train-real", "--model-variant", VARIANT,
                         "--route-mode", ARMS[arm], "--data-paths", str(folder / "train.jsonl.gz"),
                         "--output-dir", str(out), "--repeat-data", "--max-steps", str(args.steps),
                         "--seed", str(seed), "--lambda-dti", "1", "--lambda-dta", "0",
                         "--d-model", str(args.width), "--layers", str(args.layers)]
                if args.standardize_endpoints and arm in "DEFGH":
                    train.append("--standardize-endpoints")
                if arm in "GH":
                    train.append("--disable-observed-attention")
                train_step7.main(train)
                pred, metrics = out / "valid.npz", out / "valid.json"
                evaluate_step7.main([*common, "--checkpoint", str(out / "latest_model.pt"),
                                     "--data-paths", str(valid), "--max-samples", "0",
                                     "--output", str(metrics), "--predictions-output", str(pred)])
                result = json.loads(metrics.read_text())
                result.update(summarize(pred, valid))
                metrics.write_text(json.dumps(result, indent=2))
                scores[arm] = result["dti"]["auprc"]
            row = {"split": split, "seed": seed, "ap": scores,
                   "E-D": scores["E"] - scores["D"], "E-C": scores["E"] - scores["C"]}
            if "F" in scores:
                row["E-F"] = scores["E"] - scores["F"]
            if "H" in scores:
                row["interaction"] = row["E-D"] - (scores["G"] - scores["H"])
            comparisons.append(row)
            (args.output / "paired_valid.json").write_text(json.dumps(comparisons, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("splits", "summary", "drug", "target", "output"):
        parser.add_argument("--" + field, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--arms", choices=["ABCDE", "ABCDEFGH"], default="ABCDE")
    parser.add_argument("--standardize-endpoints", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.layers < 2 or args.steps < 1 or args.width <= 0 or args.width % 8 or args.batch_size < 1:
        parser.error("use at least two layers, positive steps and batch size, and width divisible by eight")
    if min(args.seeds) <= 0:
        parser.error("use positive seeds")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("training seeds must be distinct")
    run(args)


if __name__ == "__main__":
    main()
