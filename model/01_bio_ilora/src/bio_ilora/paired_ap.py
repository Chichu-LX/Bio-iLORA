"""Paired AP differences on development folds, resampling exact held-out entities."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def bootstrap(labels, groups, left, right, repetitions=1000, seed=42):
    """Recalculate each seed's AP with the same group weights, then average differences."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    left, right = np.asarray(left), np.asarray(right)
    if labels.ndim != 1 or groups.shape != labels.shape or set(labels) != {0, 1}:
        raise ValueError("need aligned groups and two classes")
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != len(labels) or not len(left):
        raise ValueError("need paired seed by sample scores")
    _, index = np.unique(groups, return_inverse=True)
    n = int(index.max()) + 1
    rng = np.random.default_rng(seed)

    def differences(weights):
        return [float(average_precision_score(labels, a, sample_weight=weights)
                      - average_precision_score(labels, b, sample_weight=weights))
                for a, b in zip(left, right)]

    observed = differences(None)
    draws = []
    for _ in range(repetitions):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        weights = counts[index]
        if len(set(labels[weights > 0])) < 2:
            continue
        draws.append(np.mean(differences(weights)))
    return dict(n_groups=n, n_examples=len(labels), seed_deltas=observed,
                mean=float(np.mean(observed)), valid_draws=len(draws),
                skipped=repetitions - len(draws),
                percentile_95=np.quantile(draws, [0.025, 0.975]).tolist() if draws else None)


def compare(folder, repetitions, seed):
    protocol = json.loads((folder / "protocol.json").read_text())
    settings = protocol["settings"]
    result = {"resampling_seed": seed, "training_seeds": settings["seeds"]}
    for split, key in [("cold-drug", "canonical_drug"), ("cold-protein", "canonical_protein")]:
        groups, ids, labels = [], [], []
        h = hashlib.sha256()
        with gzip.open(Path(settings["splits"]) / split / "valid.jsonl.gz", "rb") as src:
            for line in src:
                h.update(line)
                row = json.loads(line)
                ids.append(row["unified_pair_id"])
                groups.append(row[key])
                labels.append(row["dti_label"] if row["dti_weight"] else -1)
        if h.hexdigest() != protocol["split_manifests"][split]["folds"]["valid"]["uncompressed_sha256"]:
            raise ValueError("validation data changed after training")
        labels = np.asarray(labels)
        known = labels >= 0
        scores = {"D": [], "E": []}
        for training_seed in settings["seeds"]:
            for arm in scores:
                path = folder / split / str(training_seed) / arm / "valid.npz"
                with np.load(path) as pred:
                    if not (np.array_equal(pred["unified_pair_id"], ids)
                            and np.array_equal(pred["dti_label"], labels)
                            and np.array_equal(pred["dti_weight"], known)):
                        raise ValueError(f"inconsistent predictions: {path}")
                    scores[arm].append(pred["dti_probability"][known])
        result[split] = bootstrap(labels[known], np.asarray(groups)[known], scores["E"],
                                  scores["D"], repetitions, seed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("use a positive repetition count")
    summary = compare(args.folder, args.repetitions, args.seed)
    (args.folder / "paired_intervals.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
