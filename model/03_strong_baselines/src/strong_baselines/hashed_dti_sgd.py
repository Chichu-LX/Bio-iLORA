"""Sparse hashed DTI classifier for large warm-split internal checks."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .pair_memory_lgbm import Running, edge_stats, infer_dti


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def stable_bucket(value: str, n: int) -> str:
    return str(int(hashlib.md5(value.encode("utf-8")).hexdigest(), 16) % n)


def build_stats(paths: list[Path]):
    drug = defaultdict(Running)
    target = defaultdict(Running)
    source_target = defaultdict(Running)
    source = defaultdict(Running)
    n = pos = aff_n = 0
    aff_sum = 0.0
    for path in paths:
        for row in read_jsonl(path):
            aff = float(row.get("affinity_label") or 0.0)
            y = infer_dti(row.get("dti_label"), aff)
            d = str(row.get("drug_id", ""))
            t = str(row.get("target_id", ""))
            s = str(row.get("source", ""))
            n += 1
            pos += y
            if aff > 0:
                aff_n += 1
                aff_sum += aff
            drug[d].add(y, aff)
            target[t].add(y, aff)
            source[s].add(y, aff)
            source_target[(s, t)].add(y, aff)
    return {
        "drug": drug,
        "target": target,
        "source": source,
        "source_target": source_target,
        "global_pos": pos / max(n, 1),
        "global_aff": aff_sum / max(aff_n, 1),
        "n": n,
        "pos": pos,
        "neg": n - pos,
    }


def add_running_features(feats: dict[str, float], prefix: str, run: Running, global_pos: float, global_aff: float) -> None:
    vals = run.feats(global_pos, global_aff)
    names = ["log_n", "log_pos", "log_neg", "pos_rate", "neg_rate", "log_aff_n", "aff_mean", "aff_std", "aff_min", "aff_max", "aff_range"]
    for name, val in zip(names, vals):
        feats[f"{prefix}:{name}"] = float(val)
        if name in {"pos_rate", "aff_mean"}:
            feats[f"{prefix}:{name}:bin={int(float(val) * 20)}"] = 1.0


def row_features(row: dict, stats: dict) -> tuple[dict[str, float], int]:
    aff = float(row.get("affinity_label") or 0.0)
    y = infer_dti(row.get("dti_label"), aff)
    d = str(row.get("drug_id", ""))
    t = str(row.get("target_id", ""))
    s = str(row.get("source", ""))
    at = str(row.get("affinity_type", ""))
    n_ls = int(row.get("drug_small_count") or 0)
    n_ps = int(row.get("protein_small_count") or 0)
    n_lm = int(row.get("drug_macro_count") or 0)
    n_pm = int(row.get("protein_macro_count") or 0)
    small = edge_stats(row.get("small_cross_edges") or [])
    macro = edge_stats(row.get("macro_cross_edges") or [])
    feats: dict[str, float] = {
        "bias": 1.0,
        f"drug={d}": 1.0,
        f"target={t}": 1.0,
        f"source={s}": 1.0,
        f"affinity_type={at}": 1.0,
        f"source_target={s}|{t}": 1.0,
        f"drug_skeleton={d.split('-')[0]}": 1.0,
        f"drug_skeleton_target={d.split('-')[0]}|{t}": 1.0,
        f"drug_hash={stable_bucket(d, 8192)}": 1.0,
        f"target_hash={stable_bucket(t, 8192)}": 1.0,
        f"count_ls={min(n_ls, 32)}": 1.0,
        f"count_ps={min(n_ps, 64)}": 1.0,
        f"count_lm={min(n_lm, 16)}": 1.0,
        f"count_pm={min(n_pm, 16)}": 1.0,
        "n_ls": float(n_ls),
        "n_ps": float(n_ps),
        "n_lm": float(n_lm),
        "n_pm": float(n_pm),
        "small_sum": float(small[1]),
        "small_mean": float(small[2]),
        "small_max": float(small[5]),
        "macro_sum": float(macro[1]),
        "macro_mean": float(macro[2]),
        "macro_max": float(macro[5]),
    }
    for prefix, mapping, key in [
        ("drug_stat", stats["drug"], d),
        ("target_stat", stats["target"], t),
        ("source_stat", stats["source"], s),
        ("source_target_stat", stats["source_target"], (s, t)),
    ]:
        add_running_features(feats, prefix, mapping.get(key, Running()), stats["global_pos"], stats["global_aff"])
    return feats, y


def chunked_features(paths: list[Path], stats: dict, chunk_size: int):
    feats, labels = [], []
    for path in paths:
        for row in read_jsonl(path):
            x, y = row_features(row, stats)
            feats.append(x)
            labels.append(y)
            if len(labels) >= chunk_size:
                yield feats, np.asarray(labels, dtype=np.int8)
                feats, labels = [], []
    if labels:
        yield feats, np.asarray(labels, dtype=np.int8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_hashed_dti_sgd")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--n-features", type=int, default=2**22)
    parser.add_argument("--chunk-size", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    valid_paths = [project / args.valid]
    print(json.dumps({"event": "build_stats"}, ensure_ascii=False), flush=True)
    stats = build_stats(train_paths)
    hasher = FeatureHasher(n_features=args.n_features, input_type="dict", alternate_sign=False)
    clf = SGDClassifier(
        loss="log_loss",
        penalty="elasticnet",
        alpha=2e-7,
        l1_ratio=0.02,
        learning_rate="optimal",
        class_weight=None,
        average=True,
        random_state=20260611,
    )
    classes = np.asarray([0, 1], dtype=np.int8)
    class_weights = {
        0: stats["n"] / max(2.0 * stats["neg"], 1.0),
        1: stats["n"] / max(2.0 * stats["pos"], 1.0),
    }
    rows_seen = 0
    for epoch in range(args.epochs):
        for feats, y in chunked_features(train_paths, stats, args.chunk_size):
            x = hasher.transform(feats)
            sample_weight = np.asarray([class_weights[int(v)] for v in y], dtype=np.float32)
            clf.partial_fit(x, y, classes=classes, sample_weight=sample_weight)
            rows_seen += len(y)
        print(json.dumps({"event": "epoch_done", "epoch": epoch + 1, "rows_seen": rows_seen}, ensure_ascii=False), flush=True)
    ys, ps = [], []
    for feats, y in chunked_features(valid_paths, stats, args.chunk_size):
        x = hasher.transform(feats)
        p = clf.predict_proba(x)[:, 1]
        ys.append(y)
        ps.append(p)
    y_valid = np.concatenate(ys)
    p_valid = np.concatenate(ps)
    metrics = {
        "train_rows_seen": int(rows_seen),
        "valid_rows": int(len(y_valid)),
        "dti": {
            "auroc": float(roc_auc_score(y_valid, p_valid)),
            "auprc": float(average_precision_score(y_valid, p_valid)),
        },
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=p_valid)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
