"""Fast sparse hashed DTI classifier without expensive train-stat prepass."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .pair_memory_lgbm import edge_stats, infer_dti


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def bucket(text: str, n: int) -> str:
    return str(int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % n)


def row_features(row: dict):
    aff = float(row.get("affinity_label") or 0.0)
    y = infer_dti(row.get("dti_label"), aff)
    d = str(row.get("drug_id", ""))
    t = str(row.get("target_id", ""))
    s = str(row.get("source", ""))
    at = str(row.get("affinity_type", ""))
    sk = d.split("-")[0]
    n_ls = int(row.get("drug_small_count") or 0)
    n_ps = int(row.get("protein_small_count") or 0)
    n_lm = int(row.get("drug_macro_count") or 0)
    n_pm = int(row.get("protein_macro_count") or 0)
    small = edge_stats(row.get("small_cross_edges") or [])
    macro = edge_stats(row.get("macro_cross_edges") or [])
    feats = {
        "bias": 1.0,
        f"d={d}": 1.0,
        f"t={t}": 1.0,
        f"s={s}": 1.0,
        f"at={at}": 1.0,
        f"st={s}|{t}": 1.0,
        f"sk={sk}": 1.0,
        f"sk_t={sk}|{t}": 1.0,
        f"dh={bucket(d, 32768)}": 1.0,
        f"th={bucket(t, 32768)}": 1.0,
        f"ct={min(n_ls,32)}|{min(n_ps,64)}|{min(n_lm,16)}|{min(n_pm,16)}": 1.0,
        f"small_bin={int(min(small[1] // 5, 30))}": 1.0,
        f"macro_bin={int(min(macro[1] // 10, 30))}": 1.0,
        "n_ls": float(n_ls) / 32.0,
        "n_ps": float(n_ps) / 64.0,
        "n_lm": float(n_lm) / 16.0,
        "n_pm": float(n_pm) / 16.0,
        "small_sum": float(small[1]) / 100.0,
        "macro_sum": float(macro[1]) / 100.0,
    }
    return feats, y


def chunks(paths: list[Path], chunk_size: int):
    feats, labels = [], []
    for path in paths:
        for row in read_jsonl(path):
            x, y = row_features(row)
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
    parser.add_argument("--output-dir", default="results/step14_hashed_dti_fast")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=150000)
    parser.add_argument("--n-features", type=int, default=2**22)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    valid_paths = [project / args.valid]
    hasher = FeatureHasher(n_features=args.n_features, input_type="dict", alternate_sign=False)
    clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-7, average=True, random_state=20260611)
    classes = np.asarray([0, 1], dtype=np.int8)
    rows = 0
    for epoch in range(args.epochs):
        for feats, y in chunks(train_paths, args.chunk_size):
            x = hasher.transform(feats)
            clf.partial_fit(x, y, classes=classes)
            rows += len(y)
        print(json.dumps({"event": "epoch_done", "epoch": epoch + 1, "rows_seen": rows}, ensure_ascii=False), flush=True)
    ys, ps = [], []
    for feats, y in chunks(valid_paths, args.chunk_size):
        x = hasher.transform(feats)
        ys.append(y)
        ps.append(clf.predict_proba(x)[:, 1])
    y_valid = np.concatenate(ys)
    p_valid = np.concatenate(ps)
    metrics = {
        "train_rows_seen": int(rows),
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
