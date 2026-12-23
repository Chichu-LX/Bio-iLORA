"""Top-k target-conditioned Morgan/Tanimoto calibrated DTI baseline."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .pair_memory_lgbm import infer_dti
from .target_morgan_knn_dti import load_drug_fps_from_jsonl, tanimoto


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def split_bucket(drug: str, target: str) -> int:
    return stable_hash(drug + "|" + target) % 10


def collect_rows(path: Path, max_rows: int):
    rows = []
    drug_ids = set()
    for n, row in enumerate(read_jsonl(path), 1):
        if max_rows and n > max_rows:
            break
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        s = str(row.get("source", ""))
        rows.append((d, t, s, y))
        drug_ids.add(d)
    return rows, drug_ids


def collect_valid(path: Path):
    rows = []
    drug_ids = set()
    for row in read_jsonl(path):
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        s = str(row.get("source", ""))
        rows.append((d, t, s, y))
        drug_ids.add(d)
    return rows, drug_ids


def build_refs(rows, fps: dict[str, int], max_per_class: int):
    by_target: dict[str, dict[int, set[str]]] = defaultdict(lambda: {0: set(), 1: set()})
    target_counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    source_target_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    drug_counts: dict[str, Counter] = defaultdict(Counter)
    skeleton_counts: dict[str, Counter] = defaultdict(Counter)
    for d, t, s, y in rows:
        by_target[t][y].add(d)
        target_counts[t][y] += 1
        source_counts[s][y] += 1
        source_target_counts[(s, t)][y] += 1
        drug_counts[d][y] += 1
        skeleton_counts[d.split("-")[0]][y] += 1
    refs = {}
    for target, labels in by_target.items():
        pos_ids = sorted(labels[1], key=stable_hash)[:max_per_class]
        neg_ids = sorted(labels[0], key=stable_hash)[:max_per_class]
        refs[target] = (
            [fps[d] for d in pos_ids if fps.get(d)],
            [fps[d] for d in neg_ids if fps.get(d)],
            target_counts[target],
        )
    total_pos = sum(c[1] for c in target_counts.values())
    total = sum(sum(c.values()) for c in target_counts.values())
    global_prior = total_pos / max(total, 1)
    stats = {
        "source": source_counts,
        "source_target": source_target_counts,
        "drug": drug_counts,
        "skeleton": skeleton_counts,
        "target": target_counts,
    }
    return refs, stats, global_prior


def prior(counter: Counter, default: float) -> float:
    total = counter[0] + counter[1]
    return counter[1] / total if total else default


def topk_summary(fp: int, refs: list[int], ks: tuple[int, ...] = (1, 3, 5, 10, 25)):
    if not fp or not refs:
        return [0.0] * (len(ks) * 2 + 4)
    sims = [tanimoto(fp, ref) for ref in refs]
    sims.sort(reverse=True)
    out = []
    for k in ks:
        vals = sims[: min(k, len(sims))]
        out.append(vals[0] if vals else 0.0)
        out.append(float(np.mean(vals)) if vals else 0.0)
    arr = np.asarray(sims, dtype=np.float32)
    out.extend(
        [
            float((arr >= 0.9).sum()),
            float((arr >= 0.8).sum()),
            float((arr >= 0.7).sum()),
            float((arr >= 0.6).sum()),
        ]
    )
    return out


def stat_features(counter: Counter, default: float):
    pos = float(counter[1])
    neg = float(counter[0])
    total = pos + neg
    return [math.log1p(total), math.log1p(pos), math.log1p(neg), pos / total if total else default]


def row_feature(row, refs, stats, fps, global_prior: float):
    d, t, s, y = row
    fp = fps.get(d, 0)
    pos_refs, neg_refs, tc = refs.get(t, ([], [], Counter()))
    pos = topk_summary(fp, pos_refs)
    neg = topk_summary(fp, neg_refs)
    x = []
    x.extend(pos)
    x.extend(neg)
    x.extend([a - b for a, b in zip(pos, neg)])
    x.extend(
        [
            float(len(pos_refs)),
            float(len(neg_refs)),
            prior(tc, global_prior),
            float(fp.bit_count()) / 128.0 if fp else 0.0,
            float(stable_hash(s) % 64) / 63.0,
        ]
    )
    for name, key in [
        ("source", s),
        ("source_target", (s, t)),
        ("drug", d),
        ("skeleton", d.split("-")[0]),
        ("target", t),
    ]:
        x.extend(stat_features(stats[name].get(key, Counter()), global_prior))
    return x, y


def featurize(rows, refs, stats, fps, global_prior):
    xs, ys = [], []
    for i, row in enumerate(rows, 1):
        x, y = row_feature(row, refs, stats, fps, global_prior)
        xs.append(x)
        ys.append(y)
        if i % 50000 == 0:
            print(json.dumps({"event": "featurized", "rows": i}, ensure_ascii=False), flush=True)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8)


def metric_block(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--output-dir", default="results/step14_target_morgan_topk_calibrated")
    parser.add_argument("--max-train-rows", type=int, default=1200000)
    parser.add_argument("--max-per-class", type=int, default=3000)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"event": "collect"}, ensure_ascii=False), flush=True)
    train_rows, train_drugs = collect_rows(project / args.train, args.max_train_rows)
    valid_rows, valid_drugs = collect_valid(project / args.valid)
    print(json.dumps({"event": "load_fps", "drug_ids": len(train_drugs | valid_drugs)}, ensure_ascii=False), flush=True)
    fps = load_drug_fps_from_jsonl(project / args.entity_jsonl, train_drugs | valid_drugs)

    ref_rows = [r for r in train_rows if split_bucket(r[0], r[1]) < 8]
    calib_rows = [r for r in train_rows if split_bucket(r[0], r[1]) >= 8]
    print(json.dumps({"event": "build_refs", "ref_rows": len(ref_rows), "calib_rows": len(calib_rows)}, ensure_ascii=False), flush=True)
    refs, stats, prior0 = build_refs(ref_rows, fps, args.max_per_class)
    print(json.dumps({"event": "featurize_calib"}, ensure_ascii=False), flush=True)
    x_calib, y_calib = featurize(calib_rows, refs, stats, fps, prior0)
    clf = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.035,
        num_leaves=63,
        min_child_samples=35,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        objective="binary",
        n_jobs=12,
        random_state=20260612,
    )
    print(json.dumps({"event": "fit"}, ensure_ascii=False), flush=True)
    clf.fit(x_calib, y_calib, eval_set=[(x_calib, y_calib)], eval_metric=["auc", "average_precision"], callbacks=[lgb.log_evaluation(50)])

    print(json.dumps({"event": "build_full_refs"}, ensure_ascii=False), flush=True)
    full_refs, full_stats, full_prior = build_refs(train_rows, fps, args.max_per_class)
    print(json.dumps({"event": "featurize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid = featurize(valid_rows, full_refs, full_stats, fps, full_prior)
    pred = clf.predict_proba(x_valid)[:, 1]
    metrics = {
        "train_rows": len(train_rows),
        "calib_rows": len(calib_rows),
        "valid_rows": len(valid_rows),
        "drug_fps_loaded": len(fps),
        "max_per_class": args.max_per_class,
        "dti": metric_block(y_valid, pred),
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
