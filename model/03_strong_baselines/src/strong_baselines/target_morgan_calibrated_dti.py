"""Calibrated target-conditioned Morgan/Tanimoto DTI baseline."""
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
from .target_morgan_knn_dti import bits_to_int, load_drug_fps_from_jsonl, max_sim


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
    n = 0
    for row in read_jsonl(path):
        if max_rows and n >= max_rows:
            break
        n += 1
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
    counts: dict[str, Counter] = defaultdict(Counter)
    source_counts: dict[str, Counter] = defaultdict(Counter)
    for d, t, s, y in rows:
        by_target[t][y].add(d)
        counts[t][y] += 1
        source_counts[s][y] += 1
    refs = {}
    for target, labels in by_target.items():
        pos_ids = sorted(labels[1], key=stable_hash)[:max_per_class]
        neg_ids = sorted(labels[0], key=stable_hash)[:max_per_class]
        pos = [fps[d] for d in pos_ids if fps.get(d)]
        neg = [fps[d] for d in neg_ids if fps.get(d)]
        total = counts[target][0] + counts[target][1]
        prior = counts[target][1] / max(total, 1)
        refs[target] = (pos, neg, prior, counts[target][1], counts[target][0])
    total_pos = sum(c[1] for c in counts.values())
    total = sum(sum(c.values()) for c in counts.values())
    global_prior = total_pos / max(total, 1)
    source_prior = {s: c[1] / max(sum(c.values()), 1) for s, c in source_counts.items()}
    return refs, global_prior, source_prior


def build_entity_stats(rows):
    stats = {
        "drug": defaultdict(Counter),
        "skeleton": defaultdict(Counter),
        "target": defaultdict(Counter),
        "source_target": defaultdict(Counter),
    }
    for d, t, s, y in rows:
        stats["drug"][d][y] += 1
        stats["skeleton"][d.split("-")[0]][y] += 1
        stats["target"][t][y] += 1
        stats["source_target"][(s, t)][y] += 1
    return stats


def stat_features(counter: Counter, global_prior: float):
    pos = float(counter[1])
    neg = float(counter[0])
    total = pos + neg
    prior = pos / total if total else global_prior
    return [math.log1p(total), math.log1p(pos), math.log1p(neg), prior]


def row_feature(row, refs, fps, global_prior: float, source_prior: dict[str, float], entity_stats=None):
    d, t, s, y = row
    fp = fps.get(d, 0)
    pos_refs, neg_refs, prior, pos_n, neg_n = refs.get(t, ([], [], global_prior, 0, 0))
    mp = max_sim(fp, pos_refs)
    mn = max_sim(fp, neg_refs)
    sp = source_prior.get(s, global_prior)
    bit_count = fp.bit_count() if fp else 0
    x = [
        mp,
        mn,
        mp - mn,
        mp / max(mn, 1e-4),
        mn / max(mp, 1e-4),
        prior,
        sp,
        math.log1p(pos_n),
        math.log1p(neg_n),
        float(bool(pos_refs)),
        float(bool(neg_refs)),
        float(bit_count) / 128.0,
        float(stable_hash(s) % 32) / 31.0,
        float(stable_hash(t) % 4096) / 4095.0,
        float(stable_hash(d.split("-")[0]) % 4096) / 4095.0,
    ]
    if entity_stats is not None:
        x.extend(stat_features(entity_stats["drug"].get(d, Counter()), global_prior))
        x.extend(stat_features(entity_stats["skeleton"].get(d.split("-")[0], Counter()), global_prior))
        x.extend(stat_features(entity_stats["target"].get(t, Counter()), global_prior))
        x.extend(stat_features(entity_stats["source_target"].get((s, t), Counter()), global_prior))
    return x, y


def featurize(rows, refs, fps, global_prior, source_prior, entity_stats=None):
    xs, ys = [], []
    for i, row in enumerate(rows):
        x, y = row_feature(row, refs, fps, global_prior, source_prior, entity_stats)
        xs.append(x)
        ys.append(y)
        if (i + 1) % 50000 == 0:
            print(json.dumps({"event": "featurized", "rows": i + 1}, ensure_ascii=False), flush=True)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_target_morgan_calibrated_1m")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--max-train-rows", type=int, default=1000000)
    parser.add_argument("--max-per-class", type=int, default=1000)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"event": "collect_rows"}, ensure_ascii=False), flush=True)
    train_rows, train_drugs = collect_rows(project / args.train, args.max_train_rows)
    valid_rows, valid_drugs = collect_valid(project / args.valid)
    print(json.dumps({"event": "load_fps", "drug_ids": len(train_drugs | valid_drugs)}, ensure_ascii=False), flush=True)
    fps = load_drug_fps_from_jsonl(project / args.entity_jsonl, train_drugs | valid_drugs)

    ref_rows = [r for r in train_rows if split_bucket(r[0], r[1]) < 8]
    calib_rows = [r for r in train_rows if split_bucket(r[0], r[1]) >= 8]
    print(json.dumps({"event": "build_calibration_refs", "ref_rows": len(ref_rows), "calib_rows": len(calib_rows)}, ensure_ascii=False), flush=True)
    calib_refs, calib_prior, calib_source_prior = build_refs(ref_rows, fps, args.max_per_class)
    calib_entity_stats = build_entity_stats(ref_rows)
    print(json.dumps({"event": "featurize_calib"}, ensure_ascii=False), flush=True)
    x_calib, y_calib = featurize(calib_rows, calib_refs, fps, calib_prior, calib_source_prior, calib_entity_stats)
    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary",
        n_jobs=8,
        random_state=20260611,
    )
    print(json.dumps({"event": "fit_calibrator"}, ensure_ascii=False), flush=True)
    clf.fit(x_calib, y_calib, eval_set=[(x_calib, y_calib)], eval_metric=["auc", "average_precision"], callbacks=[lgb.log_evaluation(20)])

    print(json.dumps({"event": "build_full_refs"}, ensure_ascii=False), flush=True)
    full_refs, full_prior, full_source_prior = build_refs(train_rows, fps, args.max_per_class)
    full_entity_stats = build_entity_stats(train_rows)
    print(json.dumps({"event": "featurize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid = featurize(valid_rows, full_refs, fps, full_prior, full_source_prior, full_entity_stats)
    pred = clf.predict_proba(x_valid)[:, 1]
    metrics = {
        "train_rows": len(train_rows),
        "calib_rows": len(calib_rows),
        "valid_rows": len(valid_rows),
        "drug_fps_loaded": len(fps),
        "max_per_class": args.max_per_class,
        "dti": {
            "auroc": float(roc_auc_score(y_valid, pred)),
            "auprc": float(average_precision_score(y_valid, pred)),
        },
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
