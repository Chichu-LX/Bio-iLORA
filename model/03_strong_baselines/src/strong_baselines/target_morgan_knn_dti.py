"""Target-conditioned Morgan/Tanimoto nearest-neighbor DTI baseline."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .pair_memory_lgbm import infer_dti


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def stable_order(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def bits_to_int(bits: list[int]) -> int:
    value = 0
    for bit in bits or []:
        b = int(bit)
        if 0 <= b < 2048:
            value |= 1 << b
    return value


def tanimoto(a: int, b: int) -> float:
    if not a or not b:
        return 0.0
    inter = (a & b).bit_count()
    union = (a | b).bit_count()
    return inter / union if union else 0.0


def max_sim(fp: int, refs: list[int]) -> float:
    best = 0.0
    for ref in refs:
        s = tanimoto(fp, ref)
        if s > best:
            best = s
    return best


def load_drug_fps_from_sqlite(db_path: Path, drug_ids: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    ids = list(drug_ids)
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    for i in range(0, len(ids), 800):
        chunk = ids[i : i + 800]
        placeholders = ",".join("?" for _ in chunk)
        sql = f"select entity_id, record_json from entities where entity_type=? and status=? and entity_id in ({placeholders})"
        for entity_id, record_json in cur.execute(sql, ["drug", "ok", *chunk]):
            try:
                obj = json.loads(record_json)
                out[entity_id] = bits_to_int((obj.get("descriptors") or {}).get("morgan_on_bits") or [])
            except Exception:
                continue
    con.close()
    return out


def load_drug_fps_from_jsonl(entity_jsonl: Path, drug_ids: set[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    with gzip.open(entity_jsonl, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("entity_type") != "drug" or obj.get("status") != "ok":
                continue
            entity_id = str(obj.get("entity_id", ""))
            if entity_id not in drug_ids:
                continue
            out[entity_id] = bits_to_int((obj.get("descriptors") or {}).get("morgan_on_bits") or [])
            if len(out) >= len(drug_ids):
                break
            if i % 200000 == 0:
                print(json.dumps({"event": "scan_entity_jsonl", "lines": i, "fps": len(out)}, ensure_ascii=False), flush=True)
    return out


def collect(train_path: Path, valid_path: Path, max_train_rows: int):
    train_by_target: dict[str, dict[int, set[str]]] = defaultdict(lambda: {0: set(), 1: set()})
    target_counts: dict[str, Counter] = defaultdict(Counter)
    drug_ids: set[str] = set()
    n = 0
    for row in read_jsonl(train_path):
        if max_train_rows and n >= max_train_rows:
            break
        n += 1
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        train_by_target[t][y].add(d)
        target_counts[t][y] += 1
        drug_ids.add(d)
    valid_rows = []
    for row in read_jsonl(valid_path):
        aff = float(row.get("affinity_label") or 0.0)
        y = infer_dti(row.get("dti_label"), aff)
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        valid_rows.append((d, t, y))
        drug_ids.add(d)
    return train_by_target, target_counts, valid_rows, drug_ids, n


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_target_morgan_knn_dti")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-db", default="data/03_processed/unified/entity_cache.sqlite")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--fp-source", choices=["jsonl", "sqlite"], default="jsonl")
    parser.add_argument("--max-train-rows", type=int, default=800000)
    parser.add_argument("--max-per-class", type=int, default=300)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "collect_pairs"}, ensure_ascii=False), flush=True)
    train_by_target, target_counts, valid_rows, drug_ids, train_rows = collect(project / args.train, project / args.valid, args.max_train_rows)
    print(json.dumps({"event": "load_fps", "drug_ids": len(drug_ids), "source": args.fp_source}, ensure_ascii=False), flush=True)
    if args.fp_source == "jsonl":
        fps = load_drug_fps_from_jsonl(project / args.entity_jsonl, drug_ids)
    else:
        fps = load_drug_fps_from_sqlite(project / args.entity_db, drug_ids)
    print(json.dumps({"event": "build_target_refs", "fps": len(fps)}, ensure_ascii=False), flush=True)
    refs: dict[str, tuple[list[int], list[int], float]] = {}
    for target, by_label in train_by_target.items():
        pos_ids = sorted(by_label[1], key=stable_order)[: args.max_per_class]
        neg_ids = sorted(by_label[0], key=stable_order)[: args.max_per_class]
        pos = [fps[d] for d in pos_ids if fps.get(d)]
        neg = [fps[d] for d in neg_ids if fps.get(d)]
        total = target_counts[target][0] + target_counts[target][1]
        prior = target_counts[target][1] / max(total, 1)
        refs[target] = (pos, neg, prior)
    global_prior = sum(c[1] for c in target_counts.values()) / max(sum(sum(c.values()) for c in target_counts.values()), 1)
    y_true, pred, max_pos_list, max_neg_list = [], [], [], []
    missing_fp = 0
    for i, (drug, target, y) in enumerate(valid_rows):
        fp = fps.get(drug, 0)
        if not fp:
            missing_fp += 1
        pos_refs, neg_refs, prior = refs.get(target, ([], [], global_prior))
        mp = max_sim(fp, pos_refs)
        mn = max_sim(fp, neg_refs)
        if not pos_refs and not neg_refs:
            score = global_prior
        else:
            logit_prior = math.log(max(prior, 1e-4) / max(1.0 - prior, 1e-4))
            score = sigmoid(8.0 * (mp - mn) + 0.5 * logit_prior)
        y_true.append(y)
        pred.append(score)
        max_pos_list.append(mp)
        max_neg_list.append(mn)
        if (i + 1) % 50000 == 0:
            print(json.dumps({"event": "scored", "rows": i + 1}, ensure_ascii=False), flush=True)
    y_arr = np.asarray(y_true, dtype=np.int8)
    p_arr = np.asarray(pred, dtype=np.float32)
    metrics = {
        "train_rows": train_rows,
        "valid_rows": len(y_true),
        "drug_fps_loaded": len(fps),
        "missing_valid_fp": missing_fp,
        "targets": len(refs),
        "max_per_class": args.max_per_class,
        "dti": {
            "auroc": float(roc_auc_score(y_arr, p_arr)),
            "auprc": float(average_precision_score(y_arr, p_arr)),
        },
        "diagnostics": {
            "pred_min": float(p_arr.min()),
            "pred_max": float(p_arr.max()),
            "pred_mean": float(p_arr.mean()),
            "max_pos_mean": float(np.mean(max_pos_list)),
            "max_neg_mean": float(np.mean(max_neg_list)),
        },
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_arr, valid_dti_pred=p_arr)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
