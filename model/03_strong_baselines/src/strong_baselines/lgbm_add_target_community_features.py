"""Add protein community summary features to saved pair feature matrices."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


GROUPS = ("polar", "hydrophobic", "acidic", "special", "basic", "aromatic")


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def split_bucket(drug: str, target: str) -> int:
    return stable_hash(drug + "|" + target) % 10


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def collect_target_ids(project: Path, train_rel: str, valid_rel: str):
    calib_targets = []
    valid_targets = []
    for row in read_jsonl(project / train_rel):
        d = str(row.get("drug_id", ""))
        t = str(row.get("target_id", ""))
        if split_bucket(d, t) >= 8:
            calib_targets.append(t)
    for row in read_jsonl(project / valid_rel):
        valid_targets.append(str(row.get("target_id", "")))
    return calib_targets, valid_targets


def empty_vec() -> np.ndarray:
    return np.zeros(42, dtype=np.float32)


def target_vec(obj: dict) -> np.ndarray:
    small = obj.get("small_communities") or []
    macro = obj.get("macro_communities") or []
    seq_len = float(obj.get("sequence_length") or 0)
    total_size = sum(float(c.get("size") or 0) for c in small) or 1.0
    group_counts = Counter()
    aa_counts = Counter()
    phys = np.zeros(13, dtype=np.float64)
    motif_count = 0
    terminal_count = 0
    rel_centers = []
    rel_radii = []
    for c in small:
        size = float(c.get("size") or 0)
        group_counts.update(c.get("residue_group_counts") or {})
        aa_counts.update(c.get("residue_counts") or {})
        p = c.get("physicochemical_13d_mean") or []
        if len(p) == 13 and size:
            phys += np.asarray(p, dtype=np.float64) * size
        motif_count += len(c.get("motifs") or [])
        terminal_count += int(c.get("terminal_flag") or 0)
        rel_centers.append(float(c.get("relative_position_center") or 0.0))
        rel_radii.append(float(c.get("relative_position_radius") or 0.0))
    phys = phys / max(total_size, 1.0)
    group_arr = np.asarray([float(group_counts[g]) / max(total_size, 1.0) for g in GROUPS], dtype=np.float32)
    aa_div = len(aa_counts) / 20.0
    rel_centers_arr = np.asarray(rel_centers or [0.0], dtype=np.float32)
    rel_radii_arr = np.asarray(rel_radii or [0.0], dtype=np.float32)
    macro_sizes = np.asarray([float(c.get("size") or 0) for c in macro] or [0.0], dtype=np.float32)
    vec = [
        math.log1p(seq_len),
        float(len(small)),
        float(len(macro)),
        float(total_size) / max(seq_len, 1.0),
        float(motif_count),
        float(terminal_count),
        float(aa_div),
        float(rel_centers_arr.mean()),
        float(rel_centers_arr.std()),
        float(rel_radii_arr.mean()),
        float(rel_radii_arr.max()),
        float(macro_sizes.mean()),
        float(macro_sizes.max()),
        float(len(obj.get("membership_edges") or [])),
        float(len(obj.get("small_graph_edges") or [])),
        float(len(obj.get("macro_graph_edges") or [])),
    ]
    out = np.concatenate([np.asarray(vec, dtype=np.float32), group_arr, phys.astype(np.float32), empty_vec()[:7]])
    return out[:42].astype(np.float32)


def load_target_vectors(db_path: Path, target_ids: set[str]) -> dict[str, np.ndarray]:
    out = {}
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    ids = list(target_ids)
    for i in range(0, len(ids), 500):
        chunk = ids[i : i + 500]
        ph = ",".join("?" for _ in chunk)
        sql = f"select entity_id, record_json from entities where entity_type='protein' and entity_id in ({ph})"
        for eid, js in cur.execute(sql, chunk):
            try:
                out[str(eid)] = target_vec(json.loads(js))
            except Exception:
                out[str(eid)] = empty_vec()
    con.close()
    return out


def matrix_for(ids: list[str], vecs: dict[str, np.ndarray]) -> np.ndarray:
    return np.vstack([vecs.get(t, empty_vec()) for t in ids]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-db", default="data/03_processed/unified/entity_cache.sqlite")
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "load_saved_features"}), flush=True)
    calib = np.load(project / args.feature_dir / "calib_features.npz")
    valid = np.load(project / args.feature_dir / "valid_features.npz")
    x_calib, y_calib = calib["x"], calib["y"]
    x_valid, y_valid = valid["x"], valid["y"]
    print(json.dumps({"event": "collect_target_ids"}), flush=True)
    calib_targets, valid_targets = collect_target_ids(project, args.train, args.valid)
    if len(calib_targets) != len(y_calib) or len(valid_targets) != len(y_valid):
        raise RuntimeError(f"row mismatch calib {len(calib_targets)} vs {len(y_calib)}, valid {len(valid_targets)} vs {len(y_valid)}")
    print(json.dumps({"event": "load_target_vectors", "targets": len(set(calib_targets) | set(valid_targets))}), flush=True)
    target_vecs = load_target_vectors(project / args.entity_db, set(calib_targets) | set(valid_targets))
    tx_calib = matrix_for(calib_targets, target_vecs)
    tx_valid = matrix_for(valid_targets, target_vecs)
    x_calib2 = np.hstack([x_calib, tx_calib])
    x_valid2 = np.hstack([x_valid, tx_valid])
    configs = [
        {"name": "target_rfbag", "n_estimators": 1200, "learning_rate": 0.018, "num_leaves": 127, "reg_lambda": 5.0, "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8},
        {"name": "target_deep", "n_estimators": 1000, "learning_rate": 0.022, "num_leaves": 159, "reg_lambda": 4.0, "min_child_samples": 45, "subsample": 0.9, "colsample_bytree": 0.88},
        {"name": "target_smooth", "n_estimators": 1600, "learning_rate": 0.012, "num_leaves": 95, "reg_lambda": 6.0, "min_child_samples": 70, "subsample": 0.92, "colsample_bytree": 0.9},
    ]
    report = {"feature_dir": args.feature_dir, "target_vectors_loaded": len(target_vecs), "models": {}}
    best = None
    for cfg in configs:
        name = cfg.pop("name")
        clf = lgb.LGBMClassifier(**cfg, objective="binary", n_jobs=14, random_state=20260614)
        print(json.dumps({"event": "fit", "name": name, **cfg}), flush=True)
        clf.fit(x_calib2, y_calib, eval_set=[(x_calib2, y_calib)], eval_metric=["auc", "average_precision"], callbacks=[lgb.log_evaluation(100)])
        pred = clf.predict_proba(x_valid2)[:, 1]
        auroc = float(roc_auc_score(y_valid, pred))
        auprc = float(average_precision_score(y_valid, pred))
        report["models"][name] = {"params": cfg, "dti": {"auroc": auroc, "auprc": auprc}}
        np.savez_compressed(out_dir / f"predictions_{name}.npz", valid_dti=y_valid, valid_dti_pred=pred)
        if best is None or auroc > best["dti"]["auroc"]:
            best = {"name": name, "dti": {"auroc": auroc, "auprc": auprc}}
            np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred)
        (out_dir / "metrics.json").write_text(json.dumps({**report, "best": best}, indent=2), encoding="utf-8")
        print(json.dumps({"event": "done", "name": name, "auroc": auroc, "auprc": auprc}), flush=True)
    print(json.dumps({**report, "best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
