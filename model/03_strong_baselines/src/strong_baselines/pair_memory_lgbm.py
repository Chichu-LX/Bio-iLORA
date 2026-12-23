"""Train-only pair-memory LightGBM baseline for internal DTI/DTA checks.

The unified split is warm for many entities. This baseline makes that explicit:
it uses only statistics computed from the training split for drug, target and
drug-target pairs, then trains LightGBM on top of those statistics plus the
existing multi-scale community edge summaries.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score


def stable_hash(text: str, modulo: int) -> int:
    return int(hashlib.md5(str(text).encode("utf-8")).hexdigest(), 16) % modulo


def infer_dti(raw_label, affinity: float) -> int:
    if raw_label is None or raw_label == "":
        return int(float(affinity or 0.0) > 0.0)
    try:
        return int(float(raw_label) >= 0.5)
    except Exception:
        return int(float(affinity or 0.0) > 0.0)


def read_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


class Running:
    def __init__(self) -> None:
        self.n = 0
        self.pos = 0
        self.neg = 0
        self.aff_n = 0
        self.aff_sum = 0.0
        self.aff_sq = 0.0
        self.aff_min = float("inf")
        self.aff_max = float("-inf")

    def add(self, dti: int, aff: float) -> None:
        self.n += 1
        self.pos += int(dti)
        self.neg += int(not dti)
        if aff > 0:
            self.aff_n += 1
            self.aff_sum += aff
            self.aff_sq += aff * aff
            self.aff_min = min(self.aff_min, aff)
            self.aff_max = max(self.aff_max, aff)

    def feats(self, global_pos: float, global_aff: float) -> list[float]:
        pos_rate = self.pos / self.n if self.n else global_pos
        neg_rate = self.neg / self.n if self.n else 1.0 - global_pos
        aff_mean = self.aff_sum / self.aff_n if self.aff_n else global_aff
        aff_var = max(self.aff_sq / self.aff_n - aff_mean * aff_mean, 0.0) if self.aff_n else 0.0
        aff_min = self.aff_min if self.aff_n else global_aff
        aff_max = self.aff_max if self.aff_n else global_aff
        return [
            math.log1p(self.n),
            math.log1p(self.pos),
            math.log1p(self.neg),
            pos_rate,
            neg_rate,
            math.log1p(self.aff_n),
            aff_mean,
            math.sqrt(aff_var),
            aff_min,
            aff_max,
            aff_max - aff_min,
        ]


def edge_stats(edges: list[dict]) -> list[float]:
    weights = [float(e.get("weight", 0.0) or 0.0) for e in edges or []]
    if not weights:
        return [0.0] * 11
    arr = np.asarray(weights, dtype=np.float32)
    return [
        float(len(weights)),
        float(arr.sum()),
        float(arr.mean()),
        float(arr.std()),
        float(arr.min()),
        float(arr.max()),
        float(np.percentile(arr, 10)),
        float(np.percentile(arr, 25)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 75)),
        float(np.percentile(arr, 90)),
    ]


def row_key(row: dict) -> tuple[str, str]:
    return str(row.get("drug_id", "")), str(row.get("target_id", ""))


def build_stats(paths: list[Path], max_rows: int = 0):
    drug = defaultdict(Running)
    target = defaultdict(Running)
    pair = defaultdict(Running)
    source = defaultdict(Running)
    source_target = defaultdict(Running)
    n = pos = aff_n = 0
    aff_sum = 0.0
    for path in paths:
        for row in read_jsonl(path):
            if max_rows and n >= max_rows:
                break
            aff = float(row.get("affinity_label") or 0.0)
            dti = infer_dti(row.get("dti_label"), aff)
            drug_id, target_id = row_key(row)
            source_id = str(row.get("source", ""))
            n += 1
            pos += dti
            if aff > 0:
                aff_n += 1
                aff_sum += aff
            drug[drug_id].add(dti, aff)
            target[target_id].add(dti, aff)
            pair[(drug_id, target_id)].add(dti, aff)
            source[source_id].add(dti, aff)
            source_target[(source_id, target_id)].add(dti, aff)
    global_pos = pos / max(n, 1)
    global_aff = aff_sum / max(aff_n, 1)
    return {
        "drug": drug,
        "target": target,
        "pair": pair,
        "source": source,
        "source_target": source_target,
        "global_pos": global_pos,
        "global_aff": global_aff,
        "rows": n,
    }


def featurize(row: dict, stats: dict):
    aff = float(row.get("affinity_label") or 0.0)
    dti = infer_dti(row.get("dti_label"), aff)
    drug_id, target_id = row_key(row)
    source_id = str(row.get("source", ""))
    affinity_type = str(row.get("affinity_type", ""))
    n_ls = float(row.get("drug_small_count") or 0)
    n_ps = float(row.get("protein_small_count") or 0)
    n_lm = float(row.get("drug_macro_count") or 0)
    n_pm = float(row.get("protein_macro_count") or 0)
    small = edge_stats(row.get("small_cross_edges") or [])
    macro = edge_stats(row.get("macro_cross_edges") or [])
    global_pos = float(stats["global_pos"])
    global_aff = float(stats["global_aff"])
    pair_seen = (drug_id, target_id) in stats["pair"]
    drug_seen = drug_id in stats["drug"]
    target_seen = target_id in stats["target"]
    source_target_seen = (source_id, target_id) in stats["source_target"]
    x = [
        n_ls,
        n_ps,
        n_lm,
        n_pm,
        n_ls * n_ps,
        n_lm * n_pm,
        n_ls / max(n_ps, 1.0),
        n_lm / max(n_pm, 1.0),
        float(stable_hash(source_id, 128)) / 127.0,
        float(stable_hash(affinity_type, 128)) / 127.0,
        float(stable_hash(drug_id, 1_048_576)) / 1_048_575.0,
        float(stable_hash(target_id, 1_048_576)) / 1_048_575.0,
        float(stable_hash(drug_id + "|" + target_id, 1_048_576)) / 1_048_575.0,
        float(pair_seen),
        float(drug_seen),
        float(target_seen),
        float(source_target_seen),
    ]
    x.extend(small)
    x.extend(macro)
    for name, key in [
        ("drug", drug_id),
        ("target", target_id),
        ("pair", (drug_id, target_id)),
        ("source", source_id),
        ("source_target", (source_id, target_id)),
    ]:
        x.extend(stats[name].get(key, Running()).feats(global_pos, global_aff))
    x.extend([
        small[1] / max(n_ls + n_ps, 1.0),
        macro[1] / max(n_lm + n_pm, 1.0),
        small[5] - small[2],
        macro[5] - macro[2],
        small[1] / max(macro[1], 1.0),
        small[0] / max(macro[0], 1.0),
    ])
    return x, dti, aff


def materialize(paths: list[Path], stats: dict, max_rows: int = 0):
    xs, yd, ya = [], [], []
    for path in paths:
        for row in read_jsonl(path):
            if max_rows and len(xs) >= max_rows:
                break
            x, dti, aff = featurize(row, stats)
            xs.append(x)
            yd.append(dti)
            ya.append(aff)
    return np.asarray(xs, dtype=np.float32), np.asarray(yd, dtype=np.int8), np.asarray(ya, dtype=np.float32)


def fit_dti(x_train, y_train, x_valid, y_valid):
    clf = lgb.LGBMClassifier(
        n_estimators=4000,
        learning_rate=0.018,
        num_leaves=192,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary",
        n_jobs=-1,
        random_state=20260611,
    )
    clf.fit(
        x_train,
        y_train,
        eval_set=[(x_valid, y_valid)],
        eval_metric=["auc", "average_precision"],
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(250)],
    )
    pred = clf.predict_proba(x_valid)[:, 1]
    return clf, pred


def fit_dta(x_train, y_train_aff, x_valid, y_valid_aff, x_csar, y_csar_aff):
    pos_train = y_train_aff > 0
    pos_valid = y_valid_aff > 0
    pos_csar = y_csar_aff > 0
    reg = lgb.LGBMRegressor(
        n_estimators=5000,
        learning_rate=0.015,
        num_leaves=192,
        min_child_samples=15,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="regression",
        n_jobs=-1,
        random_state=20260612,
    )
    reg.fit(
        x_train[pos_train],
        y_train_aff[pos_train],
        eval_set=[(x_valid[pos_valid], y_valid_aff[pos_valid])],
        eval_metric="rmse",
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(250)],
    )
    return reg, reg.predict(x_valid[pos_valid]), reg.predict(x_csar[pos_csar]), pos_valid, pos_csar


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_pair_memory_lgbm")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--csar", default="data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz")
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    valid_path = project / args.valid
    csar_path = project / args.csar

    print(json.dumps({"event": "build_stats"}, ensure_ascii=False), flush=True)
    stats = build_stats(train_paths, args.max_train_rows)
    print(json.dumps({"event": "materialize_train", "stats_rows": stats["rows"]}, ensure_ascii=False), flush=True)
    x_train, y_train_dti, y_train_aff = materialize(train_paths, stats, args.max_train_rows)
    print(json.dumps({"event": "materialize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid_dti, y_valid_aff = materialize([valid_path], stats)
    print(json.dumps({"event": "materialize_csar"}, ensure_ascii=False), flush=True)
    x_csar, y_csar_dti, y_csar_aff = materialize([csar_path], stats)

    coverage = {
        "valid_pair_seen_rate": float(x_valid[:, 13].mean()),
        "valid_drug_seen_rate": float(x_valid[:, 14].mean()),
        "valid_target_seen_rate": float(x_valid[:, 15].mean()),
        "valid_source_target_seen_rate": float(x_valid[:, 16].mean()),
        "csar_pair_seen_rate": float(x_csar[:, 13].mean()),
        "csar_drug_seen_rate": float(x_csar[:, 14].mean()),
        "csar_target_seen_rate": float(x_csar[:, 15].mean()),
    }

    print(json.dumps({"event": "fit_dti"}, ensure_ascii=False), flush=True)
    clf, p_valid = fit_dti(x_train, y_train_dti, x_valid, y_valid_dti)
    print(json.dumps({"event": "fit_dta"}, ensure_ascii=False), flush=True)
    reg, pv, pc, pos_valid, pos_csar = fit_dta(x_train, y_train_aff, x_valid, y_valid_aff, x_csar, y_csar_aff)

    metrics = {
        "train_rows": int(len(y_train_dti)),
        "valid_rows": int(len(y_valid_dti)),
        "csar_rows": int(len(y_csar_aff)),
        "coverage": coverage,
        "dti": {
            "auroc": float(roc_auc_score(y_valid_dti, p_valid)),
            "auprc": float(average_precision_score(y_valid_dti, p_valid)),
            "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
        },
        "dta": {
            "valid_rmse_pos": float(math.sqrt(mean_squared_error(y_valid_aff[pos_valid], pv))),
            "valid_mae_pos": float(mean_absolute_error(y_valid_aff[pos_valid], pv)),
            "csar_rmse": float(math.sqrt(mean_squared_error(y_csar_aff[pos_csar], pc))),
            "csar_mae": float(mean_absolute_error(y_csar_aff[pos_csar], pc)),
            "best_iteration": int(reg.best_iteration_ or reg.n_estimators),
        },
    }
    np.savez_compressed(
        out_dir / "predictions.npz",
        valid_dti=y_valid_dti,
        valid_dti_pred=p_valid,
        valid_aff=y_valid_aff[pos_valid],
        valid_aff_pred=pv,
        csar_aff=y_csar_aff[pos_csar],
        csar_aff_pred=pc,
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
