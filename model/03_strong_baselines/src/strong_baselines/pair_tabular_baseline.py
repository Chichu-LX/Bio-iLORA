"""Strong pair-level tabular baseline for unified DTI/DTA artifacts."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
        self.aff_n = 0
        self.aff_sum = 0.0
        self.aff_sq = 0.0

    def add(self, dti: int, aff: float) -> None:
        self.n += 1
        self.pos += int(dti)
        if aff > 0:
            self.aff_n += 1
            self.aff_sum += aff
            self.aff_sq += aff * aff

    def feats(self, global_pos: float, global_aff: float) -> list[float]:
        pos_rate = self.pos / self.n if self.n else global_pos
        aff_mean = self.aff_sum / self.aff_n if self.aff_n else global_aff
        aff_var = max(self.aff_sq / self.aff_n - aff_mean * aff_mean, 0.0) if self.aff_n else 0.0
        return [math.log1p(self.n), pos_rate, math.log1p(self.aff_n), aff_mean, math.sqrt(aff_var)]


def edge_stats(edges: list[dict]) -> list[float]:
    weights = [float(e.get("weight", 0.0) or 0.0) for e in edges or []]
    if not weights:
        return [0.0] * 9
    arr = np.asarray(weights, dtype=np.float32)
    return [
        float(len(weights)),
        float(arr.sum()),
        float(arr.mean()),
        float(arr.std()),
        float(arr.min()),
        float(arr.max()),
        float(np.percentile(arr, 25)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 75)),
    ]


def build_stats(paths: list[Path]) -> tuple[dict, dict, dict, float, float]:
    drug = defaultdict(Running)
    target = defaultdict(Running)
    source = defaultdict(Running)
    n = pos = aff_n = 0
    aff_sum = 0.0
    for path in paths:
        for row in read_jsonl(path):
            aff = float(row.get("affinity_label") or 0.0)
            dti = infer_dti(row.get("dti_label"), aff)
            n += 1
            pos += dti
            if aff > 0:
                aff_n += 1
                aff_sum += aff
            drug[row.get("drug_id", "")].add(dti, aff)
            target[row.get("target_id", "")].add(dti, aff)
            source[row.get("source", "")].add(dti, aff)
    return drug, target, source, pos / max(n, 1), aff_sum / max(aff_n, 1)


def featurize(row: dict, stats, include_label: bool = True):
    drug_stats, target_stats, source_stats, global_pos, global_aff = stats
    aff = float(row.get("affinity_label") or 0.0)
    dti = infer_dti(row.get("dti_label"), aff)
    n_ls = float(row.get("drug_small_count") or 0)
    n_ps = float(row.get("protein_small_count") or 0)
    n_lm = float(row.get("drug_macro_count") or 0)
    n_pm = float(row.get("protein_macro_count") or 0)
    small = edge_stats(row.get("small_cross_edges") or [])
    macro = edge_stats(row.get("macro_cross_edges") or [])
    source = str(row.get("source", ""))
    affinity_type = str(row.get("affinity_type", ""))
    drug_id = str(row.get("drug_id", ""))
    target_id = str(row.get("target_id", ""))
    x = [
        n_ls, n_ps, n_lm, n_pm,
        n_ls * n_ps, n_lm * n_pm,
        n_ls / max(n_ps, 1.0), n_lm / max(n_pm, 1.0),
        float(stable_hash(source, 32)) / 31.0,
        float(stable_hash(affinity_type, 32)) / 31.0,
        float(stable_hash(drug_id, 4096)) / 4095.0,
        float(stable_hash(target_id, 4096)) / 4095.0,
    ]
    x.extend(small)
    x.extend(macro)
    x.extend(drug_stats.get(drug_id, Running()).feats(global_pos, global_aff))
    x.extend(target_stats.get(target_id, Running()).feats(global_pos, global_aff))
    x.extend(source_stats.get(source, Running()).feats(global_pos, global_aff))
    x.extend([
        small[1] / max(n_ls + n_ps, 1.0),
        macro[1] / max(n_lm + n_pm, 1.0),
        small[5] - small[2],
        macro[5] - macro[2],
    ])
    if include_label:
        return x, dti, aff
    return x


def materialize(paths: list[Path], stats, max_rows: int = 0, seed: int = 2026):
    xs, yd, ya = [], [], []
    rng = np.random.default_rng(seed)
    seen = 0
    for path in paths:
        for row in read_jsonl(path):
            seen += 1
            if max_rows and seen > max_rows:
                # Deterministic light reservoir behavior without retaining rows.
                if rng.random() > max_rows / seen:
                    continue
            x, dti, aff = featurize(row, stats)
            xs.append(x)
            yd.append(dti)
            ya.append(aff)
            if max_rows and len(xs) >= max_rows:
                # Good enough for large shuffled-ish jsonl streams.
                pass
    return np.asarray(xs, dtype=np.float32), np.asarray(yd, dtype=np.int8), np.asarray(ya, dtype=np.float32)


def metrics_dti(y, p) -> dict:
    return {
        "auroc": float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else None,
        "auprc": float(average_precision_score(y, p)) if y.sum() > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_pair_tabular")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--csar", default="data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz")
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    stats = build_stats(train_paths)
    x_train, y_train_dti, y_train_aff = materialize(train_paths, stats, args.max_train_rows)
    x_valid, y_valid_dti, y_valid_aff = materialize([project / args.valid], stats)
    x_csar, y_csar_dti, y_csar_aff = materialize([project / args.csar], stats)

    clf_models = {
        "hgb": make_pipeline(SimpleImputer(), StandardScaler(), HistGradientBoostingClassifier(max_iter=900, learning_rate=0.035, l2_regularization=0.01, random_state=2026)),
        "extra_trees": make_pipeline(SimpleImputer(), ExtraTreesClassifier(n_estimators=700, min_samples_leaf=2, max_features=0.75, n_jobs=-1, random_state=2026)),
    }
    reg_models = {
        "hgb": make_pipeline(SimpleImputer(), StandardScaler(), HistGradientBoostingRegressor(max_iter=900, learning_rate=0.035, l2_regularization=0.01, random_state=2026)),
        "extra_trees": make_pipeline(SimpleImputer(), ExtraTreesRegressor(n_estimators=700, min_samples_leaf=2, max_features=0.75, n_jobs=-1, random_state=2026)),
    }
    metrics = {"train_rows": int(len(y_train_dti)), "valid_rows": int(len(y_valid_dti)), "csar_rows": int(len(y_csar_dti)), "dti": {}, "dta": {}}
    clf_preds_valid = []
    for name, model in clf_models.items():
        model.fit(x_train, y_train_dti)
        p_valid = model.predict_proba(x_valid)[:, 1]
        clf_preds_valid.append(p_valid)
        metrics["dti"][name] = metrics_dti(y_valid_dti, p_valid)
    p_ens = np.mean(np.vstack(clf_preds_valid), axis=0)
    metrics["dti"]["ensemble"] = metrics_dti(y_valid_dti, p_ens)

    pos_train = y_train_aff > 0
    pos_valid = y_valid_aff > 0
    pos_csar = y_csar_aff > 0
    reg_preds_valid = []
    reg_preds_csar = []
    for name, model in reg_models.items():
        model.fit(x_train[pos_train], y_train_aff[pos_train])
        pv = model.predict(x_valid[pos_valid])
        pc = model.predict(x_csar[pos_csar])
        reg_preds_valid.append(pv)
        reg_preds_csar.append(pc)
        metrics["dta"][name] = {
            "valid_rmse_pos": float(math.sqrt(mean_squared_error(y_valid_aff[pos_valid], pv))),
            "valid_mae_pos": float(mean_absolute_error(y_valid_aff[pos_valid], pv)),
            "csar_rmse": float(math.sqrt(mean_squared_error(y_csar_aff[pos_csar], pc))),
            "csar_mae": float(mean_absolute_error(y_csar_aff[pos_csar], pc)),
        }
    pv_ens = np.mean(np.vstack(reg_preds_valid), axis=0)
    pc_ens = np.mean(np.vstack(reg_preds_csar), axis=0)
    metrics["dta"]["ensemble"] = {
        "valid_rmse_pos": float(math.sqrt(mean_squared_error(y_valid_aff[pos_valid], pv_ens))),
        "valid_mae_pos": float(mean_absolute_error(y_valid_aff[pos_valid], pv_ens)),
        "csar_rmse": float(math.sqrt(mean_squared_error(y_csar_aff[pos_csar], pc_ens))),
        "csar_mae": float(mean_absolute_error(y_csar_aff[pos_csar], pc_ens)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
