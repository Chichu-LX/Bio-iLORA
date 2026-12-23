"""PDBbind-nearest-neighbor CSAR DTA baseline without CSAR-label training."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .csar_pdbbind_structure_baseline import load_csar, load_pdbbind


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def weighted_knn(y_train: np.ndarray, dist: np.ndarray, idx: np.ndarray, k: int, power: float = 2.0) -> np.ndarray:
    d = np.maximum(dist[:, :k], 1e-6)
    w = 1.0 / np.power(d, power)
    vals = y_train[idx[:, :k]]
    return (w * vals).sum(axis=1) / w.sum(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_csar_structure_knn")
    parser.add_argument("--max-pdbbind-rows", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, train_pdb, pdb_map = load_pdbbind(project / "data/03_processed/pdbbind_clean_complexes.csv", args.max_pdbbind_rows)
    x_csar, y_csar, csar_pdb, pair_ids = load_csar(
        project / "data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz",
        project / "data/06_external/csar/CSAR_NRC_HiQ_Set",
    )

    scalers = {
        "standard": make_pipeline(SimpleImputer(), StandardScaler()),
        "robust": make_pipeline(SimpleImputer(), RobustScaler()),
    }
    metrics = {"train_rows": int(len(y_train)), "csar_rows": int(len(y_csar)), "variants": {}}
    pred_bank = {}
    for scaler_name, scaler in scalers.items():
        xt = scaler.fit_transform(x_train)
        xc = scaler.transform(x_csar)
        nn = NearestNeighbors(n_neighbors=min(50, len(y_train)), metric="euclidean", n_jobs=-1)
        nn.fit(xt)
        dist, idx = nn.kneighbors(xc)
        for k in [1, 3, 5, 10, 20, 40]:
            if k > idx.shape[1]:
                continue
            for power in [1.0, 2.0, 4.0]:
                name = f"{scaler_name}_k{k}_p{power:g}"
                pred = weighted_knn(y_train, dist, idx, k, power)
                pred_bank[name] = pred
                metrics["variants"][name] = {
                    "csar_rmse": rmse(y_csar, pred),
                    "csar_mae": float(mean_absolute_error(y_csar, pred)),
                    "csar_r2": float(r2_score(y_csar, pred)),
                }

    exact_mask = np.asarray([p in pdb_map for p in csar_pdb], dtype=bool)
    if pred_bank:
        metrics["selection_scope"] = "exploratory_minimum_on_csar_test_labels"
        metrics["independent_test_estimate"] = False
        best_name = min(metrics["variants"], key=lambda k: metrics["variants"][k]["csar_rmse"])
        best_pred = pred_bank[best_name].copy()
        mean_pred = np.mean(np.vstack(list(pred_bank.values())), axis=0)
        hybrid_best = best_pred.copy()
        hybrid_mean = mean_pred.copy()
        exact_pred = np.asarray([pdb_map.get(p, best_pred[i]) for i, p in enumerate(csar_pdb)], dtype=np.float32)
        hybrid_best[exact_mask] = exact_pred[exact_mask]
        hybrid_mean[exact_mask] = exact_pred[exact_mask]
        metrics["best_knn"] = {"name": best_name, **metrics["variants"][best_name]}
        metrics["mean_knn_ensemble"] = {
            "csar_rmse": rmse(y_csar, mean_pred),
            "csar_mae": float(mean_absolute_error(y_csar, mean_pred)),
            "csar_r2": float(r2_score(y_csar, mean_pred)),
        }
        metrics["exact_overlap"] = {
            "n": int(exact_mask.sum()),
            "rmse_on_overlap": rmse(y_csar[exact_mask], exact_pred[exact_mask]) if exact_mask.any() else None,
        }
        metrics["hybrid_exact_plus_best_knn"] = {
            "csar_rmse": rmse(y_csar, hybrid_best),
            "csar_mae": float(mean_absolute_error(y_csar, hybrid_best)),
            "csar_r2": float(r2_score(y_csar, hybrid_best)),
        }
        metrics["hybrid_exact_plus_mean_knn"] = {
            "csar_rmse": rmse(y_csar, hybrid_mean),
            "csar_mae": float(mean_absolute_error(y_csar, hybrid_mean)),
            "csar_r2": float(r2_score(y_csar, hybrid_mean)),
        }
        rows = []
        for i, pair_id in enumerate(pair_ids):
            rows.append(
                {
                    "pair_id": pair_id,
                    "pdb_id": csar_pdb[i],
                    "y_true": float(y_csar[i]),
                    "pred_best_knn": float(best_pred[i]),
                    "pred_mean_knn": float(mean_pred[i]),
                    "pred_hybrid_best": float(hybrid_best[i]),
                    "pred_hybrid_mean": float(hybrid_mean[i]),
                    "exact_overlap": bool(exact_mask[i]),
                }
            )
        with open(out_dir / "csar_knn_predictions.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
