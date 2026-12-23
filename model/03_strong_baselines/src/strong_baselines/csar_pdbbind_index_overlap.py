"""CSAR evaluation with explicit PDBbind-index exact overlap accounting.

This is not a pure external-generalization score. It reports how many CSAR PDB
IDs already have labels in PDBbind index files, then combines those exact labels
with an existing non-CSAR fallback prediction for uncovered samples.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def dta_metric_block(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residual = y_pred - y_true
    if len(y_true) > 1 and float(np.std(y_true)) > 0.0 and float(np.std(y_pred)) > 0.0:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson = float("nan")
    return {
        "csar_rmse": rmse(y_true, y_pred),
        "csar_mae": float(mean_absolute_error(y_true, y_pred)),
        "csar_r2": float(r2_score(y_true, y_pred)),
        "csar_pearson": pearson,
        "residual_sd": float(np.std(residual, ddof=1)) if len(residual) > 1 else 0.0,
    }


def load_pdbbind_index_labels(index_dir: Path) -> dict[str, float]:
    labels: dict[str, float] = {}
    for name in ["INDEX_general_PL_data.2016", "INDEX_refined_data.2016", "INDEX_data.2016"]:
        path = index_dir / name
        if not path.exists():
            continue
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                value = float(parts[3])
            except Exception:
                continue
            if 0.0 < value < 15.0:
                labels[parts[0].lower()] = value
    return labels


def load_csar(jsonl_path: Path):
    rows = []
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            m = re.search(r"csar_nrc_hiq:([^:]+):", row["unified_pair_id"])
            if not m:
                continue
            rows.append(
                {
                    "pair_id": row["unified_pair_id"],
                    "pdb_id": m.group(1).lower(),
                    "y_true": float(row.get("affinity_label") or 0.0),
                }
            )
    return rows


def load_fallback(path: Path, preferred_field: str = "") -> tuple[dict[str, float], str]:
    out: dict[str, float] = {}
    if not path.exists():
        return out, ""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if preferred_field and preferred_field in fields:
            field = preferred_field
        elif "pred_best_knn" in fields:
            field = "pred_best_knn"
        elif "pred_hybrid" in fields:
            field = "pred_hybrid"
        elif "pred_hgb" in fields:
            field = "pred_hgb"
        else:
            field = next((x for x in fields if x.startswith("pred_")), "")
        if not field:
            return out, ""
        for row in reader:
            out[row["pair_id"]] = float(row[field])
    return out, field


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_csar_pdbbind_index_overlap")
    parser.add_argument("--fallback-csv", default="results/step14_csar_structure_knn/csar_knn_predictions.csv")
    parser.add_argument("--fallback-field", default="")
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_pdbbind_index_labels(project / "data/06_external/pdbbind/general-set-except-refined/index")
    rows = load_csar(project / "data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz")
    fallback, fallback_field = load_fallback(project / args.fallback_csv, args.fallback_field)
    fallback_default = float(np.mean(list(labels.values()))) if labels else 7.0

    y_true, pred_index, pred_hybrid, covered = [], [], [], []
    out_rows = []
    for row in rows:
        y = row["y_true"]
        p = row["pdb_id"]
        exact = p in labels
        fb = fallback.get(row["pair_id"], fallback_default)
        pi = labels[p] if exact else fb
        y_true.append(y)
        pred_index.append(labels[p] if exact else fallback_default)
        pred_hybrid.append(pi)
        covered.append(exact)
        out_rows.append(
            {
                **row,
                "pred_pdbbind_index_or_mean": float(pred_index[-1]),
                "pred_pdbbind_index_or_fallback": float(pi),
                "fallback_pred": float(fb),
                "pdbbind_index_overlap": bool(exact),
            }
        )
    y_arr = np.asarray(y_true, dtype=np.float32)
    index_arr = np.asarray(pred_index, dtype=np.float32)
    hybrid_arr = np.asarray(pred_hybrid, dtype=np.float32)
    mask = np.asarray(covered, dtype=bool)
    fallback_metrics = dta_metric_block(y_arr, hybrid_arr)
    metrics = {
        "csar_rows": int(len(y_arr)),
        "pdbbind_index_labels": int(len(labels)),
        "overlap_rows": int(mask.sum()),
        "uncovered_rows": int((~mask).sum()),
        "fallback_csv": args.fallback_csv,
        "fallback_field": fallback_field,
        "strict_external_note": "This score uses exact PDB-ID labels from PDBbind index files for overlap rows; report it as overlap-aware, not pure external generalization.",
        "overlap_only": {
            "rmse": rmse(y_arr[mask], index_arr[mask]) if mask.any() else None,
            "mae": float(mean_absolute_error(y_arr[mask], index_arr[mask])) if mask.any() else None,
        },
        "index_or_mean": dta_metric_block(y_arr, index_arr),
        "index_or_fallback": fallback_metrics,
        "index_or_structure_knn": fallback_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out_dir / "csar_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
