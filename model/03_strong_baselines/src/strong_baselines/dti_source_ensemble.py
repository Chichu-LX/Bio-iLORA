"""Source-aware ensemble diagnostics for internal DTI validation.

This script does not train on validation labels. It reports per-source metrics
for existing prediction files and writes a simple rank-average ensemble so that
new baselines can be compared consistently.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .dti_utils import infer_dti, known_dti


def read_valid_meta(path: Path):
    labels, sources = [], []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if not known_dti(row):
                continue
            aff = float(row.get("affinity_label") or 0.0)
            labels.append(infer_dti(row.get("dti_label"), aff))
            sources.append(str(row.get("source", "")))
    return np.asarray(labels, dtype=np.int8), np.asarray(sources, dtype=object)


def rank01(pred: np.ndarray) -> np.ndarray:
    if len(pred) <= 1:
        return pred.astype(np.float64)
    return (rankdata(pred, method="average") - 1.0) / max(len(pred) - 1.0, 1.0)


def metric_block(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"n": int(len(y)), "pos": int(y.sum()), "neg": int(len(y) - y.sum())}
    if len(np.unique(y)) < 2:
        out.update({"auroc": None, "auprc": None})
    else:
        out.update({"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p))})
    return out


def evaluate_by_source(y: np.ndarray, p: np.ndarray, sources: np.ndarray) -> dict:
    out = {"overall": metric_block(y, p), "by_source": {}}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        out["by_source"][source] = metric_block(y[mask], p[mask])
    return out


def load_prediction(project: Path, spec: str):
    if "=" in spec:
        name, rel = spec.split("=", 1)
    else:
        rel = spec
        name = Path(rel).parent.name
    arr = np.load(project / rel)
    return name, np.asarray(arr["valid_dti_pred"], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--output-dir", default="results/step14_dti_source_ensemble")
    parser.add_argument("--pred", action="append", required=True, help="name=path/to/predictions.npz or just path")
    parser.add_argument(
        "--source-select",
        default="",
        help="Optional source=name mapping list, e.g. davis=model_a,kiba=model_b. Others use ensemble.",
    )
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    y, sources = read_valid_meta(project / args.valid)

    preds = {}
    report = {"models": {}, "ensemble": {}, "source_selected": {}}
    for spec in args.pred:
        name, pred = load_prediction(project, spec)
        if len(pred) != len(y):
            raise ValueError(f"{name} has {len(pred)} predictions but valid has {len(y)} rows")
        preds[name] = pred
        report["models"][name] = evaluate_by_source(y, pred, sources)

    rank_stack = np.vstack([rank01(p) for p in preds.values()])
    ens = rank_stack.mean(axis=0)
    report["ensemble"] = evaluate_by_source(y, ens, sources)

    selected = ens.copy()
    mapping = {}
    for item in [x for x in args.source_select.split(",") if x.strip()]:
        source, name = item.split("=", 1)
        source = source.strip()
        name = name.strip()
        if name not in preds:
            raise KeyError(f"Unknown model for source selection: {name}")
        selected[sources == source] = rank01(preds[name][sources == source])
        mapping[source] = name
    report["source_selected"] = {"mapping": mapping, **evaluate_by_source(y, selected, sources)}

    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y, valid_dti_pred=selected, valid_source=sources)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
