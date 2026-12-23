"""Shared utilities for the current DTI evaluation pipeline."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

def known_dti(row: dict) -> bool:
    return row.get("dti_label") not in (None, "") and float(row.get("dti_weight", 1)) > 0


def read_jsonl(path: Path):
    """Classification controls only consume rows with ground truth."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if known_dti(row):
                yield row


def infer_dti(raw_label, affinity: float, affinity_rule: str = "") -> int:
    if not math.isfinite(float(affinity)):
        raise ValueError(f"affinity must be finite, got {affinity!r}")
    if raw_label is None or raw_label == "":
        raise ValueError("missing dti_label, filter with known_dti before classification")
    numeric = float(raw_label)
    if not math.isfinite(numeric) or numeric not in {0.0, 1.0}:
        raise ValueError(f"dti_label must be binary, got {raw_label!r}")
    return int(numeric)


def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)


def fold_for_pair(drug: str, target: str, folds: int) -> int:
    return stable_hash(drug + "|" + target) % folds


def read_pair_rows(path: Path, max_rows: int = 0):
    """Read unified DTI/DTA jsonl.gz rows into (drug, target, source, dti, affinity)."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if max_rows and n > max_rows:
                break
            row = json.loads(line)
            if not known_dti(row):
                continue
            aff = float(row.get("affinity_label") or 0.0)
            rows.append(
                (
                    str(row.get("drug_id", "")),
                    str(row.get("target_id", "")),
                    str(row.get("source", "")),
                    infer_dti(
                        row.get("dti_label"),
                        aff,
                        str(row.get("affinity_rule") or ""),
                    ),
                    aff,
                )
            )
    return rows


def parse_csv(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_int_csv(text: str) -> list[int]:
    return [int(x) for x in parse_csv(text)]


def metric_block(y, pred):
    y = np.asarray(y, dtype=np.int8)
    pred = np.asarray(pred, dtype=np.float64)
    pos = int(y.sum())
    neg = int(len(y) - pos)
    out = {"n": int(len(y)), "pos": pos, "neg": neg}
    if pos and neg:
        out["auroc"] = float(roc_auc_score(y, pred))
        out["auprc"] = float(average_precision_score(y, pred))
    else:
        out["auroc"] = None
        out["auprc"] = None
    return out


def metrics_by_source(y, pred, sources):
    y = np.asarray(y, dtype=np.int8)
    pred = np.asarray(pred, dtype=np.float64)
    sources = np.asarray(sources, dtype=object)
    out = {"overall": metric_block(y, pred), "by_source": {}}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        out["by_source"][source] = metric_block(y[mask], pred[mask])
    return out


def rows_by_source(rows):
    out = defaultdict(list)
    for row in rows:
        out[row[2]].append(row)
    return dict(out)


def quantile_patch_source(base_pred, sources, source: str, source_scores, blend: float = 1.0):
    """Patch one source by replacing its within-source ranking, preserving base distribution."""
    base_pred = np.asarray(base_pred, dtype=np.float64)
    sources = np.asarray(sources, dtype=object)
    source_scores = np.asarray(source_scores, dtype=np.float64)
    out = base_pred.copy()
    idx = np.where(sources == source)[0]
    if len(idx) != len(source_scores):
        raise ValueError(f"{source}: source_scores length {len(source_scores)} != source rows {len(idx)}")
    order = idx[np.argsort(source_scores, kind="mergesort")]
    mapped = base_pred.copy()
    mapped[order] = np.sort(base_pred[idx], kind="mergesort")
    out[idx] = (1.0 - blend) * base_pred[idx] + blend * mapped[idx]
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
