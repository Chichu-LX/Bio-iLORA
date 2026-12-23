#!/usr/bin/env python3
"""Build overlap-only DTI/DTA ablation tables from per-sample predictions.

The overlap-only setting is intentionally reported as an in-distribution /
leakage-aware diagnostic:

* DTI overlap is defined against the training graph by exact pair, seen drug,
  and seen target membership.
* DTA CSAR overlap is defined by exact CSAR PDB-ID presence in the PDBbind
  refined/general index table exported by the overlap-aware baseline.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def stream_jsonl(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    for path in paths:
        if not path.exists():
            continue
        with open_text(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def rank_values(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        ranks[order[i : j + 1]] = rank
        i = j + 1
    return ranks


def corr(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    xx = x[mask].astype(float)
    yy = y[mask].astype(float)
    xx = xx - xx.mean()
    yy = yy - yy.mean()
    den = float(np.sqrt((xx * xx).sum() * (yy * yy).sum()))
    if den <= 0:
        return None
    return finite(float((xx * yy).sum() / den))


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    return corr(rank_values(x[mask].astype(float)), rank_values(y[mask].astype(float)))


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = labels.astype(int)
    pos = int(labels.sum())
    neg = int(len(labels) - pos)
    if pos == 0 or neg == 0:
        return None
    ranks = rank_values(scores.astype(float))
    pos_rank_sum = float(ranks[labels == 1].sum())
    return finite((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def auprc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = labels.astype(int)
    pos = int(labels.sum())
    if pos == 0:
        return None
    order = np.argsort(scores.astype(float))[::-1]
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for idx in order:
        if labels[idx] == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / pos
        precision = tp / max(tp + fp, 1)
        area += precision * (recall - prev_recall)
        prev_recall = recall
    return finite(area)


def best_f1(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    labels = labels.astype(int)
    if len(labels) == 0:
        return {"threshold": None, "f1": None, "precision": None, "recall": None, "accuracy": None}
    candidates = np.unique(scores.astype(float))
    if len(candidates) > 2000:
        candidates = candidates[np.linspace(0, len(candidates) - 1, 2000).astype(int)]
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0}
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        tp = int(((labels == 1) & (pred == 1)).sum())
        tn = int(((labels == 0) & (pred == 0)).sum())
        fp = int(((labels == 0) & (pred == 1)).sum())
        fn = int(((labels == 1) & (pred == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > float(best["f1"]):
            best = {
                "threshold": float(threshold),
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "accuracy": float((tp + tn) / max(len(labels), 1)),
            }
    return best


def dti_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(int)
    scores = scores.astype(float)
    f1 = best_f1(labels, scores)
    return {
        "n": int(len(labels)),
        "positive": int(labels.sum()),
        "negative": int(len(labels) - labels.sum()),
        "positive_rate": float(labels.mean()) if len(labels) else None,
        "auroc": auroc(labels, scores),
        "auprc": auprc(labels, scores),
        "best_f1": f1["f1"],
        "best_threshold": f1["threshold"],
        "precision_at_best_f1": f1["precision"],
        "recall_at_best_f1": f1["recall"],
        "accuracy_at_best_f1": f1["accuracy"],
        "prob_mean": finite(float(np.nanmean(scores))) if len(scores) else None,
        "prob_sd": finite(float(np.nanstd(scores))) if len(scores) else None,
    }


def dta_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    err = y_pred - y_true
    if len(y_true) == 0:
        return {
            "n": 0,
            "rmse": None,
            "mae": None,
            "pearson": None,
            "spearman": None,
            "sd": None,
            "bias": None,
            "label_mean": None,
            "prediction_mean": None,
        }
    return {
        "n": int(len(y_true)),
        "rmse": finite(float(np.sqrt(np.mean(err * err)))),
        "mae": finite(float(np.mean(np.abs(err)))),
        "pearson": corr(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
        "sd": finite(float(np.std(err))),
        "bias": finite(float(np.mean(err))),
        "label_mean": finite(float(np.mean(y_true))),
        "prediction_mean": finite(float(np.mean(y_pred))),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def fmt(value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return "-"
    try:
        x = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(x):
        return "-"
    return f"{x:.{digits}f}"


def escape(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def draw_heatmap(path: Path, title: str, rows: list[str], cols: list[str], values: list[list[float | None]], lower_is_better: set[int] | None = None) -> None:
    lower_is_better = lower_is_better or set()
    w = max(860, 230 + 120 * len(cols))
    h = max(320, 115 + 34 * len(rows))
    scored: list[list[float | None]] = []
    for row in values:
        out_row: list[float | None] = []
        for j, value in enumerate(row):
            if value is None or not math.isfinite(float(value)):
                out_row.append(None)
            else:
                out_row.append(-float(value) if j in lower_is_better else float(value))
        scored.append(out_row)
    flat = [v for row in scored for v in row if v is not None and math.isfinite(v)]
    vmin, vmax = (min(flat), max(flat)) if flat else (0.0, 1.0)
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1.0
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.title{font-size:20px;font-weight:700}.small{font-size:11px}.lab{font-size:12px;font-weight:700}</style>',
        f'<text class="title" x="34" y="38">{escape(title)}</text>',
        '<text class="small" x="34" y="60">Higher color intensity means better within the overlap-only diagnostic subset.</text>',
    ]
    left, top, cell_w, cell_h = 230, 94, 112, 28
    for j, col in enumerate(cols):
        x = left + j * cell_w + 4
        body.append(f'<text class="small" x="{x}" y="{top-14}" transform="rotate(-28 {x},{top-14})">{escape(col)}</text>')
    for i, row_name in enumerate(rows):
        y = top + i * cell_h
        body.append(f'<text class="lab" x="18" y="{y+18}">{escape(row_name[:34])}</text>')
        for j, raw in enumerate(values[i]):
            x = left + j * cell_w
            score = scored[i][j]
            if score is None:
                color, label = "#eeeeee", "-"
            else:
                t = (score - vmin) / (vmax - vmin)
                r = int(43 + 198 * t)
                g = int(91 + 116 * (1 - abs(t - 0.45)))
                b = int(130 + 45 * (1 - t))
                color, label = f"rgb({r},{g},{b})", fmt(raw, 3)
            body.append(f'<rect x="{x}" y="{y}" width="{cell_w-5}" height="{cell_h-4}" rx="6" fill="{color}" opacity="0.9"/>')
            body.append(f'<text class="small" x="{x+8}" y="{y+18}">{label}</text>')
    body.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8")


def train_index(paths: list[Path]) -> dict[str, set[Any]]:
    pairs: set[tuple[str, str]] = set()
    drugs: set[str] = set()
    targets: set[str] = set()
    pair_ids: set[str] = set()
    for row in stream_jsonl(paths):
        drug = str(row.get("drug_id", ""))
        target = str(row.get("target_id", ""))
        pair_id = str(row.get("unified_pair_id", ""))
        if drug and target:
            pairs.add((drug, target))
        if drug:
            drugs.add(drug)
        if target:
            targets.add(target)
        if pair_id:
            pair_ids.add(pair_id)
    return {"pairs": pairs, "drugs": drugs, "targets": targets, "pair_ids": pair_ids}


def load_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def str_array(data: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in data:
        return np.array([""] * len(next(iter(data.values()))), dtype=object)
    return data[key].astype(str)


def known_dti_prediction_specs() -> list[dict[str, str]]:
    specs = [
        {
            "model": "Bio-iLORA V4 full",
            "dataset": "internal_valid",
            "path": "results/step13_v4_routing_ilora/predictions_unified_valid.npz",
            "train_scope": "unified",
        },
        {
            "model": "Bio-iLORA V4 full",
            "dataset": "yamanishi_warm",
            "path": "results/step13_v4_routing_ilora/predictions_yamanishi_warm.npz",
            "train_scope": "yamanishi",
        },
    ]
    for mode in ["small_only", "macro_only", "no_bias", "edge_shuffle"]:
        base = f"results/publication_required/graph_ablation/v4_{mode}"
        specs.extend(
            [
                {"model": f"V4 graph {mode}", "dataset": "internal_valid", "path": f"{base}/predictions_unified_valid.npz", "train_scope": "unified"},
                {"model": f"V4 graph {mode}", "dataset": "yamanishi_warm", "path": f"{base}/predictions_yamanishi_warm_test.npz", "train_scope": "yamanishi"},
            ]
        )
    for name, dirname in [
        ("Static LoRA", "static_lora"),
        ("Token-pooled dynamic LoRA", "token_pooled_dynamic_lora"),
        ("V4 no Poisson KL", "v4_no_poisson_kl"),
        ("V4 no Laplace KL", "v4_no_laplace_kl"),
        ("V4 experts=2", "v4_experts2"),
        ("V4 experts=8", "v4_experts8"),
    ]:
        base = f"results/publication_required/ilora_ablation/{dirname}"
        specs.append({"model": name, "dataset": "internal_valid", "path": f"{base}/predictions_unified_valid.npz", "train_scope": "unified"})
    return specs


def dti_overlap_rows(indexes: dict[str, dict[str, set[Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in known_dti_prediction_specs():
        path = ROOT / spec["path"]
        data = load_npz(path)
        if data is None:
            rows.append(
                {
                    "model": spec["model"],
                    "dataset": spec["dataset"],
                    "subset": "pending_predictions",
                    "prediction_path": spec["path"],
                    "status": "missing",
                }
            )
            continue
        labels = data["dti_label"].astype(int)
        scores = data["dti_probability"].astype(float)
        drugs = str_array(data, "drug_id")
        targets = str_array(data, "target_id")
        idx = indexes[spec["train_scope"]]
        pair_seen = np.array([(d, t) in idx["pairs"] for d, t in zip(drugs, targets)], dtype=bool)
        drug_seen = np.array([d in idx["drugs"] for d in drugs], dtype=bool)
        target_seen = np.array([t in idx["targets"] for t in targets], dtype=bool)
        masks = {
            "all": np.ones(len(labels), dtype=bool),
            "overlap_only_exact_pair": pair_seen,
            "overlap_only_seen_drug_and_target": drug_seen & target_seen,
            "seen_drug_and_target_not_pair": (drug_seen & target_seen) & ~pair_seen,
            "seen_drug_only": drug_seen & ~target_seen,
            "seen_target_only": target_seen & ~drug_seen,
            "uncovered_no_seen_drug_or_target": ~drug_seen & ~target_seen,
        }
        for subset, mask in masks.items():
            mask = mask & (data.get("dti_weight", labels >= 0) > 0)
            if int(mask.sum()) == 0:
                metric = {"n": 0}
            else:
                metric = dti_metrics(labels[mask], scores[mask])
            rows.append(
                {
                    "model": spec["model"],
                    "dataset": spec["dataset"],
                    "subset": subset,
                    "prediction_path": spec["path"],
                    "status": "complete",
                    "train_scope": spec["train_scope"],
                    **metric,
                }
            )
    return rows


def read_csar_overlap_index(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pair_id = str(row.get("pair_id", ""))
            if not pair_id:
                continue
            overlap = str(row.get("pdbbind_index_overlap", "")).lower() in {"1", "true", "yes"}
            out[pair_id] = {
                "pdb_id": str(row.get("pdb_id", "")).lower(),
                "pdbbind_index_overlap": overlap,
                "y_true": to_float(row.get("y_true")),
                "pred_pdbbind_index_or_mean": to_float(row.get("pred_pdbbind_index_or_mean")),
                "pred_pdbbind_index_or_fallback": to_float(row.get("pred_pdbbind_index_or_fallback")),
                "fallback_pred": to_float(row.get("fallback_pred")),
            }
    return out


def to_float(value: Any) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def parse_csar_set(pair_id: str) -> str:
    parts = pair_id.split(":")
    for part in parts:
        if part.lower() in {"set1", "set2"}:
            return part.lower()
    return ""


def known_dta_prediction_specs() -> list[dict[str, str]]:
    specs = [{"model": "Bio-iLORA V4 full", "path": "results/step13_v4_routing_ilora/predictions_csar_dta.npz"}]
    for mode in ["small_only", "macro_only", "no_bias", "edge_shuffle"]:
        specs.append({"model": f"V4 graph {mode}", "path": f"results/publication_required/graph_ablation/v4_{mode}/predictions_csar_dta_test.npz"})
    for name, dirname in [
        ("Static LoRA", "static_lora"),
        ("Token-pooled dynamic LoRA", "token_pooled_dynamic_lora"),
        ("V4 no Poisson KL", "v4_no_poisson_kl"),
        ("V4 no Laplace KL", "v4_no_laplace_kl"),
        ("V4 experts=2", "v4_experts2"),
        ("V4 experts=8", "v4_experts8"),
    ]:
        specs.append({"model": name, "path": f"results/publication_required/ilora_ablation/{dirname}/predictions_csar_dta_test.npz"})
    return specs


def add_dta_subset_rows(rows: list[dict[str, Any]], model: str, path: str, pair_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, overlap_index: dict[str, dict[str, Any]]) -> None:
    overlaps = np.array([bool(overlap_index.get(pid, {}).get("pdbbind_index_overlap", False)) for pid in pair_ids], dtype=bool)
    sets = np.array([parse_csar_set(pid) for pid in pair_ids], dtype=object)
    masks = {
        "all_csar": np.ones(len(pair_ids), dtype=bool),
        "overlap_only_exact_pdb_id": overlaps,
        "uncovered_only_no_pdb_id_overlap": ~overlaps,
        "set1_all": sets == "set1",
        "set2_all": sets == "set2",
        "set1_overlap_only": (sets == "set1") & overlaps,
        "set2_overlap_only": (sets == "set2") & overlaps,
        "set1_uncovered_only": (sets == "set1") & ~overlaps,
        "set2_uncovered_only": (sets == "set2") & ~overlaps,
    }
    for subset, mask in masks.items():
        metric = dta_metrics(y_true[mask], y_pred[mask]) if int(mask.sum()) else dta_metrics(np.array([]), np.array([]))
        rows.append(
            {
                "model": model,
                "dataset": "csar_nrc_hiq",
                "subset": subset,
                "prediction_path": path,
                "status": "complete",
                **metric,
            }
        )


def dta_overlap_rows(overlap_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in known_dta_prediction_specs():
        path = ROOT / spec["path"]
        data = load_npz(path)
        if data is None:
            rows.append(
                {
                    "model": spec["model"],
                    "dataset": "csar_nrc_hiq",
                    "subset": "pending_predictions",
                    "prediction_path": spec["path"],
                    "status": "missing",
                }
            )
            continue
        pair_ids = str_array(data, "unified_pair_id")
        add_dta_subset_rows(rows, spec["model"], spec["path"], pair_ids, data["dta_label"].astype(float), data["dta_prediction"].astype(float), overlap_index)

    if overlap_index:
        pair_ids = np.array(list(overlap_index.keys()), dtype=object)
        y_true = np.array([overlap_index[pid].get("y_true", np.nan) for pid in pair_ids], dtype=float)
        for pred_key, model_name in [
            ("pred_pdbbind_index_or_fallback", "PDBbind-index overlap-aware reference"),
            ("pred_pdbbind_index_or_mean", "PDBbind-index mean-fill reference"),
            ("fallback_pred", "Bio-iLORA fallback from overlap reference"),
        ]:
            y_pred = np.array([overlap_index[pid].get(pred_key, np.nan) for pid in pair_ids], dtype=float)
            add_dta_subset_rows(rows, model_name, "results/current_best_csar_overlap/csar_predictions.csv", pair_ids, y_true, y_pred, overlap_index)
    return rows


def write_markdown(path: Path, title: str, note: str, rows: list[dict[str, Any]], fields: list[str], csv_rel: str, fig_rel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    md = [f"# {title}", "", "## Definition", "", note, "", "## Key Rows", ""]
    md.append("| " + " | ".join(fields) + " |")
    md.append("|" + "|".join(["---"] * len(fields)) + "|")
    for row in rows[:40]:
        md.append("| " + " | ".join(fmt(row.get(field)) if field not in {"model", "dataset", "subset", "status"} else str(row.get(field, "")) for field in fields) + " |")
    md.extend(["", "## Outputs", "", f"- `{csv_rel}`", f"- `{fig_rel}`"])
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def top_rows(rows: list[dict[str, Any]], subset_names: set[str], sort_key: str, lower: bool = False) -> list[dict[str, Any]]:
    chosen = [r for r in rows if r.get("subset") in subset_names and r.get("status") == "complete" and r.get(sort_key) not in (None, "")]
    return sorted(chosen, key=lambda r: float(r.get(sort_key)), reverse=not lower)


def run(args: argparse.Namespace) -> dict[str, Any]:
    unified_train = [ROOT / p for p in args.unified_train.split(",") if p]
    yamanishi_train = [ROOT / p for p in args.yamanishi_train.split(",") if p]
    indexes = {
        "unified": train_index(unified_train),
        "yamanishi": train_index(yamanishi_train),
    }
    overlap_index = read_csar_overlap_index(ROOT / args.csar_overlap_csv)

    dti_rows = dti_overlap_rows(indexes)
    dta_rows = dta_overlap_rows(overlap_index)

    dti_out = EXP / "03_cross_graph_interaction_map"
    dta_out = EXP / "08_3d_pocket_structure"
    write_csv(dti_out / "tables/dti_overlap_only_ablation.csv", dti_rows)
    write_csv(dta_out / "tables/dta_overlap_only_ablation.csv", dta_rows)

    dti_focus = top_rows(dti_rows, {"overlap_only_exact_pair", "overlap_only_seen_drug_and_target", "seen_drug_and_target_not_pair"}, "auprc")
    dta_focus = top_rows(dta_rows, {"overlap_only_exact_pdb_id", "set1_overlap_only", "set2_overlap_only"}, "rmse", lower=True)
    draw_heatmap(
        dti_out / "figures/dti_overlap_only_ablation_matrix.svg",
        "DTI Overlap-Only Ablation Matrix",
        [f"{r['model']} / {r['dataset']} / {r['subset']}" for r in dti_focus[:18]],
        ["AUROC", "AUPRC", "F1", "n(k)"],
        [[to_float(r.get("auroc")), to_float(r.get("auprc")), to_float(r.get("best_f1")), (to_float(r.get("n")) or 0.0) / 1000.0] for r in dti_focus[:18]],
    )
    draw_heatmap(
        dta_out / "figures/dta_overlap_only_ablation_matrix.svg",
        "CSAR DTA Overlap-Only Ablation Matrix",
        [f"{r['model']} / {r['subset']}" for r in dta_focus[:18]],
        ["RMSE", "MAE", "Pearson", "SD", "n"],
        [[to_float(r.get("rmse")), to_float(r.get("mae")), to_float(r.get("pearson")), to_float(r.get("sd")), to_float(r.get("n"))] for r in dta_focus[:18]],
        lower_is_better={0, 1, 3},
    )

    dti_note = (
        "DTI overlap-only uses train-set membership: exact pair overlap, seen-drug+seen-target, "
        "and entity-level overlap slices. These rows diagnose in-distribution memorization/control behavior "
        "and should not be described as cold-start generalization."
    )
    dta_note = (
        "CSAR DTA overlap-only uses exact PDB-ID overlap with the PDBbind index. "
        "It is a structure-overlap diagnostic / upper-bound control, reported separately from uncovered CSAR rows."
    )
    write_markdown(
        dti_out / "overlap_only_results.md",
        "Experiment 03 Overlap-Only DTI Ablation",
        dti_note,
        dti_focus,
        ["model", "dataset", "subset", "n", "positive", "negative", "auroc", "auprc", "best_f1"],
        "tables/dti_overlap_only_ablation.csv",
        "figures/dti_overlap_only_ablation_matrix.svg",
    )
    write_markdown(
        dta_out / "overlap_only_results.md",
        "Experiment 08 Overlap-Only CSAR DTA Ablation",
        dta_note,
        dta_focus,
        ["model", "subset", "n", "rmse", "mae", "pearson", "spearman", "sd", "bias"],
        "tables/dta_overlap_only_ablation.csv",
        "figures/dta_overlap_only_ablation_matrix.svg",
    )

    manifest = {
        "dti_rows": len(dti_rows),
        "dta_rows": len(dta_rows),
        "dti_complete_rows": sum(1 for r in dti_rows if r.get("status") == "complete"),
        "dta_complete_rows": sum(1 for r in dta_rows if r.get("status") == "complete"),
        "unified_train_pairs": len(indexes["unified"]["pairs"]),
        "unified_train_drugs": len(indexes["unified"]["drugs"]),
        "unified_train_targets": len(indexes["unified"]["targets"]),
        "yamanishi_train_pairs": len(indexes["yamanishi"]["pairs"]),
        "csar_overlap_index_rows": len(overlap_index),
        "outputs": [
            "experiments/03_cross_graph_interaction_map/tables/dti_overlap_only_ablation.csv",
            "experiments/03_cross_graph_interaction_map/figures/dti_overlap_only_ablation_matrix.svg",
            "experiments/03_cross_graph_interaction_map/overlap_only_results.md",
            "experiments/08_3d_pocket_structure/tables/dta_overlap_only_ablation.csv",
            "experiments/08_3d_pocket_structure/figures/dta_overlap_only_ablation_matrix.svg",
            "experiments/08_3d_pocket_structure/overlap_only_results.md",
        ],
    }
    out = ROOT / "results/publication_required/overlap_only/manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unified-train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--yamanishi-train", default="data/06_external/step7/yamanishi_08_warm_train.jsonl.gz")
    parser.add_argument("--csar-overlap-csv", default="results/current_best_csar_overlap/csar_predictions.csv")
    args = parser.parse_args()
    manifest = run(args)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
