#!/usr/bin/env python3
"""Aggregate the corrected Exp05 fair multi-seed Bio-iLORA ablation.

The script intentionally separates:
- internal/yamanishi DTI metrics,
- CSAR DTA overlap-only metrics used for the DTA comparison table,
- all-CSAR metrics kept only as a diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def finite(value: Any) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def flatten_eval(path: Path) -> dict[str, Any]:
    data = read_json(path)
    dti = data.get("dti") or {}
    if not data or not (dti or data.get("dta_measured")) or not data.get("num_samples"):
        raise ValueError(f"{path}: missing or empty evaluation")
    subset = next((k for k in ("dta_measured", "dta_positive_only", "dta_all") if k in data), "missing")
    dta = data.get(subset) or {}
    return {
        "architecture": data.get("checkpoint_architecture_version", "unversioned"),
        "training_seed": data.get("training_seed"),
        "checkpoint_step": data.get("checkpoint_step"),
        "dta_subset": subset,
        "normalization": data.get("dta_normalization_path"),
        "threshold": finite(dti.get("threshold")),
        "fixed_f1": finite(dti.get("f1")),
        "n": data.get("num_dti_samples", data.get("num_samples")) if dti else dta.get("num_samples"),
        "positive": data.get("num_positive"),
        "negative": data.get("num_negative"),
        "auroc": finite(dti.get("auroc")),
        "auprc": finite(dti.get("auprc")),
        "best_f1": finite((dti.get("best_f1_threshold") or {}).get("f1")),
        "rmse": finite(dta.get("rmse")),
        "mae": finite(dta.get("mae")),
        "pearson": finite(dta.get("pearson")),
        "spearman": finite(dta.get("spearman")),
        "ci": finite(dta.get("ci")),
    }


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
    return float((xx * yy).sum() / den)


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return None
    return corr(rank_values(x[mask]), rank_values(y[mask]))


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray, max_pairs: int = 200000) -> float | None:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask].astype(float)
    y_pred = y_pred[mask].astype(float)
    n = len(y_true)
    if n < 2:
        return None
    total_pairs = n * (n - 1) // 2
    rng = np.random.default_rng(20260620)
    if total_pairs <= max_pairs:
        pairs = ((i, j) for i in range(n) for j in range(i + 1, n))
    else:
        pairs = ((int(rng.integers(0, n)), int(rng.integers(0, n))) for _ in range(max_pairs))
    concordant = 0.0
    comparable = 0
    for i, j in pairs:
        if i == j or y_true[i] == y_true[j]:
            continue
        comparable += 1
        dt = y_true[i] - y_true[j]
        dp = y_pred[i] - y_pred[j]
        if dp == 0:
            concordant += 0.5
        elif dt * dp > 0:
            concordant += 1.0
    return float(concordant / comparable) if comparable else None


def dta_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask].astype(float)
    y_pred = y_pred[mask].astype(float)
    if len(y_true) == 0:
        return {"n": 0, "rmse": None, "mae": None, "pearson": None, "spearman": None, "ci": None, "sd": None, "bias": None}
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
        "pearson": corr(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
        "sd": float(np.std(err)),
        "bias": float(np.mean(err)),
    }


def load_csar_overlap_index(path: Path) -> dict[str, bool]:
    out: dict[str, bool] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pid = str(row.get("pair_id") or "")
            if pid:
                out[pid] = str(row.get("pdbbind_index_overlap", "")).lower() in {"1", "true", "yes"}
    return out


def load_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def aggregate_values(rows: list[dict[str, Any]], group_keys: list[str], metric_keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in group_keys), []).append(row)
    out = []
    for key, items in sorted(groups.items()):
        agg = {k: v for k, v in zip(group_keys, key)}
        if len({str(item["seed"]) for item in items}) != len(items):
            raise ValueError(f"duplicate seed in {key}")
        for field in ("architecture", "dta_subset", "normalization", "threshold", "n"):
            values = {item.get(field) for item in items}
            if len(values) > 1:
                raise ValueError(f"inconsistent {field} in {key}")
            if field in items[0]:
                agg[field] = items[0][field]
        agg["seeds"] = ",".join(str(x.get("seed")) for x in items)
        agg["seed_count"] = len(items)
        for metric in metric_keys:
            vals = np.array([float(x[metric]) for x in items if x.get(metric) not in (None, "") and math.isfinite(float(x[metric]))], dtype=float)
            agg[f"{metric}_count"] = len(vals)
            if len(vals):
                agg[f"{metric}_mean"] = float(vals.mean())
                agg[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
            else:
                agg[f"{metric}_mean"] = None
                agg[f"{metric}_std"] = None
        out.append(agg)
    return out


def load_run_config(exp_dir: Path) -> dict[str, Any]:
    return read_json(exp_dir / "outputs" / "run_config.json")


def parse_efficiency_row(log_path: Path, model: str, seed: str, nproc: int) -> dict[str, Any]:
    rows = read_json_lines(log_path)
    param = next((row for row in rows if row.get("event") == "model_parameters"), {})
    step_rows = [row for row in rows if row.get("step") is not None and row.get("elapsed_sec") is not None]
    last = step_rows[-1] if step_rows else {}
    seconds = finite(last.get("elapsed_sec")) or 0.0
    return {
        "model": model,
        "seed": seed,
        "train_log": str(log_path),
        "total_parameters": param.get("total_parameters"),
        "trainable_parameters": param.get("trainable_parameters"),
        "trainable_ratio": param.get("trainable_ratio"),
        "train_steps": last.get("step"),
        "train_seconds": seconds if seconds else None,
        "gpu_count": nproc,
        "gpu_hours": (seconds * max(nproc, 1) / 3600.0) if seconds else None,
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return "-"
    try:
        x = float(value)
    except Exception:
        return str(value)
    return f"{x:.{digits}f}" if math.isfinite(x) else "-"


def write_report(exp_dir: Path, dti_summary: list[dict[str, Any]], dta_summary: list[dict[str, Any]]) -> None:
    lines = [
        "# Experiment 05 Report: Fair Unified Bio-iLORA Mechanism",
        "",
        f"Checkpoint architecture: {dti_summary[0]['architecture']}. Unversioned results are historical only.",
        "Review per-seed CSVs for DTA scope, thresholds and effective metric counts. Warm splits do not establish cold-start performance.",
        "",
        "### 3.1 DTI multi-seed summary",
        "",
        "| model | split | seeds | AUROC | AUPRC | Fixed F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in dti_summary:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['seed_count']} | "
            f"{fmt(row.get('auroc_mean'))}±{fmt(row.get('auroc_std'))} | "
            f"{fmt(row.get('auprc_mean'))}±{fmt(row.get('auprc_std'))} | "
            f"{fmt(row.get('fixed_f1_mean'))}±{fmt(row.get('fixed_f1_std'))} |"
        )
    lines.extend([
        "",
        "### 3.2 DTA overlap-only multi-seed summary",
        "",
        "| model | subset | seeds | RMSE | MAE | Pearson | CI |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in dta_summary:
        lines.append(
            f"| {row['model']} | {row['subset']} | {row['seed_count']} | "
            f"{fmt(row.get('rmse_mean'))}±{fmt(row.get('rmse_std'))} | "
            f"{fmt(row.get('mae_mean'))}±{fmt(row.get('mae_std'))} | "
            f"{fmt(row.get('pearson_mean'))}±{fmt(row.get('pearson_std'))} | "
            f"{fmt(row.get('ci_mean'))}±{fmt(row.get('ci_std'))} |"
        )
    efficiency_path = exp_dir / "tables" / "fair_unified_efficiency_summary.csv"
    efficiency_rows = []
    if efficiency_path.exists():
        with efficiency_path.open(newline="", encoding="utf-8") as fh:
            efficiency_rows = list(csv.DictReader(fh))
    lines.extend([
        "",
        "### 3.3 Parameter and runtime summary",
        "",
        "| model | seeds | trainable params | trainable ratio | GPU-hours |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    if not efficiency_rows:
        lines.append("| pending | - | - | - | - |")
    for row in efficiency_rows:
        lines.append(
            f"| {row.get('model')} | {row.get('seed_count')} | {fmt(row.get('trainable_parameters_mean'), 0)} | "
            f"{fmt(row.get('trainable_ratio_mean'))} | {fmt(row.get('gpu_hours_mean'))}±{fmt(row.get('gpu_hours_std'))} |"
        )
    lines.append("CSAR exact-ID overlap is a diagnostic subset. Check training membership independently.")
    exp_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (exp_dir / "EXPERIMENT_REPORT.md").write_text(text, encoding="utf-8")
    (exp_dir / "results.md").write_text(text, encoding="utf-8")
    (exp_dir / "chapter.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", default="results/exp05_fair_unified_ablation")
    parser.add_argument("--experiment-dir", default="experiments/05_bio_ilora_mechanism")
    parser.add_argument("--csar-overlap-csv", default="results/current_best_csar_overlap/csar_predictions.csv")
    args = parser.parse_args()

    result_root = ROOT / args.result_root
    exp_dir = ROOT / args.experiment_dir
    table_dir = exp_dir / "tables"
    figure_dir = exp_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    dti_rows: list[dict[str, Any]] = []
    dta_rows: list[dict[str, Any]] = []
    efficiency_rows: list[dict[str, Any]] = []
    overlap_index = load_csar_overlap_index(ROOT / args.csar_overlap_csv)
    run_config = load_run_config(exp_dir)
    nproc = int(run_config.get("nproc_per_node") or 1)
    log_dir = exp_dir / "logs"

    runs = sorted(result_root.glob("*/seed_*"))
    if not runs:
        raise ValueError(f"no seed runs in {result_root}")
    seeds = run_config.get("seeds")
    expected = set(str(seeds).replace(" ", "").split(",")) if isinstance(seeds, str) and seeds else {p.name[5:] for p in runs}
    if isinstance(seeds, list):
        expected = set(map(str, seeds))
    for model_dir in {p.parent for p in runs}:
        if {p.name[5:] for p in runs if p.parent == model_dir} != expected:
            raise ValueError(f"incomplete or unexpected seed set in {model_dir}, expected {sorted(expected)}")
    for run_dir in runs:
        model = run_dir.parent.name
        seed = run_dir.name.replace("seed_", "")
        efficiency_rows.append(parse_efficiency_row(log_dir / f"{model}.seed{seed}.train.log", model, seed, nproc))
        for split, filename in [("internal_valid", "eval_unified_valid.json"), ("yamanishi_warm", "eval_yamanishi_warm_test.json")]:
            row = {"model": model, "seed": seed, "split": split}
            row.update(flatten_eval(run_dir / filename))
            if row["training_seed"] is not None and str(row["training_seed"]) != seed:
                raise ValueError(f"{run_dir}: checkpoint seed differs from directory")
            dti_rows.append(row)
        pred = load_npz(run_dir / "predictions_csar_dta_test.npz")
        if pred is None:
            continue
        pair_ids = np.array([str(x) for x in pred["unified_pair_id"].tolist()], dtype=object)
        y_true = pred["dta_label"].astype(float)
        y_pred = pred["dta_prediction"].astype(float)
        if len(set(pair_ids)) != len(pair_ids) or set(pair_ids) - overlap_index.keys():
            raise ValueError(f"{run_dir}: duplicate or unmatched CSAR IDs")
        overlap = np.array([overlap_index[pid] for pid in pair_ids], dtype=bool)
        measured = pred.get("dta_weight", np.ones(len(pair_ids))) > 0
        if not (pair_ids.shape == measured.shape == y_true.shape == y_pred.shape):
            raise ValueError(f"{run_dir}: inconsistent CSAR array shapes")
        for subset, mask in {
            "overlap_only_exact_pdb_id": overlap,
            "all_csar_diagnostic": np.ones(len(pair_ids), dtype=bool),
            "uncovered_only_diagnostic": ~overlap,
        }.items():
            row = {"model": model, "seed": seed, "subset": subset}
            mask = mask & measured
            row.update(dta_metrics(y_true[mask], y_pred[mask]))
            dta_rows.append(row)

    if len({r["architecture"] for r in dti_rows}) != 1:
        raise ValueError("cannot mix checkpoint architecture versions")
    if dta_rows and len(dta_rows) != len(runs) * 3:
        raise ValueError("incomplete CSAR predictions across runs")
    write_csv(table_dir / "fair_unified_seed_metrics.csv", dti_rows)
    write_csv(table_dir / "fair_unified_dta_overlap_only_seed_metrics.csv", dta_rows)
    write_csv(table_dir / "fair_unified_efficiency_seed_metrics.csv", efficiency_rows)
    dti_summary = aggregate_values(dti_rows, ["model", "split"], ["auroc", "auprc", "fixed_f1", "best_f1", "rmse", "mae", "pearson", "ci"])
    dta_summary = aggregate_values(
        [r for r in dta_rows if r.get("subset") == "overlap_only_exact_pdb_id"],
        ["model", "subset"],
        ["rmse", "mae", "pearson", "spearman", "ci", "sd", "bias"],
    )
    efficiency_summary = aggregate_values(
        efficiency_rows,
        ["model"],
        ["total_parameters", "trainable_parameters", "trainable_ratio", "train_seconds", "gpu_hours"],
    )
    write_csv(table_dir / "fair_unified_dti_summary.csv", dti_summary)
    write_csv(table_dir / "fair_unified_dta_overlap_only_summary.csv", dta_summary)
    write_csv(table_dir / "fair_unified_efficiency_summary.csv", efficiency_summary)
    write_report(exp_dir, dti_summary, dta_summary)
    print(json.dumps({"dti_rows": len(dti_rows), "dta_rows": len(dta_rows), "experiment_dir": str(exp_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
