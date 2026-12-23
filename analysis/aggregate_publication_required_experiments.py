#!/usr/bin/env python3
"""Aggregate strict publication-required runs into experiment folders."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def escape(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt(value: Any, digits: int = 4) -> str:
    if value in ("", None):
        return "-"
    try:
        x = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(x):
        return "-"
    return f"{x:.{digits}f}"


def flatten_eval(path: Path) -> dict[str, Any]:
    m = read_json(path, {})
    dti = m.get("dti") or {}
    dta = (
        m.get("dta_measured")
        or m.get("dta_positive_only")
        or m.get("dta_all")
        or {}
    )
    row = {
        "samples": m.get("num_samples", ""),
        "positive": m.get("num_positive", ""),
        "negative": m.get("num_negative", ""),
        "auroc": dti.get("auroc", ""),
        "auprc": dti.get("auprc", ""),
        "best_f1": ((dti.get("best_f1_threshold") or {}).get("f1", "")),
        "rmse": dta.get("rmse", ""),
        "mae": dta.get("mae", ""),
        "pearson": dta.get("pearson", ""),
        "spearman": dta.get("spearman", ""),
        "ci": dta.get("ci", ""),
    }
    for key in ["routing_entropy", "routing_max_prob", "routing_margin", "poisson_kl", "laplace_kl", "latent_edge_density"]:
        if isinstance(m.get(key), dict):
            row[f"{key}_mean"] = m[key].get("mean", "")
    return row


def draw_matrix(path: Path, title: str, rows: list[str], cols: list[str], values: list[list[float | None]]) -> None:
    w = max(760, 150 + 120 * len(cols))
    h = max(320, 115 + 46 * len(rows))
    vals = [v for row in values for v in row if v is not None and math.isfinite(v)]
    vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1.0
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.title{font-size:20px;font-weight:700}.small{font-size:11px}.lab{font-size:12px;font-weight:700}</style>',
        f'<text class="title" x="34" y="36">{escape(title)}</text>',
    ]
    left, top, cell_w, cell_h = 150, 80, 108, 34
    for j, col in enumerate(cols):
        x = left + j * cell_w + 8
        body.append(f'<text class="small" x="{x}" y="{top-18}" transform="rotate(-32 {x},{top-18})">{escape(col)}</text>')
    for i, row_name in enumerate(rows):
        y = top + i * cell_h
        body.append(f'<text class="lab" x="18" y="{y+22}">{escape(row_name[:22])}</text>')
        for j, value in enumerate(values[i]):
            x = left + j * cell_w
            if value is None or not math.isfinite(value):
                color = "#eeeeee"
                label = "-"
            else:
                t = (value - vmin) / (vmax - vmin)
                r = int(70 + 170 * t)
                g = int(125 + 80 * (1 - abs(t - 0.5) * 2))
                b = int(170 - 110 * t)
                color = f"rgb({r},{g},{b})"
                label = fmt(value, 3)
            body.append(f'<rect x="{x}" y="{y}" width="{cell_w-4}" height="{cell_h-4}" rx="6" fill="{color}" opacity="0.88"/>')
            body.append(f'<text class="small" x="{x+10}" y="{y+21}">{label}</text>')
    body.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8")


def draw_scatter(path: Path, title: str, points: list[tuple[float, float, str, float]]) -> None:
    if not points:
        return
    w, h = 860, 560
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx = xmax - xmin or 1.0
    dy = ymax - ymin or 1.0
    def sx(x: float) -> float:
        return 70 + (x - xmin) / dx * 690
    def sy(y: float) -> float:
        return h - 70 - (y - ymin) / dy * 410
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.title{font-size:20px;font-weight:700}.small{font-size:11px}</style>',
        f'<text class="title" x="34" y="38">{escape(title)}</text>',
    ]
    palette = {"bindingdb": "#4c78a8", "pdbbind": "#f58518", "davis": "#54a24b", "kiba": "#b279a2", "yamanishi_08": "#e45756"}
    for x, y, label, size in points:
        body.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="{2.2 + size:.2f}" fill="{palette.get(label, "#777777")}" opacity="0.45"/>')
    lx = 610
    for i, (lab, color) in enumerate(palette.items()):
        body.append(f'<circle cx="{lx}" cy="{86+i*24}" r="6" fill="{color}" opacity="0.7"/>')
        body.append(f'<text class="small" x="{lx+14}" y="{90+i*24}">{escape(lab)}</text>')
    body.append('<text class="small" x="360" y="535">PCA-1 of exported Bio-iLORA fusion embedding</text>')
    body.append('<text class="small" x="12" y="292" transform="rotate(-90 12,292)">PCA-2</text>')
    body.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8")


def update_exp03() -> None:
    base = ROOT / "results/publication_required/graph_ablation"
    modes = [
        ("full_existing_v4", ROOT / "results/step13_v4_routing_ilora"),
        ("small_only", base / "v4_small_only"),
        ("macro_only", base / "v4_macro_only"),
        ("no_bias", base / "v4_no_bias"),
        ("edge_shuffle", base / "v4_edge_shuffle"),
    ]
    rows = []
    for mode, d in modes:
        row = {"graph_setting": mode, "result_dir": str(d.relative_to(ROOT)) if d.exists() else str(d)}
        for split, file in [
            ("internal", "eval_unified_valid.json"),
            ("yamanishi_warm", "eval_yamanishi_warm_test.json"),
            ("csar", "eval_csar_dta_test.json"),
        ]:
            m = flatten_eval(d / file)
            for key, value in m.items():
                row[f"{split}_{key}"] = value
        rows.append(row)
    out = EXP / "03_cross_graph_interaction_map"
    write_csv(out / "tables/graph_ablation.csv", rows)
    draw_matrix(
        out / "figures/graph_perturbation_dominance.svg",
        "Strict Graph Perturbation Dominance",
        [r["graph_setting"] for r in rows],
        ["int AUROC", "int AUPRC", "DTA RMSE", "Yam AUROC"],
        [
            [
                _to_float(r.get("internal_auroc")),
                _to_float(r.get("internal_auprc")),
                _invert(_to_float(r.get("internal_rmse"))),
                _to_float(r.get("yamanishi_warm_auroc")),
            ]
            for r in rows
        ],
    )
    _write_results_table(
        out / "results.md",
        "Experiment 03 Results: Cross-Graph Interaction Map",
        "Completed with strict graph perturbation training/evaluation where available.",
        rows,
        ["graph_setting", "internal_auroc", "internal_auprc", "internal_rmse", "yamanishi_warm_auroc", "csar_rmse"],
        ["tables/graph_ablation.csv", "figures/graph_perturbation_dominance.svg"],
    )


def update_exp05() -> None:
    out = EXP / "05_bio_ilora_mechanism"
    fair_dti = out / "tables/fair_unified_dti_summary.csv"
    fair_dta = out / "tables/fair_unified_dta_overlap_only_summary.csv"
    if fair_dti.exists() or fair_dta.exists():
        # Exp05 is now owned by analysis/aggregate_fair_unified_ablation.py.
        # Do not recreate the legacy mixed-split strict_ilora_ablation table.
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(
        "# Experiment 05 Results: Fair Unified Bio-iLORA Mechanism\n\n"
        "Status: pending fair multi-seed rerun.\n\n"
        "Run `scripts/publication/run_fair_unified_ablation.sh` to generate the official Exp05 tables. "
        "The legacy mixed-split strict ablation is intentionally not regenerated.\n",
        encoding="utf-8",
    )


def update_exp07() -> None:
    base = ROOT / "results/publication_required/cold_splits"
    runs = [
        ("Bio-iLORA V4", "internal", ROOT / "results/step13_v4_routing_ilora/eval_unified_valid.json"),
        ("Bio-iLORA V4 drug-cold", "yamanishi_drug_cold", base / "yamanishi_drug_cold/eval_test.json"),
        ("Bio-iLORA V4 protein-cold", "yamanishi_protein_cold", base / "yamanishi_protein_cold/eval_test.json"),
        ("Bio-iLORA V4 source-heldout Davis", "source_heldout_davis", base / "source_heldout_davis/eval_heldout.json"),
        ("Bio-iLORA V4 source-heldout KIBA", "source_heldout_kiba", base / "source_heldout_kiba/eval_heldout.json"),
        ("Bio-iLORA V4 scaffold-cold", "scaffold_cold", base / "scaffold_cold/eval_heldout.json"),
    ]
    rows = []
    for model, split, path in runs:
        row = {"model": model, "split": split}
        row.update(flatten_eval(path))
        rows.append(row)
    out = EXP / "07_generalization_benchmark"
    write_csv(out / "tables/cold_split_metrics.csv", rows)
    draw_matrix(
        out / "figures/cold_split_surface.svg",
        "Strict Cold/Shift Generalization Surface",
        [r["split"] for r in rows],
        ["AUROC", "AUPRC", "F1", "RMSE score"],
        [[_to_float(r.get("auroc")), _to_float(r.get("auprc")), _to_float(r.get("best_f1")), _invert(_to_float(r.get("rmse")))] for r in rows],
    )
    _write_results_table(
        out / "results.md",
        "Experiment 07 Results: Generalization Benchmark",
        "Completed with strict cold/shift split evaluations where result directories are present.",
        rows,
        ["model", "split", "samples", "auroc", "auprc", "best_f1", "rmse", "mae", "pearson"],
        ["tables/cold_split_metrics.csv", "figures/cold_split_surface.svg"],
    )


def update_exp09_and_exp04() -> None:
    pred_path = ROOT / "results/publication_required/exports/v4_unified_valid_with_routing.npz"
    emb_path = ROOT / "results/publication_required/exports/v4_unified_valid_embeddings.npz"
    out9 = EXP / "09_calibration_uncertainty"
    if pred_path.exists():
        data = np.load(pred_path, allow_pickle=True)
        labels = data["dti_label"].astype(int)
        probs = data["dti_probability"].astype(float)
        entropy = data["routing_entropy"].astype(float)
        known = data.get("dti_weight", labels >= 0) > 0
        labels, probs, entropy = labels[known], probs[known], entropy[known]
        correct = ((probs >= 0.5).astype(int) == labels).astype(float)
        conf = np.maximum(probs, 1.0 - probs)
        error = 1.0 - correct
        rows = [
            {"metric": "routing_entropy_mean", "value": float(np.nanmean(entropy))},
            {"metric": "routing_entropy_std", "value": float(np.nanstd(entropy))},
            {"metric": "confidence_error_corr", "value": _corr(conf, error)},
            {"metric": "entropy_error_corr", "value": _corr(entropy, error)},
            {"metric": "high_conf_error_rate", "value": float(error[conf >= np.nanquantile(conf, 0.8)].mean())},
            {"metric": "low_entropy_error_rate", "value": float(error[entropy <= np.nanquantile(entropy, 0.2)].mean())},
        ]
        write_csv(out9 / "tables/bio_ilora_routing_uncertainty.csv", rows)
        bins = []
        qs = np.nanquantile(entropy, np.linspace(0, 1, 6))
        for i in range(5):
            mask = (entropy >= qs[i]) & (entropy <= qs[i + 1])
            bins.append({
                "entropy_bin": i,
                "min_entropy": float(qs[i]),
                "max_entropy": float(qs[i + 1]),
                "samples": int(mask.sum()),
                "error_rate": float(error[mask].mean()) if mask.any() else "",
                "mean_confidence": float(conf[mask].mean()) if mask.any() else "",
            })
        write_csv(out9 / "tables/bio_ilora_routing_uncertainty_bins.csv", bins)
        draw_matrix(
            out9 / "figures/routing_uncertainty_carpet.svg",
            "Routing Entropy And Prediction Reliability",
            [f"bin {b['entropy_bin']}" for b in bins],
            ["error", "confidence", "samples(k)"],
            [[_to_float(b.get("error_rate")), _to_float(b.get("mean_confidence")), _to_float(b.get("samples")) / 1000.0] for b in bins],
        )
        _write_results_table(
            out9 / "results.md",
            "Experiment 09 Results: Calibration And Uncertainty",
            "Completed with Bio-iLORA per-sample probability and routing/latent uncertainty exports.",
            rows,
            ["metric", "value"],
            ["tables/bio_ilora_routing_uncertainty.csv", "figures/routing_uncertainty_carpet.svg"],
        )
    out4 = EXP / "04_feature_modality_landscape"
    if emb_path.exists():
        emb = np.load(emb_path, allow_pickle=True)
        z = emb["z_dp"].astype(np.float32)
        if z.shape[0] > 8000:
            idx = np.linspace(0, z.shape[0] - 1, 8000).astype(int)
            z = z[idx]
            sources = emb["source"][idx] if "source" in emb else np.array([""] * len(idx), dtype=object)
            probs = emb["dti_probability"][idx]
        else:
            sources = emb["source"] if "source" in emb else np.array([""] * len(z), dtype=object)
            probs = emb["dti_probability"]
        z = z - z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        coords = z @ vt[:2].T
        points = [(float(coords[i, 0]), float(coords[i, 1]), str(sources[i]), float(abs(probs[i] - 0.5) * 2.5)) for i in range(len(coords))]
        draw_scatter(out4 / "figures/modality_umap_density.svg", "Bio-iLORA Pair-Level Fusion Embedding Atlas", points)
        write_csv(out4 / "tables/fusion_embedding_export.csv", [{"item": "samples", "value": len(coords)}, {"item": "embedding_dim", "value": emb["z_dp"].shape[1]}])


def _to_float(value: Any) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _invert(value: float | None) -> float | None:
    if value is None or value <= 0:
        return None
    return 1.0 / value


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    aa = a[mask] - a[mask].mean()
    bb = b[mask] - b[mask].mean()
    den = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / den) if den > 0 else float("nan")


def _write_results_table(path: Path, title: str, status: str, rows: list[dict[str, Any]], fields: list[str], outputs: list[str]) -> None:
    md = [f"# {title}", "", "## Status", "", status, "", "## Key Results", "", "| " + " | ".join(fields) + " |", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        md.append("| " + " | ".join(fmt(row.get(f)) for f in fields) + " |")
    md.extend(["", "## Outputs", ""])
    md.extend(f"- `{item}`" for item in outputs)
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    update_exp03()
    update_exp05()
    update_exp07()
    update_exp09_and_exp04()
    print("publication-required experiment aggregation complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
