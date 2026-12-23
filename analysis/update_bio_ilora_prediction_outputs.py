#!/usr/bin/env python3
"""Update experiments 09/10 using exported Bio-iLORA per-sample predictions."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
PRED_DIR = ROOT / "results/step13_v4_routing_ilora"


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_pred(name: str) -> dict[str, np.ndarray]:
    path = PRED_DIR / name
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def calibration(y: np.ndarray, p: np.ndarray, source: np.ndarray | None = None) -> tuple[dict, list[dict], list[dict]]:
    p = np.clip(p.astype(float), 1e-7, 1 - 1e-7)
    y = y.astype(int)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    bins = np.linspace(0, 1, 11)
    rows = []
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
        if not np.any(m):
            continue
        conf = float(np.mean(p[m]))
        acc = float(np.mean(y[m]))
        frac = float(np.mean(m))
        ece += frac * abs(acc - conf)
        rows.append({"model": "Bio-iLORA V4 routing", "source": "all", "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(np.sum(m)), "confidence": conf, "accuracy": acc, "gap": acc - conf})
    if source is not None:
        for src in sorted(set(source.tolist())):
            ms = source == src
            for i in range(10):
                m = ms & (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
                if np.sum(m) < 20:
                    continue
                rows.append({"model": "Bio-iLORA V4 routing", "source": str(src), "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(np.sum(m)), "confidence": float(np.mean(p[m])), "accuracy": float(np.mean(y[m])), "gap": float(np.mean(y[m]) - np.mean(p[m]))})
    order = np.argsort(-p)
    risk_rows = []
    for cov in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        k = max(1, int(len(y) * cov))
        yy = y[order[:k]]
        pp = p[order[:k]]
        risk_rows.append({"model": "Bio-iLORA V4 routing", "coverage": cov, "error_rate": float(np.mean((pp >= 0.5) != yy)), "mean_confidence": float(np.mean(pp))})
    metrics = {"model": "Bio-iLORA V4 routing", "ECE_10bin": float(ece), "Brier": brier, "NLL": nll}
    return metrics, rows, risk_rows


def svg_heatmap(path: Path, title: str, rows: list[str], cols: list[str], values: list[list[float]]) -> None:
    cell = 56
    left = 160
    top = 76
    width = left + cell * len(cols) + 70
    height = top + cell * len(rows) + 80
    flat = [v for row in values for v in row] or [0]
    mx = max(flat) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.t{font-size:20px;font-weight:700}.s{font-size:11px}.m{fill:#666}</style>',
        f'<text class="t" x="34" y="38">{title}</text>',
    ]
    for j, col in enumerate(cols):
        x = left + j * cell + 4
        parts.append(f'<text class="s m" x="{x}" y="{top-12}" transform="rotate(-35 {x},{top-12})">{col}</text>')
    for i, row in enumerate(rows):
        parts.append(f'<text class="s" x="24" y="{top+i*cell+32}">{row}</text>')
        for j, val in enumerate(values[i]):
            t = min(max(val / mx, 0), 1)
            r = int(245 - 170 * t)
            g = int(245 - 105 * t)
            b = int(245 - 20 * t)
            x = left + j * cell
            y = top + i * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell-5}" height="{cell-5}" rx="8" fill="rgb({r},{g},{b})"/>')
            parts.append(f'<text class="s" x="{x+8}" y="{y+30}">{val:.3f}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def svg_scatter(path: Path, title: str, points: list[tuple[float, float, str]]) -> None:
    width, height = 840, 560
    left, bottom, top, right = 78, 68, 62, 42
    xs = [p[0] for p in points] or [0, 1]
    ys = [p[1] for p in points] or [0, 1]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmax += 1
    if ymin == ymax:
        ymax += 1
    def sx(x): return left + (x - xmin) / (xmax - xmin) * (width - left - right)
    def sy(y): return height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)
    colors = {"Bio-iLORA V4 routing": "#4c78a8", "set1": "#f58518", "set2": "#54a24b", "EGFR": "#4c78a8", "ABL1": "#f58518"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.t{font-size:20px;font-weight:700}.s{font-size:11px}.m{fill:#666}</style>',
        f'<text class="t" x="34" y="38">{title}</text>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#222"/>',
    ]
    for x, y, group in points:
        parts.append(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="8" fill="{colors.get(group, "#999")}" opacity="0.65" stroke="#222" stroke-width="0.4"/>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def update_exp09() -> None:
    pred = load_pred("predictions_unified_valid.npz")
    known = pred.get("dti_weight", pred["dti_label"] >= 0) > 0
    metrics, bins, risk = calibration(pred["dti_label"][known], pred["dti_probability"][known],
                                      pred["source"][known] if "source" in pred else None)
    exp = EXP / "09_calibration_uncertainty"
    write_csv(exp / "tables/bio_ilora_calibration_metrics.csv", [metrics])
    write_csv(exp / "tables/bio_ilora_calibration_bins.csv", bins)
    write_csv(exp / "tables/bio_ilora_selective_prediction_metrics.csv", risk)
    sources = sorted(set(r["source"] for r in bins if r["source"] != "all"))
    cols = sorted(set(r["bin"] for r in bins))
    matrix = []
    for src in sources:
        row = []
        for col in cols:
            hit = next((r for r in bins if r["source"] == src and r["bin"] == col), None)
            row.append(abs(float(hit["gap"])) if hit else 0.0)
        matrix.append(row)
    svg_heatmap(exp / "figures/bio_ilora_calibration_carpet.svg", "Bio-iLORA calibration carpet", sources, cols, matrix)
    svg_scatter(exp / "figures/bio_ilora_risk_coverage.svg", "Bio-iLORA risk-coverage", [(float(r["coverage"]), float(r["error_rate"]), r["model"]) for r in risk])
    status_rows = [
        {"model": "Current-best DTI", "probability_export": "available", "calibration": "computed"},
        {"model": "V4 routing Bio-iLORA", "probability_export": "available", "calibration": "computed"},
    ]
    write_csv(exp / "tables/calibration_status.csv", status_rows)
    base = read_json(PRED_DIR / "eval_unified_valid_with_predictions.json")
    result = [
        "# Experiment 09 Results: Calibration And Uncertainty",
        "",
        "## Status",
        "",
        "Completed for current-best DTI and Bio-iLORA V4 per-sample probability exports.",
        "",
        "## Key Results",
        "",
        "| model | ECE_10bin | Brier | NLL | AUROC | AUPRC |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Bio-iLORA V4 routing | {metrics['ECE_10bin']:.4f} | {metrics['Brier']:.4f} | {metrics['NLL']:.4f} | {base.get('dti',{}).get('auroc',0):.4f} | {base.get('dti',{}).get('auprc',0):.4f} |",
        "",
        "Current-best DTI calibration remains in `tables/calibration_metrics.csv`; Bio-iLORA calibration is now in `tables/bio_ilora_calibration_metrics.csv`.",
        "",
        "## Outputs",
        "",
        "- `tables/bio_ilora_calibration_metrics.csv`",
        "- `tables/bio_ilora_calibration_bins.csv`",
        "- `tables/bio_ilora_selective_prediction_metrics.csv`",
        "- `figures/bio_ilora_calibration_carpet.svg`",
        "- `figures/bio_ilora_risk_coverage.svg`",
    ]
    (exp / "results.md").write_text("\n".join(result) + "\n", encoding="utf-8")


def update_exp10() -> None:
    pred = load_pred("predictions_unified_valid.npz")
    target_names = {"P00533": "EGFR", "P00519": "ABL1"}
    rows = []
    for i, target in enumerate(pred["target_id"]):
        target = str(target)
        if target not in target_names:
            continue
        rows.append({
            "case": target_names[target],
            "target_id": target,
            "drug_id": str(pred["drug_id"][i]),
            "unified_pair_id": str(pred["unified_pair_id"][i]),
            "source": str(pred["source"][i]),
            "dti_label": int(pred["dti_label"][i]),
            "dti_probability_bio_ilora": float(pred["dti_probability"][i]),
            "dta_label": float(pred["dta_label"][i]),
            "dta_prediction_bio_ilora": float(pred["dta_prediction"][i]),
            "abs_dta_error": abs(float(pred["dta_prediction"][i]) - float(pred["dta_label"][i])),
        })
    rows.sort(key=lambda r: (r["dti_probability_bio_ilora"], -r["abs_dta_error"]), reverse=True)
    exp = EXP / "10_disease_case_study"
    write_csv(exp / "tables/bio_ilora_candidate_pair_ranking.csv", rows)
    write_csv(exp / "tables/bio_ilora_top_case_candidates.csv", rows[:30])
    svg_scatter(exp / "figures/bio_ilora_case_probability_error.svg", "Bio-iLORA case probability vs DTA error", [(r["dti_probability_bio_ilora"], r["abs_dta_error"], r["case"]) for r in rows[:80]])
    result = [
        "# Experiment 10 Results: Disease Case Study",
        "",
        "## Status",
        "",
        "Completed with Bio-iLORA V4 per-sample predictions for EGFR/ABL1 validation cases. PyMOL pocket render remains unavailable because PyMOL is not installed on the server.",
        "",
        "## Key Results",
        "",
        "| case | target_id | drug_id | dti_label | Bio-iLORA DTI probability | DTA label | Bio-iLORA DTA prediction | abs error |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows[:12]:
        result.append(f"| {r['case']} | {r['target_id']} | {r['drug_id']} | {r['dti_label']} | {r['dti_probability_bio_ilora']:.4f} | {r['dta_label']:.4f} | {r['dta_prediction_bio_ilora']:.4f} | {r['abs_dta_error']:.4f} |")
    result.extend([
        "",
        "## Outputs",
        "",
        "- `tables/bio_ilora_candidate_pair_ranking.csv`",
        "- `tables/bio_ilora_top_case_candidates.csv`",
        "- `figures/bio_ilora_case_probability_error.svg`",
    ])
    (exp / "results.md").write_text("\n".join(result) + "\n", encoding="utf-8")


def main() -> int:
    update_exp09()
    update_exp10()
    print("Bio-iLORA prediction experiment outputs updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
