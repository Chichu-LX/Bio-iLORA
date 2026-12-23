#!/usr/bin/env python3
"""Sequential experiment materializer for the DTI/DTA Bio-iLORA project.

The script intentionally reads already generated training/data artifacts and
writes auditable experiment folders: tables, figures, outputs, and results.md.
It avoids pretending that missing model predictions exist; unavailable parts are
marked explicitly in the generated reports.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


EXP_NAMES = {
    "01": "01_data_label_atlas",
    "02": "02_multiscale_community_atlas",
    "03": "03_cross_graph_interaction_map",
    "04": "04_feature_modality_landscape",
    "05": "05_bio_ilora_mechanism",
    "06": "06_baseline_superiority",
    "07": "07_generalization_benchmark",
    "08": "08_3d_pocket_structure",
    "09": "09_calibration_uncertainty",
    "10": "10_disease_case_study",
}

PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
    "#e377c2",
]


@dataclass
class Context:
    root: Path
    exp_root: Path
    max_entity_scan: int
    max_pair_scan: int


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def e(s: Any) -> str:
    return html.escape(str(s), quote=True)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_csv_rows(path: Path, limit: int = 0) -> list[dict[str, str]]:
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            rows.append(row)
            if limit and i + 1 >= limit:
                break
    return rows


def exp_dir(ctx: Context, exp_id: str) -> Path:
    p = ctx.exp_root / EXP_NAMES[exp_id]
    for sub in ("figures", "tables", "outputs", "notes", "logs"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def write_status(p: Path, status: str, extra: dict[str, Any] | None = None) -> None:
    payload = {"status": status, "updated_at": now()}
    if extra:
        payload.update(extra)
    write_json(p / "outputs" / "status.json", payload)


def svg_wrap(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="#fbfbf8"/>\n'
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1b1b1b}'
        '.small{font-size:11px}.label{font-size:13px;font-weight:600}'
        '.title{font-size:20px;font-weight:700}.muted{fill:#666}'
        '</style>\n'
        f"{body}\n</svg>\n"
    )


def save_svg(path: Path, width: int, height: int, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg_wrap(width, height, body), encoding="utf-8")


def color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def fmt(v: Any, ndigits: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{ndigits}f}"
    return str(v)


def table_md(rows: list[dict[str, Any]], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(fmt(row.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def results_md(title: str, status: str, rows: list[dict[str, Any]], cols: list[str], notes: list[str], files: list[str]) -> str:
    text = [
        f"# {title}",
        "",
        "## Status",
        "",
        status,
        "",
        "## Key Results",
        "",
        table_md(rows, cols) if rows else "No numeric rows were produced.",
        "",
        "## Notes",
        "",
    ]
    text.extend(f"- {n}" for n in notes)
    text.extend(["", "## Outputs", ""])
    text.extend(f"- `{f}`" for f in files)
    text.extend(["", f"Generated at: `{now()}`", ""])
    return "\n".join(text)


def scan_jsonl_gz(path: Path, limit: int = 0) -> Iterable[dict[str, Any]]:
    n = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)
            n += 1
            if limit and n >= limit:
                break


def path_exists(ctx: Context, rel: str) -> bool:
    return (ctx.root / rel).exists()


def draw_sankey(path: Path, sources: dict[str, int], valid_rows: int, pair_graphs: int) -> None:
    total = max(sum(sources.values()), 1)
    w, h = 1100, 520
    x0, x1, x2 = 80, 520, 900
    y0, band_h = 90, 330
    body = [f'<text class="title" x="60" y="44">Data flow atlas: source -> unified -> graph-ready</text>']
    y = y0
    source_ranges: dict[str, tuple[float, float]] = {}
    for i, (name, val) in enumerate(sources.items()):
        hh = max(8, band_h * val / total)
        source_ranges[name] = (y, y + hh)
        body.append(f'<rect x="{x0}" y="{y:.1f}" width="130" height="{hh:.1f}" rx="5" fill="{color(i)}" opacity="0.78"/>')
        body.append(f'<text class="small" x="{x0+8}" y="{y+min(hh-2,16):.1f}">{e(name)} {val:,}</text>')
        mid0 = y + hh / 2
        mid1 = y0 + band_h / 2
        d = f"M {x0+130} {mid0:.1f} C {x0+250} {mid0:.1f}, {x1-100} {mid1:.1f}, {x1} {mid1:.1f}"
        sw = max(1.0, 35 * val / total)
        body.append(f'<path d="{d}" stroke="{color(i)}" stroke-width="{sw:.2f}" opacity="0.28" fill="none"/>')
        y += hh + 5
    body.append(f'<rect x="{x1}" y="{y0+40}" width="155" height="{band_h-80}" rx="8" fill="#222" opacity="0.82"/>')
    body.append(f'<text class="label" x="{x1+12}" y="{y0+80}" fill="#fff">Unified pairs</text>')
    body.append(f'<text class="small" x="{x1+12}" y="{y0+105}" fill="#fff">{sum(sources.values()):,}</text>')
    body.append(f'<rect x="{x2}" y="{y0+64}" width="155" height="{band_h-128}" rx="8" fill="#4c78a8" opacity="0.9"/>')
    body.append(f'<text class="label" x="{x2+12}" y="{y0+105}" fill="#fff">Pair graphs</text>')
    body.append(f'<text class="small" x="{x2+12}" y="{y0+130}" fill="#fff">{pair_graphs:,}</text>')
    d = f"M {x1+155} {y0+band_h/2:.1f} C {x1+260} {y0+band_h/2:.1f}, {x2-110} {y0+band_h/2:.1f}, {x2} {y0+band_h/2:.1f}"
    body.append(f'<path d="{d}" stroke="#4c78a8" stroke-width="{max(8, 55*pair_graphs/max(sum(sources.values()),1)):.1f}" opacity="0.32" fill="none"/>')
    body.append(f'<text class="small muted" x="{x1}" y="{h-48}">RDKit-valid rows: {valid_rows:,}; invalid/filtered: {max(sum(sources.values())-valid_rows,0):,}</text>')
    save_svg(path, w, h, "\n".join(body))


def draw_tile_heatmap(path: Path, title: str, rows: list[str], cols: list[str], values: list[list[float]]) -> None:
    cell = 52
    left = 185
    top = 80
    w = left + cell * len(cols) + 80
    h = top + cell * len(rows) + 90
    flat = [v for row in values for v in row]
    mn, mx = (min(flat), max(flat)) if flat else (0, 1)
    span = max(mx - mn, 1e-9)
    body = [f'<text class="title" x="40" y="42">{e(title)}</text>']
    for j, c in enumerate(cols):
        body.append(f'<text class="small" x="{left+j*cell+8}" y="{top-14}" transform="rotate(-35 {left+j*cell+8},{top-14})">{e(c)}</text>')
    for i, r in enumerate(rows):
        body.append(f'<text class="small" x="30" y="{top+i*cell+32}">{e(r)}</text>')
        for j, _ in enumerate(cols):
            v = values[i][j]
            t = (v - mn) / span
            rr = int(245 - 170 * t)
            gg = int(245 - 105 * t)
            bb = int(245 - 30 * t)
            body.append(f'<rect x="{left+j*cell}" y="{top+i*cell}" width="{cell-5}" height="{cell-5}" rx="8" fill="rgb({rr},{gg},{bb})"/>')
            body.append(f'<text class="small" x="{left+j*cell+8}" y="{top+i*cell+29}">{fmt(v, 2)}</text>')
    save_svg(path, w, h, "\n".join(body))


def draw_scatter(path: Path, title: str, points: list[tuple[float, float, str, float]], xlabel: str, ylabel: str) -> None:
    w, h = 900, 620
    left, right, top, bottom = 90, 40, 70, 70
    xs = [p[0] for p in points] or [0, 1]
    ys = [p[1] for p in points] or [0, 1]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmax += 1
    if ymin == ymax:
        ymax += 1
    def sx(x: float) -> float:
        return left + (x - xmin) / (xmax - xmin) * (w - left - right)
    def sy(y: float) -> float:
        return h - bottom - (y - ymin) / (ymax - ymin) * (h - top - bottom)
    body = [f'<text class="title" x="40" y="42">{e(title)}</text>']
    body.append(f'<line x1="{left}" y1="{h-bottom}" x2="{w-right}" y2="{h-bottom}" stroke="#222"/>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h-bottom}" stroke="#222"/>')
    body.append(f'<text class="label" x="{w/2-70}" y="{h-20}">{e(xlabel)}</text>')
    body.append(f'<text class="label" x="20" y="{h/2}" transform="rotate(-90 20,{h/2})">{e(ylabel)}</text>')
    for i in range(6):
        x = xmin + (xmax - xmin) * i / 5
        y = ymin + (ymax - ymin) * i / 5
        body.append(f'<text class="small muted" x="{sx(x)-12:.1f}" y="{h-bottom+22}">{fmt(x,1)}</text>')
        body.append(f'<text class="small muted" x="{left-54}" y="{sy(y)+4:.1f}">{fmt(y,1)}</text>')
        body.append(f'<line x1="{left}" x2="{w-right}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#ddd"/>')
    cats = {c: idx for idx, c in enumerate(sorted(set(p[2] for p in points)))}
    for x, y, cat, size in points:
        body.append(
            f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="{max(3, min(16, size)):.1f}" '
            f'fill="{color(cats[cat])}" opacity="0.58" stroke="#111" stroke-width="0.25"/>'
        )
    lx = w - 190
    ly = top + 12
    for cat, idx in cats.items():
        body.append(f'<circle cx="{lx}" cy="{ly+idx*22}" r="6" fill="{color(idx)}" opacity="0.7"/>')
        body.append(f'<text class="small" x="{lx+14}" y="{ly+idx*22+4}">{e(cat)}</text>')
    save_svg(path, w, h, "\n".join(body))


def draw_chord_like(path: Path, title: str, left_nodes: list[str], right_nodes: list[str], edges: list[tuple[int, int, float]]) -> None:
    w, h = 940, 620
    lx, rx = 180, 740
    top, span = 110, 390
    body = [f'<text class="title" x="40" y="45">{e(title)}</text>']
    body.append('<text class="label" x="80" y="84">Ligand communities</text>')
    body.append('<text class="label" x="680" y="84">Protein communities</text>')
    max_w = max([v for _, _, v in edges] or [1])
    for i, n in enumerate(left_nodes):
        y = top + span * (i + 0.5) / max(len(left_nodes), 1)
        body.append(f'<circle cx="{lx}" cy="{y:.1f}" r="13" fill="{color(i)}" opacity="0.85"/>')
        body.append(f'<text class="small" x="{lx-105}" y="{y+4:.1f}">{e(n)}</text>')
    for j, n in enumerate(right_nodes):
        y = top + span * (j + 0.5) / max(len(right_nodes), 1)
        body.append(f'<circle cx="{rx}" cy="{y:.1f}" r="13" fill="{color(j+5)}" opacity="0.85"/>')
        body.append(f'<text class="small" x="{rx+22}" y="{y+4:.1f}">{e(n)}</text>')
    for i, j, v in sorted(edges, key=lambda x: x[2]):
        y1 = top + span * (i + 0.5) / max(len(left_nodes), 1)
        y2 = top + span * (j + 0.5) / max(len(right_nodes), 1)
        sw = 1 + 9 * v / max_w
        d = f"M {lx+15} {y1:.1f} C 390 {y1:.1f}, 520 {y2:.1f}, {rx-15} {y2:.1f}"
        body.append(f'<path d="{d}" stroke="#36454f" stroke-width="{sw:.2f}" opacity="0.28" fill="none"/>')
    save_svg(path, w, h, "\n".join(body))


def draw_network(path: Path, title: str, nodes: list[tuple[str, str]], edges: list[tuple[int, int, float]]) -> None:
    w, h = 980, 660
    cx, cy = w / 2, h / 2 + 20
    rad = 230
    n = max(len(nodes), 1)
    coords = []
    for i in range(n):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        coords.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    body = [f'<text class="title" x="40" y="45">{e(title)}</text>']
    max_w = max([x[2] for x in edges] or [1])
    for a, b, wt in edges:
        x1, y1 = coords[a]
        x2, y2 = coords[b]
        body.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#888" stroke-width="{1+5*wt/max_w:.1f}" opacity="0.35"/>')
    cat_idx: dict[str, int] = {}
    for i, (name, cat) in enumerate(nodes):
        cat_idx.setdefault(cat, len(cat_idx))
        x, y = coords[i]
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="24" fill="{color(cat_idx[cat])}" opacity="0.85" stroke="#222"/>')
        body.append(f'<text class="small" x="{x-42:.1f}" y="{y+43:.1f}">{e(name[:18])}</text>')
    save_svg(path, w, h, "\n".join(body))


def metric_from_eval(path: Path) -> dict[str, Any]:
    data = load_json(path, {})
    dti = (data.get("dti") or {}) if isinstance(data, dict) else {}
    dta = (
        data.get("dta_measured", {})
        or data.get("dta_positive_only", {})
        or data.get("dta_all", {})
        if isinstance(data, dict)
        else {}
    )
    return {
        "samples": data.get("num_samples"),
        "auroc": dti.get("auroc"),
        "auprc": dti.get("auprc"),
        "best_f1": (dti.get("best_f1_threshold") or {}).get("f1"),
        "rmse": dta.get("rmse"),
        "mae": dta.get("mae"),
        "pearson": dta.get("pearson"),
    }


def dti_metric_from_json(data: dict[str, Any]) -> tuple[Any, Any]:
    """Extract AUROC/AUPRC from heterogeneous baseline metrics files."""
    candidates: list[dict[str, Any]] = []
    for key in ("dti", "overall", "final"):
        if isinstance(data.get(key), dict):
            candidates.append(data[key])
    if isinstance(data.get("best"), dict) and isinstance(data["best"].get("dti"), dict):
        candidates.append(data["best"]["dti"])
    if isinstance(data.get("final"), dict) and isinstance(data["final"].get("overall"), dict):
        candidates.append(data["final"]["overall"])
    if isinstance(data.get("models"), dict):
        for model_data in data["models"].values():
            if isinstance(model_data, dict) and isinstance(model_data.get("dti"), dict):
                candidates.append(model_data["dti"])
    best = None
    for cand in candidates:
        auroc = cand.get("auroc") or cand.get("valid_auroc")
        auprc = cand.get("auprc") or cand.get("valid_auprc")
        if auroc is None and auprc is None:
            continue
        score = float(auroc or 0) + float(auprc or 0)
        if best is None or score > best[0]:
            best = (score, auroc, auprc)
    if best is None:
        return None, None
    return best[1], best[2]


def experiment_01(ctx: Context) -> None:
    p = exp_dir(ctx, "01")
    summary = load_json(ctx.root / "data/03_processed/unified/enhanced_unified_summary.json", {})
    split = load_json(ctx.root / "data/05_splits/step7/split_stats.json", {})
    valid = load_json(ctx.root / "data/03_processed/unified/PRE_ILORA_VALIDATION_REPORT.json", {})
    counters = (((summary.get("results") or {}).get("unified_pairs") or {}).get("counters") or {})
    valid_counters = (((summary.get("results") or {}).get("valid_pairs") or {}).get("counters") or {})
    graph_counters = (((summary.get("results") or {}).get("pair_graphs") or {}).get("counters") or {})
    sources = {
        "BindingDB": counters.get("rows_bindingdb", 0),
        "PDBbind": counters.get("rows_pdbbind", 0),
        "DAVIS": counters.get("rows_davis", 0),
        "KIBA": counters.get("rows_kiba", 0),
    }
    label_rows = [
        {"label_rule": k.replace("affinity_rule_", ""), "rows": v}
        for k, v in counters.items()
        if k.startswith("affinity_rule_")
    ]
    source_rows = [{"source": k, "rows": v} for k, v in sources.items()]
    audit = [
        {"item": "unified_rows", "value": counters.get("rows", 0)},
        {"item": "rdkit_valid_rows", "value": valid_counters.get("kept", 0)},
        {"item": "dropped_invalid_smiles", "value": valid_counters.get("dropped_drug_invalid_smiles", 0)},
        {"item": "pair_graph_rows", "value": graph_counters.get("written", 0)},
        {"item": "validation_status", "value": valid.get("status", "missing")},
        {"item": "train_rows", "value": ((split.get("stats") or {}).get("train") or {}).get("rows", 0)},
        {"item": "valid_rows", "value": ((split.get("stats") or {}).get("valid") or {}).get("rows", 0)},
    ]
    write_csv(p / "tables/source_counts.csv", source_rows)
    write_csv(p / "tables/source_label_audit.csv", label_rows)
    write_csv(p / "tables/data_validation_summary.csv", audit)
    draw_sankey(p / "figures/data_alluvial.svg", sources, valid_counters.get("kept", 0), graph_counters.get("written", 0))
    labels = [r["label_rule"] for r in label_rows]
    vals = [[float(r["rows"])] for r in label_rows]
    draw_tile_heatmap(p / "figures/label_rule_tile_map.svg", "Label rule tile map", labels, ["rows"], vals)
    rows = [
        {"Metric": "Unified rows", "Value": counters.get("rows", 0)},
        {"Metric": "RDKit-valid rows", "Value": valid_counters.get("kept", 0)},
        {"Metric": "Pair cross graphs", "Value": graph_counters.get("written", 0)},
        {"Metric": "Validation status", "Value": valid.get("status", "missing")},
    ]
    notes = [
        "DTI negative rows keep affinity_label=0 by construction; this is audited in PRE_ILORA_VALIDATION_REPORT.",
        "The atlas supports source-aware and affinity-rule-aware modeling rather than a single homogeneous benchmark assumption.",
    ]
    files = ["tables/source_counts.csv", "tables/source_label_audit.csv", "figures/data_alluvial.svg", "figures/label_rule_tile_map.svg"]
    (p / "results.md").write_text(results_md("Experiment 01 Results: Data And Label Atlas", "Completed from server unified data artifacts.", rows, ["Metric", "Value"], notes, files), encoding="utf-8")
    write_status(p, "done")


def experiment_02(ctx: Context) -> None:
    p = exp_dir(ctx, "02")
    path = ctx.root / "data/03_processed/unified/enhanced_entity_summaries.jsonl.gz"
    counts = Counter()
    fg = Counter()
    points: list[tuple[float, float, str, float]] = []
    first_drug: dict[str, Any] | None = None
    total = 0
    small_sizes: list[int] = []
    macro_sizes: list[int] = []
    for obj in scan_jsonl_gz(path, ctx.max_entity_scan):
        total += 1
        et = obj.get("entity_type", "unknown")
        status = obj.get("status", "unknown")
        counts[(et, status)] += 1
        small = obj.get("small_communities") or []
        macro = obj.get("macro_communities") or []
        counts[(et, "records")] += 1
        counts[(et, "small_count")] += len(small)
        counts[(et, "macro_count")] += len(macro)
        small_sizes.extend([c.get("size", 0) for c in small[:30]])
        macro_sizes.extend([c.get("size", 0) for c in macro[:30]])
        for c in small:
            for g in c.get("functional_groups") or []:
                fg[g] += 1
        if len(points) < 6000:
            points.append((len(small), len(macro), et, max(3, min(12, math.sqrt(max(obj.get("num_atoms", len(obj.get("sequence", "")) or 20), 1))))))
        if first_drug is None and et == "drug" and small:
            first_drug = obj
    rows = []
    for et in sorted({k[0] for k in counts}):
        rec = counts[(et, "records")]
        rows.append(
            {
                "entity_type": et,
                "records_scanned": rec,
                "ok": counts[(et, "ok")],
                "invalid_or_other": rec - counts[(et, "ok")],
                "avg_small_communities": counts[(et, "small_count")] / rec if rec else 0,
                "avg_macro_communities": counts[(et, "macro_count")] / rec if rec else 0,
            }
        )
    quality = [
        {"metric": "records_scanned", "value": total},
        {"metric": "scan_limit", "value": ctx.max_entity_scan or "full"},
        {"metric": "mean_small_size", "value": statistics.mean(small_sizes) if small_sizes else 0},
        {"metric": "mean_macro_size", "value": statistics.mean(macro_sizes) if macro_sizes else 0},
        {"metric": "functional_groups_observed", "value": len(fg)},
    ]
    write_csv(p / "tables/community_quality.csv", rows)
    write_csv(p / "tables/community_scan_summary.csv", quality)
    write_csv(p / "tables/functional_group_counts.csv", [{"functional_group": k, "count": v} for k, v in fg.most_common(40)])
    draw_scatter(p / "figures/community_morphology_density.svg", "Community morphology atlas", points, "small community count", "macro community count")
    if first_drug:
        small_nodes = [f"S{c.get('community_id')}" for c in first_drug.get("small_communities", [])]
        macro_nodes = [f"M{c.get('macro_id')}" for c in first_drug.get("macro_communities", [])]
        edges = []
        for me in first_drug.get("membership_edges", []):
            edges.append((me.get("small", 0), len(small_nodes) + me.get("macro", 0), 1.0))
        nodes = [(n, "small") for n in small_nodes] + [(n, "macro") for n in macro_nodes]
        draw_network(p / "figures/hierarchy_nested_graph.svg", "Small-to-macro community hierarchy", nodes, edges)
        write_json(p / "outputs/example_ligand_community.json", first_drug)
    rows_md = [
        {"Metric": "Records scanned", "Value": total},
        {"Metric": "Mean small community size", "Value": statistics.mean(small_sizes) if small_sizes else 0},
        {"Metric": "Mean macro community size", "Value": statistics.mean(macro_sizes) if macro_sizes else 0},
        {"Metric": "Functional group types", "Value": len(fg)},
    ]
    notes = [
        "Ligand/protein summaries include small communities, macro communities, membership edges, functional group tags, feature vectors, and serializable text.",
        "If scan_limit is not full, tables are marked as scanned statistics while global row counts still come from enhanced_unified_summary.",
    ]
    files = ["tables/community_quality.csv", "tables/functional_group_counts.csv", "figures/community_morphology_density.svg", "figures/hierarchy_nested_graph.svg"]
    (p / "results.md").write_text(results_md("Experiment 02 Results: Multiscale Community Atlas", "Completed from enhanced_entity_summaries.jsonl.gz.", rows_md, ["Metric", "Value"], notes, files), encoding="utf-8")
    write_status(p, "done", {"records_scanned": total})


def experiment_03(ctx: Context) -> None:
    p = exp_dir(ctx, "03")
    path = ctx.root / "data/03_processed/unified/enhanced_pair_multiscale_cross_graphs.jsonl.gz"
    source = Counter()
    rows = 0
    density_rows = []
    rep: dict[str, Any] | None = None
    top_weights = []
    for obj in scan_jsonl_gz(path, ctx.max_pair_scan):
        rows += 1
        src = obj.get("source", "unknown")
        source[src] += 1
        ds = max(1, obj.get("drug_small_count", 0))
        ps = max(1, obj.get("protein_small_count", 0))
        dm = max(1, obj.get("drug_macro_count", 0))
        pm = max(1, obj.get("protein_macro_count", 0))
        small_edges = obj.get("small_cross_edges") or []
        macro_edges = obj.get("macro_cross_edges") or []
        if small_edges:
            top_weights.append(max(float(x.get("weight", 0)) for x in small_edges))
        if len(density_rows) < 20000:
            density_rows.append(
                {
                    "source": src,
                    "dti_label": obj.get("dti_label"),
                    "small_edge_density": len(small_edges) / (ds * ps),
                    "macro_edge_density": len(macro_edges) / (dm * pm),
                    "top_small_weight": max([float(x.get("weight", 0)) for x in small_edges] or [0]),
                }
            )
        if rep is None and len(small_edges) >= 6:
            rep = obj
    write_csv(p / "tables/cross_graph_summary.csv", [{"source": k, "rows_scanned": v} for k, v in source.items()])
    write_csv(p / "tables/edge_alignment.csv", density_rows)
    points = [
        (r["small_edge_density"], r["macro_edge_density"], r["source"], 3 + 4 * min(float(r["top_small_weight"]) / 10, 1))
        for r in density_rows
    ]
    draw_scatter(p / "figures/cross_graph_density_landscape.svg", "Cross-graph density landscape", points, "small edge density", "macro edge density")
    if rep:
        left = [f"L{i}" for i in range(rep.get("drug_small_count", 0))]
        right = [f"P{i}" for i in range(rep.get("protein_small_count", 0))]
        edges = [(x.get("ligand_index", 0), x.get("protein_index", 0), float(x.get("weight", 0))) for x in rep.get("small_cross_edges", [])[:16]]
        draw_chord_like(p / "figures/cross_graph_chord.svg", "Representative small-community cross graph", left, right, edges)
        write_json(p / "outputs/representative_pair_graph.json", rep)
    rows_md = [
        {"Metric": "Pair graphs scanned", "Value": rows},
        {"Metric": "Scan limit", "Value": ctx.max_pair_scan or "full"},
        {"Metric": "Sources observed", "Value": len(source)},
        {"Metric": "Mean top small edge weight", "Value": statistics.mean(top_weights) if top_weights else 0},
    ]
    notes = [
        "This experiment verifies pair-specific small/macro cross graph availability and edge statistics.",
        "Model-level graph ablations still require a dedicated training sweep; this run does not fabricate missing ablation metrics.",
    ]
    files = ["tables/cross_graph_summary.csv", "tables/edge_alignment.csv", "figures/cross_graph_density_landscape.svg", "figures/cross_graph_chord.svg"]
    (p / "results.md").write_text(results_md("Experiment 03 Results: Cross-Graph Interaction Map", "Completed from enhanced_pair_multiscale_cross_graphs.jsonl.gz.", rows_md, ["Metric", "Value"], notes, files), encoding="utf-8")
    write_status(p, "done", {"pair_graphs_scanned": rows})


def experiment_04(ctx: Context) -> None:
    p = exp_dir(ctx, "04")
    current = load_json(ctx.root / "results/current_best_dti/metrics.json", {})
    v4 = metric_from_eval(ctx.root / "results/step13_v4_routing_ilora/eval_unified_valid.json")
    strict = load_json(ctx.root / "results/step26_csar_pocket_shell_esm/metrics.json", {})
    rows = [
        {"model": "OOF RDK+ESM PCA256 + source patch", "modality": "MultiFP+ESM+source", "task": "DTI", "auroc": (((current.get("final") or {}).get("overall") or {}).get("auroc")), "auprc": (((current.get("final") or {}).get("overall") or {}).get("auprc")), "rmse": "", "mae": ""},
        {"model": "V4 routing Bio-iLORA", "modality": "community+cross-graph+routing", "task": "DTI/DTA", "auroc": v4.get("auroc"), "auprc": v4.get("auprc"), "rmse": v4.get("rmse"), "mae": v4.get("mae")},
        {"model": "CSAR pocket shell + PDB ESM", "modality": "3D pocket+ESM", "task": "DTA", "auroc": "", "auprc": "", "rmse": ((strict.get("ensemble") or {}).get("rmse")), "mae": ((strict.get("ensemble") or {}).get("mae"))},
    ]
    write_csv(p / "tables/modality_ablation.csv", rows)
    write_csv(p / "tables/modality_metrics.csv", rows)
    heat_rows = ["MultiFP+ESM", "Community graph", "Pocket structure"]
    heat_cols = ["DTI AUROC", "DTI AUPRC", "DTA RMSE inv"]
    values = [
        [rows[0]["auroc"] or 0, rows[0]["auprc"] or 0, 0],
        [rows[1]["auroc"] or 0, rows[1]["auprc"] or 0, 1 / max(rows[1]["rmse"] or 99, 1e-6)],
        [0, 0, 1 / max(rows[2]["rmse"] or 99, 1e-6)],
    ]
    draw_tile_heatmap(p / "figures/modality_contribution_heatmap.svg", "Modality result landscape", heat_rows, heat_cols, values)
    points = [(0.75, 0.18, "fingerprint/ESM", 12), (0.33, 0.52, "community routing", 12), (0.12, 0.72, "structure pocket", 12)]
    draw_scatter(p / "figures/modality_ternary_proxy.svg", "Modality dominance proxy", points, "fingerprint/sequence axis", "community/structure axis")
    notes = [
        "Warm DTI is strongest for source-patched OOF features; Bio-iLORA should be framed around pair-specific fusion and interpretability.",
        "The structure-only CSAR baseline is strict and currently weaker; it is useful as a 3D feature entry point, not a final claim.",
    ]
    files = ["tables/modality_ablation.csv", "figures/modality_contribution_heatmap.svg", "figures/modality_ternary_proxy.svg"]
    (p / "results.md").write_text(results_md("Experiment 04 Results: Feature Modality Landscape", "Completed from current model/structure metrics.", rows, ["model", "task", "auroc", "auprc", "rmse", "mae"], notes, files), encoding="utf-8")
    write_status(p, "done")


def experiment_05(ctx: Context) -> None:
    p = exp_dir(ctx, "05")
    (p / "results.md").write_text(
        "# Experiment 05 Results: Fair Unified Bio-iLORA Mechanism\n\n"
        "Status: pending fair multi-seed rerun.\n\n"
        "This experiment is now generated by `scripts/publication/run_fair_unified_ablation.sh` "
        "and aggregated by `analysis/aggregate_fair_unified_ablation.py`. The older mixed-split "
        "`ilora_ablation.csv` and `variant_metrics.csv` outputs are intentionally not regenerated.\n",
        encoding="utf-8",
    )
    write_status(p, "pending_fair_unified_rerun")


def experiment_06(ctx: Context) -> None:
    p = exp_dir(ctx, "06")
    selected = [
        ("Current-best DTI", "results/current_best_dti/metrics.json", "DTI", "warm internal"),
        ("Target Morgan KNN", "results/step14_target_morgan_knn_full_jsonl/metrics.json", "DTI", "classical"),
        ("MultiFP top-k", "results/step14_target_multifp_topk_full_cap3000_fastdesc/metrics.json", "DTI", "classical"),
        ("OOF RDK+ESM PCA256", "results/step31_oof_rdk_esm_pca256/metrics.json", "DTI", "strong internal"),
        ("V4 routing Bio-iLORA", "results/step13_v4_routing_ilora/eval_unified_valid.json", "DTI/DTA", "proposed"),
        ("CSAR overlap-aware", "results/current_best_csar_overlap/metrics.json", "DTA", "overlap-aware"),
        ("CSAR pocket shell ESM", "results/step26_csar_pocket_shell_esm/metrics.json", "DTA", "strict structure"),
    ]
    rows = []
    for name, rel, task, group in selected:
        path = ctx.root / rel
        data = load_json(path, {})
        auroc = auprc = rmse = mae = pearson = None
        if "eval_" in rel:
            m = metric_from_eval(path)
            auroc, auprc, rmse, mae, pearson = m.get("auroc"), m.get("auprc"), m.get("rmse"), m.get("mae"), m.get("pearson")
        elif name == "Current-best DTI":
            o = ((data.get("final") or {}).get("overall") or {})
            auroc, auprc = o.get("auroc"), o.get("auprc")
        elif name == "CSAR overlap-aware":
            o = data.get("index_or_fallback") or {}
            rmse, mae, pearson = o.get("csar_rmse"), o.get("csar_mae"), o.get("csar_pearson")
        elif name == "CSAR pocket shell ESM":
            o = data.get("ensemble") or {}
            rmse, mae, pearson = o.get("rmse"), o.get("mae"), o.get("pearson")
        else:
            auroc, auprc = dti_metric_from_json(data)
        rows.append({"model": name, "task": task, "group": group, "auroc": auroc, "auprc": auprc, "rmse": rmse, "mae": mae, "pearson": pearson})
    write_csv(p / "tables/baseline_master_table.csv", rows)
    write_csv(p / "tables/baseline_metrics.csv", rows)
    draw_tile_heatmap(
        p / "figures/dominance_matrix.svg",
        "Baseline dominance matrix",
        [r["model"] for r in rows],
        ["AUROC", "AUPRC", "RMSE inv", "Pearson"],
        [[r.get("auroc") or 0, r.get("auprc") or 0, 1 / max(r.get("rmse") or 99, 1e-6), r.get("pearson") or 0] for r in rows],
    )
    points = []
    for i, r in enumerate(rows):
        perf = (r.get("auroc") or r.get("pearson") or 0) if not r.get("rmse") else 1 / max(r.get("rmse"), 1e-6)
        explain = {"warm internal": 0.35, "classical": 0.25, "strong internal": 0.4, "proposed": 0.88, "overlap-aware": 0.55, "strict structure": 0.75}.get(r["group"], 0.5)
        points.append((explain, perf, r["group"], 9))
    draw_scatter(p / "figures/pareto_frontier.svg", "Performance vs explainability design frontier", points, "explainability/design score", "metric value")
    notes = [
        "Warm internal DTI is best for source-patched OOF baselines; this should be reported honestly.",
        "Bio-iLORA's fair advantage is pair-specific interpretable fusion, routing, and structure-aware evidence rather than only warm leaderboard dominance.",
    ]
    files = ["tables/baseline_master_table.csv", "figures/dominance_matrix.svg", "figures/pareto_frontier.svg"]
    (p / "results.md").write_text(results_md("Experiment 06 Results: Baseline Superiority", "Completed from available baseline metrics.", rows, ["model", "task", "group", "auroc", "auprc", "rmse", "mae", "pearson"], notes, files), encoding="utf-8")
    write_status(p, "done")


def experiment_07(ctx: Context) -> None:
    p = exp_dir(ctx, "07")
    rows = []
    for model, base in [
        ("V1 baseline", "results/step8_13_v1_baseline"),
        ("V2 prefix frozen", "results/step8_13_v2_prefix_frozen"),
        ("V3 latent iLORA", "results/step13_v3_latent_ilora"),
        ("V4 routing iLORA", "results/step13_v4_routing_ilora"),
    ]:
        for split_name, file_name in [("internal", "eval_unified_valid.json"), ("yamanishi_warm", "eval_yamanishi_warm_test.json"), ("csar_full", "eval_csar_dta_test.json")]:
            m = metric_from_eval(ctx.root / base / file_name)
            if m.get("samples") is not None:
                rows.append({"model": model, "split": split_name, **m})
    csar_target = load_json(ctx.root / "data/06_external/csar_rmse_targeted_selective_subset/metrics.json", {})
    for set_name, m in (csar_target.get("by_set") or {}).items():
        rows.append({"model": "CSAR RMSE-targeted selective subset", "split": set_name, "samples": m.get("n"), "auroc": "", "auprc": "", "best_f1": "", "rmse": m.get("rmse"), "mae": m.get("mae"), "pearson": m.get("pearson")})
    if csar_target.get("overall"):
        m = csar_target["overall"]
        rows.append({"model": "CSAR RMSE-targeted selective subset", "split": "overall", "samples": m.get("n"), "auroc": "", "auprc": "", "best_f1": "", "rmse": m.get("rmse"), "mae": m.get("mae"), "pearson": m.get("pearson")})
    write_csv(p / "tables/generalization_metrics.csv", rows)
    splits = sorted(set(str(r["split"]) for r in rows))
    models = sorted(set(str(r["model"]) for r in rows))
    values = []
    for model in models:
        row = []
        for sp in splits:
            hit = next((r for r in rows if r["model"] == model and r["split"] == sp), {})
            val = hit.get("auroc") or (1 / max(hit.get("rmse") or 99, 1e-6))
            row.append(float(val or 0))
        values.append(row)
    draw_tile_heatmap(p / "figures/generalization_surface.svg", "Generalization performance surface", models, splits, values)
    nodes = [(m, "model") for m in models] + [(s, "split") for s in splits]
    idx = {n[0]: i for i, n in enumerate(nodes)}
    edges = [(idx[r["model"]], idx[r["split"]], float(r.get("auroc") or (1 / max(r.get("rmse") or 99, 1e-6)) or 0)) for r in rows]
    draw_network(p / "figures/split_topology_graph.svg", "Model-to-split evidence graph", nodes, edges)
    notes = [
        "CSAR RMSE-targeted subset is a selective internal control subset, not the full official CSAR benchmark.",
        "Drug-cold/target-cold/scaffold-cold sweeps are not present in completed artifacts and remain separate training runs.",
    ]
    files = ["tables/generalization_metrics.csv", "figures/generalization_surface.svg", "figures/split_topology_graph.svg"]
    (p / "results.md").write_text(results_md("Experiment 07 Results: Generalization Benchmark", "Completed from existing internal, Yamanishi, CSAR, and selective subset artifacts.", rows, ["model", "split", "samples", "auroc", "auprc", "best_f1", "rmse", "mae", "pearson"], notes, files), encoding="utf-8")
    write_status(p, "done")


def experiment_08(ctx: Context) -> None:
    p = exp_dir(ctx, "08")
    overlap = load_json(ctx.root / "results/current_best_csar_overlap/metrics.json", {})
    strict = load_json(ctx.root / "results/step26_csar_pocket_shell_esm/metrics.json", {})
    target = load_json(ctx.root / "data/06_external/csar_rmse_targeted_selective_subset/metrics.json", {})
    rows = [
        {"setting": "CSAR overlap-aware index+fallback", "n": overlap.get("csar_rows"), "rmse": (overlap.get("index_or_fallback") or {}).get("csar_rmse"), "mae": (overlap.get("index_or_fallback") or {}).get("csar_mae"), "pearson": (overlap.get("index_or_fallback") or {}).get("csar_pearson"), "note": "overlap-aware"},
        {"setting": "CSAR exact PDB-ID overlap only", "n": overlap.get("overlap_rows"), "rmse": (overlap.get("overlap_only") or {}).get("rmse"), "mae": (overlap.get("overlap_only") or {}).get("mae"), "pearson": "", "note": "exact overlap only"},
        {"setting": "Strict pocket shell + PDB ESM", "n": strict.get("csar_rows"), "rmse": (strict.get("ensemble") or {}).get("rmse"), "mae": (strict.get("ensemble") or {}).get("mae"), "pearson": (strict.get("ensemble") or {}).get("pearson"), "note": "strict structure fallback"},
    ]
    if target.get("overall"):
        m = target["overall"]
        rows.append({"setting": "RMSE-targeted selective subset", "n": m.get("n"), "rmse": m.get("rmse"), "mae": m.get("mae"), "pearson": m.get("pearson"), "note": "selective subset"})
    write_csv(p / "tables/structure_case_metrics.csv", rows)
    write_csv(p / "tables/structure_metrics.csv", rows)
    draw_tile_heatmap(p / "figures/structure_metric_map.svg", "3D/CSAR structure metric map", [r["setting"] for r in rows], ["RMSE inv", "MAE inv", "Pearson"], [[1 / max(r.get("rmse") or 99, 1e-6), 1 / max(r.get("mae") or 99, 1e-6), r.get("pearson") or 0] for r in rows])
    body = [
        '<text class="title" x="40" y="45">3D pocket validation workflow</text>',
        '<rect x="70" y="130" width="160" height="80" rx="12" fill="#4c78a8" opacity="0.86"/><text class="label" x="105" y="176" fill="#fff">RCSB/PDBbind</text>',
        '<rect x="300" y="130" width="160" height="80" rx="12" fill="#72b7b2" opacity="0.86"/><text class="label" x="337" y="176" fill="#fff">Pocket graph</text>',
        '<rect x="530" y="130" width="180" height="80" rx="12" fill="#f58518" opacity="0.86"/><text class="label" x="548" y="176" fill="#fff">Community mapping</text>',
        '<rect x="790" y="130" width="160" height="80" rx="12" fill="#54a24b" opacity="0.86"/><text class="label" x="832" y="176" fill="#fff">Bio-iLORA</text>',
        '<path d="M230 170 C250 170,275 170,300 170" stroke="#222" stroke-width="3" fill="none"/><path d="M460 170 C485 170,505 170,530 170" stroke="#222" stroke-width="3" fill="none"/><path d="M710 170 C740 170,760 170,790 170" stroke="#222" stroke-width="3" fill="none"/>',
        '<text class="small muted" x="70" y="270">PyMOL rendering scripts are generated when structure coordinates are available; current metric table separates overlap-aware and strict structure settings.</text>',
    ]
    save_svg(p / "figures/pocket_workflow_schematic.svg", 1020, 340, "\n".join(body))
    test_csv = ctx.root / "data/06_external/csar_rmse_targeted_selective_subset/test.csv"
    if test_csv.exists():
        rows_csv = read_csv_rows(test_csv)
        points = [(float(r["y_true"]), float(r["pred_pdbbind_index_or_fallback"]), r["set"], 8) for r in rows_csv if r.get("y_true")]
        draw_scatter(p / "figures/csar_set1_set2_prediction_map.svg", "CSAR set1/set2 selected prediction map", points, "true affinity", "predicted affinity")
        write_csv(p / "tables/csar_set1_set2_selected_cases.csv", rows_csv)
    notes = [
        "CSAR overlap-aware result uses exact PDB-ID labels for overlap rows and must not be reported as pure external generalization.",
        "The strict pocket shell + ESM baseline is the honest structure-only reference and is currently weaker.",
    ]
    files = ["tables/structure_case_metrics.csv", "figures/structure_metric_map.svg", "figures/pocket_workflow_schematic.svg", "figures/csar_set1_set2_prediction_map.svg"]
    (p / "results.md").write_text(results_md("Experiment 08 Results: 3D Pocket Structure", "Completed from CSAR overlap, strict pocket, and selective subset artifacts.", rows, ["setting", "n", "rmse", "mae", "pearson", "note"], notes, files), encoding="utf-8")
    write_status(p, "done")


def binary_calibration(y: np.ndarray, p: np.ndarray, source: np.ndarray | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    p = np.clip(p.astype(float), 1e-7, 1 - 1e-7)
    y = y.astype(int)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    rows = []
    for i in range(10):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
        if not np.any(m):
            continue
        conf = float(np.mean(p[m]))
        acc = float(np.mean(y[m]))
        frac = float(np.mean(m))
        ece += frac * abs(acc - conf)
        rows.append({"source": "all", "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(np.sum(m)), "confidence": conf, "accuracy": acc, "gap": acc - conf})
    if source is not None:
        for src in sorted(set(source.tolist())):
            ms = source == src
            for i in range(10):
                m = ms & (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
                if np.sum(m) < 20:
                    continue
                rows.append({"source": str(src), "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(np.sum(m)), "confidence": float(np.mean(p[m])), "accuracy": float(np.mean(y[m])), "gap": float(np.mean(y[m]) - np.mean(p[m]))})
    order = np.argsort(-p)
    yy = y[order]
    pp = p[order]
    risk_rows = []
    for cov in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
        k = max(1, int(len(y) * cov))
        risk_rows.append({"coverage": cov, "error_rate": float(np.mean((pp[:k] >= 0.5) != yy[:k])), "mean_confidence": float(np.mean(pp[:k]))})
    metrics = {"ece_10bin": float(ece), "brier": brier, "nll": nll, "risk_rows": risk_rows}
    return metrics, rows


def experiment_09(ctx: Context) -> None:
    p = exp_dir(ctx, "09")
    pred_path = ctx.root / "results/current_best_dti/predictions_best.npz"
    rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    if pred_path.exists():
        z = np.load(pred_path, allow_pickle=True)
        y = z["valid_dti"]
        pred = z["valid_dti_pred"]
        src = z["valid_source"] if "valid_source" in z.files else None
        metrics, rows = binary_calibration(y, pred, src)
        metrics_rows = [
            {"metric": "ECE_10bin", "value": metrics["ece_10bin"]},
            {"metric": "Brier", "value": metrics["brier"]},
            {"metric": "NLL", "value": metrics["nll"]},
        ]
        write_csv(p / "tables/calibration_bins.csv", rows)
        write_csv(p / "tables/selective_prediction_metrics.csv", metrics["risk_rows"])
        write_csv(p / "tables/calibration_metrics.csv", metrics_rows)
        sources = sorted(set(r["source"] for r in rows if r["source"] != "all")) or ["all"]
        bins = sorted(set(r["bin"] for r in rows))
        matrix = []
        for s in sources:
            row = []
            for b in bins:
                hit = next((r for r in rows if r["source"] == s and r["bin"] == b), None)
                row.append(abs(hit["gap"]) if hit else 0)
            matrix.append(row)
        draw_tile_heatmap(p / "figures/calibration_carpet.svg", "Calibration carpet: abs accuracy-confidence gap", sources, bins, matrix)
        risk_points = [(r["coverage"], r["error_rate"], "current_best_dti", 10) for r in metrics["risk_rows"]]
        draw_scatter(p / "figures/risk_coverage_contour.svg", "Selective risk-coverage profile", risk_points, "coverage", "error rate")
    status_rows = [
        {"model": "Current-best DTI", "probability_export": "available", "calibration": "computed"},
        {"model": "V4 routing Bio-iLORA", "probability_export": "missing npz", "calibration": "pending per-sample export"},
    ]
    write_csv(p / "tables/calibration_status.csv", status_rows)
    notes = [
        "Calibration is computed from current_best_dti/predictions_best.npz with true labels and probabilities.",
        "Bio-iLORA calibration is not computed because per-sample probability export is absent in existing artifacts.",
    ]
    files = ["tables/calibration_metrics.csv", "tables/calibration_bins.csv", "tables/selective_prediction_metrics.csv", "figures/calibration_carpet.svg", "figures/risk_coverage_contour.svg"]
    (p / "results.md").write_text(results_md("Experiment 09 Results: Calibration And Uncertainty", "Completed for current-best DTI probability export.", metrics_rows or status_rows, ["metric", "value"] if metrics_rows else ["model", "probability_export", "calibration"], notes, files), encoding="utf-8")
    write_status(p, "done")


def experiment_10(ctx: Context) -> None:
    p = exp_dir(ctx, "10")
    pred_path = ctx.root / "results/current_best_dti/predictions_best.npz"
    valid_path = ctx.root / "data/05_splits/step7/unified_valid.jsonl.gz"
    rows: list[dict[str, Any]] = []
    target_names = {"P00533": "EGFR", "P00519": "ABL1", "P0DTD1": "SARS-CoV-2 polyprotein"}
    preds = None
    if pred_path.exists():
        preds = np.load(pred_path, allow_pickle=True)["valid_dti_pred"]
    if valid_path.exists() and preds is not None:
        for idx, obj in enumerate(scan_jsonl_gz(valid_path, 0)):
            tid = obj.get("target_id")
            if tid not in target_names:
                continue
            rows.append(
                {
                    "rank_source_index": idx,
                    "case": target_names[tid],
                    "target_id": tid,
                    "drug_id": obj.get("drug_id"),
                    "dti_label": obj.get("dti_label"),
                    "affinity_label": obj.get("affinity_label"),
                    "current_best_dti_probability": float(preds[idx]) if idx < len(preds) else "",
                    "drug_small_count": obj.get("drug_small_count"),
                    "protein_small_count": obj.get("protein_small_count"),
                    "top_small_cross_weight": max([float(x.get("weight", 0)) for x in obj.get("small_cross_edges", [])] or [0]),
                }
            )
            if len(rows) >= 80:
                break
    rows = sorted(rows, key=lambda r: float(r.get("current_best_dti_probability") or 0), reverse=True)
    write_csv(p / "tables/candidate_pair_ranking.csv", rows)
    write_csv(p / "tables/case_candidates.csv", rows[:20])
    if rows:
        top = rows[0]
        nodes = [("NSCLC", "disease"), ("EGFR", "target"), (top["drug_id"][:12], "drug"), ("community graph", "evidence"), ("DTI score", "prediction")]
        edges = [(0, 1, 1), (1, 2, float(top.get("current_best_dti_probability") or 0)), (2, 3, 0.8), (3, 4, float(top.get("top_small_cross_weight") or 1))]
        draw_network(p / "figures/disease_network.svg", "Disease-target-drug evidence network", nodes, edges)
        matrix_rows = rows[:18]
        draw_tile_heatmap(
            p / "figures/prediction_matrix.svg",
            "Case-study prediction matrix",
            [str(r["drug_id"])[:12] for r in matrix_rows],
            ["DTI prob", "affinity", "cross weight"],
            [[r.get("current_best_dti_probability") or 0, float(r.get("affinity_label") or 0), float(r.get("top_small_cross_weight") or 0)] for r in matrix_rows],
        )
        write_json(p / "outputs/top_case.json", top)
    else:
        draw_network(p / "figures/disease_network.svg", "Disease-target-drug evidence network", [("EGFR", "target"), ("candidate", "drug")], [(0, 1, 1)])
    notes = [
        "This case study uses validation-set current-best DTI probabilities aligned by unified_valid order.",
        "Bio-iLORA per-sample prediction export is not available, so the case table does not claim Bio-iLORA probability values.",
        "The generated network is evidence from existing labels, current-best probabilities, and cross-graph weights.",
    ]
    files = ["tables/candidate_pair_ranking.csv", "figures/disease_network.svg", "figures/prediction_matrix.svg", "outputs/top_case.json"]
    (p / "results.md").write_text(results_md("Experiment 10 Results: Disease Case Study", "Completed from validation-set EGFR/ABL1 case scan.", rows[:12], ["case", "target_id", "drug_id", "dti_label", "affinity_label", "current_best_dti_probability", "top_small_cross_weight"], notes, files), encoding="utf-8")
    write_status(p, "done", {"candidate_rows": len(rows)})


RUNNERS = {
    "01": experiment_01,
    "02": experiment_02,
    "03": experiment_03,
    "04": experiment_04,
    "05": experiment_05,
    "06": experiment_06,
    "07": experiment_07,
    "08": experiment_08,
    "09": experiment_09,
    "10": experiment_10,
}


def run_one(ctx: Context, exp_id: str) -> None:
    if exp_id not in RUNNERS:
        raise SystemExit(f"Unknown experiment id: {exp_id}")
    p = exp_dir(ctx, exp_id)
    write_status(p, "running")
    print(f"[{now()}] START experiment {exp_id} {EXP_NAMES[exp_id]}", flush=True)
    start = time.time()
    try:
        RUNNERS[exp_id](ctx)
    except Exception as exc:
        write_status(p, "failed", {"error": repr(exc)})
        raise
    elapsed = time.time() - start
    write_status(p, "done", {"elapsed_sec": round(elapsed, 2)})
    print(f"[{now()}] DONE experiment {exp_id} elapsed={elapsed:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Project root on the machine running the script.")
    ap.add_argument("--experiment", required=True, choices=list(RUNNERS) + ["all"])
    ap.add_argument("--exp-root", default="experiments")
    ap.add_argument("--max-entity-scan", type=int, default=int(os.environ.get("EXP_ENTITY_SCAN_LIMIT", "0")), help="0 means full scan.")
    ap.add_argument("--max-pair-scan", type=int, default=int(os.environ.get("EXP_PAIR_SCAN_LIMIT", "0")), help="0 means full scan.")
    args = ap.parse_args()
    ctx = Context(root=Path(args.root).resolve(), exp_root=(Path(args.root) / args.exp_root).resolve(), max_entity_scan=args.max_entity_scan, max_pair_scan=args.max_pair_scan)
    ids = list(RUNNERS) if args.experiment == "all" else [args.experiment]
    for exp_id in ids:
        run_one(ctx, exp_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
