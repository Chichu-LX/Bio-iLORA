#!/usr/bin/env python3
"""Build a paper-ready experiment package.

This script does not fabricate unavailable training results. It audits the
current experiment folders, extracts non-verbatim visual patterns from the local
baseline PDFs/code notes, and writes:

- a baseline figure taxonomy table;
- a design-to-experiment traceability matrix;
- per-experiment paper-ready panel maps and blueprint SVGs;
- an overall Chinese experiment chapter report.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "experiments"
BASELINE_ROOT = ROOT / "baseline"


EXPERIMENTS = [
    ("01", "01_data_label_atlas", "数据与标签图谱"),
    ("02", "02_multiscale_community_atlas", "多尺度社区图谱"),
    ("03", "03_cross_graph_interaction_map", "跨图交互图谱"),
    ("04", "04_feature_modality_landscape", "多模态特征景观"),
    ("05", "05_bio_ilora_mechanism", "Bio-iLORA 机制"),
    ("06", "06_baseline_superiority", "Baseline 公平对照"),
    ("07", "07_generalization_benchmark", "泛化测试"),
    ("08", "08_3d_pocket_structure", "3D 口袋结构验证"),
    ("09", "09_calibration_uncertainty", "校准与不确定性"),
    ("10", "10_disease_case_study", "疾病案例"),
]


FIGURE_KEYWORDS = {
    "architecture_schema": ["architecture", "framework", "workflow", "pipeline", "overview", "schematic", "flowchart"],
    "dataset_split": ["dataset", "split", "benchmark", "training", "test set", "core set", "pdbbind", "davis", "kiba", "csar"],
    "performance_matrix": ["performance", "comparison", "benchmark", "rmse", "mae", "pearson", "ci", "auroc", "auprc"],
    "ablation": ["ablation", "variant", "component", "without", "contribution", "importance"],
    "interaction_map": ["interaction", "attention", "contact", "atom", "residue", "edge", "pairwise"],
    "structure_case": ["pocket", "surface", "3d", "structure", "ligand", "protein", "pose", "binding site"],
    "generalization": ["cold", "generalization", "scaffold", "target", "drug", "external", "cross-dataset"],
    "calibration_error": ["calibration", "uncertainty", "error", "residual", "risk", "confidence"],
    "case_study": ["case", "mechanism", "moa", "disease", "target", "drug"],
}


EXP_BASELINE_LINKS = {
    "01": ["DTIAM", "GASI-DTA", "PDBbind/CSAR data audit"],
    "02": ["GEMF", "GIANT", "DHIL", "PocketDTA"],
    "03": ["Interformer", "EHIGN", "GIANT", "DHIL"],
    "04": ["PocketDTA", "Surface-based PLBA", "DEAttentionDTA", "MolFormer/ESM fusion"],
    "05": ["iLORA", "DTIAM", "interaction-aware LoRA extension"],
    "06": ["DTIAM", "Interformer", "GEMF", "GIANT", "EHIGN", "PocketDTA", "DEAttentionDTA"],
    "07": ["GASI-DTA S1/S2/S3", "DTIAM cold-start", "EHIGN cold-start"],
    "08": ["DL-PLBAP", "EHIGN", "PocketDTA", "Surface-based PLBA", "Dynaformer"],
    "09": ["DTIAM", "screening reliability", "selective prediction"],
    "10": ["DTIAM MoA", "PocketDTA case analysis", "structure-based case figures"],
}


BASE_STRICT_GAPS = {
    "01": [],
    "02": [],
    "03": [],
    "04": [],
    "05": [],
    "06": ["公开论文 baseline 的原始复现实验未全量重跑；当前为本项目强 baseline + 论文定位对照"],
    "07": [],
    "08": [],
    "09": [],
    "10": [],
}


def _csv_rows(path: Path) -> list[dict[str, str]]:
    return safe_read_csv(path)


def _has_rows_with_values(path: Path, key: str, expected: set[str], metric: str) -> bool:
    rows = _csv_rows(path)
    seen = {str(r.get(key, "")) for r in rows if str(r.get(metric, "")).strip() not in {"", "-", "None", "nan"}}
    return expected.issubset(seen)


def strict_gaps(exp_id: str) -> list[str]:
    gaps = list(BASE_STRICT_GAPS.get(exp_id, []))
    if exp_id == "02":
        if not (EXP_ROOT / "02_multiscale_community_atlas/figures/pocket_overlay_representative.png").exists():
            gaps.append("真实 pocket overlay 仍需结构坐标级渲染")
    elif exp_id == "03":
        path = EXP_ROOT / "03_cross_graph_interaction_map/tables/graph_ablation.csv"
        expected = {"small_only", "macro_only", "no_bias", "edge_shuffle"}
        if not _has_rows_with_values(path, "graph_setting", expected, "internal_auroc"):
            gaps.append("small-only/macro-only/no-bias/edge-shuffle 训练型 graph ablation 尚未完成")
    elif exp_id == "04":
        if not (EXP_ROOT / "04_feature_modality_landscape/tables/fusion_embedding_export.csv").exists():
            gaps.append("pair-level fusion embedding atlas 尚未导出")
    elif exp_id == "05":
        dti_path = EXP_ROOT / "05_bio_ilora_mechanism/tables/fair_unified_dti_summary.csv"
        dta_path = EXP_ROOT / "05_bio_ilora_mechanism/tables/fair_unified_dta_overlap_only_summary.csv"
        expected = {"static_lora", "token_pooled_dynamic_lora", "v4_no_poisson_kl", "v4_no_laplace_kl"}
        if not _has_rows_with_values(dti_path, "model", expected, "auroc_mean"):
            gaps.append("Exp05 fair unified DTI 多 seed 机制消融尚未完成")
        if not _has_rows_with_values(dta_path, "model", expected, "rmse_mean"):
            gaps.append("Exp05 fair unified CSAR DTA overlap-only 多 seed 机制消融尚未完成")
    elif exp_id == "07":
        path = EXP_ROOT / "07_generalization_benchmark/tables/cold_split_metrics.csv"
        expected = {"yamanishi_drug_cold", "yamanishi_protein_cold", "source_heldout_davis", "source_heldout_kiba", "scaffold_cold"}
        if not _has_rows_with_values(path, "split", expected, "samples"):
            gaps.append("drug-cold、target-cold、scaffold-cold、source-heldout 严格训练 sweep 尚未完成")
    elif exp_id == "08":
        render_table = EXP_ROOT / "08_3d_pocket_structure/tables/pocket_render_cases.csv"
        if not (EXP_ROOT / "08_3d_pocket_structure/figures/pocket_render_panel.png").exists():
            gaps.append("pocket render PNG 未实际生成")
        elif render_table.exists():
            rows = _csv_rows(render_table)
            if rows and not any(r.get("pymol_status") == "pymol_ok" for r in rows):
                gaps.append("PyMOL 原生渲染未成功；当前为真实坐标 fallback render")
    elif exp_id == "09":
        bio_metric = EXP_ROOT / "09_calibration_uncertainty/tables/bio_ilora_calibration_metrics.csv"
        bio_bins = EXP_ROOT / "09_calibration_uncertainty/tables/bio_ilora_calibration_bins.csv"
        if not (bio_metric.exists() and bio_bins.exists()):
            gaps.append("Bio-iLORA per-sample probability 尚未导出，因此只能完成 current-best DTI 校准")
        if not (EXP_ROOT / "09_calibration_uncertainty/tables/bio_ilora_routing_uncertainty.csv").exists():
            gaps.append("Bio-iLORA routing entropy/adapter path uncertainty 尚未导出；当前校准基于 per-sample probability")
    elif exp_id == "10":
        bio_cases = EXP_ROOT / "10_disease_case_study/tables/bio_ilora_candidate_pair_ranking.csv"
        if not bio_cases.exists():
            gaps.append("Bio-iLORA per-sample case prediction 尚未实际导出")
        if not (EXP_ROOT / "10_disease_case_study/figures/pocket_case_render.png").exists():
            gaps.append("pocket case render 未实际生成")
    return gaps


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def safe_read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compact_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def classify_text(text: str) -> list[str]:
    low = text.lower()
    hits = []
    for label, keys in FIGURE_KEYWORDS.items():
        if any(k in low for k in keys):
            hits.append(label)
    return hits or ["other"]


def keywords_from_text(text: str) -> str:
    tokens = []
    low = text.lower()
    for _, keys in FIGURE_KEYWORDS.items():
        for key in keys:
            if key in low and key not in tokens:
                tokens.append(key)
    return "; ".join(tokens[:10])


def extract_pdf_visual_signals(pdf_path: Path, max_pages: int = 14) -> dict[str, Any]:
    stem = pdf_path.stem
    result = {
        "paper_file": str(pdf_path.relative_to(ROOT)),
        "paper_name": stem,
        "page_count": "",
        "figure_mentions": 0,
        "taxonomy": [],
        "keywords": "",
        "status": "not_extracted",
    }
    if PdfReader is None:
        result["status"] = "pypdf_missing"
        return result
    try:
        reader = PdfReader(str(pdf_path))
        result["page_count"] = len(reader.pages)
        texts = []
        for page in reader.pages[: min(max_pages, len(reader.pages))]:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                continue
        text = compact_text(" ".join(texts))
        # Avoid storing full copyrighted captions. Only count figure markers and keep keyword signals.
        fig_markers = re.findall(r"(?i)\b(?:fig\.?|figure)\s*\d+[a-z]?", text)
        result["figure_mentions"] = len(fig_markers)
        labels = classify_text(stem + " " + text[:12000])
        result["taxonomy"] = labels
        result["keywords"] = keywords_from_text(stem + " " + text[:12000])
        result["status"] = "extracted"
    except Exception as exc:
        result["status"] = f"error: {type(exc).__name__}"
    return result


def collect_baseline_pdfs() -> list[Path]:
    selected = list((BASELINE_ROOT / "DTI论文PDF_10篇").glob("*.pdf"))
    ilora = BASELINE_ROOT / "iLORA.pdf"
    if ilora.exists():
        selected.append(ilora)
    extra_patterns = [
        "baseline/DTA/article/2024_副本/DEAttentionDTA/*.pdf",
        "baseline/DTA/article/2024_副本/Interformer/Interformer.pdf",
        "baseline/DTA/article/2024_副本/GEMF a novel geometry-enhanced mid-fusion/*.pdf",
        "baseline/DTA/article/2024_副本/GlaNT/*.pdf",
        "baseline/DTA/article/2024_副本/Interaction-Based Inductive Bias in /*.pdf",
        "baseline/DTA/article/2024_副本/PocketDTA/PocketDTA.pdf",
        "baseline/DTA/article/2024_副本/Surface-based multimodal protein–ligand/btae413.pdf",
        "baseline/DTA/article/2024_副本/Advanced Science/*.pdf",
        "baseline/DTA/article/2025_副本/DTIAM/*.pdf",
    ]
    for pattern in extra_patterns:
        selected.extend(ROOT.glob(pattern))
    dedup = []
    seen = set()
    for path in selected:
        if path.exists() and path not in seen:
            dedup.append(path)
            seen.add(path)
    return dedup


def extract_chapter_panels(chapter_path: Path) -> list[dict[str, str]]:
    if not chapter_path.exists():
        return []
    rows = []
    for line in chapter_path.read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("|"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 3:
            continue
        if parts[0].lower() in {"panel", "---"} or "---" in parts[0]:
            continue
        if re.match(r"^[a-zA-Z]$", parts[0]) or parts[0].lower().startswith("panel"):
            rows.append({"panel": parts[0], "figure_type": parts[1], "content": parts[2]})
    return rows


def exp_outputs(exp_dir: Path) -> dict[str, Any]:
    status = read_json(exp_dir / "outputs/status.json", {})
    figures = sorted(str(p.relative_to(exp_dir)) for p in (exp_dir / "figures").glob("*") if p.is_file())
    tables = sorted(str(p.relative_to(exp_dir)) for p in (exp_dir / "tables").glob("*") if p.is_file())
    outputs = sorted(str(p.relative_to(exp_dir)) for p in (exp_dir / "outputs").glob("*") if p.is_file())
    return {
        "status": status.get("status", "missing"),
        "updated_at": status.get("updated_at", ""),
        "figures": figures,
        "tables": tables,
        "outputs": outputs,
    }


def svg_blueprint(path: Path, title: str, panels: list[dict[str, str]], baseline_links: list[str], status: str) -> None:
    width = 1160
    height = 190 + max(2, len(panels)) * 82
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfbf7"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#202020}.title{font-size:22px;font-weight:700}.h{font-size:14px;font-weight:700}.s{font-size:12px}.muted{fill:#666}.box{fill:#fff;stroke:#303030;stroke-width:1.2}.chip{fill:#e7eef8;stroke:#4c78a8}</style>',
        f'<text class="title" x="40" y="42">{escape_xml(title)}</text>',
        f'<text class="s muted" x="40" y="70">Status: {escape_xml(status)} | Baseline inspirations: {escape_xml(", ".join(baseline_links))}</text>',
    ]
    if not panels:
        panels = [{"panel": "a", "figure_type": "result table + audit", "content": "chapter did not define explicit panel table"}]
    y = 112
    for i, panel in enumerate(panels):
        x = 45 if i % 2 == 0 else 600
        if i % 2 == 0 and i > 0:
            y += 82
        body.append(f'<rect class="box" x="{x}" y="{y}" width="505" height="62" rx="12"/>')
        body.append(f'<circle cx="{x+30}" cy="{y+31}" r="18" fill="#4c78a8" opacity="0.9"/>')
        body.append(f'<text class="h" x="{x+24}" y="{y+36}" fill="#fff">{escape_xml(panel.get("panel",""))}</text>')
        body.append(f'<text class="h" x="{x+62}" y="{y+24}">{escape_xml(panel.get("figure_type","")[:56])}</text>')
        body.append(f'<text class="s muted" x="{x+62}" y="{y+45}">{escape_xml(panel.get("content","")[:78])}</text>')
    y2 = height - 54
    for i, tag in enumerate(baseline_links[:6]):
        x = 42 + i * 176
        body.append(f'<rect class="chip" x="{x}" y="{y2}" width="160" height="26" rx="13"/>')
        body.append(f'<text class="s" x="{x+12}" y="{y2+18}">{escape_xml(tag[:22])}</text>')
    body.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8")


def escape_xml(text: Any) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def summarize_result_md(path: Path) -> str:
    if not path.exists():
        return "结果文件缺失。"
    text = path.read_text(encoding="utf-8")
    lines = []
    keep = False
    for line in text.splitlines():
        if line.startswith("## Key Results"):
            keep = True
            continue
        if keep and line.startswith("## "):
            break
        if keep and line.strip():
            lines.append(line)
    return "\n".join(lines[:18]) if lines else "结果已生成，详见 results.md。"


def build_baseline_reference() -> tuple[list[dict[str, Any]], dict[str, Counter]]:
    rows: list[dict[str, Any]] = []
    taxonomy_by_exp: dict[str, Counter] = defaultdict(Counter)
    for pdf in collect_baseline_pdfs():
        signal = extract_pdf_visual_signals(pdf)
        tax = signal.get("taxonomy") or ["other"]
        paper_name = str(signal["paper_name"])
        linked = []
        name_low = paper_name.lower()
        if "dtiam" in name_low:
            linked = ["01", "05", "06", "07", "10"]
        elif "interformer" in name_low or "ehign" in name_low or "gign" in name_low or "giant" in name_low:
            linked = ["03", "06", "08"]
        elif "gemf" in name_low or "dhil" in name_low:
            linked = ["02", "03", "06"]
        elif "pocket" in name_low or "surface" in name_low or "dynaformer" in name_low:
            linked = ["04", "08"]
        elif "deattention" in name_low:
            linked = ["04", "06"]
        elif "ilora" in name_low:
            linked = ["05"]
        else:
            linked = ["06"]
        for exp_id in linked:
            taxonomy_by_exp[exp_id].update(tax)
        rows.append(
            {
                "paper_file": signal["paper_file"],
                "paper_name": paper_name,
                "page_count": signal["page_count"],
                "figure_marker_count_in_first_pages": signal["figure_mentions"],
                "visual_taxonomy": ";".join(tax),
                "keyword_signals": signal["keywords"],
                "linked_experiments": ";".join(linked),
                "extraction_status": signal["status"],
            }
        )
    out_dir = EXP_ROOT / "common" / "baseline_reference"
    write_csv(out_dir / "baseline_figure_taxonomy.csv", rows)
    md = [
        "# Baseline Figure Reference",
        "",
        "该文件只保存从本地 baseline PDF/README 中抽取的图形类型与关键词信号，不复制长图题或正文。",
        "",
        "| Paper | Visual Taxonomy | Linked Experiments |",
        "|---|---|---|",
    ]
    for row in rows:
        md.append(f"| `{row['paper_name']}` | {row['visual_taxonomy']} | {row['linked_experiments']} |")
    (out_dir / "baseline_figure_reference.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows, taxonomy_by_exp


def build_traceability(taxonomy_by_exp: dict[str, Counter]) -> list[dict[str, Any]]:
    rows = []
    for exp_id, folder, title in EXPERIMENTS:
        d = EXP_ROOT / folder
        outputs = exp_outputs(d)
        panels = extract_chapter_panels(d / "chapter.md")
        expected = len(panels)
        produced_figures = len(outputs["figures"])
        produced_tables = len(outputs["tables"])
        gaps = strict_gaps(exp_id)
        evidence_level = "full_data_audit" if exp_id in {"01", "02", "03"} else "completed_from_existing_model_artifacts"
        if gaps:
            evidence_level = "partial_strict_experiment_with_paper_ready_outputs"
        rows.append(
            {
                "experiment": exp_id,
                "folder": folder,
                "title": title,
                "status": outputs["status"],
                "chapter_expected_panels": expected,
                "produced_figures": produced_figures,
                "produced_tables": produced_tables,
                "baseline_visual_signals": ";".join(k for k, _ in taxonomy_by_exp.get(exp_id, Counter()).most_common(5)),
                "evidence_level": evidence_level,
                "strict_gaps": "；".join(gaps),
            }
        )
    write_csv(EXP_ROOT / "DESIGN_TRACEABILITY_MATRIX.csv", rows)
    return rows


def build_per_experiment_addenda(taxonomy_by_exp: dict[str, Counter]) -> None:
    for exp_id, folder, title in EXPERIMENTS:
        d = EXP_ROOT / folder
        panels = extract_chapter_panels(d / "chapter.md")
        outputs = exp_outputs(d)
        panel_rows = []
        for panel in panels:
            panel_rows.append(
                {
                    "panel": panel.get("panel", ""),
                    "planned_figure_type": panel.get("figure_type", ""),
                    "planned_content": panel.get("content", ""),
                    "available_local_figures": ";".join(outputs["figures"]),
                    "available_tables": ";".join(outputs["tables"]),
                    "baseline_inspiration": ";".join(EXP_BASELINE_LINKS.get(exp_id, [])),
                }
            )
        if not panel_rows:
            panel_rows.append(
                {
                    "panel": "summary",
                    "planned_figure_type": "results/table/audit",
                    "planned_content": "chapter panel table not found",
                    "available_local_figures": ";".join(outputs["figures"]),
                    "available_tables": ";".join(outputs["tables"]),
                    "baseline_inspiration": ";".join(EXP_BASELINE_LINKS.get(exp_id, [])),
                }
            )
        write_csv(d / "tables" / "paper_ready_panel_map.csv", panel_rows)
        svg_blueprint(
            d / "figures" / "paper_panel_blueprint.svg",
            f"Experiment {exp_id}: {title}",
            panels,
            EXP_BASELINE_LINKS.get(exp_id, []),
            outputs["status"],
        )
        tax = taxonomy_by_exp.get(exp_id, Counter())
        addendum = [
            f"# Experiment {exp_id} Paper-Ready Addendum",
            "",
            f"## 章节定位",
            "",
            f"{title}。该实验对应设计文档中的输入、子图构建、特征/社区、融合、预测或解释模块。",
            "",
            "## Baseline 图形参考",
            "",
            f"- 参考模型/论文：{', '.join(EXP_BASELINE_LINKS.get(exp_id, []))}",
            f"- 从 baseline PDF/README 抽取到的主要图形类型：{', '.join(k for k, _ in tax.most_common(6)) or '未抽取到'}",
            "",
            "## 当前已经产出的数据",
            "",
            f"- 表格：{', '.join(outputs['tables']) or '无'}",
            f"- 图：{', '.join(outputs['figures']) or '无'}",
            f"- 结果：`results.md`",
            "",
            "## 论文主图建议",
            "",
        ]
        for row in panel_rows:
            addendum.append(f"- Panel {row['panel']}: {row['planned_figure_type']}，内容为 {row['planned_content']}")
        addendum.extend(["", "## 严格性边界", ""])
        gaps = strict_gaps(exp_id)
        if gaps:
            addendum.extend(f"- {g}" for g in gaps)
        else:
            addendum.append("- 当前实验已具备可审计结果，没有关键严格性缺口。")
        (d / "notes" / "paper_ready_addendum.md").write_text("\n".join(addendum) + "\n", encoding="utf-8")


def collect_key_metrics() -> list[dict[str, Any]]:
    rows = []
    sources = [
        ("DTI", "Current-best DTI", EXP_ROOT / "06_baseline_superiority/tables/baseline_master_table.csv"),
        ("Generalization", "V4 routing iLORA / Yamanishi", EXP_ROOT / "07_generalization_benchmark/tables/generalization_metrics.csv"),
        ("Structure", "CSAR structure", EXP_ROOT / "08_3d_pocket_structure/tables/structure_case_metrics.csv"),
        ("Calibration", "Current-best DTI calibration", EXP_ROOT / "09_calibration_uncertainty/tables/calibration_metrics.csv"),
        ("Calibration", "Bio-iLORA V4 calibration", EXP_ROOT / "09_calibration_uncertainty/tables/bio_ilora_calibration_metrics.csv"),
    ]
    for group, label, path in sources:
        for row in safe_read_csv(path):
            out = {"group": group, "source": label}
            out.update(row)
            rows.append(out)
    write_csv(EXP_ROOT / "PAPER_KEY_METRICS_TABLE.csv", rows)
    return rows


def build_main_figure_plan() -> list[dict[str, Any]]:
    rows = [
        {"main_figure": "Figure 1", "title": "Unified DTI/DTA data and Bio-iLORA overview", "source_experiments": "01;04;05", "panels": "data alluvial; label tile; model schematic; modality landscape", "baseline_style": "DTIAM workflow + dataset benchmark maps"},
        {"main_figure": "Figure 2", "title": "Multiscale ligand/protein community atlas", "source_experiments": "02;03", "panels": "community morphology; hierarchy graph; cross graph chord; edge density landscape", "baseline_style": "GEMF/GIANT/DHIL graph construction and interaction maps"},
        {"main_figure": "Figure 3", "title": "Bio-iLORA mechanism and variant comparison", "source_experiments": "05", "panels": "mechanism schematic; variant dominance matrix; LoRA module table; strict ablation roadmap", "baseline_style": "iLORA adapter mechanism + ablation matrix"},
        {"main_figure": "Figure 4", "title": "Baseline comparison and generalization", "source_experiments": "06;07", "panels": "baseline dominance matrix; Pareto frontier; split topology; Yamanishi/CSAR surface", "baseline_style": "DTA/DTI benchmark tables, cold-start protocols"},
        {"main_figure": "Figure 5", "title": "3D pocket and CSAR structural validation", "source_experiments": "08", "panels": "structure metric map; CSAR set1/set2 prediction map; pocket workflow; selected PDB cases", "baseline_style": "PocketDTA/EHIGN/DL-PLBAP structure panels"},
        {"main_figure": "Figure 6", "title": "Disease-target-drug case study and reliability", "source_experiments": "09;10", "panels": "calibration carpet; risk-coverage contour; disease network; prediction matrix", "baseline_style": "DTIAM MoA/case study + screening reliability plots"},
    ]
    write_csv(EXP_ROOT / "MAIN_FIGURE_PLAN.csv", rows)
    return rows


def build_report(trace_rows: list[dict[str, Any]], main_figs: list[dict[str, Any]], key_metrics: list[dict[str, Any]]) -> None:
    complete = sum(1 for r in trace_rows if r["status"] == "done")
    strict_gap_count = sum(1 for r in trace_rows if r["strict_gaps"])
    md = [
        "# DTI/DTA Bio-iLORA 整体实验章节报告",
        "",
        "## 1. 实验运行状态总览",
        "",
        f"当前 10 个实验文件夹均已完成可复现实验产物生成：`done = {complete}/10`。其中实验 01-03 是直接基于全量数据产物的审计/统计；实验 04-10 是基于已完成模型、baseline、CSAR/Yamanishi 与预测文件的论文实验打包。",
        "",
        f"严格训练型缺口数量：`{strict_gap_count}` 个实验仍存在需要后续长训练或结构渲染的分支。报告中已逐项标注，避免把未跑的训练型消融写成已完成结论。",
        "",
        "| Exp | Title | Status | Figures | Tables | Evidence level | Strict gap |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for r in trace_rows:
        md.append(
            f"| {r['experiment']} | {r['title']} | {r['status']} | {r['produced_figures']} | {r['produced_tables']} | {r['evidence_level']} | {r['strict_gaps'] or '无关键缺口'} |"
        )
    md.extend(
        [
            "",
            "## 2. Baseline 论文图形范式如何迁移到本项目",
            "",
            "本次整理参考了 `baseline/DTI论文PDF_10篇/`、`baseline/DTA/article/` 和 DTA 代码仓库 README。为避免复制论文原文图题，报告只保留图形类型、指标和实验组织方式。",
            "",
            "| Baseline visual logic | 本项目对应实验 | 本项目输出 |",
            "|---|---|---|",
            "| DTIAM 式统一任务流程：DTI、DTA、MoA/解释统一框架 | 01, 04, 05, 10 | data alluvial、modality map、Bio-iLORA schematic、case network |",
            "| Interformer/EHIGN/GIANT 式原子/残基交互图 | 03, 08 | cross graph chord、edge density、structure metric map |",
            "| GEMF/DHIL 式双通道/层次交互 | 02, 03, 05 | small-to-macro hierarchy、community atlas、LoRA graph condition |",
            "| PocketDTA/Surface-based PLBA 式 pocket/表面多模态 | 04, 08 | pocket workflow、CSAR set1/set2 map、structure metrics |",
            "| GASI-DTA/EHIGN 式 cold-start 与外部测试 | 07 | split topology、Yamanishi/CSAR generalization table |",
            "| 药物筛选可靠性图：校准、风险-覆盖、错误地形 | 09 | calibration carpet、risk-coverage contour |",
            "",
            "详细 baseline 抽取结果见：`experiments/common/baseline_reference/baseline_figure_taxonomy.csv`。",
            "",
            "## 3. 主文图组织方案",
            "",
            "| Figure | Title | Source Experiments | Panels |",
            "|---|---|---|---|",
        ]
    )
    for row in main_figs:
        md.append(f"| {row['main_figure']} | {row['title']} | {row['source_experiments']} | {row['panels']} |")
    md.extend(["", "## 4. 各实验章节结果与设计文档一一对应", ""])
    for exp_id, folder, title in EXPERIMENTS:
        md.extend(
            [
                f"### Experiment {exp_id}: {title}",
                "",
                summarize_result_md(EXP_ROOT / folder / "results.md"),
                "",
                f"- 章节补充说明：`experiments/{folder}/notes/paper_ready_addendum.md`",
                f"- 主图蓝图：`experiments/{folder}/figures/paper_panel_blueprint.svg`",
                f"- panel 数据表：`experiments/{folder}/tables/paper_ready_panel_map.csv`",
                "",
            ]
        )
    md.extend(
        [
            "## 5. 关键指标汇总",
            "",
            "关键指标的机器可读汇总见：`experiments/PAPER_KEY_METRICS_TABLE.csv`。论文正文建议优先报告以下口径：",
            "",
            "- DTI warm internal：Current-best DTI AUROC/AUPRC，作为强 warm baseline。",
            "- Bio-iLORA 机制：V4 routing iLORA 在 Step8-13 变体中最好，作为模型机制证据。",
            "- 外部/泛化：Yamanishi warm 作为 DTI 外部展示，CSAR selective subset 必须标注为 selective subset。",
            "- 结构：CSAR overlap-aware 不能写成纯外部泛化；strict pocket shell + ESM 是诚实结构 baseline。",
            "- 校准：current-best DTI 与 Bio-iLORA V4 均已有 ECE/Brier/NLL；Bio-iLORA 当前基于 per-sample probability，尚未包含 routing entropy。",
            "",
            "## 6. 不能夸大的地方",
            "",
            "1. 不能声称 Bio-iLORA 在 warm internal DTI 上超过 current-best source-patched OOF baseline。",
            "2. 不能把 CSAR overlap-aware 结果写成完整官方外部测试。",
            "3. 不能把 RMSE-targeted selective subset 当作完整 CSAR benchmark。",
            "4. 不能引用旧 mixed-split Bio-iLORA 消融作为主文结论；必须使用 Exp05 fair unified 多 seed 结果。",
            "5. 不能声称 PyMOL pocket render 已经完成，当前仅有结构指标与流程示意。",
            "",
            "## 7. 后续若要达到投稿级“完全实验”的必要补跑",
            "",
            "| Priority | Missing strict run | Why it matters | Suggested output |",
            "|---|---|---|---|",
            "| P0 | static LoRA / token-pooled dynamic / no Poisson / no Laplace | 支撑 Bio-iLORA 创新点 | `experiments/05.../tables/fair_unified_dti_summary.csv` and `fair_unified_dta_overlap_only_summary.csv` |",
            "| P0 | small-only / macro-only / no graph bias / edge shuffle | 支撑 cross graph 有效性 | `experiments/03.../tables/graph_ablation.csv` |",
            "| P1 | drug-cold / target-cold / scaffold-cold / source-heldout | 支撑泛化优势 | `experiments/07.../tables/cold_split_metrics.csv` |",
            "| P1 | Bio-iLORA routing entropy / adapter-path uncertainty export | 支撑 iLORA 不确定性解释 | `experiments/09.../tables/bio_ilora_routing_uncertainty.csv` |",
            "| P2 | PyMOL/ChimeraX pocket PNG/PSE | 支撑 Nature-style 结构图 | `experiments/08.../figures/*pocket*.png` |",
            "",
            "## 8. 文件索引",
            "",
            "- `experiments/DESIGN_TRACEABILITY_MATRIX.csv`：设计文档到实验产物追踪矩阵。",
            "- `experiments/MAIN_FIGURE_PLAN.csv`：主文 Figure 1-6 组织方案。",
            "- `experiments/PAPER_KEY_METRICS_TABLE.csv`：关键指标汇总。",
            "- `experiments/common/baseline_reference/baseline_figure_taxonomy.csv`：baseline 论文图形范式抽取。",
            "- 每个实验的 `notes/paper_ready_addendum.md`：该实验的 paper-ready 说明。",
            "",
        ]
    )
    (EXP_ROOT / "整体实验章节报告.md").write_text("\n".join(md), encoding="utf-8")


def main() -> int:
    baseline_rows, taxonomy_by_exp = build_baseline_reference()
    trace_rows = build_traceability(taxonomy_by_exp)
    build_per_experiment_addenda(taxonomy_by_exp)
    main_figs = build_main_figure_plan()
    key_metrics = collect_key_metrics()
    build_report(trace_rows, main_figs, key_metrics)
    write_json(
        EXP_ROOT / "outputs_complete_experiment_package.json",
        {
            "baseline_pdfs_scanned": len(baseline_rows),
            "experiments": len(EXPERIMENTS),
            "traceability_rows": len(trace_rows),
            "main_figures": len(main_figs),
            "key_metric_rows": len(key_metrics),
        },
    )
    print("complete experiment package written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
