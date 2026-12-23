"""Validate pre-iLORA artifacts produced by steps 0-6.

The validator checks:
  - required files exist and are non-empty
  - summary counters are internally consistent
  - valid DTA rows match pair cross-graph rows
  - forced-zero rows have affinity_label=0 and measured rows remain distinguishable
  - entity cache count matches entity summary count

Use --mode quick for summary + row counts; use --mode full to stream all rows.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Dict


REQUIRED = [
    "unified_dta_pairs.csv.gz",
    "unified_dta_pairs.valid_rdkit.csv.gz",
    "enhanced_entity_summaries.jsonl.gz",
    "enhanced_pair_multiscale_cross_graphs.jsonl.gz",
    "entity_cache.sqlite",
    "enhanced_unified_summary.json",
]
MEASURED_DTA_RULES = {
    "pAffinity_median",
    "pdbbind_positive_pAffinity",
    "Kd_nM_to_pAffinity",
    "kiba_positive_score",
    "kiba_measured_score",
    "csar_neg_log10_k",
}
PAIR_GRAPH_SCHEMA_VERSION = 2


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data_process").exists() and (parent / "data").exists():
            return parent
    return Path.cwd()


def count_gzip_rows(path: Path, has_header: bool) -> int:
    count = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for count, _ in enumerate(fh, start=1):
            pass
    return max(0, count - 1) if has_header else count


def gzip_readable(path: Path) -> bool:
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            next(fh, None)
        return True
    except Exception:
        return False


def file_info(path: Path) -> Dict:
    return {
        "path": str(path),
        "exists": path.exists(),
        "bytes": path.stat().st_size if path.exists() else 0,
    }


def check_affinity_provenance(path: Path, mode: str) -> Dict:
    counters = Counter()
    if not path.is_file():
        counters["missing_file"] = 1
        return dict(counters)
    max_rows = None if mode == "full" else 250000
    with gzip.open(path, "rt", newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            counters["scanned"] += 1
            raw_dti = row.get("dti_label")
            if raw_dti in {"0", "0.0"}:
                counters["dti_negative"] += 1
            try:
                aff = float(row.get("affinity_label", "nan"))
            except (TypeError, ValueError):
                aff = None
            if aff is None or not math.isfinite(aff):
                counters["invalid_affinity"] += 1
            rule = str(row.get("affinity_rule") or "").strip()
            if rule == "dti_negative_forced_zero":
                counters["forced_zero_rows"] += 1
                if raw_dti not in {"0", "0.0"}:
                    counters["bad_forced_zero_dti_label"] += 1
                if aff != 0.0:
                    counters["bad_forced_zero_affinity"] += 1
            elif rule == "dti_binary_no_affinity":
                counters["unmeasured_binary_rows"] += 1
                if aff != 0.0:
                    counters["bad_unmeasured_binary_affinity"] += 1
            elif rule in MEASURED_DTA_RULES:
                counters["measured_rows"] += 1
                if raw_dti in {"0", "0.0"}:
                    counters["measured_dti_negative_rows"] += 1
            else:
                counters["unknown_affinity_rule_rows"] += 1
            if max_rows is not None and counters["scanned"] >= max_rows:
                counters["quick_scan_limit_reached"] = 1
                break
    return dict(counters)


def check_pair_graph_schema(path: Path, mode: str) -> Dict:
    counters = Counter()
    if not path.is_file():
        counters["missing_file"] = 1
        return dict(counters)
    max_rows = None if mode == "full" else 250000
    with gzip.open(path, "rt", encoding="utf-8", errors="strict") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            counters["scanned"] += 1
            try:
                version = int(row.get("pair_graph_schema_version", 1))
            except (TypeError, ValueError):
                counters["invalid_schema_version"] += 1
                version = None
            if version != PAIR_GRAPH_SCHEMA_VERSION:
                counters[f"unexpected_version_{version}"] += 1
            if max_rows is not None and counters["scanned"] >= max_rows:
                counters["quick_scan_limit_reached"] = 1
                break
    return dict(counters)


def main() -> None:
    project_dir = find_project_dir()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(project_dir / "data" / "03_processed" / "unified"),
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--write-report", default="")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_dir / out_dir
    report = {
        "created_at": now(),
        "output_dir": str(out_dir),
        "mode": args.mode,
        "files": {name: file_info(out_dir / name) for name in REQUIRED},
        "checks": [],
    }

    def add_check(name: str, ok: bool, detail) -> None:
        report["checks"].append({"name": name, "status": "pass" if ok else "fail", "detail": detail})

    for name, info in report["files"].items():
        add_check(f"file:{name}", info["exists"] and info["bytes"] > 0, info)

    summary_path = out_dir / "enhanced_unified_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    result = summary.get("results", {})
    unified_summary = result.get("unified_pairs", {}).get("counters", {}).get("rows")
    valid_summary = result.get("valid_pairs", {}).get("counters", {}).get("kept")
    pair_summary = result.get("pair_graphs", {}).get("counters", {}).get("written")
    entity_summary = result.get("entities", {}).get("counters", {}).get("processed_entities")

    if unified_summary is not None:
        add_check("summary:unified_rows_positive", unified_summary > 0, unified_summary)
    if valid_summary is not None and pair_summary is not None:
        add_check("summary:valid_rows_match_pair_graphs", valid_summary == pair_summary, {"valid": valid_summary, "pair_graph": pair_summary})

    if args.mode == "full":
        valid_rows = count_gzip_rows(out_dir / "unified_dta_pairs.valid_rdkit.csv.gz", has_header=True)
        pair_rows = count_gzip_rows(out_dir / "enhanced_pair_multiscale_cross_graphs.jsonl.gz", has_header=False)
        entity_rows = count_gzip_rows(out_dir / "enhanced_entity_summaries.jsonl.gz", has_header=False)
    else:
        valid_rows = int(valid_summary or 0)
        pair_rows = int(pair_summary or 0)
        entity_rows = int(entity_summary or 0)
        for name in [
            "unified_dta_pairs.csv.gz",
            "unified_dta_pairs.valid_rdkit.csv.gz",
            "enhanced_entity_summaries.jsonl.gz",
            "enhanced_pair_multiscale_cross_graphs.jsonl.gz",
        ]:
            add_check(f"gzip_readable:{name}", gzip_readable(out_dir / name), name)
    report["row_counts"] = {
        "valid_rows": valid_rows,
        "pair_graph_rows": pair_rows,
        "entity_rows": entity_rows,
    }
    add_check("rows:valid_equals_pair_graph", valid_rows == pair_rows, report["row_counts"])
    if entity_summary is not None:
        add_check("rows:entity_summary_matches_jsonl", entity_summary == entity_rows, {"summary": entity_summary, "jsonl": entity_rows})

    sqlite_path = out_dir / "entity_cache.sqlite"
    if sqlite_path.exists():
        con = sqlite3.connect(sqlite_path)
        sqlite_entities = con.execute("select count(*) from entities").fetchone()[0]
        con.close()
        report["row_counts"]["sqlite_entities"] = sqlite_entities
        add_check("rows:sqlite_matches_entity_jsonl", sqlite_entities == entity_rows, {"sqlite": sqlite_entities, "jsonl": entity_rows})

    provenance = check_affinity_provenance(
        out_dir / "unified_dta_pairs.csv.gz", args.mode
    )
    report["affinity_provenance_check"] = provenance
    add_check(
        "labels:finite_affinity",
        provenance.get("invalid_affinity", 0) == 0
        and provenance.get("missing_file", 0) == 0,
        provenance,
    )
    add_check(
        "labels:no_affinity_rules_consistent",
        provenance.get("bad_forced_zero_dti_label", 0) == 0
        and provenance.get("bad_forced_zero_affinity", 0) == 0
        and provenance.get("bad_unmeasured_binary_affinity", 0) == 0
        and provenance.get("unknown_affinity_rule_rows", 0) == 0,
        provenance,
    )

    pair_schema = check_pair_graph_schema(
        out_dir / "enhanced_pair_multiscale_cross_graphs.jsonl.gz",
        args.mode,
    )
    report["pair_graph_schema_check"] = pair_schema
    schema_errors = sum(
        count
        for name, count in pair_schema.items()
        if name.startswith("unexpected_version_")
        or name in {"invalid_schema_version", "missing_file"}
    )
    add_check(
        "pair_graph:schema_version_2",
        pair_schema.get("scanned", 0) > 0 and schema_errors == 0,
        pair_schema,
    )

    failed = [c for c in report["checks"] if c["status"] != "pass"]
    report["status"] = "pass" if not failed else "fail"

    report_path = Path(args.write_report) if args.write_report else out_dir / "PRE_ILORA_VALIDATION_REPORT.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "report": str(report_path),
        "row_counts": report["row_counts"],
        "failed": failed,
    }, indent=2, ensure_ascii=False))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
