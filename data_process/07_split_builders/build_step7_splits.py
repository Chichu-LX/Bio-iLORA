"""Build deterministic train/validation splits for Step 7 pair graph files."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable


MEASURED_DTA_RULES = {
    "pAffinity_median",
    "pdbbind_positive_pAffinity",
    "Kd_nM_to_pAffinity",
    "kiba_positive_score",
    "kiba_measured_score",
    "csar_neg_log10_k",
}
PAIR_GRAPH_SCHEMA_VERSION = 2


def stable_fraction(key: str, seed: int) -> float:
    digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest, 16) / float(16 ** len(digest))


def iter_jsonl_gz(path: Path) -> Iterable[Dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def update_stats(stats: Dict, split: str, row: Dict) -> None:
    schema_version = int(row.get("pair_graph_schema_version", 1))
    if schema_version != PAIR_GRAPH_SCHEMA_VERSION:
        raise ValueError(
            "pair graph schema is stale: "
            f"found={schema_version}, expected={PAIR_GRAPH_SCHEMA_VERSION}; "
            "rebuild pair graphs with --overwrite"
        )
    raw_dti = row.get("dti_label")
    affinity = float(row.get("affinity_label") or 0.0)
    if not math.isfinite(affinity):
        raise ValueError(f"non-finite affinity_label: {affinity!r}")
    rule = str(row.get("affinity_rule") or "").strip()
    affinity_type = str(row.get("affinity_type") or "").strip()
    if raw_dti is None or raw_dti == "":
        dti = None
    else:
        numeric_dti = float(raw_dti)
        if not math.isfinite(numeric_dti) or numeric_dti not in {0.0, 1.0}:
            raise ValueError(f"dti_label must be binary, got {raw_dti!r}")
        dti = int(numeric_dti)
    source = str(row.get("source") or "unknown")
    has_dta_supervision = (
        rule in MEASURED_DTA_RULES
        and affinity_type != "dti_binary_no_affinity"
        and row.get("affinity_label") not in (None, "")
        and float(row.get("dta_weight", 1)) > 0
    )
    stats[split]["rows"] += 1
    if dti is not None and float(row.get("dti_weight", 1)) > 0:
        stats[split]["dti_positive"] += dti
        stats[split]["dti_negative"] += 1 - dti
    stats[split]["source_counts"][source] += 1
    if not has_dta_supervision:
        stats[split]["dta_unmeasured_rows"] += 1
        if rule == "dti_negative_forced_zero":
            stats[split]["dta_forced_zero_rows"] += 1
    else:
        stats[split]["dta_measured_rows"] += 1
        stats[split]["dta_affinity_sum"] += affinity
        stats[split]["dta_affinity_min"] = min(stats[split]["dta_affinity_min"], affinity)
        stats[split]["dta_affinity_max"] = max(stats[split]["dta_affinity_max"], affinity)


def finalize_stats(stats: Dict) -> Dict:
    out = {}
    for split, s in stats.items():
        rows = s["rows"]
        dta_n = s["dta_measured_rows"]
        known = s["dti_positive"] + s["dti_negative"]
        out[split] = {
            "rows": rows,
            "dti_positive": s["dti_positive"],
            "dti_negative": s["dti_negative"],
            "dti_unknown": rows - known,
            "dti_positive_rate": s["dti_positive"] / known if known else None,
            "dta_measured_rows": dta_n,
            "dta_unmeasured_rows": s["dta_unmeasured_rows"],
            "dta_forced_zero_rows": s["dta_forced_zero_rows"],
            "dta_affinity_mean_measured": s["dta_affinity_sum"] / max(dta_n, 1),
            "dta_affinity_min_measured": None if dta_n == 0 else s["dta_affinity_min"],
            "dta_affinity_max_measured": None if dta_n == 0 else s["dta_affinity_max"],
            "source_counts": dict(s["source_counts"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/03_processed/unified/enhanced_pair_multiscale_cross_graphs.jsonl.gz")
    parser.add_argument("--output-dir", default="data/05_splits/step7")
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 < args.valid_fraction < 1:
        parser.error("--valid-fraction must be in (0, 1)")

    in_path = Path(args.input)
    if not in_path.is_file():
        parser.error(f"input file not found: {in_path}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "unified_train.jsonl.gz"
    valid_path = out_dir / "unified_valid.jsonl.gz"
    stats_path = out_dir / "split_stats.json"
    info = in_path.stat()
    contract = {
        "schema": PAIR_GRAPH_SCHEMA_VERSION,
        "supervision": "explicit_dti_v1",
        "path": str(in_path.resolve()),
        "bytes": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "seed": args.seed,
        "valid_fraction": args.valid_fraction,
    }
    files = (train_path, valid_path, stats_path)
    if not args.overwrite and any(p.exists() for p in files):
        if not all(p.is_file() for p in files):
            parser.error("incomplete split outputs, rebuild with --overwrite")
        previous = json.loads(stats_path.read_text(encoding="utf-8"))
        if previous.get("contract") != contract:
            parser.error("split inputs or options changed, rebuild with --overwrite")
        print(json.dumps({"status": "exists", "train": str(train_path), "valid": str(valid_path)}, ensure_ascii=False))
        return

    stats = defaultdict(lambda: {
        "rows": 0,
        "dti_positive": 0,
        "dti_negative": 0,
        "dta_measured_rows": 0,
        "dta_unmeasured_rows": 0,
        "dta_forced_zero_rows": 0,
        "dta_affinity_sum": 0.0,
        "dta_affinity_min": float("inf"),
        "dta_affinity_max": float("-inf"),
        "source_counts": Counter(),
    })
    train_tmp = train_path.with_suffix(train_path.suffix + ".tmp")
    valid_tmp = valid_path.with_suffix(valid_path.suffix + ".tmp")
    try:
        with gzip.open(train_tmp, "wt", encoding="utf-8") as train_fh, gzip.open(valid_tmp, "wt", encoding="utf-8") as valid_fh:
            for row in iter_jsonl_gz(in_path):
                key = str(row.get("unified_pair_id") or f"{row.get('drug_id')}|{row.get('target_id')}|{row.get('source')}")
                split = "valid" if stable_fraction(key, args.seed) < args.valid_fraction else "train"
                fh = valid_fh if split == "valid" else train_fh
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                update_stats(stats, split, row)
        if stats["train"]["rows"] == 0 or stats["valid"]["rows"] == 0:
            raise RuntimeError("deterministic split produced an empty train or valid set")
        stats_path.unlink(missing_ok=True)  # The manifest is the completion marker.
        train_tmp.replace(train_path)
        valid_tmp.replace(valid_path)
    finally:
        train_tmp.unlink(missing_ok=True)
        valid_tmp.unlink(missing_ok=True)

    final = {
        "contract": contract,
        "input": str(in_path),
        "seed": args.seed,
        "valid_fraction": args.valid_fraction,
        "outputs": {"train": str(train_path), "valid": str(valid_path)},
        "stats": finalize_stats(stats),
        "note": "Deterministic hash split by pair id. External CSAR/Yamanishi test sets are built separately.",
    }
    manifest = stats_path.with_suffix(".json.tmp")
    manifest.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest.replace(stats_path)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
