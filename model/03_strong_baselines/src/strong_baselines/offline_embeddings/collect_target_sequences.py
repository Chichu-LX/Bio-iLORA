"""Collect unique target sequences needed by the DTI validation pipeline.

The unified CSV is the most reliable source because it already contains the
resolved `target_id -> protein_sequence` mapping used when the split jsonl files
were created. This avoids guessing BindingDB polymer ids from FASTA headers.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


AA_RE = re.compile(r"[^ACDEFGHIKLMNPQRSTVWYBXZUO]", re.I)


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore", newline="")
    return open(path, "rt", encoding="utf-8", errors="ignore", newline="")


def read_split_targets(path: Path) -> tuple[set[str], Counter]:
    targets: set[str] = set()
    sources: Counter = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            tid = str(obj.get("target_id") or "").strip()
            if tid:
                targets.add(tid)
                sources[str(obj.get("source") or "unknown")] += 1
    return targets, sources


def clean_sequence(seq: str) -> str:
    seq = AA_RE.sub("", str(seq or "").upper())
    return seq.replace("U", "X").replace("Z", "X").replace("B", "X").replace("O", "X")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--unified-csv", default="data/03_processed/unified/unified_dta_pairs.csv.gz")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--output-jsonl", default="data/04_features/embeddings/target_sequences_for_esm.jsonl")
    parser.add_argument("--min-length", type=int, default=20)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_path = project / args.output_jsonl
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_targets, train_sources = read_split_targets(project / args.train)
    valid_targets, valid_sources = read_split_targets(project / args.valid)
    wanted = train_targets | valid_targets

    seq_by_target: dict[str, str] = {}
    conflict_counts: Counter = Counter()
    source_by_target: dict[str, Counter] = defaultdict(Counter)

    with open_text(project / args.unified_csv) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tid = str(row.get("target_id") or "").strip()
            if tid not in wanted or tid in seq_by_target:
                continue
            seq = clean_sequence(row.get("protein_sequence") or "")
            if len(seq) < args.min_length:
                continue
            old = seq_by_target.get(tid)
            if old and old != seq:
                conflict_counts[tid] += 1
                if len(seq) > len(old):
                    seq_by_target[tid] = seq
            else:
                seq_by_target[tid] = seq
            source_by_target[tid][str(row.get("source") or "unknown")] += 1
            if len(seq_by_target) == len(wanted):
                break

    with open(out_path, "w", encoding="utf-8") as out:
        for tid in sorted(seq_by_target):
            out.write(json.dumps({
                "target_id": tid,
                "sequence": seq_by_target[tid],
                "length": len(seq_by_target[tid]),
                "sources_seen": dict(source_by_target.get(tid, Counter())),
            }, ensure_ascii=False) + "\n")

    missing = sorted(wanted - set(seq_by_target))
    report = {
        "wanted_targets": len(wanted),
        "train_targets": len(train_targets),
        "valid_targets": len(valid_targets),
        "written_targets": len(seq_by_target),
        "missing_targets": len(missing),
        "missing_sample": missing[:30],
        "train_source_rows": dict(train_sources),
        "valid_source_rows": dict(valid_sources),
        "sequence_conflict_targets": len(conflict_counts),
        "output_jsonl": str(out_path),
    }
    (out_path.with_suffix(".summary.json")).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

