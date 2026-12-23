#!/usr/bin/env python3
"""Build pair-id filters for a true RDKit Bemis-Murcko scaffold-cold split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:  # pragma: no cover
    Chem = None
    MurckoScaffold = None


def stable_bucket(text: str, buckets: int) -> int:
    digest = hashlib.md5(str(text).encode("utf-8")).hexdigest()
    return int(digest, 16) % buckets


def scaffold_smiles(smiles: str) -> str:
    if Chem is None or MurckoScaffold is None:
        return ""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return ""
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaf or Chem.MolToSmiles(mol, isomericSmiles=False)


def write_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for pair_id in ids:
            fh.write(f"{pair_id}\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified", default="data/03_processed/unified/unified_dta_pairs.valid_rdkit.csv.gz")
    ap.add_argument("--output-dir", default="data/05_splits/publication/scaffold_cold")
    ap.add_argument("--holdout-buckets", type=int, default=10)
    ap.add_argument("--holdout-bucket", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=200000)
    args = ap.parse_args()

    if Chem is None or MurckoScaffold is None:
        ap.error("RDKit is required for a scaffold split")
    if args.holdout_buckets < 2 or not 0 <= args.holdout_bucket < args.holdout_buckets:
        ap.error("invalid holdout bucket or bucket count")
    if args.chunksize <= 0:
        ap.error("chunksize must be positive")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaffold_cache: dict[str, str] = {}
    heldout_pair_ids: list[str] = []
    rows = 0
    scaffold_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    heldout_source_counts: dict[str, int] = {}

    usecols = ["unified_pair_id", "source", "drug_id", "smiles"]
    for chunk in pd.read_csv(args.unified, usecols=usecols, chunksize=args.chunksize, dtype=str, keep_default_na=False):
        for rec in chunk.itertuples(index=False):
            rows += 1
            smiles = str(rec.smiles)
            drug_id = str(rec.drug_id)
            scaf = scaffold_cache.get(drug_id)
            if scaf is None:
                scaf = scaffold_smiles(smiles)
                if not scaf or not drug_id:
                    raise ValueError(f"invalid drug ID or SMILES at row {rows}")
                scaffold_cache[drug_id] = scaf
            scaffold_counts[scaf] = scaffold_counts.get(scaf, 0) + 1
            src = str(rec.source)
            source_counts[src] = source_counts.get(src, 0) + 1
            if stable_bucket(scaf, args.holdout_buckets) == args.holdout_bucket:
                heldout_pair_ids.append(str(rec.unified_pair_id))
                heldout_source_counts[src] = heldout_source_counts.get(src, 0) + 1

    if not 0 < len(heldout_pair_ids) < rows:
        raise ValueError("empty train or held-out split")
    write_ids(out_dir / "heldout_pair_ids.txt", heldout_pair_ids)
    write_ids(out_dir / "train_exclude_pair_ids.txt", heldout_pair_ids)
    write_ids(out_dir / "valid_include_pair_ids.txt", heldout_pair_ids)
    summary = {
        "input": args.unified,
        "rows_scanned": rows,
        "unique_drugs": len(scaffold_cache),
        "unique_scaffolds": len(scaffold_counts),
        "holdout_buckets": args.holdout_buckets,
        "holdout_bucket": args.holdout_bucket,
        "heldout_pair_ids": len(heldout_pair_ids),
        "heldout_fraction_over_unified": len(heldout_pair_ids) / max(rows, 1),
        "source_counts": source_counts,
        "heldout_source_counts": heldout_source_counts,
        "rdkit_available": Chem is not None and MurckoScaffold is not None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "scaffold_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["scaffold", "count", "heldout"])
        writer.writeheader()
        for scaf, count in sorted(scaffold_counts.items(), key=lambda kv: kv[1], reverse=True)[:10000]:
            writer.writerow({
                "scaffold": scaf,
                "count": count,
                "heldout": int(stable_bucket(scaf, args.holdout_buckets) == args.holdout_bucket),
            })
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
