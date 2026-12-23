"""Pool all supervision sources before exact identity splits. No model imports."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import zlib

MODES = {"cold-drug": "drug", "cold-protein": "protein", "warm": "pair"}
FOLDS = ("train", "valid", "test")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fold(key, seed):
    bucket = int(digest(f"{seed}|{key}")[:12], 16) % 10
    return FOLDS[0 if bucket < 8 else bucket - 7]


def ingest(db, paths):
    db.execute("""CREATE TABLE examples (
        uid TEXT PRIMARY KEY, drug TEXT, protein TEXT, pair TEXT, label INTEGER,
        sampled INTEGER, ordering TEXT, payload BLOB)""")
    inputs = []
    for path in paths:
        h = hashlib.sha256()
        with gzip.open(path, "rb") as src:
            for line in src:
                h.update(line)
                row = json.loads(line)
                drug, protein = row.get("canonical_drug", ""), row.get("canonical_protein", "")
                if row.get("pair_graph_schema_version") != 2 or not all(
                    re.fullmatch("[0-9a-f]{64}", value or "") for value in [drug, protein]
                ):
                    raise ValueError(f"rebuild schema 2 with canonical keys: {path}")
                uid = row["unified_pair_id"]
                label = row["dti_label"]
                if not uid or label not in (None, 0, 1) or row["dti_weight"] not in (0, 1) or row["dta_weight"] not in (0, 1):
                    raise ValueError(f"invalid ID or mask for {uid}")
                if not row["dti_weight"]:
                    label = None
                elif label is None:
                    raise ValueError(f"missing supervised label for {uid}")
                sampled = row.get("sampled_negative", False)
                if sampled and label != 0:
                    raise ValueError(f"invalid sampled negative for {uid}")
                db.execute("INSERT INTO examples VALUES (?,?,?,?,?,?,?,?)",
                           (uid, drug, protein, digest(drug + protein), label, int(sampled),
                            digest(uid), zlib.compress(line.strip(), 1)))
        inputs.append({"file": str(path), "uncompressed_sha256": h.hexdigest()})
    db.execute("CREATE INDEX pairs ON examples(pair, label)")
    db.execute("CREATE INDEX ordered ON examples(ordering)")
    initial = db.execute("SELECT count(*) FROM examples").fetchone()[0]
    removed = db.execute("""DELETE FROM examples WHERE sampled = 1 AND EXISTS (
        SELECT 1 FROM examples AS pos WHERE pos.pair = examples.pair AND pos.label = 1)""").rowcount
    db.commit()
    return {"inputs": inputs, "input_rows": initial, "removed_sampled_negatives": removed}


def export(db, out, mode, seed, provenance):
    column = MODES[mode]
    out.mkdir()
    db.create_function("partition_id", 1, lambda key: fold(key, seed))
    db.execute("DROP TABLE IF EXISTS assignment")
    db.execute(f"CREATE TABLE assignment AS SELECT uid, partition_id({column}) AS part FROM examples")
    db.execute("CREATE UNIQUE INDEX by_uid ON assignment(uid)")
    overlaps = {}
    for name in ("pair", "drug", "protein"):
        query = f"""SELECT count(*) FROM (SELECT {name} FROM examples JOIN assignment USING(uid)
                    GROUP BY {name} HAVING min(part) != max(part))"""
        overlaps[name] = db.execute(query).fetchone()[0]
    if overlaps["pair"] or overlaps[column]:
        raise RuntimeError(f"split leakage: {overlaps}")
    conflicts = 0
    with gzip.open(out / "conflicts.jsonl.gz", "wt") as log:
        for pair, ids in db.execute("""SELECT pair, group_concat(uid, char(10)) FROM examples
                GROUP BY pair HAVING min(label) != max(label)"""):
            log.write(json.dumps({"pair": pair, "ids": ids.splitlines()}) + "\n")
            conflicts += 1
    stats = {}
    for part in FOLDS:
        sources = defaultdict(Counter)
        content = hashlib.sha256()
        with gzip.open(out / f"{part}.jsonl.gz", "wb") as dst:
            query = """SELECT payload, label FROM examples JOIN assignment USING(uid)
                       WHERE part = ? ORDER BY ordering"""
            for payload, label in db.execute(query, (part,)):
                line = zlib.decompress(payload) + b"\n"
                content.update(line)
                dst.write(line)
                row = json.loads(line)
                counts = sources[row["source"]]
                counts["rows"] += 1
                counts[{None: "unknown", 1: "positive", 0: "negative"}[label]] += 1
                counts["dta_measured"] += row["dta_weight"]
                counts["both_unknown"] += int(label is None and not row["dta_weight"])
        if not sources:
            raise ValueError(f"empty {mode}/{part}, insufficient groups for this split seed")
        stats[part] = {"sources": sources, "uncompressed_sha256": content.hexdigest()}
    manifest = dict(provenance, seed=seed, mode=mode, folds=stats, overlap_groups=overlaps,
                    conflict_pairs=conflicts, policy="canonical-isomeric-exact-v1")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build(inputs, destination, modes, seed):
    if destination.exists():
        raise FileExistsError(f"choose a new split directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        staging = Path(work) / "splits"
        staging.mkdir()
        with closing(sqlite3.connect(Path(work) / "pairs.db")) as db:
            provenance = ingest(db, inputs)
            for mode in modes:
                export(db, staging / mode, mode, seed, provenance)
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.inputs, args.output_dir, args.modes, args.seed)
