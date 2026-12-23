"""Clean BindingDB and PDBbind assets into model-ready metadata tables.

This script is intended to run on the server under /root/dti-dta.
It does not download data. It consumes already present BindingDB/PDBbind files.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import sqlite3
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_DIR = find_project_dir()
DATA_DIR = PROJECT_DIR / "data"
EXTERNAL_DIR = DATA_DIR / "06_external"
INTERIM_DIR = DATA_DIR / "02_interim"
PROCESSED_DIR = DATA_DIR / "03_processed" / "source"
BINDINGDB_TSV = EXTERNAL_DIR / "bindingdb" / "extracted" / "BindingDB_All.tsv"
PDBBIND_DIR = EXTERNAL_DIR / "pdbbind"

MEASUREMENT_TYPES = ["Kd", "Ki", "IC50", "EC50"]
DTI_POSITIVE_NM = 1000.0
DTI_NEGATIVE_NM = 10000.0


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _sha1(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def _safe_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _parse_affinity(value) -> Tuple[Optional[str], Optional[float]]:
    """Parse BindingDB affinity cell into (relation, nM).

    BindingDB columns are already in nM, but cells often include signs such as
    >, <, ~=, or textual fragments. We keep the first numeric value and the
    leading relation when present.
    """
    text = _safe_text(value).replace(",", "")
    if not text:
        return None, None
    rel_match = re.match(r"^\s*([<>]=?|=|~|~=|~<|~>)?", text)
    relation = rel_match.group(1) if rel_match and rel_match.group(1) else "="
    num_match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not num_match:
        return relation, None
    try:
        value_nm = float(num_match.group(0))
    except ValueError:
        return relation, None
    if not np.isfinite(value_nm) or value_nm <= 0:
        return relation, None
    return relation, value_nm


def _p_affinity(value_nm: float) -> float:
    return float(9.0 - math.log10(value_nm))


def _dti_label(relation: str, value_nm: float) -> Optional[int]:
    """Create conservative DTI labels from quantitative affinity.

    Positive: strong binder <= 1000 nM. "<" evidence is also positive when the
    reported upper bound is <= threshold.
    Negative: weak/non-binder >= 10000 nM. ">" evidence is also negative when
    the reported lower bound is >= threshold.
    Middle-range samples are left unlabeled for DTI but retained for DTA.
    """
    rel = relation or "="
    if value_nm <= DTI_POSITIVE_NM and rel not in {">", ">="}:
        return 1
    if value_nm >= DTI_NEGATIVE_NM and rel not in {"<", "<="}:
        return 0
    return None


def _is_dta_usable(relation: str) -> bool:
    return (relation or "=") in {"=", "~", "~=", ""}


def _first_nonempty(row: pd.Series, cols: Iterable[str]) -> str:
    for col in cols:
        val = _safe_text(row.get(col))
        if val:
            return val
    return ""


def _join_nonempty(row: pd.Series, cols: Iterable[str], sep: str = "|") -> str:
    values = []
    seen = set()
    for col in cols:
        val = _safe_text(row.get(col))
        if val and val not in seen:
            values.append(val)
            seen.add(val)
    return sep.join(values)


def _bindingdb_columns(path: Path) -> Tuple[List[str], List[str], List[str]]:
    header = path.open(errors="ignore").readline().rstrip("\n").split("\t")
    base_cols = [
        "BindingDB Reactant_set_id",
        "Ligand SMILES",
        "Ligand InChI Key",
        "BindingDB MonomerID",
        "Target Name",
        "Target Source Organism According to Curator or DataSource",
        "PDB ID(s) for Ligand-Target Complex",
    ]
    measure_cols = [f"{m} (nM)" for m in MEASUREMENT_TYPES]
    seq_cols = [c for c in header if c.startswith("BindingDB Target Chain Sequence")]
    uniprot_cols = [
        c for c in header
        if ("UniProt (SwissProt) Primary ID" in c or "UniProt (TrEMBL) Primary ID" in c)
    ]
    usecols = [c for c in base_cols + measure_cols + seq_cols + uniprot_cols if c in header]
    return usecols, seq_cols, uniprot_cols


def clean_bindingdb(chunksize: int = 50000) -> Dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    if not BINDINGDB_TSV.exists():
        return {"status": "missing", "path": str(BINDINGDB_TSV)}

    measure_path = PROCESSED_DIR / "bindingdb_clean_measurements.csv.gz"
    pair_path = PROCESSED_DIR / "bindingdb_pair_level.csv.gz"
    stats_path = PROCESSED_DIR / "bindingdb_clean_stats.json"

    usecols, seq_cols, uniprot_cols = _bindingdb_columns(BINDINGDB_TSV)

    total_rows = 0
    emitted = 0
    dta_rows = 0
    dti_pos = 0
    dti_neg = 0
    dti_unknown = 0
    measurement_counts = Counter()
    relation_counts = Counter()
    organism_counts = Counter()
    aggregation_path = INTERIM_DIR / "bindingdb_pair_aggregation.sqlite"
    aggregation_path.unlink(missing_ok=True)
    aggregation = sqlite3.connect(aggregation_path)
    aggregation.execute("pragma journal_mode=wal")
    aggregation.execute("pragma synchronous=normal")
    aggregation.execute(
        """
        create table pairs(
            pair_id text primary key,
            source text,
            drug_id text,
            target_id text,
            smiles text,
            inchi_key text,
            target_name text,
            organism text,
            uniprot_id text,
            protein_sequence text,
            pdb_ids text
        )
        """
    )
    aggregation.execute(
        """
        create table measurements(
            pair_id text,
            measurement_type text,
            affinity_nm real,
            p_affinity real,
            dta_usable integer,
            dti_label integer
        )
        """
    )

    with gzip.open(measure_path, "wt", newline="") as gz:
        writer = csv.DictWriter(
            gz,
            fieldnames=[
                "source", "reactant_set_id", "pair_id", "drug_id", "target_id",
                "smiles", "inchi_key", "target_name", "organism", "uniprot_id",
                "protein_sequence", "pdb_ids", "measurement_type", "relation",
                "affinity_nM", "pAffinity", "dta_usable", "dti_label",
            ],
        )
        writer.writeheader()

        reader = pd.read_csv(
            BINDINGDB_TSV,
            sep="\t",
            usecols=usecols,
            chunksize=chunksize,
            dtype=str,
            low_memory=False,
        )
        for chunk_idx, chunk in enumerate(reader, start=1):
            total_rows += len(chunk)
            for _, row in chunk.iterrows():
                smiles = _safe_text(row.get("Ligand SMILES"))
                if not smiles:
                    continue
                sequence = _join_nonempty(row, seq_cols)
                if not sequence:
                    continue
                inchi_key = _safe_text(row.get("Ligand InChI Key"))
                monomer_id = _safe_text(row.get("BindingDB MonomerID"))
                target_name = _safe_text(row.get("Target Name"))
                organism = _safe_text(row.get("Target Source Organism According to Curator or DataSource"))
                uniprot_id = _first_nonempty(row, uniprot_cols)
                pdb_ids = _safe_text(row.get("PDB ID(s) for Ligand-Target Complex"))
                reactant_set_id = _safe_text(row.get("BindingDB Reactant_set_id"))
                drug_id = inchi_key or (f"BDBM:{monomer_id}" if monomer_id else f"SMI:{_sha1(smiles)}")
                target_basis = uniprot_id or sequence
                target_id = uniprot_id or f"SEQ:{_sha1(sequence)}"
                pair_id = _sha1(drug_id + "||" + target_basis)
                organism_counts[organism or "unknown"] += 1

                for m in MEASUREMENT_TYPES:
                    col = f"{m} (nM)"
                    relation, value_nm = _parse_affinity(row.get(col))
                    if value_nm is None:
                        continue
                    pa = _p_affinity(value_nm)
                    label = _dti_label(relation or "=", value_nm)
                    dta_usable = _is_dta_usable(relation or "=")
                    out = {
                        "source": "BindingDB",
                        "reactant_set_id": reactant_set_id,
                        "pair_id": pair_id,
                        "drug_id": drug_id,
                        "target_id": target_id,
                        "smiles": smiles,
                        "inchi_key": inchi_key,
                        "target_name": target_name,
                        "organism": organism,
                        "uniprot_id": uniprot_id,
                        "protein_sequence": sequence,
                        "pdb_ids": pdb_ids,
                        "measurement_type": m,
                        "relation": relation or "=",
                        "affinity_nM": f"{value_nm:.8g}",
                        "pAffinity": f"{pa:.6f}",
                        "dta_usable": int(dta_usable),
                        "dti_label": "" if label is None else label,
                    }
                    writer.writerow(out)
                    emitted += 1
                    dta_rows += int(dta_usable)
                    if label == 1:
                        dti_pos += 1
                    elif label == 0:
                        dti_neg += 1
                    else:
                        dti_unknown += 1
                    measurement_counts[m] += 1
                    relation_counts[relation or "="] += 1

                    aggregation.execute(
                        """
                        insert or ignore into pairs(
                            pair_id, source, drug_id, target_id, smiles,
                            inchi_key, target_name, organism, uniprot_id,
                            protein_sequence, pdb_ids
                        ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pair_id,
                            "BindingDB",
                            drug_id,
                            target_id,
                            smiles,
                            inchi_key,
                            target_name,
                            organism,
                            uniprot_id,
                            sequence,
                            pdb_ids,
                        ),
                    )
                    aggregation.execute(
                        """
                        insert into measurements(
                            pair_id, measurement_type, affinity_nm, p_affinity,
                            dta_usable, dti_label
                        ) values (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pair_id,
                            m,
                            value_nm,
                            pa,
                            int(dta_usable),
                            label,
                        ),
                    )

            if chunk_idx % 20 == 0:
                aggregation.commit()
                pair_count = aggregation.execute(
                    "select count(*) from pairs"
                ).fetchone()[0]
                print(f"[bindingdb] chunks={chunk_idx}, raw_rows={total_rows}, measurements={emitted}, pairs={pair_count}", flush=True)
    aggregation.commit()
    aggregation.execute(
        "create index measurements_pair_id_idx on measurements(pair_id)"
    )
    aggregation.commit()

    with gzip.open(pair_path, "wt", newline="") as gz:
        writer = csv.DictWriter(
            gz,
            fieldnames=[
                "source", "pair_id", "drug_id", "target_id", "smiles", "inchi_key",
                "target_name", "organism", "uniprot_id", "protein_sequence", "pdb_ids",
                "measurement_types", "affinity_nM_median", "pAffinity_median",
                "num_dta_measurements", "dti_label",
            ],
        )
        writer.writeheader()
        pair_dta = 0
        pair_pos = 0
        pair_neg = 0
        pair_unknown = 0
        query = """
            select
                p.source, p.pair_id, p.drug_id, p.target_id, p.smiles,
                p.inchi_key, p.target_name, p.organism, p.uniprot_id,
                p.protein_sequence, p.pdb_ids,
                group_concat(distinct m.measurement_type),
                group_concat(case when m.dta_usable=1 then m.affinity_nm end),
                group_concat(case when m.dta_usable=1 then m.p_affinity end),
                group_concat(case when m.dti_label is not null then m.dti_label end)
            from pairs p
            join measurements m on m.pair_id = p.pair_id
            group by p.pair_id
            order by p.pair_id
        """
        for row in aggregation.execute(query):
            (
                source,
                pair_id,
                drug_id,
                target_id,
                smiles,
                inchi_key,
                target_name,
                organism,
                uniprot_id,
                protein_sequence,
                pdb_ids,
                measurement_types_text,
                affinity_text,
                p_affinity_text,
                label_text,
            ) = row
            labels = (
                [int(value) for value in label_text.split(",")]
                if label_text
                else []
            )
            if 1 in labels:
                dti_label = 1
                pair_pos += 1
            elif labels and all(x == 0 for x in labels):
                dti_label = 0
                pair_neg += 1
            else:
                dti_label = ""
                pair_unknown += 1
            values = (
                [float(value) for value in p_affinity_text.split(",")]
                if p_affinity_text
                else []
            )
            affinities = (
                [float(value) for value in affinity_text.split(",")]
                if affinity_text
                else []
            )
            if values:
                pair_dta += 1
            writer.writerow({
                "source": source,
                "pair_id": pair_id,
                "drug_id": drug_id,
                "target_id": target_id,
                "smiles": smiles,
                "inchi_key": inchi_key,
                "target_name": target_name,
                "organism": organism,
                "uniprot_id": uniprot_id,
                "protein_sequence": protein_sequence,
                "pdb_ids": pdb_ids,
                "measurement_types": "|".join(
                    sorted((measurement_types_text or "").split(","))
                ),
                "affinity_nM_median": "" if not affinities else f"{float(np.median(affinities)):.8g}",
                "pAffinity_median": "" if not values else f"{float(np.median(values)):.6f}",
                "num_dta_measurements": len(values),
                "dti_label": dti_label,
            })
    unique_pairs = aggregation.execute("select count(*) from pairs").fetchone()[0]
    aggregation.close()
    aggregation_path.unlink(missing_ok=True)

    stats = {
        "status": "cleaned",
        "started_input": str(BINDINGDB_TSV),
        "created_at": _now(),
        "rules": {
            "affinity_unit": "nM",
            "pAffinity": "-log10(affinity_M) = 9 - log10(affinity_nM)",
            "dta_usable_relations": ["=", "~", "~=", ""],
            "dti_positive": f"affinity_nM <= {DTI_POSITIVE_NM} and not lower-bound-only",
            "dti_negative": f"affinity_nM >= {DTI_NEGATIVE_NM} and not upper-bound-only",
            "pair_level_label": "positive if any positive measurement; negative if all labeled measurements are negative; otherwise unknown",
        },
        "raw_rows": total_rows,
        "measurement_rows": emitted,
        "dta_usable_measurement_rows": dta_rows,
        "dti_measurement_positive": dti_pos,
        "dti_measurement_negative": dti_neg,
        "dti_measurement_unknown": dti_unknown,
        "unique_pairs": unique_pairs,
        "pair_level_dta_rows": pair_dta,
        "pair_level_dti_positive": pair_pos,
        "pair_level_dti_negative": pair_neg,
        "pair_level_dti_unknown": pair_unknown,
        "measurement_type_counts": dict(measurement_counts),
        "relation_counts": dict(relation_counts),
        "top_organisms": dict(organism_counts.most_common(20)),
        "outputs": {
            "measurement_csv_gz": str(measure_path),
            "pair_csv_gz": str(pair_path),
            "stats_json": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = member.filename
            if name.startswith("__MACOSX/") or "/__MACOSX/" in name or Path(name).name.startswith("._"):
                continue
            target = dest / name
            if not str(target.resolve()).startswith(str(dest.resolve())):
                raise RuntimeError(f"Unsafe zip member: {name}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.stat().st_size == member.file_size:
                    continue
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _parse_pdbbind_index(index_path: Path) -> Dict[str, Dict]:
    meta = {}
    if not index_path.exists():
        return meta
    for line in index_path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        pdb_id = parts[0].lower()
        try:
            resolution = float(parts[1])
        except ValueError:
            resolution = None
        try:
            year = int(parts[2])
        except ValueError:
            year = None
        try:
            affinity = float(parts[3])
        except ValueError:
            continue
        raw_value = parts[4] if len(parts) > 4 else ""
        ligand = ""
        lig_match = re.search(r"\(([^()]+)\)\s*$", line)
        if lig_match:
            ligand = lig_match.group(1)
        meta[pdb_id] = {
            "pdb_id": pdb_id,
            "resolution": resolution,
            "release_year": year,
            "pAffinity": affinity,
            "raw_affinity": raw_value,
            "ligand_name": ligand,
        }
    return meta


def _complex_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-zA-Z]{4}", p.name)]
    if dirs:
        return sorted(dirs)
    nested = root / root.name
    if nested.exists():
        return sorted([p for p in nested.iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-zA-Z]{4}", p.name)])
    return []


def _find_complex_file(comp_dir: Path, pdb_id: str, suffixes: List[str]) -> str:
    for suffix in suffixes:
        candidate = comp_dir / f"{pdb_id}_{suffix}"
        if candidate.exists():
            return str(candidate)
    for suffix in suffixes:
        matches = list(comp_dir.glob(f"*_{suffix}"))
        if matches:
            return str(matches[0])
    return ""


def clean_pdbbind() -> Dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    general_zip = PDBBIND_DIR / "general-set-except-refined.zip"
    general_root = PDBBIND_DIR / "general-set-except-refined"
    if general_zip.exists():
        _safe_extract_zip(general_zip, PDBBIND_DIR)

    index_candidates = [
        PDBBIND_DIR / "INDEX_data.2016",
        PDBBIND_DIR / "dhil" / "INDEX_data.2016",
        PDBBIND_DIR / "INDEX_general_PL_data.2016",
    ]
    index_path = next((p for p in index_candidates if p.exists()), index_candidates[0])
    index = _parse_pdbbind_index(index_path)

    set_roots = {
        "general-set-except-refined": general_root,
        "dhil-refined-set": PDBBIND_DIR / "dhil" / "refined-set",
        "dhil-core-set": PDBBIND_DIR / "dhil" / "core-set",
    }

    out_path = PROCESSED_DIR / "pdbbind_clean_complexes.csv"
    stats_path = PROCESSED_DIR / "pdbbind_clean_stats.json"
    rows = []
    missing_index = 0
    for set_name, root in set_roots.items():
        for comp_dir in _complex_dirs(root):
            pdb_id = comp_dir.name.lower()
            meta = index.get(pdb_id, {})
            if not meta:
                missing_index += 1
            protein = _find_complex_file(comp_dir, pdb_id, ["protein.pdb"])
            ligand_sdf = _find_complex_file(comp_dir, pdb_id, ["ligand.sdf"])
            ligand_mol2 = _find_complex_file(comp_dir, pdb_id, ["ligand.mol2"])
            pocket_pdb = _find_complex_file(comp_dir, pdb_id, ["pocket.pdb"])
            row = {
                "source": "PDBbind",
                "source_set": set_name,
                "pdb_id": pdb_id,
                "complex_dir": str(comp_dir),
                "protein_pdb": protein,
                "ligand_sdf": ligand_sdf,
                "ligand_mol2": ligand_mol2,
                "pocket_pdb": pocket_pdb,
                "has_protein": int(bool(protein)),
                "has_ligand": int(bool(ligand_sdf or ligand_mol2)),
                "has_pocket": int(bool(pocket_pdb)),
                "pAffinity": meta.get("pAffinity", ""),
                "raw_affinity": meta.get("raw_affinity", ""),
                "resolution": meta.get("resolution", ""),
                "release_year": meta.get("release_year", ""),
                "ligand_name": meta.get("ligand_name", ""),
            }
            rows.append(row)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "source", "source_set", "pdb_id", "complex_dir", "protein_pdb",
            "ligand_sdf", "ligand_mol2", "pocket_pdb", "has_protein",
            "has_ligand", "has_pocket", "pAffinity", "raw_affinity",
            "resolution", "release_year", "ligand_name",
        ])
        writer.writeheader()
        writer.writerows(rows)

    by_set = Counter(r["source_set"] for r in rows)
    complete_rows = [
        r for r in rows
        if r["has_protein"] and r["has_ligand"] and r["has_pocket"] and r["pAffinity"] != ""
    ]
    affinities = np.array([float(r["pAffinity"]) for r in complete_rows], dtype=float) if complete_rows else np.array([])
    stats = {
        "status": "cleaned",
        "created_at": _now(),
        "index_path": str(index_path),
        "index_entries": len(index),
        "complex_rows": len(rows),
        "complete_complex_rows": len(complete_rows),
        "missing_index_rows": missing_index,
        "by_set": dict(by_set),
        "file_availability": {
            "protein": int(sum(r["has_protein"] for r in rows)),
            "ligand": int(sum(r["has_ligand"] for r in rows)),
            "pocket": int(sum(r["has_pocket"] for r in rows)),
        },
        "pAffinity": {
            "min": None if affinities.size == 0 else float(affinities.min()),
            "max": None if affinities.size == 0 else float(affinities.max()),
            "mean": None if affinities.size == 0 else float(affinities.mean()),
            "std": None if affinities.size == 0 else float(affinities.std()),
        },
        "outputs": {
            "complex_csv": str(out_path),
            "stats_json": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


def write_combined_summary(bindingdb_stats: Dict, pdbbind_stats: Dict) -> Dict:
    summary_path = PROCESSED_DIR / "final_dataset_summary.json"
    summary = {
        "created_at": _now(),
        "bindingdb": bindingdb_stats,
        "pdbbind": pdbbind_stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bindingdb", action="store_true")
    parser.add_argument("--skip-pdbbind", action="store_true")
    parser.add_argument("--chunksize", type=int, default=50000)
    args = parser.parse_args()

    bindingdb_stats = {"status": "skipped"}
    pdbbind_stats = {"status": "skipped"}
    if not args.skip_bindingdb:
        bindingdb_stats = clean_bindingdb(chunksize=args.chunksize)
        print(json.dumps(bindingdb_stats, indent=2, ensure_ascii=False))
    if not args.skip_pdbbind:
        pdbbind_stats = clean_pdbbind()
        print(json.dumps(pdbbind_stats, indent=2, ensure_ascii=False))
    summary = write_combined_summary(bindingdb_stats, pdbbind_stats)
    print(json.dumps({
        "summary_path": str(PROCESSED_DIR / "final_dataset_summary.json"),
        "bindingdb_status": summary["bindingdb"].get("status"),
        "pdbbind_status": summary["pdbbind"].get("status"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
