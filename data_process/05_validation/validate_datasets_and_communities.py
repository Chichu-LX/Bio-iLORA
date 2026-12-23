"""Validate prepared DTI/DTA datasets and multi-scale community artifacts.

Read-only for datasets. Writes JSON and Markdown reports under validation/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZJUO-*?")


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path(__file__).resolve().parent.parent


PROJECT_DIR = find_project_dir()
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "03_processed" / "source"
COMMUNITY_DIR = DATA_DIR / "03_processed" / "communities"
VALIDATION_DIR = PROJECT_DIR / "reports" / "data_validation"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def file_info(path: Path) -> Dict:
    return {"path": str(path), "exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0}


def finite_stats(values: Iterable[float]) -> Dict:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"count": 0, "finite": 0}
    finite = arr[np.isfinite(arr)]
    out = {"count": int(arr.size), "finite": int(finite.size), "nan_or_inf": int(arr.size - finite.size)}
    if finite.size:
        out.update({"min": float(np.min(finite)), "max": float(np.max(finite)), "mean": float(np.mean(finite)), "std": float(np.std(finite))})
    return out


def valid_smiles_count(smiles_values: Iterable[str], limit: Optional[int] = None) -> Dict:
    total = valid = invalid = empty = 0
    examples = []
    for smi in smiles_values:
        if limit is not None and total >= limit:
            break
        total += 1
        if smi is None or (isinstance(smi, float) and math.isnan(smi)) or not str(smi).strip():
            empty += 1
            continue
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            invalid += 1
            if len(examples) < 5:
                examples.append(str(smi)[:120])
        else:
            valid += 1
    return {"checked": total, "valid": valid, "invalid": invalid, "empty": empty, "invalid_examples": examples}


def sequence_quality(values: Iterable[str]) -> Dict:
    total = empty = invalid_chars = 0
    lengths = []
    examples = []
    for seq in values:
        total += 1
        text = "" if seq is None or (isinstance(seq, float) and math.isnan(seq)) else str(seq).strip()
        if not text:
            empty += 1
            continue
        lengths.append(len(text))
        bad = sorted(set(text.upper()) - AA_ALLOWED)
        if bad:
            invalid_chars += 1
            if len(examples) < 5:
                examples.append({"bad_chars": "".join(bad), "prefix": text[:80]})
    out = {"count": total, "empty": empty, "invalid_char_rows": invalid_chars, "invalid_examples": examples}
    if lengths:
        arr = np.asarray(lengths)
        out.update({"min_len": int(arr.min()), "max_len": int(arr.max()), "mean_len": float(arr.mean())})
    return out


def validate_deepdta(name: str) -> Dict:
    root = DATA_DIR / "01_raw" / name
    out = {"files": {p.name: file_info(p) for p in sorted(root.glob("*"))}}
    ligands_path = root / "ligands_can.txt"
    proteins_path = root / "proteins.txt"
    y_path = root / "Y"
    ligands = json.loads(ligands_path.read_text()) if ligands_path.exists() else {}
    proteins = json.loads(proteins_path.read_text()) if proteins_path.exists() else {}
    out["ligands"] = {
        "count": len(ligands),
        "empty_keys": sum(1 for k in ligands if not str(k).strip()),
        "empty_smiles": sum(1 for v in ligands.values() if not str(v).strip()),
        "smiles_validity": valid_smiles_count(ligands.values()),
    }
    out["proteins"] = {"count": len(proteins), **sequence_quality(proteins.values())}
    if y_path.exists():
        try:
            y = pickle.load(open(y_path, "rb"), encoding="latin1")
        except Exception:
            y = np.loadtxt(y_path, delimiter=",")
        arr = np.asarray(y, dtype=float)
        finite = np.isfinite(arr)
        out["affinity_matrix"] = {
            "shape": list(arr.shape),
            "expected_shape": [len(ligands), len(proteins)],
            "shape_matches": list(arr.shape) == [len(ligands), len(proteins)],
            "finite_pairs": int(finite.sum()),
            "missing_or_inf": int(arr.size - finite.sum()),
            "stats": finite_stats(arr[finite].ravel()),
        }
    else:
        out["affinity_matrix"] = {"exists": False}
    return out


def validate_csv(path: Path, required_cols, numeric_cols=(), label_col: Optional[str] = None, chunksize: int = 200000) -> Dict:
    out = {"file": file_info(path), "rows": 0, "nulls": Counter(), "numeric": {}, "label_counts": {}}
    if not path.exists():
        return out
    numeric_values = {col: [] for col in numeric_cols}
    label_counts = Counter()
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        out["rows"] += len(chunk)
        for col in required_cols:
            if col in chunk.columns:
                empty_strings = (chunk[col].astype(str).str.strip() == "").sum()
                out["nulls"][col] += int(chunk[col].isna().sum() + empty_strings)
            else:
                out["nulls"][col] += len(chunk)
        for col in numeric_cols:
            if col in chunk.columns:
                vals = pd.to_numeric(chunk[col], errors="coerce")
                numeric_values[col].extend(vals.dropna().tolist())
        if label_col and label_col in chunk.columns:
            vals = chunk[label_col].where(~chunk[label_col].isna(), "unknown")
            label_counts.update(str(v) for v in vals.tolist())
    out["nulls"] = dict(out["nulls"])
    out["numeric"] = {col: finite_stats(vals) for col, vals in numeric_values.items()}
    out["label_counts"] = dict(label_counts)
    return out


def validate_bindingdb(sample_smiles: int = 100000, sample_sequences: int = 100000) -> Dict:
    pair_path = PROCESSED_DIR / "bindingdb_pair_level.csv.gz"
    meas_path = PROCESSED_DIR / "bindingdb_clean_measurements.csv.gz"
    out = {
        "pair_level": validate_csv(pair_path, ["pair_id", "drug_id", "target_id", "smiles", "protein_sequence"], ["affinity_nM_median", "pAffinity_median", "num_dta_measurements"], "dti_label"),
        "measurements": validate_csv(meas_path, ["pair_id", "drug_id", "target_id", "smiles", "protein_sequence", "measurement_type", "affinity_nM"], ["affinity_nM", "pAffinity"], "dti_label"),
    }
    if pair_path.exists():
        sample = pd.read_csv(pair_path, usecols=["pair_id", "smiles", "protein_sequence"], nrows=max(sample_smiles, sample_sequences))
        out["sample_smiles_validity"] = valid_smiles_count(sample["smiles"].head(sample_smiles), limit=sample_smiles)
        out["sample_sequence_quality"] = sequence_quality(sample["protein_sequence"].head(sample_sequences))
        out["sample_duplicate_pair_ids"] = int(sample["pair_id"].duplicated().sum())
        out["sample_size_note"] = "Full BindingDB SMILES validation is sampled for speed; full community artifacts also record invalid_smiles statuses."
    return out


def validate_pdbbind() -> Dict:
    path = PROCESSED_DIR / "pdbbind_clean_complexes.csv"
    out = validate_csv(path, ["pdb_id", "complex_dir", "protein_pdb", "has_protein", "has_ligand", "pAffinity"], ["pAffinity", "resolution", "release_year"])
    if path.exists():
        df = pd.read_csv(path)
        out["flag_counts"] = {col: df[col].value_counts(dropna=False).to_dict() for col in ["has_protein", "has_ligand", "has_pocket"] if col in df.columns}
        path_cols = ["complex_dir", "protein_pdb", "ligand_sdf", "ligand_mol2", "pocket_pdb"]
        out["missing_physical_paths"] = {col: int(sum(not Path(str(v)).exists() for v in df[col].dropna())) for col in path_cols if col in df.columns}
    return out


def validate_community_entities() -> Dict:
    path = COMMUNITY_DIR / "entity_multiscale_communities.jsonl.gz"
    out = {"file": file_info(path), "rows": 0, "entity_type_counts": Counter(), "status_counts": Counter(), "empty_small": 0, "empty_macro": 0, "missing_small_text": 0, "missing_macro_text": 0, "small_graph_edge_total": 0, "macro_graph_edge_total": 0}
    if not path.exists():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out["rows"] += 1
            out["entity_type_counts"][rec.get("entity_type", "unknown")] += 1
            out["status_counts"][rec.get("status", "unknown")] += 1
            small = rec.get("small_communities") or []
            macro = rec.get("macro_communities") or []
            if not small:
                out["empty_small"] += 1
            if not macro:
                out["empty_macro"] += 1
            out["missing_small_text"] += sum(1 for c in small if not str(c.get("text", "")).strip())
            out["missing_macro_text"] += sum(1 for c in macro if not str(c.get("text", "")).strip())
            out["small_graph_edge_total"] += len(rec.get("small_graph_edges") or [])
            out["macro_graph_edge_total"] += len(rec.get("macro_graph_edges") or [])
    out["entity_type_counts"] = dict(out["entity_type_counts"])
    out["status_counts"] = dict(out["status_counts"])
    return out


def validate_community_pairs() -> Dict:
    path = COMMUNITY_DIR / "pair_multiscale_cross_graphs.jsonl.gz"
    out = {"file": file_info(path), "rows": 0, "source_counts": Counter(), "dti_label_counts": Counter(), "dta_missing": 0, "empty_small_cross": 0, "empty_macro_cross": 0, "zero_drug_community": 0, "zero_protein_community": 0}
    if not path.exists():
        return out
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out["rows"] += 1
            out["source_counts"][rec.get("source", "unknown")] += 1
            label = rec.get("dti_label")
            out["dti_label_counts"]["unknown" if label is None else str(label)] += 1
            if rec.get("dta_value") is None:
                out["dta_missing"] += 1
            if not rec.get("small_cross_edges"):
                out["empty_small_cross"] += 1
            if not rec.get("macro_cross_edges"):
                out["empty_macro_cross"] += 1
            if int(rec.get("drug_small_count") or 0) == 0 or int(rec.get("drug_macro_count") or 0) == 0:
                out["zero_drug_community"] += 1
            if int(rec.get("protein_small_count") or 0) == 0 or int(rec.get("protein_macro_count") or 0) == 0:
                out["zero_protein_community"] += 1
    out["source_counts"] = dict(out["source_counts"])
    out["dti_label_counts"] = dict(out["dti_label_counts"])
    return out


def validate_sqlite() -> Dict:
    path = COMMUNITY_DIR / "community_cache.sqlite"
    out = {"file": file_info(path), "tables": {}}
    if not path.exists():
        return out
    con = sqlite3.connect(path)
    tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
    for table in tables:
        out["tables"][table] = int(con.execute(f"select count(*) from {table}").fetchone()[0])
    con.close()
    return out


def add_assessment(report: Dict) -> None:
    checks = []
    def check(name, ok, detail, level="error"):
        checks.append({"name": name, "status": "pass" if ok else level, "detail": detail})
    for name in ["davis", "kiba"]:
        ds = report["datasets"].get(name, {})
        mat = ds.get("affinity_matrix", {})
        check(f"{name} matrix shape", mat.get("shape_matches") is True, str(mat.get("shape")))
        check(f"{name} smiles validity", ds.get("ligands", {}).get("smiles_validity", {}).get("invalid", 1) == 0, str(ds.get("ligands", {}).get("smiles_validity")))
        check(f"{name} protein empties", ds.get("proteins", {}).get("empty", 1) == 0, str(ds.get("proteins", {})))
    bdb = report["datasets"].get("bindingdb", {})
    pair = bdb.get("pair_level", {})
    check("BindingDB pair rows", pair.get("rows", 0) > 0, str(pair.get("rows")))
    for col in ["pair_id", "drug_id", "target_id", "smiles", "protein_sequence"]:
        check(f"BindingDB null {col}", pair.get("nulls", {}).get(col, 1) == 0, str(pair.get("nulls", {}).get(col)))
    check("BindingDB sampled SMILES", bdb.get("sample_smiles_validity", {}).get("invalid", 1) == 0, str(bdb.get("sample_smiles_validity")), level="warning")
    pdb = report["datasets"].get("pdbbind", {})
    check("PDBbind rows", pdb.get("rows", 0) > 0, str(pdb.get("rows")))
    missing_paths = sum(pdb.get("missing_physical_paths", {}).values()) if pdb.get("missing_physical_paths") else 0
    check("PDBbind physical files", missing_paths == 0, str(pdb.get("missing_physical_paths")), level="warning")
    ent = report["communities"].get("entities", {})
    pairs = report["communities"].get("pairs", {})
    sql = report["communities"].get("sqlite", {}).get("tables", {})
    check("Entity communities readable", ent.get("rows", 0) > 0, str(ent.get("rows")))
    check("Pair cross graphs readable", pairs.get("rows", 0) > 0, str(pairs.get("rows")))
    check("Entity JSONL equals SQLite", ent.get("rows") == sql.get("entities"), f"jsonl={ent.get('rows')} sqlite={sql.get('entities')}")
    check("Pair JSONL equals SQLite", pairs.get("rows") == sql.get("processed_pairs"), f"jsonl={pairs.get('rows')} sqlite={sql.get('processed_pairs')}")
    check("Community summary text", ent.get("missing_small_text", 1) == 0 and ent.get("missing_macro_text", 1) == 0, f"small_missing={ent.get('missing_small_text')} macro_missing={ent.get('missing_macro_text')}", level="warning")
    check("Cross graph non-empty rate", pairs.get("empty_small_cross", 0) < pairs.get("rows", 0), f"empty_small={pairs.get('empty_small_cross')} empty_macro={pairs.get('empty_macro_cross')}", level="warning")
    report["assessment"] = checks
    report["assessment_counts"] = dict(Counter(c["status"] for c in checks))


def write_markdown(report: Dict, path: Path) -> None:
    lines = ["# DTI/DTA Data Quality Validation", "", f"- Created at: `{report['created_at']}`", f"- Project: `{report['project_dir']}`", f"- Assessment counts: `{report.get('assessment_counts', {})}`", ""]
    lines.append("## Dataset Overview")
    for name, ds in report["datasets"].items():
        lines.append(f"### {name}")
        if name in {"davis", "kiba"}:
            lines.append(f"- Ligands: `{ds.get('ligands', {}).get('count')}`; proteins: `{ds.get('proteins', {}).get('count')}`")
            lines.append(f"- Matrix: `{ds.get('affinity_matrix', {}).get('shape')}`; finite pairs: `{ds.get('affinity_matrix', {}).get('finite_pairs')}`")
            lines.append(f"- SMILES validity: `{ds.get('ligands', {}).get('smiles_validity')}`")
        elif name == "bindingdb":
            lines.append(f"- Pair-level rows: `{ds.get('pair_level', {}).get('rows')}`")
            lines.append(f"- Measurement rows: `{ds.get('measurements', {}).get('rows')}`")
            lines.append(f"- DTI labels: `{ds.get('pair_level', {}).get('label_counts')}`")
            lines.append(f"- Pair nulls: `{ds.get('pair_level', {}).get('nulls')}`")
            lines.append(f"- Sample SMILES validity: `{ds.get('sample_smiles_validity')}`")
        elif name == "pdbbind":
            lines.append(f"- Complex rows: `{ds.get('rows')}`")
            lines.append(f"- Flags: `{ds.get('flag_counts')}`")
            lines.append(f"- Missing physical paths: `{ds.get('missing_physical_paths')}`")
            lines.append(f"- pAffinity stats: `{ds.get('numeric', {}).get('pAffinity')}`")
        lines.append("")
    ent = report["communities"]["entities"]
    pairs = report["communities"]["pairs"]
    lines += ["## Community Artifacts", f"- Entity community records: `{ent.get('rows')}`; types: `{ent.get('entity_type_counts')}`; statuses: `{ent.get('status_counts')}`", f"- Pair cross-graph records: `{pairs.get('rows')}`; sources: `{pairs.get('source_counts')}`", f"- Pair DTI labels: `{pairs.get('dti_label_counts')}`; DTA missing: `{pairs.get('dta_missing')}`", f"- Empty cross edges: small=`{pairs.get('empty_small_cross')}`, macro=`{pairs.get('empty_macro_cross')}`", f"- SQLite counts: `{report['communities']['sqlite'].get('tables')}`", "", "## Checks"]
    for item in report.get("assessment", []):
        lines.append(f"- `{item['status']}` {item['name']}: {item['detail']}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-json", default=str(VALIDATION_DIR / "data_quality_report.json"))
    parser.add_argument("--output-md", default=str(VALIDATION_DIR / "data_quality_report.md"))
    parser.add_argument("--bindingdb-smiles-sample", type=int, default=100000)
    args = parser.parse_args()
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": now(),
        "project_dir": str(PROJECT_DIR),
        "datasets": {"davis": validate_deepdta("davis"), "kiba": validate_deepdta("kiba"), "bindingdb": validate_bindingdb(args.bindingdb_smiles_sample), "pdbbind": validate_pdbbind()},
        "communities": {"entities": validate_community_entities(), "pairs": validate_community_pairs(), "sqlite": validate_sqlite()},
    }
    add_assessment(report)
    out_json = Path(args.output_json)
    out_md = Path(args.output_md)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, out_md)
    print(json.dumps({"created_at": report["created_at"], "assessment_counts": report["assessment_counts"], "json": str(out_json), "markdown": str(out_md)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
