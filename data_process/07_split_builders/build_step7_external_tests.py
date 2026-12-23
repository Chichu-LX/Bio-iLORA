"""Build external Step 7 DTA/DTI benchmark files.

Outputs are jsonl.gz pair graph files consumable by
bio_ilora.dataset.PairGraphIterableDataset.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SOLVENT_OR_ION = {
    "HOH", "WAT", "DOD", "NA", "CL", "CA", "MG", "MN", "ZN", "K",
    "SO4", "PO4", "EDO", "GOL",
}


def load_unified_module(project_dir: Path):
    path = (
        project_dir
        / "data_process"
        / "04_unified"
        / "build_unified_enhanced_dataset.py"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Unified dataset builder not found: {path}")
    spec = importlib.util.spec_from_file_location("build_unified_enhanced_dataset", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl_gz(path: Path, rows: Iterable[Dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def fold_bucket(items: Sequence, n_splits: int, seed: int, fold: int) -> set:
    shuffled = list(items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return {item for idx, item in enumerate(shuffled) if idx % n_splits == fold}


def row_split(rows: Sequence[Tuple[str, str, int]], n_splits: int, seed: int, fold: int) -> Tuple[List, List]:
    shuffled = list(rows)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    test = [r for idx, r in enumerate(shuffled) if idx % n_splits == fold]
    train = [r for idx, r in enumerate(shuffled) if idx % n_splits != fold]
    return train, test


def split_train_valid(rows: Sequence[Tuple[str, str, int]], valid_fraction: float, seed: int) -> Tuple[List, List]:
    shuffled = list(rows)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n_valid = max(1, int(len(shuffled) * valid_fraction))
    return shuffled[n_valid:], shuffled[:n_valid]


def read_tsv_dict(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def build_yamanishi_rows(
    project_dir: Path,
    data_dir: Path,
    out_dir: Path,
    ratio: int,
    seed: int,
    topk: int,
    device: str,
    setting: str,
    fold: int,
    n_splits: int,
    valid_fraction: float,
) -> Dict:
    mod = load_unified_module(project_dir)
    drugs = {r["drug_id"]: r["smiles"] for r in read_tsv_dict(data_dir / "drug_smiles.csv")}
    prots = {r["pro_id"]: r["seq"] for r in read_tsv_dict(data_dir / "protein_seq.csv")}
    positives = []
    with (data_dir / "dti.csv").open("r", encoding="utf-8") as fh:
        for parts in csv.reader(fh, delimiter="\t"):
            if len(parts) >= 3 and parts[0] in drugs and parts[2] in prots:
                positives.append((parts[0], parts[2]))
    positive_set = set(positives)
    positives = sorted(positive_set)
    all_pairs = [(d, p) for d in sorted(drugs) for p in sorted(prots)]
    neg_pool = [(d, p) for d, p in all_pairs if (d, p) not in positive_set]
    rng = random.Random(seed)
    negatives = rng.sample(neg_pool, min(len(neg_pool), len(positives) * ratio))
    labelled = [(d, p, 1) for d, p in positives] + [(d, p, 0) for d, p in negatives]

    if setting == "warm":
        train_rows, test_rows = row_split(labelled, n_splits, seed, fold)
    elif setting == "drug_cold":
        test_drugs = fold_bucket(sorted(drugs), n_splits, seed, fold)
        train_rows = [r for r in labelled if r[0] not in test_drugs]
        test_rows = [r for r in labelled if r[0] in test_drugs]
    elif setting == "protein_cold":
        test_prots = fold_bucket(sorted(prots), n_splits, seed, fold)
        train_rows = [r for r in labelled if r[1] not in test_prots]
        test_rows = [r for r in labelled if r[1] in test_prots]
    else:
        raise ValueError(f"Unknown setting: {setting}")
    train_rows, valid_rows = split_train_valid(train_rows, valid_fraction, seed + 17)

    ligand_cache: Dict[str, Dict] = {}
    protein_cache: Dict[str, Dict] = {}

    def ligand(drug_id: str) -> Dict:
        if drug_id not in ligand_cache:
            ligand_cache[drug_id] = mod.ligand_record(f"yamanishi_08:{drug_id}", drugs[drug_id])
        return ligand_cache[drug_id]

    def protein(pro_id: str) -> Dict:
        if pro_id not in protein_cache:
            protein_cache[pro_id] = mod.protein_record(f"yamanishi_08:{pro_id}", prots[pro_id])
        return protein_cache[pro_id]

    counters = Counter()

    def convert(rows: Sequence[Tuple[str, str, int]], split: str) -> Iterable[Dict]:
        for idx, (drug_id, pro_id, label) in enumerate(rows):
            drug = ligand(drug_id)
            prot = protein(pro_id)
            if drug.get("status") != "ok" or not str(prot.get("status", "")).startswith("ok"):
                counters[f"{split}_dropped_invalid_entity"] += 1
                continue
            small_edges = mod.complementarity_edges(drug, prot, scale="small", topk=topk, device=device)
            macro_edges = mod.complementarity_edges(drug, prot, scale="macro", topk=topk, device=device)
            yield {
                "pair_graph_schema_version": mod.PAIR_GRAPH_SCHEMA_VERSION,
                "unified_pair_id": f"yamanishi_08:{setting}:{split}:{idx}:{drug_id}:{pro_id}",
                "source": "yamanishi_08",
                "drug_id": f"yamanishi_08:{drug_id}",
                "target_id": f"yamanishi_08:{pro_id}",
                "canonical_drug": mod.canonical_drug_key(drugs[drug_id]),
                "canonical_protein": mod.canonical_protein_key(prots[pro_id]),
                "dti_label": int(label),
                "dti_weight": 1,
                "dta_weight": 0,
                "sampled_negative": label == 0,
                "affinity_label": 0.0,
                "affinity_type": "dti_binary_no_affinity",
                "affinity_rule": (
                    "dti_negative_forced_zero"
                    if label == 0
                    else "dti_binary_no_affinity"
                ),
                "drug_small_count": len(drug.get("small_communities", [])),
                "protein_small_count": len(prot.get("small_communities", [])),
                "drug_macro_count": len(drug.get("macro_communities", [])),
                "protein_macro_count": len(prot.get("macro_communities", [])),
                "small_cross_edges": small_edges,
                "macro_cross_edges": macro_edges,
            }

    outputs = {}
    for split, rows in [("train", train_rows), ("valid", valid_rows), ("test", test_rows)]:
        out_path = out_dir / f"yamanishi_08_{setting}_{split}.jsonl.gz"
        outputs[split] = {"path": str(out_path), "rows": write_jsonl_gz(out_path, convert(rows, split))}
    return {
        "dataset": "yamanishi_08",
        "setting": setting,
        "fold": fold,
        "ratio": ratio,
        "positive_pairs": len(positives),
        "sampled_negative_pairs": len(negatives),
        "raw_split_sizes": {"train": len(train_rows), "valid": len(valid_rows), "test": len(test_rows)},
        "outputs": outputs,
        "counters": dict(counters),
    }


def mol2_code(name: str) -> str:
    name = (name or "").strip().upper()
    m = re.match(r"([A-Z0-9]+)", name.replace("-", "_"))
    return m.group(1)[:3] if m else name[:3]


def parse_mol2(path: Path) -> Tuple[List[Dict], List[Tuple[int, int, str]]]:
    atoms: List[Dict] = []
    bonds: List[Tuple[int, int, str]] = []
    section = ""
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("@<TRIPOS>"):
                section = line.replace("@<TRIPOS>", "").strip().upper()
                continue
            if not line.strip() or line.startswith("#"):
                continue
            if section == "ATOM":
                parts = line.split()
                if len(parts) >= 8:
                    atoms.append({
                        "id": int(parts[0]),
                        "name": parts[1],
                        "x": float(parts[2]),
                        "y": float(parts[3]),
                        "z": float(parts[4]),
                        "type": parts[5],
                        "subst_id": int(parts[6]),
                        "subst_name": parts[7],
                        "charge": float(parts[8]) if len(parts) >= 9 else 0.0,
                    })
            elif section == "BOND":
                parts = line.split()
                if len(parts) >= 4:
                    bonds.append((int(parts[1]), int(parts[2]), parts[3]))
    return atoms, bonds


def atom_interaction_vector(atoms: Sequence[Dict], mod) -> List[float]:
    counts = Counter()
    for atom in atoms:
        typ = str(atom.get("type", "")).upper()
        name = str(atom.get("name", "")).upper()
        charge = float(atom.get("charge", 0.0) or 0.0)
        if typ.startswith("N") or typ.startswith("O") or typ.startswith("S"):
            counts["polar"] += 1
        if typ.startswith("N") or typ.startswith("O"):
            counts["donor"] += 1
            counts["acceptor"] += 1
        if typ.startswith("C"):
            counts["hydrophobic"] += 1
        if "AR" in typ:
            counts["aromatic"] += 1
        if charge > 0.15:
            counts["positive"] += 1
        if charge < -0.15:
            counts["negative"] += 1
        if name.startswith(("CL", "BR", "F", "I")):
            counts["halogen"] += 1
    return mod.common_interaction_vector(counts, max(len(atoms), 1))


def pseudo_ligand_record(entity_id: str, atoms: List[Dict], bonds: List[Tuple[int, int, str]], mod) -> Dict:
    id_to_local = {atom["id"]: i for i, atom in enumerate(atoms)}
    graph_edges = []
    for a, b, btype in bonds:
        if a in id_to_local and b in id_to_local:
            weight = 1.5 if str(btype).lower() == "ar" else 1.0
            graph_edges.append((id_to_local[a], id_to_local[b], weight))
    small, small_method = mod.detect_communities(len(atoms), graph_edges, resolution=1.0)
    node_to_comm = {node: idx for idx, comm in enumerate(small) for node in comm}
    small_summaries = []
    for cid, nodes in enumerate(small):
        comm_atoms = [atoms[i] for i in nodes]
        codes = Counter(mol2_code(a["subst_name"]) for a in comm_atoms)
        vec = atom_interaction_vector(comm_atoms, mod)
        charges = [float(a.get("charge", 0.0) or 0.0) for a in comm_atoms]
        small_summaries.append({
            "community_id": cid,
            "nodes": nodes,
            "size": len(nodes),
            "atom_type_counts": dict(Counter(str(a["type"]) for a in comm_atoms)),
            "ligand_code_counts": dict(codes),
            "charge_sum": sum(charges),
            "charge_mean": sum(charges) / max(len(charges), 1),
            "functional_groups": sorted(codes),
            "dominant_pharmacophore": "mol2_ligand_patch",
            "interaction_vector": vec,
            "feature_vector": vec,
            "text": f"CSAR ligand mol2 community {cid}: atoms={len(nodes)} ligand_codes={dict(codes)}",
        })
    rel_edges = mod.relation_edges_from_membership(graph_edges, node_to_comm)
    macro, macro_method = mod.detect_communities(len(small), rel_edges, resolution=0.5)
    if not macro:
        macro = [[i] for i in range(len(small))]
        macro_method = "identity"
    comm_to_macro = {cid: mid for mid, comms in enumerate(macro) for cid in comms}
    macro_summaries = []
    for mid, comm_ids in enumerate(macro):
        vec = [0.0] * 10
        for cid in comm_ids:
            vec = [a + b for a, b in zip(vec, small_summaries[cid]["interaction_vector"])]
        macro_summaries.append({
            "macro_id": mid,
            "small_community_ids": comm_ids,
            "size": sum(small_summaries[cid]["size"] for cid in comm_ids),
            "interaction_vector": vec,
            "feature_vector": vec,
            "text": f"CSAR ligand macro community {mid}: merges small communities {comm_ids}",
        })
    macro_edges = mod.relation_edges_from_membership(rel_edges, comm_to_macro)
    return {
        "entity_type": "drug",
        "entity_id": entity_id,
        "status": "ok" if atoms else "empty_ligand_mol2",
        "small_method": small_method,
        "macro_method": macro_method,
        "small_communities": small_summaries,
        "macro_communities": macro_summaries,
        "membership_edges": [{"small": s, "macro": m} for s, m in sorted(comm_to_macro.items())],
        "small_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in rel_edges],
        "macro_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in macro_edges],
    }


def extract_csar_entities(complex_path: Path, ligand_hint: str, entity_prefix: str, mod) -> Tuple[Dict, Dict]:
    atoms, bonds = parse_mol2(complex_path)
    hint_codes = {mol2_code(x) for x in re.split(r"[-,+;/\\s]+", ligand_hint or "") if x.strip()}
    ligand_atoms = []
    residues = []
    seen_res = set()
    for atom in atoms:
        code = mol2_code(atom["subst_name"])
        is_aa = code in AA3_TO_1
        if atom["name"].upper() == "CA" and is_aa and atom["subst_id"] not in seen_res:
            residues.append((atom["subst_id"], AA3_TO_1[code]))
            seen_res.add(atom["subst_id"])
        if hint_codes:
            is_ligand = code in hint_codes
        else:
            is_ligand = (not is_aa) and code not in SOLVENT_OR_ION
        if is_ligand and code not in SOLVENT_OR_ION:
            ligand_atoms.append(atom)
    if not ligand_atoms:
        ligand_atoms = [a for a in atoms if mol2_code(a["subst_name"]) not in AA3_TO_1 and mol2_code(a["subst_name"]) not in SOLVENT_OR_ION]
    sequence = "".join(aa for _, aa in sorted(residues))
    return pseudo_ligand_record(f"{entity_prefix}:ligand", ligand_atoms, bonds, mod), mod.protein_record(f"{entity_prefix}:protein", sequence)


def read_csar_summary(csar_dir: Path) -> List[Dict]:
    rows = []
    for set_name in ["set1", "set2"]:
        path = csar_dir / "SUMMARY_FILES" / f"{set_name}.csv"
        if not path.exists():
            continue
        with path.open("r", encoding="latin1", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                clean = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
                rows.append({
                    "set": set_name,
                    "number": str(int(float(clean["number"]))),
                    "pdbid": clean["PDBID"].lower(),
                    "affinity": float(clean["-log10(K)"]),
                    "ligand": clean.get("Ligand", ""),
                })
    return rows


def build_csar_rows(project_dir: Path, csar_dir: Path, out_dir: Path, topk: int, device: str) -> Dict:
    mod = load_unified_module(project_dir)
    out_path = out_dir / "csar_nrc_hiq_dta_test.jsonl.gz"
    counters = Counter()

    def convert() -> Iterable[Dict]:
        for row in read_csar_summary(csar_dir):
            complex_path = csar_dir / "Structures" / row["set"] / row["number"] / f"{row['set']}_{row['number']}_complex.mol2"
            if not complex_path.exists():
                counters["missing_complex"] += 1
                continue
            entity_prefix = f"csar:{row['pdbid']}:{row['set']}:{row['number']}"
            drug, prot = extract_csar_entities(complex_path, row["ligand"], entity_prefix, mod)
            if drug.get("status") != "ok" or not str(prot.get("status", "")).startswith("ok"):
                counters["dropped_invalid_entity"] += 1
                continue
            small_edges = mod.complementarity_edges(drug, prot, scale="small", topk=topk, device=device)
            macro_edges = mod.complementarity_edges(drug, prot, scale="macro", topk=topk, device=device)
            yield {
                "pair_graph_schema_version": mod.PAIR_GRAPH_SCHEMA_VERSION,
                "unified_pair_id": f"csar_nrc_hiq:{row['pdbid']}:{row['set']}:{row['number']}",
                "source": "csar",
                "drug_id": f"{entity_prefix}:ligand",
                "target_id": f"{entity_prefix}:protein",
                "dti_label": 1,
                "dti_weight": 0,
                "dta_weight": 1,
                "affinity_label": row["affinity"],
                "affinity_type": "csar_neg_log10_k",
                "affinity_rule": "csar_neg_log10_k",
                "drug_small_count": len(drug.get("small_communities", [])),
                "protein_small_count": len(prot.get("small_communities", [])),
                "drug_macro_count": len(drug.get("macro_communities", [])),
                "protein_macro_count": len(prot.get("macro_communities", [])),
                "small_cross_edges": small_edges,
                "macro_cross_edges": macro_edges,
            }

    written = write_jsonl_gz(out_path, convert())
    return {
        "dataset": "CSAR_NRC_HiQ_Set",
        "input_dir": str(csar_dir),
        "output": {"path": str(out_path), "rows": written},
        "counters": dict(counters),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--yamanishi-dir", default="data/06_external/dtiam/yamanishi_08")
    parser.add_argument("--csar-dir", default="data/06_external/csar/CSAR_NRC_HiQ_Set")
    parser.add_argument("--output-dir", default="data/06_external/step7")
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--negative-ratio", type=int, default=10)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--skip-csar", action="store_true")
    parser.add_argument("--skip-yamanishi", action="store_true")
    args = parser.parse_args()
    if args.topk <= 0:
        parser.error("--topk must be positive")
    if args.negative_ratio < 0:
        parser.error("--negative-ratio must be non-negative")
    if args.n_splits < 2 or not 0 <= args.fold < args.n_splits:
        parser.error("--n-splits must be at least 2 and --fold must be in range")
    if not 0 < args.valid_fraction < 1:
        parser.error("--valid-fraction must be in (0, 1)")

    project_dir = Path(args.project_dir).resolve()
    if not (project_dir / "data_process").is_dir():
        parser.error(f"not a project directory: {project_dir}")
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = project_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"outputs": []}
    if not args.skip_yamanishi:
        y_dir = Path(args.yamanishi_dir)
        if not y_dir.is_absolute():
            y_dir = project_dir / y_dir
        for setting in ["warm", "drug_cold", "protein_cold"]:
            report["outputs"].append(build_yamanishi_rows(
                project_dir, y_dir, out_dir, args.negative_ratio, args.seed, args.topk,
                args.device, setting, args.fold, args.n_splits, args.valid_fraction,
            ))
    if not args.skip_csar:
        c_dir = Path(args.csar_dir)
        if not c_dir.is_absolute():
            c_dir = project_dir / c_dir
        report["outputs"].append(build_csar_rows(project_dir, c_dir, out_dir, args.topk, args.device))
    report_path = out_dir / "external_build_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
