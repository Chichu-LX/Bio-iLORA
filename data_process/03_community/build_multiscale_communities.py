"""Build multi-scale DTI/DTA communities up to design-doc step 3.4.

Outputs are written as append-friendly JSONL/GZIP files so large datasets can
run under nohup and resume from the on-disk SQLite cache.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import pickle
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit import RDLogger


RDLogger.DisableLog("rdApp.*")


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_DIR = find_project_dir()
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "03_processed" / "source"
COMMUNITY_DIR = DATA_DIR / "03_processed" / "communities"

AA_GROUPS = {
    "hydrophobic": set("AILMVPFWY"),
    "aromatic": set("FWYH"),
    "polar": set("STNQCY"),
    "acidic": set("DE"),
    "basic": set("KRH"),
}

DTI_POSITIVE_NM = 1000.0
KIBA_DTI_THRESHOLD = 12.1


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha1(text: str, n: int = 16) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def open_jsonl_gz(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "at", encoding="utf-8")


def write_jsonl(handle, record: Dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def maybe_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def safe_int_label(value) -> Optional[int]:
    if value in ("", None):
        return None
    try:
        return int(float(value))
    except Exception:
        return None


def detect_communities(num_nodes: int, edges: List[Tuple[int, int, float]], resolution: float = 1.0) -> Tuple[List[List[int]], str]:
    if num_nodes <= 0:
        return [], "empty"
    if num_nodes == 1:
        return [[0]], "single"
    try:
        import igraph as ig
        import leidenalg

        graph = ig.Graph(n=num_nodes, directed=False)
        clean_edges = [(int(a), int(b)) for a, b, _ in edges if a != b]
        if clean_edges:
            graph.add_edges(clean_edges)
            graph.es["weight"] = [max(float(w), 1e-6) for a, b, w in edges if a != b]
            part = leidenalg.find_partition(
                graph,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=resolution,
            )
            communities = [sorted(map(int, comm)) for comm in part if len(comm) > 0]
            if communities:
                return communities, "leiden"
    except Exception:
        pass

    # Fast deterministic fallback: connected components.
    adj = {i: set() for i in range(num_nodes)}
    for a, b, _ in edges:
        if a == b:
            continue
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    seen = set()
    comps = []
    for i in range(num_nodes):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(sorted(comp))
    return comps, "connected_components"


def relation_edges_from_membership(edges: List[Tuple[int, int, float]], node_to_comm: Dict[int, int]) -> List[Tuple[int, int, float]]:
    weights = defaultdict(float)
    for a, b, w in edges:
        ca = node_to_comm.get(int(a))
        cb = node_to_comm.get(int(b))
        if ca is None or cb is None or ca == cb:
            continue
        key = tuple(sorted((ca, cb)))
        weights[key] += float(w)
    return [(a, b, w) for (a, b), w in sorted(weights.items())]


def summarize_drug_comm(mol: Chem.Mol, nodes: List[int], comm_id: int) -> Dict:
    atoms = [mol.GetAtomWithIdx(i) for i in nodes]
    symbols = Counter(a.GetSymbol() for a in atoms)
    donor = acceptor = hydrophobic = aromatic = ring = pos = neg = 0
    for a in atoms:
        sym = a.GetSymbol()
        donor += int(sym in {"N", "O", "S"} and a.GetTotalNumHs() > 0)
        acceptor += int(sym in {"N", "O", "S"})
        hydrophobic += int(sym in {"C", "F", "Cl", "Br", "I"})
        aromatic += int(a.GetIsAromatic())
        ring += int(a.IsInRing())
        charge = a.GetFormalCharge()
        pos += int(charge > 0)
        neg += int(charge < 0)
    return {
        "community_id": comm_id,
        "nodes": nodes,
        "size": len(nodes),
        "element_counts": dict(symbols),
        "feature_vector": [len(nodes), donor, acceptor, hydrophobic, aromatic, pos, neg],
        "text": (
            f"ligand small community {comm_id}: {len(nodes)} atoms, "
            f"elements {dict(symbols)}, donor={donor}, acceptor={acceptor}, "
            f"hydrophobic={hydrophobic}, aromatic={aromatic}, ring_atoms={ring}"
        ),
    }


def drug_community_record(entity_id: str, smiles: str) -> Dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "entity_type": "drug",
            "entity_id": entity_id,
            "status": "invalid_smiles",
            "smiles": smiles,
            "small_communities": [],
            "macro_communities": [],
            "membership_edges": [],
            "small_graph_edges": [],
            "macro_graph_edges": [],
        }
    edges = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        weight = 1.5 if bond.GetIsAromatic() else float(bond.GetBondTypeAsDouble())
        edges.append((a, b, weight))
    small, small_method = detect_communities(mol.GetNumAtoms(), edges, resolution=1.0)
    node_to_comm = {node: idx for idx, comm in enumerate(small) for node in comm}
    small_summaries = [summarize_drug_comm(mol, comm, idx) for idx, comm in enumerate(small)]
    rel_edges = relation_edges_from_membership(edges, node_to_comm)
    macro, macro_method = detect_communities(len(small), rel_edges, resolution=0.5)
    if not macro:
        macro = [[i] for i in range(len(small))]
        macro_method = "identity"
    comm_to_macro = {cid: mid for mid, comms in enumerate(macro) for cid in comms}
    macro_summaries = []
    for mid, comm_ids in enumerate(macro):
        fv = np.array([small_summaries[i]["feature_vector"] for i in comm_ids], dtype=float)
        macro_summaries.append({
            "macro_id": mid,
            "small_community_ids": comm_ids,
            "size": int(sum(small_summaries[i]["size"] for i in comm_ids)),
            "feature_vector": fv.sum(axis=0).tolist() if fv.size else [0] * 7,
            "text": f"ligand macro community {mid}: merges small communities {comm_ids}",
        })
    macro_edges = relation_edges_from_membership(rel_edges, comm_to_macro)
    return {
        "entity_type": "drug",
        "entity_id": entity_id,
        "status": "ok",
        "smiles": smiles,
        "num_atoms": mol.GetNumAtoms(),
        "small_method": small_method,
        "macro_method": macro_method,
        "small_communities": small_summaries,
        "macro_communities": macro_summaries,
        "membership_edges": [{"small": s, "macro": m} for s, m in sorted(comm_to_macro.items())],
        "small_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in rel_edges],
        "macro_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in macro_edges],
    }


def residue_feature_vector(residues: str) -> List[int]:
    n = len(residues)
    hydrophobic = sum(aa in AA_GROUPS["hydrophobic"] for aa in residues)
    aromatic = sum(aa in AA_GROUPS["aromatic"] for aa in residues)
    polar = sum(aa in AA_GROUPS["polar"] for aa in residues)
    acidic = sum(aa in AA_GROUPS["acidic"] for aa in residues)
    basic = sum(aa in AA_GROUPS["basic"] for aa in residues)
    cysteine = residues.count("C")
    return [n, hydrophobic, aromatic, polar, acidic, basic, cysteine]


def protein_edges_from_sequence(sequence: str, stride: int = 1, long_stride: int = 16) -> List[Tuple[int, int, float]]:
    n = len(sequence)
    edges = []
    for i in range(max(0, n - 1)):
        edges.append((i, i + 1, 1.0))
    for i in range(0, n - long_stride, long_stride):
        a, b = sequence[i], sequence[i + long_stride]
        weight = 0.35
        if a in AA_GROUPS["hydrophobic"] and b in AA_GROUPS["hydrophobic"]:
            weight += 0.35
        if (a in AA_GROUPS["acidic"] and b in AA_GROUPS["basic"]) or (a in AA_GROUPS["basic"] and b in AA_GROUPS["acidic"]):
            weight += 0.35
        edges.append((i, i + long_stride, weight))
    return edges


def chunk_communities(n: int, chunk_size: int) -> List[List[int]]:
    return [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)] or [[0]]


def summarize_protein_comm(sequence: str, nodes: List[int], comm_id: int) -> Dict:
    residues = "".join(sequence[i] for i in nodes if i < len(sequence))
    counts = Counter(residues)
    fv = residue_feature_vector(residues)
    return {
        "community_id": comm_id,
        "nodes": [int(x) for x in nodes],
        "span": [int(nodes[0]), int(nodes[-1])] if nodes else [0, 0],
        "size": len(nodes),
        "residue_counts": dict(counts),
        "feature_vector": fv,
        "text": (
            f"protein small community {comm_id}: residues {nodes[0] if nodes else 0}-"
            f"{nodes[-1] if nodes else 0}, size={len(nodes)}, hydrophobic={fv[1]}, "
            f"polar={fv[3]}, acidic={fv[4]}, basic={fv[5]}"
        ),
    }


def protein_community_record(entity_id: str, sequence: str, max_leiden_residues: int = 1024) -> Dict:
    sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", sequence.upper())
    if not sequence:
        return {
            "entity_type": "protein",
            "entity_id": entity_id,
            "status": "empty_sequence",
            "small_communities": [],
            "macro_communities": [],
            "membership_edges": [],
            "small_graph_edges": [],
            "macro_graph_edges": [],
        }
    n = len(sequence)
    edges = protein_edges_from_sequence(sequence)
    if n <= max_leiden_residues:
        small, small_method = detect_communities(n, edges, resolution=1.2)
    else:
        small = chunk_communities(n, 32)
        small_method = "chunked_long_sequence"
    node_to_comm = {node: idx for idx, comm in enumerate(small) for node in comm}
    small_summaries = [summarize_protein_comm(sequence, comm, idx) for idx, comm in enumerate(small)]
    rel_edges = relation_edges_from_membership(edges, node_to_comm)
    macro, macro_method = detect_communities(len(small), rel_edges, resolution=0.4)
    if not macro:
        macro = [list(range(i, min(i + 4, len(small)))) for i in range(0, len(small), 4)]
        macro_method = "chunked_macro"
    comm_to_macro = {cid: mid for mid, comms in enumerate(macro) for cid in comms}
    macro_summaries = []
    for mid, comm_ids in enumerate(macro):
        fv = np.array([small_summaries[i]["feature_vector"] for i in comm_ids], dtype=float)
        macro_summaries.append({
            "macro_id": mid,
            "small_community_ids": comm_ids,
            "size": int(sum(small_summaries[i]["size"] for i in comm_ids)),
            "feature_vector": fv.sum(axis=0).tolist() if fv.size else [0] * 7,
            "text": f"protein macro community {mid}: merges small communities {comm_ids[:12]}",
        })
    macro_edges = relation_edges_from_membership(rel_edges, comm_to_macro)
    return {
        "entity_type": "protein",
        "entity_id": entity_id,
        "status": "ok",
        "sequence_length": n,
        "small_method": small_method,
        "macro_method": macro_method,
        "small_communities": small_summaries,
        "macro_communities": macro_summaries,
        "membership_edges": [{"small": s, "macro": m} for s, m in sorted(comm_to_macro.items())],
        "small_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in rel_edges],
        "macro_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in macro_edges],
    }


def parse_pdb_sequence(path: str) -> str:
    if not path or not Path(path).exists():
        return ""
    three_to_one = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    seen = set()
    seq = []
    with open(path, errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            chain = line[21].strip()
            resi = line[22:26].strip()
            key = (chain, resi)
            if key in seen:
                continue
            seen.add(key)
            seq.append(three_to_one.get(line[17:20].strip(), "X"))
    return "".join(seq)


def smiles_from_ligand_files(sdf: str, mol2: str) -> str:
    if sdf and Path(sdf).exists():
        try:
            suppl = Chem.SDMolSupplier(sdf, sanitize=True, removeHs=True)
            mol = next((m for m in suppl if m is not None), None)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
    if mol2 and Path(mol2).exists():
        try:
            mol = Chem.MolFromMol2File(mol2, sanitize=True, removeHs=True)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
    return ""


def init_cache(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("pragma journal_mode=wal")
    conn.execute("create table if not exists entities (entity_type text, entity_id text, record_json text, primary key(entity_type, entity_id))")
    conn.execute("create table if not exists processed_pairs (pair_source text, pair_id text, primary key(pair_source, pair_id))")
    conn.commit()
    return conn


def cache_get(conn: sqlite3.Connection, entity_type: str, entity_id: str) -> Optional[Dict]:
    cur = conn.execute("select record_json from entities where entity_type=? and entity_id=?", (entity_type, entity_id))
    row = cur.fetchone()
    return json.loads(row[0]) if row else None


def cache_put(conn: sqlite3.Connection, record: Dict) -> None:
    conn.execute(
        "insert or replace into entities(entity_type, entity_id, record_json) values (?, ?, ?)",
        (record["entity_type"], record["entity_id"], json.dumps(record, ensure_ascii=False, separators=(",", ":"))),
    )


def pair_done(conn: sqlite3.Connection, source: str, pair_id: str) -> bool:
    return conn.execute("select 1 from processed_pairs where pair_source=? and pair_id=?", (source, pair_id)).fetchone() is not None


def mark_pair(conn: sqlite3.Connection, source: str, pair_id: str) -> None:
    conn.execute("insert or ignore into processed_pairs(pair_source, pair_id) values (?, ?)", (source, pair_id))


def cross_graph(drug: Dict, protein: Dict, device: torch.device, topk: int = 8) -> Dict:
    d_small = drug.get("small_communities", [])
    p_small = protein.get("small_communities", [])
    if not d_small or not p_small:
        return {"small_cross_edges": [], "macro_cross_edges": []}
    d = torch.tensor([c["feature_vector"] for c in d_small], dtype=torch.float32, device=device)
    p = torch.tensor([c["feature_vector"] for c in p_small], dtype=torch.float32, device=device)
    # Vectors: [size, donor/hydrophobic, acceptor/aromatic, hydrophobic/polar, aromatic/acidic, pos/basic, neg/cys]
    d_size = torch.sqrt(torch.clamp(d[:, 0:1], min=1.0))
    p_size = torch.sqrt(torch.clamp(p[:, 0:1].T, min=1.0))
    hbond = d[:, 1:2] @ (p[:, 3:4].T + p[:, 4:5].T + p[:, 5:6].T)
    accept = d[:, 2:3] @ (p[:, 3:4].T + p[:, 5:6].T)
    hydrophobic = d[:, 3:4] @ p[:, 1:2].T
    aromatic = d[:, 4:5] @ p[:, 2:3].T
    charge = d[:, 5:6] @ p[:, 4:5].T + d[:, 6:7] @ p[:, 5:6].T
    score = (hbond + accept + hydrophobic + aromatic + charge) / (d_size @ p_size + 1e-6)
    flat = score.flatten()
    k = min(topk, flat.numel())
    vals, idxs = torch.topk(flat, k=k)
    small_edges = []
    d_macro = {e["small"]: e["macro"] for e in drug.get("membership_edges", [])}
    p_macro = {e["small"]: e["macro"] for e in protein.get("membership_edges", [])}
    macro_weights = defaultdict(float)
    n_prot = len(p_small)
    for val, flat_idx in zip(vals.detach().cpu().tolist(), idxs.detach().cpu().tolist()):
        if val <= 0:
            continue
        ds = int(flat_idx // n_prot)
        ps = int(flat_idx % n_prot)
        dm = d_macro.get(ds, 0)
        pm = p_macro.get(ps, 0)
        small_edges.append({"ligand_small": ds, "protein_small": ps, "weight": float(val), "ligand_macro": dm, "protein_macro": pm})
        macro_weights[(dm, pm)] += float(val)
    macro_edges = [
        {"ligand_macro": dm, "protein_macro": pm, "weight": w}
        for (dm, pm), w in sorted(macro_weights.items())
    ]
    return {"small_cross_edges": small_edges, "macro_cross_edges": macro_edges}


def iter_bindingdb(max_pairs: Optional[int] = None) -> Iterator[Dict]:
    path = PROCESSED_DIR / "bindingdb_pair_level.csv.gz"
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_pairs is not None and i >= max_pairs:
                break
            yield {
                "source": "bindingdb",
                "pair_id": row["pair_id"],
                "drug_id": row["drug_id"],
                "target_id": row["target_id"],
                "smiles": row["smiles"],
                "sequence": row["protein_sequence"],
                "dti_label": safe_int_label(row.get("dti_label")),
                "dta_value": maybe_float(row.get("pAffinity_median")),
            }


def iter_pdbbind(max_pairs: Optional[int] = None) -> Iterator[Dict]:
    path = PROCESSED_DIR / "pdbbind_clean_complexes.csv"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        n = 0
        for row in reader:
            if not (row.get("has_protein") == "1" and row.get("has_ligand") == "1" and row.get("pAffinity")):
                continue
            if max_pairs is not None and n >= max_pairs:
                break
            n += 1
            smiles = smiles_from_ligand_files(row.get("ligand_sdf", ""), row.get("ligand_mol2", ""))
            seq = parse_pdb_sequence(row.get("protein_pdb", ""))
            if not smiles or not seq:
                continue
            yield {
                "source": "pdbbind",
                "pair_id": row["pdb_id"],
                "drug_id": f"PDBLIG:{row['pdb_id']}",
                "target_id": f"PDBPROT:{row['pdb_id']}",
                "smiles": smiles,
                "sequence": seq,
                "dti_label": 1,
                "dta_value": maybe_float(row.get("pAffinity")),
            }


def iter_deepdta(name: str, max_pairs: Optional[int] = None) -> Iterator[Dict]:
    root = DATA_DIR / "01_raw" / name
    ligands = json.loads((root / "ligands_can.txt").read_text())
    proteins = json.loads((root / "proteins.txt").read_text())
    try:
        with (root / "Y").open("rb") as handle:
            y = pickle.load(handle, encoding="latin1")
    except Exception:
        y = np.loadtxt(root / "Y", delimiter=",")
    arr = np.asarray(y, dtype=float)
    ligand_ids = list(ligands)
    protein_ids = list(proteins)
    expected_shape = (len(ligand_ids), len(protein_ids))
    if arr.ndim != 2 or arr.shape != expected_shape:
        raise ValueError(
            f"{name} affinity matrix shape {arr.shape} does not match "
            f"JSON insertion-order axes {expected_shape}"
        )
    n = 0
    for i, did in enumerate(ligand_ids):
        for j, pid in enumerate(protein_ids):
            if not np.isfinite(arr[i, j]):
                continue
            if max_pairs is not None and n >= max_pairs:
                return
            value = float(arr[i, j])
            if name == "davis":
                dta = 9.0 - math.log10(max(value, 1e-12))
                dti = int(value <= DTI_POSITIVE_NM)
            else:
                dta = value
                dti = int(value >= KIBA_DTI_THRESHOLD)
            n += 1
            yield {
                "source": name,
                "pair_id": f"{name}:{did}:{pid}",
                "drug_id": f"{name}:{did}",
                "target_id": f"{name}:{pid}",
                "smiles": ligands[did],
                "sequence": proteins[pid],
                "dti_label": dti,
                "dta_value": dta,
            }


def iter_sources(datasets: List[str], max_pairs_per_dataset: Optional[int]) -> Iterator[Dict]:
    for ds in datasets:
        if ds == "bindingdb":
            yield from iter_bindingdb(max_pairs_per_dataset)
        elif ds == "pdbbind":
            yield from iter_pdbbind(max_pairs_per_dataset)
        elif ds in {"davis", "kiba"}:
            yield from iter_deepdta(ds, max_pairs_per_dataset)
        else:
            raise ValueError(f"Unknown dataset: {ds}")


def write_overview(datasets: List[str]) -> None:
    stats_path = PROCESSED_DIR / "all_dataset_statistics.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    out = COMMUNITY_DIR / "dataset_overview_for_community.md"
    COMMUNITY_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# DTI/DTA Community Dataset Overview", "", f"Generated: {now()}", "", "## Selected Datasets", ""]
    for ds in datasets:
        lines.append(f"- {ds}")
    lines.extend(["", "## Existing Statistics", "", "```json", json.dumps(stats.get("combined", {}), indent=2, ensure_ascii=False), "```", ""])
    out.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="bindingdb,pdbbind,davis,kiba")
    parser.add_argument("--max-pairs-per-dataset", type=int, default=None)
    parser.add_argument("--topk-cross", type=int, default=8)
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--commit-every", type=int, default=500)
    parser.add_argument("--max-leiden-residues", type=int, default=1024)
    args = parser.parse_args()

    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    COMMUNITY_DIR.mkdir(parents=True, exist_ok=True)
    write_overview(datasets)

    if args.gpu == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.gpu)
    print(f"[community] device={device}, datasets={datasets}, max_pairs_per_dataset={args.max_pairs_per_dataset}", flush=True)

    conn = init_cache(COMMUNITY_DIR / "community_cache.sqlite")
    entity_path = COMMUNITY_DIR / "entity_multiscale_communities.jsonl.gz"
    pair_path = COMMUNITY_DIR / "pair_multiscale_cross_graphs.jsonl.gz"
    entity_out = open_jsonl_gz(entity_path)
    pair_out = open_jsonl_gz(pair_path)

    counters = Counter()
    start = time.time()
    try:
        for rec in iter_sources(datasets, args.max_pairs_per_dataset):
            source = rec["source"]
            pair_id = rec["pair_id"]
            if pair_done(conn, source, pair_id):
                counters["skipped_pairs"] += 1
                continue

            drug = cache_get(conn, "drug", rec["drug_id"])
            if drug is None:
                drug = drug_community_record(rec["drug_id"], rec["smiles"])
                cache_put(conn, drug)
                write_jsonl(entity_out, drug)
                counters["new_drugs"] += 1

            protein = cache_get(conn, "protein", rec["target_id"])
            if protein is None:
                protein = protein_community_record(rec["target_id"], rec["sequence"], max_leiden_residues=args.max_leiden_residues)
                cache_put(conn, protein)
                write_jsonl(entity_out, protein)
                counters["new_proteins"] += 1

            cross = cross_graph(drug, protein, device=device, topk=args.topk_cross)
            pair_record = {
                "source": source,
                "pair_id": pair_id,
                "drug_id": rec["drug_id"],
                "target_id": rec["target_id"],
                "dti_label": rec.get("dti_label"),
                "dta_value": rec.get("dta_value"),
                "drug_small_count": len(drug.get("small_communities", [])),
                "drug_macro_count": len(drug.get("macro_communities", [])),
                "protein_small_count": len(protein.get("small_communities", [])),
                "protein_macro_count": len(protein.get("macro_communities", [])),
                **cross,
            }
            write_jsonl(pair_out, pair_record)
            mark_pair(conn, source, pair_id)
            counters[f"pairs_{source}"] += 1
            counters["processed_pairs"] += 1
            if rec.get("dti_label") == 1:
                counters["dti_positive"] += 1
            elif rec.get("dti_label") == 0:
                counters["dti_negative"] += 1
            else:
                counters["dti_unknown"] += 1
            if rec.get("dta_value") is not None:
                counters["dta_rows"] += 1

            if counters["processed_pairs"] % args.commit_every == 0:
                conn.commit()
                entity_out.flush()
                pair_out.flush()
                elapsed = time.time() - start
                print(f"[community] processed={counters['processed_pairs']} new_drugs={counters['new_drugs']} new_proteins={counters['new_proteins']} elapsed={elapsed:.1f}s", flush=True)
    finally:
        conn.commit()
        entity_out.close()
        pair_out.close()
        conn.close()

    summary = {
        "created_at": now(),
        "device": str(device),
        "datasets": datasets,
        "max_pairs_per_dataset": args.max_pairs_per_dataset,
        "rules": {
            "scope": "Design document steps 2 through 3.4",
            "retained_scales": [
                "small community graph",
                "macro community graph",
                "small-to-macro membership edges",
                "ligand-protein small cross graph",
                "ligand-protein macro cross graph",
            ],
            "drug_communities": "Leiden on ligand atom/bond graph when available",
            "protein_communities": "Leiden on sequence graph for <= max_leiden_residues; chunked fallback for long sequences",
            "cross_edges": "GPU torch top-k complementarity between ligand/protein community feature vectors",
        },
        "counters": dict(counters),
        "outputs": {
            "overview_md": str(COMMUNITY_DIR / "dataset_overview_for_community.md"),
            "entity_communities_jsonl_gz": str(entity_path),
            "pair_cross_graphs_jsonl_gz": str(pair_path),
            "sqlite_cache": str(COMMUNITY_DIR / "community_cache.sqlite"),
            "summary_json": str(COMMUNITY_DIR / "community_build_summary.json"),
        },
    }
    (COMMUNITY_DIR / "community_build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
