"""Build a unified DTI/DTA dataset and enhanced multi-scale summaries.

Server-side script for /root/dti-dta. It consumes already prepared datasets and
writes final artifacts under data/03_processed/unified by default.

Main outputs:
  - unified_dta_pairs.csv.gz
  - unified_dta_pairs.valid_rdkit.csv.gz
  - enhanced_entity_summaries.jsonl.gz
  - enhanced_pair_multiscale_cross_graphs.jsonl.gz
  - entity_cache.sqlite
  - enhanced_unified_summary.json

The implementation follows design-doc sections 2.1 through 3.4:
  - ligand/protein small summaries
  - community relation graph
  - second-level Leiden macro communities
  - small-to-macro membership edges
  - ligand-protein small and macro cross graphs
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from multiprocessing import Pool, Process
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MACCSkeys, rdMolDescriptors


RDLogger.DisableLog("rdApp.*")


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").exists():
            return parent
    return Path.cwd()


PROJECT_DIR = find_project_dir()
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "03_processed" / "source"
RAW_DIR = DATA_DIR / "01_raw"
UNIFIED_DIR = DATA_DIR / "03_processed" / "unified"

DTI_POSITIVE_NM = 1000.0
KIBA_DTI_THRESHOLD = 12.1
PAIR_GRAPH_SCHEMA_VERSION = 2
AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")

AA_GROUPS = {
    "hydrophobic": set("AILMVPFWY"),
    "aromatic": set("FWYH"),
    "polar": set("STNQCY"),
    "acidic": set("DE"),
    "basic": set("KRH"),
    "special": set("CGP"),
}

AA_PROPS = {
    # hydrophobicity, volume, polarity, charge, aromatic, flexibility, hbond,
    # helix, sheet, turn, sulfur, tiny, branched
    "A": [1.8, 88.6, 8.1, 0, 0, 0.36, 0, 1.45, 0.97, 0.66, 0, 1, 0],
    "R": [-4.5, 173.4, 10.5, 1, 0, 0.53, 1, 1.00, 0.90, 0.95, 0, 0, 0],
    "N": [-3.5, 114.1, 11.6, 0, 0, 0.46, 1, 0.67, 0.89, 1.56, 0, 0, 0],
    "D": [-3.5, 111.1, 13.0, -1, 0, 0.51, 1, 1.01, 0.54, 1.46, 0, 0, 0],
    "C": [2.5, 108.5, 5.5, 0, 0, 0.35, 1, 0.77, 1.30, 1.19, 1, 0, 0],
    "Q": [-3.5, 143.8, 10.5, 0, 0, 0.49, 1, 1.11, 1.10, 0.98, 0, 0, 0],
    "E": [-3.5, 138.4, 12.3, -1, 0, 0.50, 1, 1.51, 0.37, 0.74, 0, 0, 0],
    "G": [-0.4, 60.1, 9.0, 0, 0, 0.54, 0, 0.57, 0.75, 1.56, 0, 1, 0],
    "H": [-3.2, 153.2, 10.4, 0.5, 1, 0.32, 1, 1.00, 0.87, 0.95, 0, 0, 0],
    "I": [4.5, 166.7, 5.2, 0, 0, 0.46, 0, 1.08, 1.60, 0.47, 0, 0, 1],
    "L": [3.8, 166.7, 4.9, 0, 0, 0.37, 0, 1.34, 1.22, 0.59, 0, 0, 1],
    "K": [-3.9, 168.6, 11.3, 1, 0, 0.47, 1, 1.23, 0.74, 1.01, 0, 0, 0],
    "M": [1.9, 162.9, 5.7, 0, 0, 0.30, 0, 1.20, 1.67, 0.60, 1, 0, 0],
    "F": [2.8, 189.9, 5.2, 0, 1, 0.31, 0, 1.12, 1.28, 0.60, 0, 0, 0],
    "P": [-1.6, 112.7, 8.0, 0, 0, 0.51, 0, 0.59, 0.62, 1.52, 0, 0, 0],
    "S": [-0.8, 89.0, 9.2, 0, 0, 0.51, 1, 0.79, 0.72, 1.43, 0, 1, 0],
    "T": [-0.7, 116.1, 8.6, 0, 0, 0.44, 1, 0.82, 1.20, 0.96, 0, 0, 1],
    "W": [-0.9, 227.8, 5.4, 0, 1, 0.31, 1, 1.14, 1.19, 0.96, 0, 0, 0],
    "Y": [-1.3, 193.6, 6.2, 0, 1, 0.42, 1, 0.61, 1.29, 1.14, 0, 0, 0],
    "V": [4.2, 140.0, 5.9, 0, 0, 0.39, 0, 1.06, 1.65, 0.50, 0, 0, 1],
}

SMARTS_PATTERNS = {
    "aromatic_ring": "a1aaaaa1",
    "carboxyl": "C(=O)[O;H1,-]",
    "amide": "C(=O)N",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "hydroxyl": "[OX2H]",
    "phosphate": "P(=O)(O)O",
    "sulfonamide": "S(=O)(=O)N",
    "halogen": "[F,Cl,Br,I]",
    "nitrile": "C#N",
    "guanidine": "NC(=N)N",
}
SMARTS_MOLS = {name: Chem.MolFromSmarts(sma) for name, sma in SMARTS_PATTERNS.items()}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha1(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n]


def maybe_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except Exception:
        return None
    return v if math.isfinite(v) else None


def safe_label(value) -> Optional[int]:
    if value is None or value == "" or str(value).lower() == "nan":
        return None
    label = float(value)
    if label not in (0.0, 1.0):
        raise ValueError(f"invalid binary label {value!r}")
    return int(label)


def pa_from_nm(value_nm: float) -> float:
    return float(9.0 - math.log10(max(value_nm, 1e-12)))


def write_jsonl(handle, record: Dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def detect_communities(num_nodes: int, edges: List[Tuple[int, int, float]], resolution: float = 1.0) -> Tuple[List[List[int]], str]:
    if num_nodes <= 0:
        return [], "empty"
    if num_nodes == 1:
        return [[0]], "single"
    if not any(a != b for a, b, _ in edges):
        return [[i] for i in range(num_nodes)], "edgeless"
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
                seed=42,
            )
            communities = [sorted(map(int, comm)) for comm in part if len(comm) > 0]
            if communities:
                return communities, "leiden"
    except Exception:
        pass

    adj = {i: set() for i in range(num_nodes)}
    for a, b, _ in edges:
        if a == b:
            continue
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    seen, comps = set(), []
    for i in range(num_nodes):
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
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


def atom_interaction_counts(atom: Chem.Atom) -> Dict[str, int]:
    sym = atom.GetSymbol()
    charge = atom.GetFormalCharge()
    return {
        "donor": int(sym in {"N", "O", "S"} and atom.GetTotalNumHs() > 0),
        "acceptor": int(sym in {"N", "O", "S"}),
        "hydrophobic": int(sym in {"C", "F", "Cl", "Br", "I"}),
        "aromatic": int(atom.GetIsAromatic()),
        "positive": int(charge > 0),
        "negative": int(charge < 0),
        "polar": int(sym in {"N", "O", "S", "P"}),
        "acidic": int(charge < 0),
        "basic": int(charge > 0),
    }


@lru_cache(maxsize=200000)
def canonical_drug_key(smiles: str) -> str:
    """Exact RDKit graph identity. Keep stereo, isotope, charge and salt fragments."""
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("cannot assign canonical identity to an invalid drug")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


@lru_cache(maxsize=50000)
def canonical_protein_key(sequence: str) -> str:
    cleaned = "".join(sequence.split()).upper()
    if not cleaned or not re.fullmatch("[A-Z]+", cleaned):
        raise ValueError("missing or invalid protein sequence for cold split")
    return hashlib.sha256(cleaned.encode()).hexdigest()


def common_interaction_vector(counts: Dict[str, float], size: int) -> List[float]:
    return [
        float(size),
        float(counts.get("donor", 0.0)),
        float(counts.get("acceptor", 0.0)),
        float(counts.get("hydrophobic", 0.0)),
        float(counts.get("aromatic", 0.0)),
        float(counts.get("positive", 0.0)),
        float(counts.get("negative", 0.0)),
        float(counts.get("polar", 0.0)),
        float(counts.get("acidic", 0.0)),
        float(counts.get("basic", 0.0)),
    ]


def try_compute_2d(mol: Chem.Mol) -> bool:
    try:
        AllChem.Compute2DCoords(mol)
        return mol.GetNumConformers() > 0
    except Exception:
        return False


def atom_positions(mol: Chem.Mol) -> Dict[int, Tuple[float, float, float]]:
    if mol.GetNumConformers() == 0:
        try_compute_2d(mol)
    if mol.GetNumConformers() == 0:
        return {}
    conf = mol.GetConformer()
    return {
        i: (float(conf.GetAtomPosition(i).x), float(conf.GetAtomPosition(i).y), float(conf.GetAtomPosition(i).z))
        for i in range(mol.GetNumAtoms())
    }


def centroid_radius(indices: Sequence[int], positions: Dict[int, Tuple[float, float, float]]) -> Tuple[List[float], float]:
    pts = np.array([positions[i] for i in indices if i in positions], dtype=float)
    if pts.size == 0:
        return [], 0.0
    centroid = pts.mean(axis=0)
    radius = float(np.sqrt(((pts - centroid) ** 2).sum(axis=1)).max()) if len(pts) else 0.0
    return centroid.round(4).tolist(), radius


def ligand_descriptors(mol: Chem.Mol) -> Dict:
    desc = {
        "mol_wt": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "formal_charge": int(sum(a.GetFormalCharge() for a in mol.GetAtoms())),
    }
    try:
        morgan = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        desc["morgan_on_bits"] = list(morgan.GetOnBits())[:256]
        desc["morgan_num_on_bits"] = int(len(morgan.GetOnBits()))
    except Exception:
        desc["morgan_on_bits"] = []
        desc["morgan_num_on_bits"] = 0
    try:
        maccs = MACCSkeys.GenMACCSKeys(mol)
        desc["maccs_on_bits"] = list(maccs.GetOnBits())
    except Exception:
        desc["maccs_on_bits"] = []
    return desc


def mmff_charges(mol: Chem.Mol) -> Dict[int, float]:
    try:
        mh = Chem.AddHs(mol)
        props = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94")
        if props is None:
            return {}
        charges = {}
        heavy_idx = 0
        for atom in mh.GetAtoms():
            if atom.GetAtomicNum() > 1:
                charges[heavy_idx] = float(props.GetMMFFPartialCharge(atom.GetIdx()))
                heavy_idx += 1
        return charges
    except Exception:
        return {}


def gasteiger_charges(mol: Chem.Mol) -> Dict[int, float]:
    try:
        Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
    except Exception:
        return {}
    charges = {}
    for atom in mol.GetAtoms():
        val = atom.GetProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else "nan"
        try:
            f = float(val)
        except Exception:
            f = 0.0
        if not math.isfinite(f):
            f = 0.0
        charges[atom.GetIdx()] = f
    return charges


def functional_group_matches(mol: Chem.Mol) -> Dict[str, List[int]]:
    out = defaultdict(set)
    for name, pattern in SMARTS_MOLS.items():
        if pattern is None:
            continue
        try:
            for match in mol.GetSubstructMatches(pattern):
                for idx in match:
                    out[name].add(int(idx))
        except Exception:
            continue
    return {k: sorted(v) for k, v in out.items()}


def summarize_ligand_comm(
    mol: Chem.Mol,
    nodes: List[int],
    comm_id: int,
    positions: Dict[int, Tuple[float, float, float]],
    gasteiger: Dict[int, float],
    mmff: Dict[int, float],
    fg_matches: Dict[str, List[int]],
) -> Dict:
    atoms = [mol.GetAtomWithIdx(i) for i in nodes]
    elements = Counter(a.GetSymbol() for a in atoms)
    counts = Counter()
    hybridization = Counter(str(a.GetHybridization()) for a in atoms)
    valence = Counter(int(a.GetTotalValence()) for a in atoms)
    chiral = sum(1 for a in atoms if str(a.GetChiralTag()) != "CHI_UNSPECIFIED")
    ring_atoms = sum(1 for a in atoms if a.IsInRing())
    halogens = sum(1 for a in atoms if a.GetSymbol() in {"F", "Cl", "Br", "I"})
    metals = sum(1 for a in atoms if a.GetAtomicNum() in {3, 4, 11, 12, 13, 19, 20, 26, 27, 28, 29, 30, 47, 48})
    for atom in atoms:
        counts.update(atom_interaction_counts(atom))
    pt = Chem.GetPeriodicTable()
    vdw = [float(pt.GetRvdw(a.GetAtomicNum())) for a in atoms if a.GetAtomicNum() > 0]
    gas = [gasteiger.get(i, 0.0) for i in nodes]
    mmf = [mmff.get(i, 0.0) for i in nodes]
    centroid, radius = centroid_radius(nodes, positions)
    fg = sorted(name for name, idxs in fg_matches.items() if set(idxs).intersection(nodes))
    dominant = []
    for label in ["aromatic", "hydrophobic", "donor", "acceptor", "positive", "negative", "polar"]:
        if counts.get(label, 0) > 0:
            dominant.append(label)
    if halogens:
        dominant.append("halogen")
    if metals:
        dominant.append("metal")
    text = (
        f"ligand small community {comm_id}: {len(nodes)} atoms; "
        f"dominant={dominant or ['neutral']}; elements={dict(elements)}; "
        f"functional_groups={fg}; charge_mean={float(np.mean(gas)) if gas else 0.0:.3f}"
    )
    return {
        "community_id": comm_id,
        "nodes": nodes,
        "size": len(nodes),
        "element_counts": dict(elements),
        "valence_counts": dict(valence),
        "hybridization_counts": dict(hybridization),
        "ring_atoms": ring_atoms,
        "chiral_atoms": chiral,
        "pharmacophore_counts": dict(counts),
        "halogen_atoms": halogens,
        "metal_atoms": metals,
        "vdw_radius_mean": float(np.mean(vdw)) if vdw else 0.0,
        "gasteiger_charge_sum": float(np.sum(gas)) if gas else 0.0,
        "gasteiger_charge_mean": float(np.mean(gas)) if gas else 0.0,
        "mmff_charge_sum": float(np.sum(mmf)) if mmf else 0.0,
        "mmff_charge_mean": float(np.mean(mmf)) if mmf else 0.0,
        "geometry_centroid": centroid,
        "geometry_radius": radius,
        "functional_groups": fg,
        "dominant_pharmacophore": dominant,
        "interaction_vector": common_interaction_vector(counts, len(nodes)),
        "feature_vector": common_interaction_vector(counts, len(nodes)),
        "text": text,
    }


def ligand_record(entity_id: str, smiles: str) -> Dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "entity_type": "drug",
            "entity_id": entity_id,
            "status": "invalid_smiles",
            "smiles": smiles,
            "drop_reason": "RDKit failed to parse SMILES",
            "small_communities": [],
            "macro_communities": [],
            "membership_edges": [],
            "small_graph_edges": [],
            "macro_graph_edges": [],
        }
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    positions = atom_positions(mol)
    gasteiger = gasteiger_charges(mol)
    mmff = mmff_charges(mol)
    fg_matches = functional_group_matches(mol)
    descriptors = ligand_descriptors(mol)

    edges = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        weight = 1.5 if bond.GetIsAromatic() else float(bond.GetBondTypeAsDouble())
        if positions and a in positions and b in positions:
            dist = float(np.linalg.norm(np.array(positions[a]) - np.array(positions[b])))
            weight += 1.0 / (dist + 1e-6)
        edges.append((a, b, weight))

    small, small_method = detect_communities(mol.GetNumAtoms(), edges, resolution=1.0)
    node_to_comm = {node: idx for idx, comm in enumerate(small) for node in comm}
    small_summaries = [
        summarize_ligand_comm(mol, comm, idx, positions, gasteiger, mmff, fg_matches)
        for idx, comm in enumerate(small)
    ]
    rel_edges = relation_edges_from_membership(edges, node_to_comm)
    if not rel_edges and len(small) > 1 and positions:
        centroids = []
        for comm in small:
            c, _ = centroid_radius(comm, positions)
            centroids.append(np.array(c if c else [0.0, 0.0, 0.0], dtype=float))
        for i in range(len(small)):
            for j in range(i + 1, len(small)):
                dist = float(np.linalg.norm(centroids[i] - centroids[j]))
                if dist <= 4.5:
                    rel_edges.append((i, j, 1.0 / (dist + 1e-6)))
    macro, macro_method = detect_communities(len(small), rel_edges, resolution=0.5)
    if not macro:
        macro = [[i] for i in range(len(small))]
        macro_method = "identity"
    comm_to_macro = {cid: mid for mid, comms in enumerate(macro) for cid in comms}
    macro_summaries = []
    for mid, comm_ids in enumerate(macro):
        vectors = np.array([small_summaries[i]["interaction_vector"] for i in comm_ids], dtype=float)
        texts = [small_summaries[i]["text"] for i in comm_ids]
        fg = sorted(set(x for i in comm_ids for x in small_summaries[i]["functional_groups"]))
        macro_summaries.append({
            "macro_id": mid,
            "small_community_ids": comm_ids,
            "size": int(sum(small_summaries[i]["size"] for i in comm_ids)),
            "interaction_vector": vectors.sum(axis=0).tolist() if vectors.size else [0.0] * 10,
            "feature_vector": vectors.sum(axis=0).tolist() if vectors.size else [0.0] * 10,
            "functional_groups": fg,
            "text": f"ligand macro community {mid}: merges small communities {comm_ids}; functional_groups={fg}; summary_count={len(texts)}",
        })
    macro_edges = relation_edges_from_membership(rel_edges, comm_to_macro)
    return {
        "entity_type": "drug",
        "entity_id": entity_id,
        "status": "ok",
        "smiles": smiles,
        "num_atoms": mol.GetNumAtoms(),
        "num_bonds": mol.GetNumBonds(),
        "descriptors": descriptors,
        "sequence_semantic_features": {
            "smiles_length": len(smiles),
            "morgan_num_on_bits": descriptors.get("morgan_num_on_bits", 0),
            "maccs_num_on_bits": len(descriptors.get("maccs_on_bits", [])),
        },
        "small_method": small_method,
        "macro_method": macro_method,
        "small_communities": small_summaries,
        "macro_communities": macro_summaries,
        "membership_edges": [{"small": s, "macro": m} for s, m in sorted(comm_to_macro.items())],
        "small_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in rel_edges],
        "macro_graph_edges": [{"src": a, "dst": b, "weight": w} for a, b, w in macro_edges],
    }


def protein_edges_from_sequence(sequence: str, max_contact_span: int = 4) -> List[Tuple[int, int, float]]:
    n = len(sequence)
    edges = []
    for i in range(max(0, n - 1)):
        edges.append((i, i + 1, 1.0))
    for span in range(2, max_contact_span + 1):
        for i in range(0, max(0, n - span), span):
            aa, bb = sequence[i], sequence[i + span]
            weight = 0.15
            if aa in AA_GROUPS["hydrophobic"] and bb in AA_GROUPS["hydrophobic"]:
                weight += 0.35
            if (aa in AA_GROUPS["acidic"] and bb in AA_GROUPS["basic"]) or (aa in AA_GROUPS["basic"] and bb in AA_GROUPS["acidic"]):
                weight += 0.45
            edges.append((i, i + span, weight))
    return edges


def chunk_communities(n: int, chunk_size: int = 32) -> List[List[int]]:
    return [list(range(i, min(i + chunk_size, n))) for i in range(0, n, chunk_size)]


def motif_hits(seq: str, start: int, end: int) -> List[str]:
    region = seq[start:end]
    hits = []
    if re.search(r"N[^P][ST]", region):
        hits.append("N_glycosylation_motif")
    if re.search(r"[ST]..[DE]", region):
        hits.append("casein_kinase_like_motif")
    if re.search(r"[RK].{2,3}[DE].{2,3}Y", region):
        hits.append("kinase_phosphosite_like_motif")
    if re.search(r"H..H", region):
        hits.append("metal_binding_HxxH_like")
    return hits


def summarize_protein_comm(sequence: str, nodes: List[int], comm_id: int) -> Dict:
    aas = [sequence[i].upper() for i in nodes if i < len(sequence)]
    counts = Counter(aas)
    prop = np.array([AA_PROPS.get(a, [0.0] * 13) for a in aas], dtype=float)
    prop_mean = prop.mean(axis=0).round(4).tolist() if prop.size else [0.0] * 13
    group_counts = Counter()
    for aa in aas:
        for name, group in AA_GROUPS.items():
            if aa in group:
                group_counts[name] += 1
    interaction_counts = {
        "donor": group_counts["polar"] + group_counts["basic"],
        "acceptor": group_counts["polar"] + group_counts["acidic"],
        "hydrophobic": group_counts["hydrophobic"],
        "aromatic": group_counts["aromatic"],
        "positive": group_counts["basic"],
        "negative": group_counts["acidic"],
        "polar": group_counts["polar"],
        "acidic": group_counts["acidic"],
        "basic": group_counts["basic"],
    }
    start, end = min(nodes), max(nodes) + 1
    center = float(np.mean(nodes)) if nodes else 0.0
    radius = float(max(abs(i - center) for i in nodes)) if nodes else 0.0
    motifs = motif_hits(sequence, start, end)
    dominant = [name for name, value in group_counts.items() if value > 0]
    text = (
        f"protein small community {comm_id}: residues {start}-{end - 1}; "
        f"dominant={dominant or ['mixed']}; aa_counts={dict(counts)}; motifs={motifs}"
    )
    return {
        "community_id": comm_id,
        "nodes": nodes,
        "size": len(nodes),
        "residue_counts": dict(counts),
        "residue_group_counts": dict(group_counts),
        "physicochemical_13d_mean": prop_mean,
        "relative_position_center": center / max(len(sequence), 1),
        "relative_position_radius": radius / max(len(sequence), 1),
        "terminal_flag": int(start == 0 or end == len(sequence)),
        "motifs": motifs,
        "pocket_surface_status": "not_computed_no_structure_or_ppocket_in_unified_sequence_mode",
        "interaction_vector": common_interaction_vector(interaction_counts, len(nodes)),
        "feature_vector": common_interaction_vector(interaction_counts, len(nodes)),
        "text": text,
    }


def protein_record(entity_id: str, sequence: str, max_leiden_residues: int = 1200) -> Dict:
    sequence = (sequence or "").strip().upper()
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
    invalid_chars = sorted(set(sequence) - AA_ALLOWED)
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
        vectors = np.array([small_summaries[i]["interaction_vector"] for i in comm_ids], dtype=float)
        motifs = sorted(set(x for i in comm_ids for x in small_summaries[i]["motifs"]))
        macro_summaries.append({
            "macro_id": mid,
            "small_community_ids": comm_ids,
            "size": int(sum(small_summaries[i]["size"] for i in comm_ids)),
            "interaction_vector": vectors.sum(axis=0).tolist() if vectors.size else [0.0] * 10,
            "feature_vector": vectors.sum(axis=0).tolist() if vectors.size else [0.0] * 10,
            "motifs": motifs,
            "text": f"protein macro community {mid}: merges small communities {comm_ids[:16]}; motifs={motifs}",
        })
    macro_edges = relation_edges_from_membership(rel_edges, comm_to_macro)
    return {
        "entity_type": "protein",
        "entity_id": entity_id,
        "status": "ok" if not invalid_chars else "ok_with_noncanonical_residues",
        "sequence_length": n,
        "invalid_residue_chars": invalid_chars,
        "protein_language_model_embedding": "not_computed; hook reserved for ESM/ProtBert embeddings",
        "structure_features": "sequence graph mode; PDB coordinates/ppocket/surface used only when added in future structure-aware pass",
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
    seen, seq = set(), []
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


def iter_bindingdb(max_pairs: Optional[int] = None) -> Iterator[Dict]:
    path = PROCESSED_DIR / "bindingdb_pair_level.csv.gz"
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_pairs is not None and i >= max_pairs:
                break
            label = safe_label(row.get("dti_label"))
            pa = maybe_float(row.get("pAffinity_median"))
            if pa is not None:
                affinity_label = pa
                affinity_rule = "pAffinity_median"
            elif label == 0:
                affinity_label = 0.0
                affinity_rule = "dti_negative_forced_zero"
            else:
                continue
            yield {
                "source": "bindingdb",
                "source_pair_id": row["pair_id"],
                "drug_id": row["drug_id"],
                "target_id": row["target_id"],
                "smiles": row["smiles"],
                "protein_sequence": row["protein_sequence"],
                "dti_label": "" if label is None else label,
                "affinity_label": affinity_label,
                "affinity_type": "unified_pAffinity_or_zero",
                "original_affinity": "" if pa is None else pa,
                "original_affinity_type": "pAffinity_median",
                "affinity_rule": affinity_rule,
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
            smiles = smiles_from_ligand_files(row.get("ligand_sdf", ""), row.get("ligand_mol2", ""))
            seq = parse_pdb_sequence(row.get("protein_pdb", ""))
            if not smiles or not seq:
                continue
            n += 1
            pa = maybe_float(row.get("pAffinity"))
            if pa is None:
                continue
            yield {
                "source": "pdbbind",
                "source_pair_id": row["pdb_id"],
                "drug_id": f"PDBLIG:{row['pdb_id']}",
                "target_id": f"PDBPROT:{row['pdb_id']}",
                "smiles": smiles,
                "protein_sequence": seq,
                "dti_label": 1,
                "affinity_label": pa,
                "affinity_type": "unified_pAffinity_or_zero",
                "original_affinity": pa,
                "original_affinity_type": "pAffinity",
                "affinity_rule": "pdbbind_positive_pAffinity",
            }


def iter_deepdta(name: str, max_pairs: Optional[int] = None) -> Iterator[Dict]:
    root = RAW_DIR / name
    ligands = json.loads((root / "ligands_can.txt").read_text())
    proteins = json.loads((root / "proteins.txt").read_text())
    try:
        with (root / "Y").open("rb") as handle:
            y = pickle.load(handle, encoding="latin1")
    except Exception:
        y = np.loadtxt(root / "Y", delimiter=",")
    arr = np.asarray(y, dtype=float)
    # DeepDTA's Y axes follow the insertion order serialized in the two JSON
    # dictionaries. Sorting the keys silently permutes labels for non-lexical
    # identifiers, so preserve that order and require an exact shape match.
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
            raw_value = float(arr[i, j])
            if name == "davis":
                dti = int(raw_value <= DTI_POSITIVE_NM)
                original_type = "Kd_nM"
                affinity_label = pa_from_nm(raw_value)
                rule = "Kd_nM_to_pAffinity"
            else:
                dti = int(raw_value >= KIBA_DTI_THRESHOLD)
                original_type = "KIBA_score"
                affinity_label = raw_value
                rule = "kiba_measured_score"
            n += 1
            yield {
                "source": name,
                "source_pair_id": f"{name}:{did}:{pid}",
                "drug_id": f"{name}:{did}",
                "target_id": f"{name}:{pid}",
                "smiles": ligands[did],
                "protein_sequence": proteins[pid],
                "dti_label": dti,
                "affinity_label": affinity_label,
                "affinity_type": "unified_pAffinity_or_kiba_or_zero",
                "original_affinity": raw_value,
                "original_affinity_type": original_type,
                "affinity_rule": rule,
            }


def iter_sources(datasets: Sequence[str], max_pairs_per_dataset: Optional[int]) -> Iterator[Dict]:
    for ds in datasets:
        if ds == "bindingdb":
            yield from iter_bindingdb(max_pairs_per_dataset)
        elif ds == "pdbbind":
            yield from iter_pdbbind(max_pairs_per_dataset)
        elif ds in {"davis", "kiba"}:
            yield from iter_deepdta(ds, max_pairs_per_dataset)
        else:
            raise ValueError(f"Unknown dataset: {ds}")


UNIFIED_FIELDS = [
    "unified_pair_id", "source", "source_pair_id", "drug_id", "target_id",
    "smiles", "protein_sequence", "dti_label", "affinity_label", "affinity_type",
    "original_affinity", "original_affinity_type", "affinity_rule",
]


def build_unified_pairs(out_dir: Path, datasets: Sequence[str], max_pairs_per_dataset: Optional[int], overwrite: bool) -> Dict:
    path = out_dir / "unified_dta_pairs.csv.gz"
    if path.exists() and not overwrite:
        return {"path": str(path), "status": "exists"}
    out_dir.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with gzip.open(tmp_path, "wt", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=UNIFIED_FIELDS)
            writer.writeheader()
            for rec in iter_sources(datasets, max_pairs_per_dataset):
                rec["unified_pair_id"] = sha1(f"{rec['source']}||{rec['source_pair_id']}||{rec['drug_id']}||{rec['target_id']}", 20)
                writer.writerow({k: rec.get(k, "") for k in UNIFIED_FIELDS})
                counters["rows"] += 1
                counters[f"rows_{rec['source']}"] += 1
                label = rec.get("dti_label", "")
                counters[f"{rec['source']}_dti_{label if label != '' else 'unknown'}"] += 1
                counters[f"dti_{label if label != '' else 'unknown'}"] += 1
                counters[f"affinity_rule_{rec['affinity_rule']}"] += 1
                if counters["rows"] % 250000 == 0:
                    print(f"[unify] rows={counters['rows']}", flush=True)
        if counters["rows"] == 0:
            raise RuntimeError("unified dataset builder produced no rows")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"path": str(path), "status": "written", "counters": dict(counters)}


def collect_entities(unified_path: Path) -> Tuple[List[Tuple[str, str, str]], Counter]:
    drugs: Dict[str, str] = {}
    proteins: Dict[str, str] = {}
    counters = Counter()
    with gzip.open(unified_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["drug_id"] not in drugs:
                drugs[row["drug_id"]] = row["smiles"]
            if row["target_id"] not in proteins:
                proteins[row["target_id"]] = row["protein_sequence"]
            counters["pairs_scanned"] += 1
    entities = [("drug", k, v) for k, v in drugs.items()] + [("protein", k, v) for k, v in proteins.items()]
    counters["unique_drugs"] = len(drugs)
    counters["unique_proteins"] = len(proteins)
    counters["unique_entities"] = len(entities)
    return entities, counters


def process_entity(args: Tuple[str, str, str, int]) -> Dict:
    entity_type, entity_id, payload, max_leiden_residues = args
    if entity_type == "drug":
        return ligand_record(entity_id, payload)
    return protein_record(entity_id, payload, max_leiden_residues=max_leiden_residues)


def init_entity_db(path: Path, overwrite: bool) -> sqlite3.Connection:
    if overwrite and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute("pragma journal_mode=wal")
    conn.execute("create table if not exists entities(entity_type text, entity_id text, status text, record_json text, primary key(entity_type, entity_id))")
    conn.commit()
    return conn


def build_entities(out_dir: Path, unified_path: Path, workers: int, max_leiden_residues: int, overwrite: bool) -> Dict:
    out_path = out_dir / "enhanced_entity_summaries.jsonl.gz"
    db_path = out_dir / "entity_cache.sqlite"
    conn = init_entity_db(db_path, overwrite=overwrite)
    entities, collect_stats = collect_entities(unified_path)
    done = {
        (r[0], r[1])
        for r in conn.execute("select entity_type, entity_id from entities")
    }
    current_entities = {(t, eid) for t, eid, _ in entities}
    stale_entities = done - current_entities
    if stale_entities:
        conn.close()
        raise RuntimeError(
            "entity cache contains entities absent from the current unified "
            f"table ({len(stale_entities)} stale rows); rerun with --overwrite"
        )
    todo = [(t, eid, payload, max_leiden_residues) for t, eid, payload in entities if (t, eid) not in done]
    counters = Counter(collect_stats)
    counters["already_done"] = len(done)
    counters["todo"] = len(todo)
    print(f"[entities] unique={len(entities)} todo={len(todo)} workers={workers}", flush=True)
    if workers <= 1:
        iterator = map(process_entity, todo)
    else:
        pool = Pool(processes=workers)
        iterator = pool.imap_unordered(process_entity, todo, chunksize=64)
    try:
        for rec in iterator:
            counters["processed_this_run"] += 1
            counters[f"entity_{rec.get('entity_type','unknown')}"] += 1
            counters[f"status_{rec.get('status','unknown')}"] += 1
            conn.execute(
                "insert or replace into entities(entity_type, entity_id, status, record_json) values (?, ?, ?, ?)",
                (rec["entity_type"], rec["entity_id"], rec.get("status", ""), json.dumps(rec, ensure_ascii=False, separators=(",", ":"))),
            )
            if counters["processed_this_run"] % 2000 == 0:
                conn.commit()
                elapsed = time.time() - START_TIME
                print(f"[entities] processed_this_run={counters['processed_this_run']} elapsed={elapsed:.1f}s", flush=True)
        conn.commit()
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    completed_entities = conn.execute("select count(*) from entities").fetchone()[0]
    if completed_entities != len(current_entities):
        conn.close()
        raise RuntimeError(
            f"entity cache incomplete: expected={len(current_entities)}, "
            f"completed={completed_entities}"
        )
    output_tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with gzip.open(output_tmp, "wt", encoding="utf-8") as out:
        for (record_json,) in conn.execute(
            "select record_json from entities order by entity_type, entity_id"
        ):
            record = json.loads(record_json)
            counters[
                f"small_method_{record.get('small_method', 'not_available')}"
            ] += 1
            counters[
                f"macro_method_{record.get('macro_method', 'not_available')}"
            ] += 1
            out.write(record_json + "\n")
    output_tmp.replace(out_path)
    counters["processed_entities"] = completed_entities
    conn.close()
    return {"path": str(out_path), "sqlite": str(db_path), "counters": dict(counters)}


def vector_from_comm(comm: Dict) -> np.ndarray:
    v = comm.get("interaction_vector") or comm.get("feature_vector") or []
    arr = np.asarray(v, dtype=float)
    if arr.size < 10:
        arr = np.pad(arr, (0, 10 - arr.size))
    return arr[:10]


def complementarity_edges(drug: Dict, prot: Dict, scale: str = "small", topk: int = 8, device: str = "cpu") -> List[Dict]:
    dkey = "small_communities" if scale == "small" else "macro_communities"
    pkey = "small_communities" if scale == "small" else "macro_communities"
    dcomms = drug.get(dkey, [])
    pcomms = prot.get(pkey, [])
    if not dcomms or not pcomms:
        return []
    d = torch.tensor(np.stack([vector_from_comm(c) for c in dcomms]), dtype=torch.float32, device=device)
    p = torch.tensor(np.stack([vector_from_comm(c) for c in pcomms]), dtype=torch.float32, device=device)
    size_norm = torch.sqrt(torch.clamp(d[:, 0:1], min=1.0)) @ torch.sqrt(torch.clamp(p[:, 0:1].T, min=1.0))
    hbond = d[:, 1:2] @ p[:, 2:3].T + d[:, 2:3] @ p[:, 1:2].T
    hydro = d[:, 3:4] @ p[:, 3:4].T
    aromatic = d[:, 4:5] @ p[:, 4:5].T
    charge = d[:, 5:6] @ p[:, 6:7].T + d[:, 6:7] @ p[:, 5:6].T
    polar = d[:, 7:8] @ p[:, 7:8].T
    score = (hbond + hydro + aromatic + charge + 0.5 * polar) / (size_norm + 1e-6)
    # The documented graph uses a separate N_k(a) for every ligand community.
    # A flattened global top-k would suppress valid edges for lower-scoring
    # ligand communities and therefore implements a different graph.
    k = min(topk, score.shape[1])
    if k <= 0:
        return []
    vals, idxs = torch.topk(score, k=k, dim=1)
    out = []
    for ligand_index, (row_values, row_indices) in enumerate(
        zip(vals.detach().cpu().tolist(), idxs.detach().cpu().tolist())
    ):
        for val, protein_index in zip(row_values, row_indices):
            if val <= 0:
                continue
            out.append(
                {
                    "ligand_index": int(ligand_index),
                    "protein_index": int(protein_index),
                    "weight": float(val),
                }
            )
    return out


def pair_worker(
    shard_id: int,
    num_shards: int,
    gpu_id: str,
    unified_path: str,
    db_path: str,
    out_path: str,
    topk: int,
) -> None:
    device = "cpu"
    if gpu_id and torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
    conn = sqlite3.connect(db_path)

    @lru_cache(maxsize=200000)
    def get_entity(entity_type: str, entity_id: str) -> Optional[Dict]:
        row = conn.execute(
            "select record_json from entities where entity_type=? and entity_id=?",
            (entity_type, entity_id),
        ).fetchone()
        return json.loads(row[0]) if row else None

    counters = Counter()
    with gzip.open(unified_path, "rt", newline="") as f, gzip.open(out_path, "wt", encoding="utf-8") as out:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if idx % num_shards != shard_id:
                continue
            counters["rows_seen"] += 1
            drug = get_entity("drug", row["drug_id"])
            prot = get_entity("protein", row["target_id"])
            if not drug or not prot:
                counters["missing_entity"] += 1
                continue
            if drug.get("status") != "ok" or not prot.get("status", "").startswith("ok"):
                counters["dropped_invalid_entity"] += 1
                continue
            small_edges = complementarity_edges(drug, prot, scale="small", topk=topk, device=device)
            macro_edges = complementarity_edges(drug, prot, scale="macro", topk=topk, device=device)
            rec = {
                "pair_graph_schema_version": PAIR_GRAPH_SCHEMA_VERSION,
                "unified_pair_id": row["unified_pair_id"],
                "source": row["source"],
                "drug_id": row["drug_id"],
                "target_id": row["target_id"],
                "canonical_drug": canonical_drug_key(row["smiles"]),
                "canonical_protein": canonical_protein_key(row["protein_sequence"]),
                "dti_label": safe_label(row["dti_label"]),
                "dti_weight": int(safe_label(row["dti_label"]) is not None),
                "dta_weight": int(row["affinity_rule"] != "dti_negative_forced_zero"
                                  and maybe_float(row["affinity_label"]) is not None),
                "original_affinity_type": row["original_affinity_type"],
                "affinity_label": maybe_float(row["affinity_label"]),
                "affinity_type": row["affinity_type"],
                "affinity_rule": row["affinity_rule"],
                "drug_small_count": len(drug.get("small_communities", [])),
                "protein_small_count": len(prot.get("small_communities", [])),
                "drug_macro_count": len(drug.get("macro_communities", [])),
                "protein_macro_count": len(prot.get("macro_communities", [])),
                "small_cross_edges": small_edges,
                "macro_cross_edges": macro_edges,
            }
            write_jsonl(out, rec)
            label = rec["dti_label"] if rec["dti_weight"] else "unknown"
            counters[f"{rec['source']}_dti_{label}"] += 1
            counters["written"] += 1
            if counters["rows_seen"] % 50000 == 0:
                print(f"[pairs:{shard_id}] seen={counters['rows_seen']} written={counters['written']}", flush=True)
    conn.close()
    Path(out_path + ".done.json").write_text(json.dumps(dict(counters), indent=2), encoding="utf-8")


def build_pair_graphs(out_dir: Path, unified_path: Path, num_shards: int, gpu_list: List[str], topk: int, overwrite: bool) -> Dict:
    final = out_dir / "enhanced_pair_multiscale_cross_graphs.jsonl.gz"
    if final.exists() and not overwrite:
        return {"path": str(final), "status": "exists"}
    db_path = out_dir / "entity_cache.sqlite"
    shard_dir = out_dir / "pair_shards"
    if overwrite and shard_dir.exists():
        shutil.rmtree(shard_dir)
    elif shard_dir.exists() and any(shard_dir.iterdir()):
        raise RuntimeError(
            f"stale pair shard directory exists: {shard_dir}; "
            "rerun with --overwrite"
        )
    shard_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for sid in range(num_shards):
        gpu = gpu_list[sid % len(gpu_list)] if gpu_list else ""
        shard_path = shard_dir / f"enhanced_pair_multiscale_cross_graphs.shard{sid:03d}.jsonl.gz"
        p = Process(target=pair_worker, args=(sid, num_shards, gpu, str(unified_path), str(db_path), str(shard_path), topk))
        p.start()
        procs.append((sid, p, shard_path))
    for sid, p, _ in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"pair shard {sid} failed with exitcode={p.exitcode}")
    final_tmp = final.with_suffix(final.suffix + ".tmp")
    with gzip.open(final_tmp, "wt", encoding="utf-8") as out:
        for _, _, shard_path in sorted(procs):
            with gzip.open(shard_path, "rt", encoding="utf-8") as f:
                shutil.copyfileobj(f, out)
    final_tmp.replace(final)
    counters = Counter()
    for _, _, shard_path in procs:
        done = Path(str(shard_path) + ".done.json")
        if not done.is_file():
            raise RuntimeError(f"pair shard completion record missing: {done}")
        data = json.loads(done.read_text())
        counters.update(data)
    return {"path": str(final), "shards": num_shards, "counters": dict(counters)}


def filter_valid_pairs(out_dir: Path, unified_path: Path, overwrite: bool) -> Dict:
    out_path = out_dir / "unified_dta_pairs.valid_rdkit.csv.gz"
    if out_path.exists() and not overwrite:
        return {"path": str(out_path), "status": "exists"}
    conn = sqlite3.connect(out_dir / "entity_cache.sqlite")
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    @lru_cache(maxsize=200000)
    def status(entity_type: str, entity_id: str) -> str:
        row = conn.execute("select status from entities where entity_type=? and entity_id=?", (entity_type, entity_id)).fetchone()
        return row[0] if row else "missing"

    counters = Counter()
    try:
        with gzip.open(unified_path, "rt", newline="") as f, gzip.open(tmp_path, "wt", newline="") as out:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"unified CSV has no header: {unified_path}")
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames + ["rdkit_filter_status"])
            writer.writeheader()
            for row in reader:
                counters["rows"] += 1
                ds = status("drug", row["drug_id"])
                ps = status("protein", row["target_id"])
                if ds == "ok" and ps.startswith("ok"):
                    row["rdkit_filter_status"] = "kept"
                    writer.writerow(row)
                    counters["kept"] += 1
                else:
                    counters[f"dropped_drug_{ds}"] += 1
                    counters[f"dropped_protein_{ps}"] += 1
        tmp_path.replace(out_path)
    finally:
        conn.close()
        tmp_path.unlink(missing_ok=True)
    return {"path": str(out_path), "counters": dict(counters)}


def summarize_outputs(out_dir: Path, results: Dict, datasets: Sequence[str]) -> Dict:
    summary = {
        "created_at": now(),
        "project_dir": str(PROJECT_DIR),
        "datasets": list(datasets),
        "design_doc_coverage": {
            "2.1_ligand_summary": {
                "implemented": [
                    "atom element/valence/hybridization/aromatic/ring/chirality summaries",
                    "pharmacophore counts: donor/acceptor/hydrophobic/aromatic/charge/polar/halogen/metal",
                    "Gasteiger charge, MMFF partial charge, VDW radius summaries",
                    "covalent bond graph with bond-order and 2D geometry-weighted relation edges",
                    "Morgan/MACCS on-bit metadata and SMILES length",
                    "functional-group SMARTS matching",
                    "serializable small/macro text summaries",
                ],
                "not_fully_computed": [
                    "true 3D conformer geometry for every molecule; fast 2D coordinates are used by default",
                    "task attribution term R_task; hook reserved for trained model attention/gradient attribution",
                    "LLM semantic embedding term R_semantic; text summaries are generated and ready for later encoding",
                ],
            },
            "2.2_protein_summary": {
                "implemented": [
                    "residue counts and residue group statistics",
                    "13-dimensional physicochemical property means",
                    "relative position, terminal flag, sequence length",
                    "sequence/contact-like graph with Leiden or long-sequence chunk fallback",
                    "motif heuristics and serializable small/macro text summaries",
                ],
                "not_fully_computed": [
                    "ESM/ProtBert embeddings are not computed in this run; hook is recorded",
                    "ppocket/surface/PDB residue coordinates are not computed for non-structure datasets",
                    "true spatial pocket contact graph is replaced by sequence/contact-like graph unless structure pass is added",
                ],
            },
            "3.1_to_3.4_hierarchy": {
                "implemented": [
                    "small community graph",
                    "community relation graph",
                    "second-level Leiden macro communities",
                    "small-to-macro membership edges",
                    "ligand-protein small cross graph",
                    "ligand-protein macro cross graph",
                    "multi-scale retention without discarding small communities",
                ]
            },
        },
        "results": results,
    }
    out = out_dir / "enhanced_unified_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="bindingdb,pdbbind,davis,kiba")
    parser.add_argument("--output-dir", default=str(UNIFIED_DIR))
    parser.add_argument("--max-pairs-per-dataset", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--pair-shards", type=int, default=4)
    parser.add_argument("--gpu-list", default="")
    parser.add_argument("--topk-cross", type=int, default=8)
    parser.add_argument("--max-leiden-residues", type=int, default=1200)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pairs", action="store_true")
    parser.add_argument("--require-leiden", action="store_true",
                        help="Refuse a connected-component fallback for Plan A")
    return parser.parse_args()


START_TIME = time.time()


def main() -> None:
    args = parse_args()
    if args.workers <= 0 or args.pair_shards <= 0:
        raise ValueError("--workers and --pair-shards must be positive")
    if args.topk_cross <= 0 or args.max_leiden_residues <= 0:
        raise ValueError("--topk-cross and --max-leiden-residues must be positive")
    if args.max_pairs_per_dataset is not None and args.max_pairs_per_dataset <= 0:
        raise ValueError("--max-pairs-per-dataset must be positive when provided")
    datasets = [x.strip().lower() for x in args.datasets.split(",") if x.strip()]
    if not datasets:
        raise ValueError("--datasets must contain at least one source")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [x.strip() for x in args.gpu_list.split(",") if x.strip()]
    print(f"[start] {now()} out_dir={out_dir} datasets={datasets}", flush=True)
    results = {}
    if args.require_leiden:
        import igraph
        import leidenalg
        if detect_communities(2, [(0, 1, 1.0)])[1] != "leiden":
            raise RuntimeError("Leiden dependency check failed")
    results["unified_pairs"] = build_unified_pairs(out_dir, datasets, args.max_pairs_per_dataset, args.overwrite)
    unified_path = out_dir / "unified_dta_pairs.csv.gz"
    results["entities"] = build_entities(out_dir, unified_path, args.workers, args.max_leiden_residues, args.overwrite)
    if args.require_leiden:
        counts = results["entities"]["counters"]
        if any(counts.get(f"{scale}_method_connected_components") for scale in ["small", "macro"]):
            raise RuntimeError("entity cache contains connected-component fallback, inspect before splitting")
    results["valid_pairs"] = filter_valid_pairs(out_dir, unified_path, args.overwrite)
    if not args.skip_pairs:
        results["pair_graphs"] = build_pair_graphs(out_dir, unified_path, args.pair_shards, gpu_list, args.topk_cross, args.overwrite)
    summary = summarize_outputs(out_dir, results, datasets)
    print(json.dumps({
        "created_at": summary["created_at"],
        "output_dir": str(out_dir),
        "results": results,
        "elapsed_sec": round(time.time() - START_TIME, 2),
    }, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
