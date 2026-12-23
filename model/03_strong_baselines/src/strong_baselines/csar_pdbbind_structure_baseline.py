"""PDBbind -> CSAR structure-aware DTA baseline.

This script intentionally keeps CSAR labels out of training. It uses PDBbind
complexes for supervision, extracts comparable ligand/pocket/contact statistics
for PDBbind and CSAR, and reports CSAR RMSE. Exact PDB-ID overlaps are reported
separately because they are not a clean external-generalization signal.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL",
}
ELEM = ["C", "N", "O", "S", "P", "F", "CL", "BR", "I", "H", "OTHER"]
RES_CLASS = {
    "hydrophobic": {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "TYR"},
    "polar": {"SER", "THR", "ASN", "GLN", "CYS", "HIS", "TYR", "TRP"},
    "positive": {"LYS", "ARG", "HIS"},
    "negative": {"ASP", "GLU"},
    "aromatic": {"PHE", "TYR", "TRP", "HIS"},
}


def finite(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else 0.0


def elem_key(e: str) -> str:
    e = re.sub(r"[^A-Za-z]", "", str(e)).upper()
    if len(e) >= 2 and e[:2] in {"CL", "BR"}:
        return e[:2]
    if e[:1] in ELEM:
        return e[:1]
    return "OTHER"


def mol_descriptors(mol: Chem.Mol | None) -> list[float]:
    if mol is None:
        return [0.0] * 18
    try:
        heavy = mol.GetNumHeavyAtoms()
        rings = rdMolDescriptors.CalcNumRings(mol)
        aromatic = sum(int(a.GetIsAromatic()) for a in mol.GetAtoms())
        hetero = sum(int(a.GetAtomicNum() not in {1, 6}) for a in mol.GetAtoms())
        return [
            finite(Descriptors.MolWt(mol)),
            finite(Descriptors.MolLogP(mol)),
            finite(rdMolDescriptors.CalcTPSA(mol)),
            float(Lipinski.NumHDonors(mol)),
            float(Lipinski.NumHAcceptors(mol)),
            float(Lipinski.NumRotatableBonds(mol)),
            float(heavy),
            float(rings),
            float(aromatic),
            float(hetero),
            finite(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(Chem.GetFormalCharge(mol)),
            finite(Descriptors.HeavyAtomMolWt(mol)),
            finite(Descriptors.NumValenceElectrons(mol)),
            finite(Descriptors.BalabanJ(mol)),
            finite(Descriptors.BertzCT(mol)),
            finite(Descriptors.MolMR(mol)),
            finite(Descriptors.TPSA(mol)),
        ]
    except Exception:
        return [0.0] * 18


def read_sdf_mol(path: str | Path) -> Chem.Mol | None:
    try:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mol = next((m for m in suppl if m is not None), None)
        if mol is not None:
            Chem.SanitizeMol(mol, catchErrors=True)
        return mol
    except Exception:
        return None


def mol_coords(mol: Chem.Mol | None) -> tuple[np.ndarray, list[str]]:
    if mol is None or mol.GetNumConformers() == 0:
        return np.zeros((0, 3), dtype=np.float32), []
    conf = mol.GetConformer()
    coords = []
    elems = []
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        coords.append([p.x, p.y, p.z])
        elems.append(elem_key(atom.GetSymbol()))
    return np.asarray(coords, dtype=np.float32), elems


def parse_pdb_atoms(path: str | Path) -> tuple[np.ndarray, list[str], list[str]]:
    coords, elems, residues = [], [], []
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                try:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                except ValueError:
                    continue
                elem = line[76:78].strip() or line[12:16].strip()[:1]
                elems.append(elem_key(elem))
                residues.append(line[17:20].strip().upper())
    except FileNotFoundError:
        pass
    return np.asarray(coords, dtype=np.float32), elems, residues


def parse_mol2_complex(path: str | Path) -> tuple[np.ndarray, list[str], np.ndarray, list[str], list[str]]:
    atoms = []
    in_atom = False
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("@<TRIPOS>ATOM"):
                    in_atom = True
                    continue
                if line.startswith("@<TRIPOS>") and in_atom:
                    break
                if not in_atom or not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 8:
                    continue
                try:
                    x, y, z = map(float, parts[2:5])
                except ValueError:
                    continue
                atype = parts[5].split(".")[0]
                subname = parts[7].upper()
                charge = float(parts[8]) if len(parts) > 8 else 0.0
                res3 = re.sub(r"[^A-Z]", "", subname)[:3]
                atoms.append((x, y, z, elem_key(atype), subname, res3, charge))
    except FileNotFoundError:
        return np.zeros((0, 3), dtype=np.float32), [], np.zeros((0, 3), dtype=np.float32), [], []

    non_aa = [a for a in atoms if a[5] not in AA3 and a[5] not in {"HOH", "WAT"}]
    by_sub: dict[str, list] = {}
    for a in non_aa:
        by_sub.setdefault(a[4], []).append(a)
    ligand_sub = ""
    ligand_atoms = []
    if by_sub:
        ligand_sub, ligand_atoms = max(by_sub.items(), key=lambda kv: sum(1 for a in kv[1] if a[3] != "H"))
    ligand_ids = {id(a) for a in ligand_atoms}
    pocket_atoms = [a for a in atoms if id(a) not in ligand_ids and a[5] in AA3]
    lig_coords = np.asarray([[a[0], a[1], a[2]] for a in ligand_atoms], dtype=np.float32)
    lig_elems = [a[3] for a in ligand_atoms]
    poc_coords = np.asarray([[a[0], a[1], a[2]] for a in pocket_atoms], dtype=np.float32)
    poc_elems = [a[3] for a in pocket_atoms]
    poc_res = [a[5] for a in pocket_atoms]
    return lig_coords, lig_elems, poc_coords, poc_elems, poc_res


def count_vector(items: Iterable[str], vocab: list[str]) -> list[float]:
    c = Counter(items)
    total = max(sum(c.values()), 1)
    return [float(c.get(v, 0)) for v in vocab] + [float(c.get(v, 0)) / total for v in vocab]


def coord_stats(coords: np.ndarray) -> list[float]:
    if len(coords) == 0:
        return [0.0] * 10
    center = coords.mean(axis=0)
    spread = coords.std(axis=0)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    radius = np.linalg.norm(coords - center, axis=1).max()
    return [float(len(coords)), *map(float, center), *map(float, spread), float(np.linalg.norm(maxs - mins)), float(radius), float(np.prod(np.maximum(maxs - mins, 0.0)))]


def contact_stats(lig: np.ndarray, pocket: np.ndarray, lig_elems: list[str], poc_elems: list[str], poc_res: list[str]) -> list[float]:
    if len(lig) == 0 or len(pocket) == 0:
        return [0.0] * 33
    dist = np.linalg.norm(lig[:, None, :] - pocket[None, :, :], axis=-1)
    nearest_l = dist.min(axis=1)
    nearest_p = dist.min(axis=0)
    out = [
        float(dist.min()),
        float(nearest_l.mean()),
        float(nearest_l.std()),
        float(nearest_p.mean()),
        float((dist < 3.5).sum()),
        float((dist < 4.0).sum()),
        float((dist < 5.0).sum()),
        float((dist < 6.0).sum()),
        float((dist < 8.0).sum()),
        float((nearest_l < 4.0).mean()),
        float((nearest_p < 4.0).mean()),
    ]
    close = dist < 4.5
    for e in ELEM:
        idx = [i for i, x in enumerate(lig_elems) if x == e]
        out.append(float(close[idx, :].sum()) if idx else 0.0)
    for name, residues in RES_CLASS.items():
        idx = [i for i, r in enumerate(poc_res) if r in residues]
        out.append(float(close[:, idx].sum()) if idx else 0.0)
    for e in ["C", "N", "O", "S", "CL", "F"]:
        lidx = [i for i, x in enumerate(lig_elems) if x == e]
        pidx = [i for i, x in enumerate(poc_elems) if x == e]
        out.append(float(close[np.ix_(lidx, pidx)].sum()) if lidx and pidx else 0.0)
    return out


def structure_features(lig_coords: np.ndarray, lig_elems: list[str], pocket_coords: np.ndarray, pocket_elems: list[str], pocket_res: list[str], mol: Chem.Mol | None = None) -> list[float]:
    feats = []
    feats.extend(mol_descriptors(mol))
    feats.extend(count_vector(lig_elems, ELEM))
    feats.extend(count_vector(pocket_elems, ELEM))
    feats.extend([float(sum(1 for r in pocket_res if r in s)) for s in RES_CLASS.values()])
    feats.extend(coord_stats(lig_coords))
    feats.extend(coord_stats(pocket_coords))
    feats.extend(contact_stats(lig_coords, pocket_coords, lig_elems, pocket_elems, pocket_res))
    return [finite(x) for x in feats]


def load_pdbbind(csv_path: Path, max_rows: int = 0) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float]]:
    x, y, pdb_ids = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if max_rows and len(y) >= max_rows:
                break
            if row.get("has_ligand") != "1" or row.get("has_pocket") != "1":
                continue
            try:
                aff = float(row["pAffinity"])
            except Exception:
                continue
            mol = read_sdf_mol(row["ligand_sdf"])
            lig_coords, lig_elems = mol_coords(mol)
            pocket_coords, pocket_elems, pocket_res = parse_pdb_atoms(row["pocket_pdb"])
            if len(lig_coords) == 0 or len(pocket_coords) == 0:
                continue
            x.append(structure_features(lig_coords, lig_elems, pocket_coords, pocket_elems, pocket_res, mol))
            y.append(aff)
            pdb_ids.append(row["pdb_id"].lower())
    pdb_map = {p: float(a) for p, a in zip(pdb_ids, y)}
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32), pdb_ids, pdb_map


def load_csar(jsonl_path: Path, csar_root: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    x, y, pdb_ids, pair_ids = [], [], [], []
    with gzip.open(jsonl_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            m = re.search(r"csar_nrc_hiq:([^:]+):(set[12]):([^:]+)", row["unified_pair_id"])
            if not m:
                continue
            pdb, set_name, idx = m.group(1).lower(), m.group(2), m.group(3)
            mol2 = csar_root / "Structures" / set_name / idx / f"{set_name}_{idx}_complex.mol2"
            lig_coords, lig_elems, pocket_coords, pocket_elems, pocket_res = parse_mol2_complex(mol2)
            if len(lig_coords) == 0 or len(pocket_coords) == 0:
                continue
            x.append(structure_features(lig_coords, lig_elems, pocket_coords, pocket_elems, pocket_res, None))
            y.append(float(row.get("affinity_label") or 0.0))
            pdb_ids.append(pdb)
            pair_ids.append(row["unified_pair_id"])
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32), pdb_ids, pair_ids


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_structure_baseline")
    parser.add_argument("--max-pdbbind-rows", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, train_pdb, pdb_map = load_pdbbind(project / "data/03_processed/pdbbind_clean_complexes.csv", args.max_pdbbind_rows)
    x_csar, y_csar, csar_pdb, pair_ids = load_csar(
        project / "data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz",
        project / "data/06_external/csar/CSAR_NRC_HiQ_Set",
    )
    models = {
        "hgb": make_pipeline(SimpleImputer(), StandardScaler(), HistGradientBoostingRegressor(max_iter=800, learning_rate=0.035, l2_regularization=0.01, random_state=2026)),
        "extra_trees": make_pipeline(SimpleImputer(), ExtraTreesRegressor(n_estimators=700, min_samples_leaf=2, max_features=0.75, n_jobs=-1, random_state=2026)),
        "rf": make_pipeline(SimpleImputer(), RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.75, n_jobs=-1, random_state=2027)),
    }
    preds = {}
    metrics = {"train_rows": int(len(y_train)), "csar_rows": int(len(y_csar)), "models": {}}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = np.asarray(model.predict(x_csar), dtype=np.float32)
        preds[name] = pred
        metrics["models"][name] = {
            "csar_rmse": rmse(y_csar, pred),
            "csar_mae": float(mean_absolute_error(y_csar, pred)),
            "csar_r2": float(r2_score(y_csar, pred)),
        }
    ensemble = np.mean(np.vstack(list(preds.values())), axis=0)
    exact_mask = np.asarray([p in pdb_map for p in csar_pdb], dtype=bool)
    exact_pred = np.asarray([pdb_map.get(p, ensemble[i]) for i, p in enumerate(csar_pdb)], dtype=np.float32)
    hybrid = ensemble.copy()
    hybrid[exact_mask] = exact_pred[exact_mask]
    metrics["ensemble"] = {
        "csar_rmse": rmse(y_csar, ensemble),
        "csar_mae": float(mean_absolute_error(y_csar, ensemble)),
        "csar_r2": float(r2_score(y_csar, ensemble)),
    }
    metrics["exact_overlap"] = {
        "n": int(exact_mask.sum()),
        "rmse_on_overlap": rmse(y_csar[exact_mask], exact_pred[exact_mask]) if exact_mask.any() else None,
    }
    metrics["hybrid_exact_overlap_plus_ensemble"] = {
        "csar_rmse": rmse(y_csar, hybrid),
        "csar_mae": float(mean_absolute_error(y_csar, hybrid)),
        "csar_r2": float(r2_score(y_csar, hybrid)),
    }
    rows = []
    for i, pair_id in enumerate(pair_ids):
        row = {
            "pair_id": pair_id,
            "pdb_id": csar_pdb[i],
            "y_true": float(y_csar[i]),
            "pred_ensemble": float(ensemble[i]),
            "pred_hybrid": float(hybrid[i]),
            "exact_overlap": bool(exact_mask[i]),
        }
        for name, pred in preds.items():
            row[f"pred_{name}"] = float(pred[i])
        rows.append(row)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out_dir / "csar_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
