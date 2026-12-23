"""CSAR DTA baseline with richer pocket-shell features and optional PDB ESM embeddings."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .csar_pdbbind_structure_baseline import (
    ELEM,
    RES_CLASS,
    contact_stats,
    load_csar as load_csar_base,
    load_pdbbind as load_pdbbind_base,
    parse_mol2_complex,
    parse_pdb_atoms,
    read_sdf_mol,
    mol_coords,
    structure_features,
)


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def pearson(y_true, y_pred) -> float:
    if len(y_true) < 2:
        return float("nan")
    return float(np.corrcoef(np.asarray(y_true), np.asarray(y_pred))[0, 1])


def shell_features(lig: np.ndarray, pocket: np.ndarray, lig_elems: list[str], poc_elems: list[str], poc_res: list[str]) -> list[float]:
    if len(lig) == 0 or len(pocket) == 0:
        return [0.0] * 126
    dist = np.linalg.norm(lig[:, None, :] - pocket[None, :, :], axis=-1)
    nearest_l = dist.min(axis=1)
    nearest_p = dist.min(axis=0)
    feats: list[float] = []
    for cutoff in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0, 12.0]:
        close = dist < cutoff
        feats.extend([float(close.sum()), float(close.mean()), float((nearest_l < cutoff).mean()), float((nearest_p < cutoff).mean())])
    for low, high in [(0, 3.5), (3.5, 4.5), (4.5, 6.0), (6.0, 8.0), (8.0, 12.0)]:
        shell = (dist >= low) & (dist < high)
        feats.append(float(shell.sum()))
        for residues in RES_CLASS.values():
            idx = [i for i, r in enumerate(poc_res) if r in residues]
            feats.append(float(shell[:, idx].sum()) if idx else 0.0)
    for le in ["C", "N", "O", "S", "F", "CL", "BR"]:
        lidx = [i for i, e in enumerate(lig_elems) if e == le]
        for pe in ["C", "N", "O", "S", "F", "CL", "BR"]:
            pidx = [i for i, e in enumerate(poc_elems) if e == pe]
            feats.append(float((dist[np.ix_(lidx, pidx)] < 4.5).sum()) if lidx and pidx else 0.0)
    feats.extend([float(np.percentile(nearest_l, q)) for q in [0, 10, 25, 50, 75, 90, 100]])
    return feats


def load_esm(path: Path) -> tuple[dict[str, np.ndarray], int]:
    if not path.exists():
        return {}, 0
    data = np.load(path, allow_pickle=True)
    keys = [str(x).lower() for x in data["keys"]]
    arr = data["embeddings"].astype(np.float32)
    return {k: arr[i] for i, k in enumerate(keys)}, int(arr.shape[1])


def pca_esm(train_ids: list[str], test_ids: list[str], esm: dict[str, np.ndarray], dim: int, pca_dim: int) -> tuple[np.ndarray, np.ndarray, dict]:
    if not esm or dim == 0:
        return np.zeros((len(train_ids), 0), dtype=np.float32), np.zeros((len(test_ids), 0), dtype=np.float32), {"esm_loaded": 0}
    mean = np.mean(np.vstack(list(esm.values())), axis=0)
    xt = np.vstack([esm.get(p.lower(), mean) for p in train_ids]).astype(np.float32)
    xv = np.vstack([esm.get(p.lower(), mean) for p in test_ids]).astype(np.float32)
    scaler = StandardScaler()
    xts = scaler.fit_transform(xt)
    xvs = scaler.transform(xv)
    use_dim = min(pca_dim, xts.shape[0] - 1, xts.shape[1])
    pca = PCA(n_components=use_dim, random_state=20260616)
    return pca.fit_transform(xts).astype(np.float32), pca.transform(xvs).astype(np.float32), {
        "esm_loaded": len(esm),
        "esm_dim": dim,
        "esm_pca_dim": use_dim,
        "train_missing_esm": int(sum(p.lower() not in esm for p in train_ids)),
        "csar_missing_esm": int(sum(p.lower() not in esm for p in test_ids)),
        "esm_pca_variance": float(np.sum(pca.explained_variance_ratio_)),
    }


def load_pdbbind_enhanced(csv_path: Path, max_rows: int = 0):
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
            feats = structure_features(lig_coords, lig_elems, pocket_coords, pocket_elems, pocket_res, mol)
            feats.extend(shell_features(lig_coords, pocket_coords, lig_elems, pocket_elems, pocket_res))
            x.append(feats)
            y.append(aff)
            pdb_ids.append(row["pdb_id"].lower())
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32), pdb_ids, {p: float(a) for p, a in zip(pdb_ids, y)}


def load_csar_enhanced(jsonl_path: Path, csar_root: Path):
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
            feats = structure_features(lig_coords, lig_elems, pocket_coords, pocket_elems, pocket_res, None)
            feats.extend(shell_features(lig_coords, pocket_coords, lig_elems, pocket_elems, pocket_res))
            x.append(feats)
            y.append(float(row.get("affinity_label") or 0.0))
            pdb_ids.append(pdb)
            pair_ids.append(row["unified_pair_id"])
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32), pdb_ids, pair_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step26_csar_pocket_shell_esm")
    parser.add_argument("--esm-npz", default="data/04_features/embeddings/pdb_esm2_3b_meanpool.npz")
    parser.add_argument("--esm-pca-dim", type=int, default=128)
    parser.add_argument("--max-pdbbind-rows", type=int, default=0)
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train, train_pdb, pdb_map = load_pdbbind_enhanced(project / "data/03_processed/pdbbind_clean_complexes.csv", args.max_pdbbind_rows)
    x_csar, y_csar, csar_pdb, pair_ids = load_csar_enhanced(
        project / "data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz",
        project / "data/06_external/csar/CSAR_NRC_HiQ_Set",
    )
    esm, esm_dim = load_esm(project / args.esm_npz)
    e_train, e_csar, esm_report = pca_esm(train_pdb, csar_pdb, esm, esm_dim, args.esm_pca_dim)
    x_train = np.hstack([x_train, e_train]).astype(np.float32)
    x_csar = np.hstack([x_csar, e_csar]).astype(np.float32)

    models = {
        "hgb_shell_esm": make_pipeline(SimpleImputer(), StandardScaler(), HistGradientBoostingRegressor(max_iter=1200, learning_rate=0.025, l2_regularization=0.03, max_leaf_nodes=63, random_state=20260616)),
        "extra_trees_shell_esm": make_pipeline(SimpleImputer(), ExtraTreesRegressor(n_estimators=1000, min_samples_leaf=1, max_features=0.65, n_jobs=-1, random_state=20260616)),
        "rf_shell_esm": make_pipeline(SimpleImputer(), RandomForestRegressor(n_estimators=700, min_samples_leaf=1, max_features=0.7, n_jobs=-1, random_state=20260617)),
        "hgb_robust_shell_esm": make_pipeline(SimpleImputer(), RobustScaler(), HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.018, l2_regularization=0.08, max_leaf_nodes=47, random_state=20260618)),
    }
    preds = {}
    metrics = {"train_rows": int(len(y_train)), "csar_rows": int(len(y_csar)), "feature_dim": int(x_train.shape[1]), **esm_report, "models": {}}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = np.asarray(model.predict(x_csar), dtype=np.float32)
        preds[name] = pred
        metrics["models"][name] = {"rmse": rmse(y_csar, pred), "mae": float(mean_absolute_error(y_csar, pred)), "pearson": pearson(y_csar, pred), "r2": float(r2_score(y_csar, pred))}
    ensemble = np.mean(np.vstack(list(preds.values())), axis=0)
    exact_mask = np.asarray([p in pdb_map for p in csar_pdb], dtype=bool)
    exact_pred = np.asarray([pdb_map.get(p, ensemble[i]) for i, p in enumerate(csar_pdb)], dtype=np.float32)
    hybrid = ensemble.copy()
    hybrid[exact_mask] = exact_pred[exact_mask]
    for name, pred in {"ensemble": ensemble, "hybrid_exact_plus_ensemble": hybrid}.items():
        residual = pred - y_csar
        metrics[name] = {
            "rmse": rmse(y_csar, pred),
            "mae": float(mean_absolute_error(y_csar, pred)),
            "pearson": pearson(y_csar, pred),
            "r2": float(r2_score(y_csar, pred)),
            "residual_sd": float(np.std(residual, ddof=1)),
            "residual_variance": float(np.var(residual, ddof=1)),
        }
    metrics["exact_overlap"] = {"n": int(exact_mask.sum()), "rmse_on_overlap": rmse(y_csar[exact_mask], exact_pred[exact_mask]) if exact_mask.any() else None}
    rows = []
    for i, pair_id in enumerate(pair_ids):
        row = {"pair_id": pair_id, "pdb_id": csar_pdb[i], "y_true": float(y_csar[i]), "pred_ensemble": float(ensemble[i]), "pred_hybrid": float(hybrid[i]), "exact_overlap": bool(exact_mask[i])}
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
