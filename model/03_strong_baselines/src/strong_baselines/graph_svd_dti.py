"""Drug-target bipartite graph SVD scores for DTI.

This script fits sparse matrix factorization only on the training interaction
graph, then scores validation pairs by reconstructed drug-target affinity.
It is used as a leakage-aware diagnostic before adding graph scores into the
larger OOF LightGBM pipeline.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .dti_utils import metric_block, parse_csv, parse_int_csv, read_pair_rows, write_json


def value_for(y: int, aff: float, mode: str) -> float:
    if mode == "signed":
        return 1.0 if y else -1.0
    if mode == "binary":
        return 1.0 if y else 0.0
    if mode == "affinity_signed":
        return max(aff, 0.0) / 10.0 if y else -1.0
    if mode == "affinity_binary":
        return max(aff, 0.0) / 10.0 if y else 0.0
    raise ValueError(f"unknown value mode: {mode}")


def build_maps(rows):
    drugs = sorted({r[0] for r in rows})
    targets = sorted({r[1] for r in rows})
    return {d: i for i, d in enumerate(drugs)}, {t: i for i, t in enumerate(targets)}


def build_matrix(rows, drug_to_i, target_to_j, mode: str, source: str | None = None):
    row_idx, col_idx, vals = [], [], []
    for d, t, s, y, aff in rows:
        if source is not None and s != source:
            continue
        i = drug_to_i.get(d)
        j = target_to_j.get(t)
        if i is None or j is None:
            continue
        row_idx.append(i)
        col_idx.append(j)
        vals.append(value_for(y, aff, mode))
    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(row_idx), np.asarray(col_idx))),
        shape=(len(drug_to_i), len(target_to_j)),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    return mat


def fit_svd_scores(train_rows, valid_rows, drug_to_i, target_to_j, mode: str, rank: int, n_iter: int, source: str | None = None):
    mat = build_matrix(train_rows, drug_to_i, target_to_j, mode, source=source)
    max_rank = max(2, min(rank, mat.shape[1] - 1, mat.shape[0] - 1))
    svd = TruncatedSVD(n_components=max_rank, n_iter=n_iter, random_state=20260617)
    drug_emb = svd.fit_transform(mat).astype(np.float32)
    target_emb = svd.components_.T.astype(np.float32)
    preds = np.zeros(len(valid_rows), dtype=np.float32)
    known = np.zeros(len(valid_rows), dtype=np.bool_)
    for idx, (d, t, s, _y, _aff) in enumerate(valid_rows):
        if source is not None and s != source:
            continue
        i = drug_to_i.get(d)
        j = target_to_j.get(t)
        if i is None or j is None:
            continue
        preds[idx] = float(np.dot(drug_emb[i], target_emb[j]))
        known[idx] = True
    return preds, known, {
        "rank_requested": rank,
        "rank_used": int(max_rank),
        "mode": mode,
        "source": source or "global",
        "matrix_shape": [int(mat.shape[0]), int(mat.shape[1])],
        "matrix_nnz": int(mat.nnz),
        "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
        "valid_known_rows": int(known.sum()),
    }


def evaluate_by_source(valid_rows, y_valid, pred):
    out = {"overall": metric_block(y_valid, pred), "by_source": {}}
    by_source = defaultdict(list)
    for i, row in enumerate(valid_rows):
        by_source[row[2]].append(i)
    for source, idxs in sorted(by_source.items()):
        out["by_source"][source] = metric_block(y_valid[idxs], pred[idxs])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--output-dir", default="results/step39_graph_svd_dti")
    parser.add_argument("--modes", default="signed,binary,affinity_signed")
    parser.add_argument("--ranks", default="32,64")
    parser.add_argument("--n-iter", type=int, default=5)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-valid-rows", type=int, default=0)
    parser.add_argument("--source-specific", action="store_true")
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "read_rows"}), flush=True)
    train_rows = read_pair_rows(project / args.train, args.max_train_rows)
    valid_rows = read_pair_rows(project / args.valid, args.max_valid_rows)
    y_valid = np.asarray([r[3] for r in valid_rows], dtype=np.int8)
    sources = sorted({r[2] for r in train_rows} & {r[2] for r in valid_rows})
    drug_to_i, target_to_j = build_maps(train_rows)
    report = {
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "train_sources": Counter(r[2] for r in train_rows),
        "valid_sources": Counter(r[2] for r in valid_rows),
        "unique_train_drugs": len(drug_to_i),
        "unique_train_targets": len(target_to_j),
        "models": {},
    }
    best = None
    for mode in parse_csv(args.modes):
        for rank in parse_int_csv(args.ranks):
            name = f"global_{mode}_rank{rank}"
            print(json.dumps({"event": "fit_svd", "name": name}), flush=True)
            pred, known, meta = fit_svd_scores(train_rows, valid_rows, drug_to_i, target_to_j, mode, rank, args.n_iter)
            metrics = evaluate_by_source(valid_rows, y_valid, pred)
            metrics["meta"] = meta
            report["models"][name] = metrics
            np.savez_compressed(out_dir / f"predictions_{name}.npz", valid_dti=y_valid, valid_dti_pred=pred, known=known)
            if best is None or (metrics["overall"]["auroc"] or -1.0) > best["dti"]["auroc"]:
                best = {"name": name, "dti": {"auroc": metrics["overall"]["auroc"], "auprc": metrics["overall"]["auprc"]}}
                np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred, known=known)
            print(json.dumps({"event": "done", "name": name, **metrics["overall"]}), flush=True)
            if args.source_specific:
                routed = np.zeros(len(valid_rows), dtype=np.float32)
                routed_known = np.zeros(len(valid_rows), dtype=np.bool_)
                source_meta = []
                for source in sources:
                    print(json.dumps({"event": "fit_source_svd", "mode": mode, "rank": rank, "source": source}), flush=True)
                    src_pred, src_known, src_meta = fit_svd_scores(
                        train_rows, valid_rows, drug_to_i, target_to_j, mode, rank, args.n_iter, source=source
                    )
                    mask = np.asarray([r[2] == source for r in valid_rows], dtype=np.bool_)
                    routed[mask] = src_pred[mask]
                    routed_known[mask] = src_known[mask]
                    source_meta.append(src_meta)
                routed_name = f"source_routed_{mode}_rank{rank}"
                routed_metrics = evaluate_by_source(valid_rows, y_valid, routed)
                routed_metrics["meta"] = {"source_models": source_meta, "valid_known_rows": int(routed_known.sum())}
                report["models"][routed_name] = routed_metrics
                np.savez_compressed(
                    out_dir / f"predictions_{routed_name}.npz",
                    valid_dti=y_valid,
                    valid_dti_pred=routed,
                    known=routed_known,
                )
                if (routed_metrics["overall"]["auroc"] or -1.0) > best["dti"]["auroc"]:
                    best = {
                        "name": routed_name,
                        "dti": {
                            "auroc": routed_metrics["overall"]["auroc"],
                            "auprc": routed_metrics["overall"]["auprc"],
                        },
                    }
                    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=routed, known=routed_known)
                print(json.dumps({"event": "done", "name": routed_name, **routed_metrics["overall"]}), flush=True)
            write_json(out_dir / "metrics.json", {**report, "best": best})
    print(json.dumps({**report, "best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
