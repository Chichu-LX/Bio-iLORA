"""Source-specific OOF SVD + LightGBM patch model for matrix-style DTI sources."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .dti_utils import fold_for_pair, metric_block, parse_csv, parse_int_csv, quantile_patch_source, read_pair_rows, write_json


def value_for(y: int, aff: float, mode: str) -> float:
    if mode == "signed":
        return 1.0 if y else -1.0
    if mode == "affinity_signed":
        if not math.isfinite(aff):
            raise ValueError(f"non-finite affinity encountered: {aff}")
        return max(aff, 0.0) / 10.0 if y else -1.0
    raise ValueError(f"unknown value mode: {mode}")


def maps_from(rows):
    drugs = sorted({r[0] for r in rows})
    targets = sorted({r[1] for r in rows})
    return {d: i for i, d in enumerate(drugs)}, {t: i for i, t in enumerate(targets)}


def matrix_from(rows, drug_to_i, target_to_j, mode: str):
    rr, cc, vv = [], [], []
    for d, t, _s, y, aff in rows:
        i = drug_to_i.get(d)
        j = target_to_j.get(t)
        if i is None or j is None:
            continue
        rr.append(i)
        cc.append(j)
        vv.append(value_for(y, aff, mode))
    mat = sparse.csr_matrix(
        (np.asarray(vv, dtype=np.float32), (np.asarray(rr), np.asarray(cc))),
        shape=(len(drug_to_i), len(target_to_j)),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    return mat


def svd_score_features(ref_rows, score_rows, modes, ranks, n_iter: int):
    drug_to_i, target_to_j = maps_from(ref_rows)
    cols = []
    meta = []
    for mode in modes:
        mat = matrix_from(ref_rows, drug_to_i, target_to_j, mode)
        if min(mat.shape) < 2:
            raise ValueError(
                "SVD reference matrix needs at least two drugs and two targets; "
                f"got shape={mat.shape}"
            )
        if mat.nnz == 0:
            raise ValueError("SVD reference matrix has no observed interactions")
        for rank in ranks:
            rank_used = max(1, min(rank, mat.shape[0] - 1, mat.shape[1] - 1))
            svd = TruncatedSVD(n_components=rank_used, n_iter=n_iter, random_state=20260617 + rank)
            drug_emb = svd.fit_transform(mat).astype(np.float32)
            target_emb = svd.components_.T.astype(np.float32)
            pred = np.zeros(len(score_rows), dtype=np.float32)
            known = np.zeros(len(score_rows), dtype=np.float32)
            for i, (d, t, _s, _y, _aff) in enumerate(score_rows):
                di = drug_to_i.get(d)
                tj = target_to_j.get(t)
                if di is None or tj is None:
                    continue
                pred[i] = float(np.dot(drug_emb[di], target_emb[tj]))
                known[i] = 1.0
            cols.extend([pred, known])
            meta.append(
                {
                    "mode": mode,
                    "rank_requested": rank,
                    "rank_used": int(rank_used),
                    "matrix_shape": [int(mat.shape[0]), int(mat.shape[1])],
                    "matrix_nnz": int(mat.nnz),
                    "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum()),
                    "known_rows": int(known.sum()),
                }
            )
    return np.vstack(cols).T.astype(np.float32), meta


def build_stats(rows):
    drug = defaultdict(Counter)
    target = defaultdict(Counter)
    total = Counter()
    for d, t, _s, y, _aff in rows:
        drug[d][y] += 1
        target[t][y] += 1
        total[y] += 1
    prior = total[1] / max(total[0] + total[1], 1)
    return drug, target, prior


def stat_matrix(ref_rows, score_rows):
    drug, target, prior = build_stats(ref_rows)
    out = []
    for d, t, _s, _y, _aff in score_rows:
        dc = drug.get(d, Counter())
        tc = target.get(t, Counter())
        dn = dc[0] + dc[1]
        tn = tc[0] + tc[1]
        dpos = dc[1] / dn if dn else prior
        tpos = tc[1] / tn if tn else prior
        out.append(
            [
                dpos,
                tpos,
                dpos - tpos,
                0.5 * (dpos + tpos),
                math.log1p(dn),
                math.log1p(tn),
                float(dn > 0),
                float(tn > 0),
                prior,
            ]
        )
    return np.asarray(out, dtype=np.float32)


def id_maps(rows):
    drugs = {d: i + 1 for i, d in enumerate(sorted({r[0] for r in rows}))}
    targets = {t: i + 1 for i, t in enumerate(sorted({r[1] for r in rows}))}
    return drugs, targets


def id_matrix(rows, drug_to_cat, target_to_cat):
    return np.asarray([[drug_to_cat.get(r[0], 0), target_to_cat.get(r[1], 0)] for r in rows], dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--source", default="kiba")
    parser.add_argument("--output-dir", default="results/step44_source_oof_svd_lgbm")
    parser.add_argument("--base-pred", default="results/step31_oof_rdk_esm_pca256/predictions.npz")
    parser.add_argument("--modes", default="signed,affinity_signed")
    parser.add_argument("--ranks", default="16,24,32,48")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=7)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--include-id-cats", action="store_true")
    parser.add_argument(
        "--model-name",
        default="",
        help=(
            "Fixed source model. Defaults to cat_regular2000 for KIBA, "
            "cat_deep1500 for Davis, and compact otherwise."
        ),
    )
    parser.add_argument(
        "--blend-weight",
        type=float,
        default=1.0,
        help="Fixed source patch weight in [0, 1].",
    )
    parser.add_argument(
        "--research-sweep",
        action="store_true",
        help=(
            "Sweep model configurations and blend weights on --valid. Results "
            "are tuning-only, not untouched held-out estimates."
        ),
    )
    args = parser.parse_args()
    if not 0.0 <= args.blend_weight <= 1.0:
        raise ValueError(f"--blend-weight must be in [0, 1], got {args.blend_weight}")

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = parse_csv(args.modes)
    ranks = parse_int_csv(args.ranks)
    if not modes:
        raise ValueError("--modes must contain at least one mode")
    if not ranks or any(rank < 1 for rank in ranks):
        raise ValueError("--ranks must contain positive integers")
    if args.folds < 2:
        raise ValueError(f"--folds must be at least 2, got {args.folds}")
    train_all = read_pair_rows(project / args.train)
    valid_all = read_pair_rows(project / args.valid)
    train_rows = [r for r in train_all if r[2] == args.source]
    valid_rows = [r for r in valid_all if r[2] == args.source]
    if not train_rows:
        raise ValueError(f"no training rows found for source {args.source!r}")
    if not valid_rows:
        raise ValueError(f"no validation rows found for source {args.source!r}")
    y_valid_source = np.asarray([r[3] for r in valid_rows], dtype=np.int8)
    drug_to_cat, target_to_cat = id_maps(train_rows)

    x_parts = []
    y_parts = []
    fold_meta = []
    for fold in range(args.folds):
        fold_rows = [r for r in train_rows if fold_for_pair(r[0], r[1], args.folds) == fold]
        ref_rows = [r for r in train_rows if fold_for_pair(r[0], r[1], args.folds) != fold]
        if not fold_rows:
            raise ValueError(
                f"fold {fold} is empty for source {args.source!r}; reduce --folds"
            )
        print(json.dumps({"event": "fold", "fold": fold, "fold_rows": len(fold_rows), "ref_rows": len(ref_rows)}), flush=True)
        x_svd, meta = svd_score_features(ref_rows, fold_rows, modes, ranks, args.n_iter)
        x_stat = stat_matrix(ref_rows, fold_rows)
        if args.include_id_cats:
            x_id = id_matrix(fold_rows, drug_to_cat, target_to_cat)
            x_parts.append(np.hstack([x_id, x_svd, x_stat]).astype(np.float32))
        else:
            x_parts.append(np.hstack([x_svd, x_stat]).astype(np.float32))
        y_parts.append(np.asarray([r[3] for r in fold_rows], dtype=np.int8))
        fold_meta.append({"fold": fold, "svd": meta})
    x_train = np.vstack(x_parts).astype(np.float32)
    y_oof = np.concatenate(y_parts).astype(np.int8)
    if len(np.unique(y_oof)) < 2:
        raise ValueError(
            f"source {args.source!r} OOF training labels contain only one class"
        )
    print(json.dumps({"event": "valid_features", "valid_rows": len(valid_rows)}), flush=True)
    x_valid_svd, valid_meta = svd_score_features(train_rows, valid_rows, modes, ranks, args.n_iter)
    if args.include_id_cats:
        x_valid = np.hstack([id_matrix(valid_rows, drug_to_cat, target_to_cat), x_valid_svd, stat_matrix(train_rows, valid_rows)]).astype(np.float32)
        categorical_feature = [0, 1]
    else:
        x_valid = np.hstack([x_valid_svd, stat_matrix(train_rows, valid_rows)]).astype(np.float32)
        categorical_feature = "auto"

    available_configs = [
        {"name": "compact", "n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 30, "reg_lambda": 4.0, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.9},
        {"name": "smooth", "n_estimators": 1000, "learning_rate": 0.018, "num_leaves": 47, "min_child_samples": 45, "reg_lambda": 8.0, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.86},
        {"name": "deep", "n_estimators": 900, "learning_rate": 0.02, "num_leaves": 79, "min_child_samples": 25, "reg_lambda": 6.0, "subsample": 0.85, "subsample_freq": 1, "colsample_bytree": 0.82},
        {"name": "cat_deep1500", "n_estimators": 1500, "learning_rate": 0.012, "num_leaves": 127, "min_child_samples": 12, "reg_lambda": 3.0, "subsample": 0.88, "subsample_freq": 1, "colsample_bytree": 0.9, "cat_smooth": 10.0, "cat_l2": 2.0, "max_cat_threshold": 64},
        {"name": "cat_wide1200", "n_estimators": 1200, "learning_rate": 0.016, "num_leaves": 191, "min_child_samples": 18, "reg_lambda": 4.0, "subsample": 0.86, "subsample_freq": 1, "colsample_bytree": 0.86, "cat_smooth": 20.0, "cat_l2": 4.0, "max_cat_threshold": 96},
        {"name": "cat_regular2000", "n_estimators": 2000, "learning_rate": 0.008, "num_leaves": 63, "min_child_samples": 40, "reg_lambda": 10.0, "subsample": 0.92, "subsample_freq": 1, "colsample_bytree": 0.92, "cat_smooth": 30.0, "cat_l2": 8.0, "max_cat_threshold": 64},
    ]
    if args.research_sweep:
        configs = available_configs
        model_selection = "validation_sweep_tuning_only"
    else:
        default_model = {
            "kiba": "cat_regular2000",
            "davis": "cat_deep1500",
        }.get(args.source.lower(), "compact")
        selected_name = args.model_name or default_model
        configs = [cfg for cfg in available_configs if cfg["name"] == selected_name]
        if not configs:
            available_names = ", ".join(cfg["name"] for cfg in available_configs)
            raise ValueError(
                f"unknown --model-name {selected_name!r}; choose one of: "
                f"{available_names}"
            )
        model_selection = "fixed_single_model"
    report = {
        "source": args.source,
        "train_rows": len(train_rows),
        "valid_source_rows": len(valid_rows),
        "feature_shape_train": list(x_train.shape),
        "feature_shape_valid": list(x_valid.shape),
        "fold_meta": fold_meta,
        "valid_svd_meta": valid_meta,
        "model_selection": model_selection,
        "validation_model_selection": bool(args.research_sweep),
        "selected_model_name": None if args.research_sweep else configs[0]["name"],
        "blend_selection": (
            "validation_sweep_tuning_only"
            if args.research_sweep
            else "fixed_predeclared_weight"
        ),
        "models": {},
    }
    best = None
    for cfg0 in configs:
        cfg = dict(cfg0)
        name = cfg.pop("name")
        clf = lgb.LGBMClassifier(**cfg, objective="binary", n_jobs=args.n_jobs, random_state=20260617)
        print(json.dumps({"event": "fit", "name": name}), flush=True)
        clf.fit(
            x_train,
            y_oof,
            eval_set=[(x_train, y_oof)],
            eval_metric=["auc", "average_precision"],
            categorical_feature=categorical_feature,
            callbacks=[lgb.log_evaluation(100)],
        )
        pred_source = clf.predict_proba(x_valid)[:, 1].astype(np.float32)
        metrics = metric_block(y_valid_source, pred_source)
        report["models"][name] = {"params": cfg, "source_metrics": metrics}
        np.savez_compressed(out_dir / f"source_predictions_{name}.npz", source_y=y_valid_source, source_pred=pred_source)
        if (
            best is None
            or (
                metrics["auroc"] is not None
                and (
                    best["source_metrics"]["auroc"] is None
                    or metrics["auroc"] > best["source_metrics"]["auroc"]
                )
            )
        ):
            best = {"name": name, "source_metrics": metrics, "source_pred": pred_source}
    base = np.load(project / args.base_pred)
    y_all = base["valid_dti"].astype(np.int8)
    base_pred = base["valid_dti_pred"].astype(np.float64)
    if len(y_all) != len(valid_all) or len(base_pred) != len(valid_all):
        raise RuntimeError(
            "base predictions and validation metadata must have identical row counts: "
            f"labels={len(y_all)}, predictions={len(base_pred)}, rows={len(valid_all)}"
        )
    expected_y = np.asarray([row[3] for row in valid_all], dtype=np.int8)
    if not np.array_equal(y_all, expected_y):
        raise RuntimeError("base prediction labels do not align with --valid row order")
    sources = np.asarray([r[2] for r in valid_all], dtype=object)
    mask = sources == args.source
    alt_full = np.zeros_like(base_pred)
    alt_full[mask] = best["source_pred"]

    patch_report = {}
    best_patch = None
    blend_weights = (
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
        if args.research_sweep
        else [args.blend_weight]
    )
    for blend in blend_weights:
        patched = quantile_patch_source(base_pred, sources, args.source, alt_full[mask], blend)
        metrics = metric_block(y_all, patched)
        patch_report[str(blend)] = metrics
        if (
            best_patch is None
            or (
                metrics["auroc"] is not None
                and (
                    best_patch["metrics"]["auroc"] is None
                    or metrics["auroc"] > best_patch["metrics"]["auroc"]
                )
            )
        ):
            best_patch = {"blend": blend, "metrics": metrics, "pred": patched}
    report["best_source_model"] = {k: v for k, v in best.items() if k != "source_pred"}
    report["patches"] = patch_report
    report["best_patch"] = {"blend": best_patch["blend"], **best_patch["metrics"]}
    np.savez_compressed(
        out_dir / "predictions_best_patch.npz",
        valid_dti=y_all,
        valid_dti_pred=best_patch["pred"],
        valid_source=sources,
    )
    write_json(out_dir / "metrics.json", report)
    print(json.dumps(report["best_patch"], indent=2), flush=True)


if __name__ == "__main__":
    main()
