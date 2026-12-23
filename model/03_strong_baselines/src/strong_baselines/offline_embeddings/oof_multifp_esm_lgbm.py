"""Out-of-fold full-train DTI LGBM with multi-fingerprint, community, and ESM.

Unlike the naive full-train script, each training row is featurized from a
reference library that excludes its own fold. This keeps target-neighbor
features comparable between train and validation and avoids self-label leakage.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np

from strong_baselines.dti_utils import fold_for_pair, metric_block, write_json
from strong_baselines.offline_embeddings.target_feature_join import (
    append_target_features,
    targets_from_rows,
)
from strong_baselines.target_multifp_topk_calibrated_dti import (
    DESC_KEYS,
    build_refs,
    collect_rows,
    collect_valid,
    featurize,
    load_drug_records,
)
from strong_baselines.target_morgan_knn_dti import bits_to_int


def load_records_cached(project: Path, entity_jsonl: str, drug_ids: set[str], cache_path: Path | None):
    if cache_path and cache_path.exists():
        print(json.dumps({"event": "load_drug_records_cache", "path": str(cache_path)}), flush=True)
        with open(cache_path, "rb") as fh:
            obj = pickle.load(fh)
        records = obj.get("records", obj)
        missing = drug_ids - set(records)
        if not missing:
            return records
        print(json.dumps({"event": "cache_missing_drugs", "missing": len(missing)}), flush=True)
    records = load_drug_records(project / entity_jsonl, drug_ids)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"records": records}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_path)
        print(json.dumps({"event": "saved_drug_records_cache", "path": str(cache_path), "records": len(records)}), flush=True)
    return records


def load_drug_records_no_rdk(entity_jsonl: Path, drug_ids: set[str]):
    """Load Morgan/MACCS/descriptors without computing expensive RDKFingerprint."""
    out = {}
    with gzip.open(entity_jsonl, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("entity_type") != "drug" or obj.get("status") != "ok":
                continue
            entity_id = str(obj.get("entity_id", ""))
            if entity_id not in drug_ids:
                continue
            desc = obj.get("descriptors") or {}
            out[entity_id] = {
                "morgan": bits_to_int(desc.get("morgan_on_bits") or []),
                "maccs": bits_to_int(desc.get("maccs_on_bits") or []),
                "rdk": 0,
                "desc": np.asarray([float(desc.get(k) or 0.0) for k in DESC_KEYS], dtype=np.float32),
            }
            if len(out) >= len(drug_ids):
                break
            if i % 200000 == 0:
                print(json.dumps({"event": "scan_entity_jsonl_fast_no_rdk", "lines": i, "records": len(out)}, ensure_ascii=False), flush=True)
    return out


def load_records_no_rdk_cached(project: Path, entity_jsonl: str, drug_ids: set[str], cache_path: Path | None):
    if cache_path and cache_path.exists():
        print(json.dumps({"event": "load_drug_records_no_rdk_cache", "path": str(cache_path)}), flush=True)
        with open(cache_path, "rb") as fh:
            obj = pickle.load(fh)
        records = obj.get("records", obj)
        missing = drug_ids - set(records)
        if not missing:
            return records
        print(json.dumps({"event": "no_rdk_cache_missing_drugs", "missing": len(missing)}), flush=True)
    records = load_drug_records_no_rdk(project / entity_jsonl, drug_ids)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"records": records}, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_path)
        print(json.dumps({"event": "saved_drug_records_no_rdk_cache", "path": str(cache_path), "records": len(records)}), flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--entity-jsonl", default="data/03_processed/unified/enhanced_entity_summaries.jsonl.gz")
    parser.add_argument("--entity-db", default="data/03_processed/unified/entity_cache.sqlite")
    parser.add_argument("--esm-npz", default="data/04_features/embeddings/target_esm2_3b_meanpool.npz")
    parser.add_argument("--output-dir", default="results/step19_oof_multifp_community_esm")
    parser.add_argument("--record-cache", default="data/04_features/cache/drug_records_multifp.pkl")
    parser.add_argument("--fast-no-rdk", action="store_true")
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-valid-rows", type=int, default=0)
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--esm-pca-dim", type=int, default=96)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--config-set", choices=["standard", "extra"], default="standard")
    parser.add_argument(
        "--model-name",
        default="",
        help="Fixed model configuration. Defaults to the first config in --config-set.",
    )
    parser.add_argument(
        "--sweep-models",
        action="store_true",
        help=(
            "Run every configuration and select on --valid. This is tuning-only "
            "and must not be reported as untouched held-out performance."
        ),
    )
    parser.add_argument("--save-feature-dir", default="", help="Optional directory for cached OOF train/valid matrices.")
    parser.add_argument("--load-feature-dir", default="", help="Load cached OOF train/valid matrices and skip feature construction.")
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = project / args.record_cache if args.record_cache else None

    if args.load_feature_dir:
        feature_dir = project / args.load_feature_dir
        print(json.dumps({"event": "load_cached_features", "dir": str(feature_dir)}), flush=True)
        train_npz = np.load(feature_dir / "train_features.npz")
        valid_npz = np.load(feature_dir / "valid_features.npz")
        x_train = train_npz["x"].astype(np.float32)
        y_train = train_npz["y"].astype(np.int8)
        x_valid = valid_npz["x"].astype(np.float32)
        y_valid = valid_npz["y"].astype(np.int8)
        meta_path = feature_dir / "feature_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        train_rows_count = int(meta.get("train_rows", len(y_train)))
        valid_rows_count = int(meta.get("valid_rows", len(y_valid)))
        ordered_train_rows_count = int(meta.get("ordered_train_rows", len(y_train)))
        drug_records_loaded = int(meta.get("drug_records_loaded", 0))
        fold_report = meta.get("fold_report", [])
        feat_report = meta.get("target_feature_report", {})
    else:
        print(json.dumps({"event": "collect_rows"}), flush=True)
        train_rows, train_drugs = collect_rows(project / args.train, args.max_train_rows)
        valid_rows, valid_drugs = collect_valid(project / args.valid)
        if args.max_valid_rows:
            valid_rows = valid_rows[: args.max_valid_rows]
            valid_drugs = {r[0] for r in valid_rows}
        print(json.dumps({"event": "load_drug_records", "drug_ids": len(train_drugs | valid_drugs)}), flush=True)
        if args.fast_no_rdk:
            records = load_records_no_rdk_cached(project, args.entity_jsonl, train_drugs | valid_drugs, cache_path)
        else:
            records = load_records_cached(project, args.entity_jsonl, train_drugs | valid_drugs, cache_path)

        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        row_parts: list[list] = []
        fold_report = []
        for fold in range(args.folds):
            fold_rows = [r for r in train_rows if fold_for_pair(str(r[0]), str(r[1]), args.folds) == fold]
            ref_rows = [r for r in train_rows if fold_for_pair(str(r[0]), str(r[1]), args.folds) != fold]
            print(json.dumps({"event": "build_oof_refs", "fold": fold, "fold_rows": len(fold_rows), "ref_rows": len(ref_rows)}), flush=True)
            refs, stats, prior0 = build_refs(ref_rows, records, args.max_per_class)
            print(json.dumps({"event": "featurize_oof_fold", "fold": fold}), flush=True)
            x_fold, y_fold = featurize(fold_rows, refs, stats, records, prior0)
            x_parts.append(x_fold)
            y_parts.append(y_fold)
            row_parts.append(fold_rows)
            fold_report.append({"fold": fold, "fold_rows": len(fold_rows), "ref_rows": len(ref_rows), "targets": len(refs)})

        train_rows_ordered = [r for part in row_parts for r in part]
        x_train = np.vstack(x_parts).astype(np.float32)
        y_train = np.concatenate(y_parts).astype(np.int8)

        print(json.dumps({"event": "build_valid_refs", "train_rows": len(train_rows), "valid_rows": len(valid_rows)}), flush=True)
        refs, stats, prior0 = build_refs(train_rows, records, args.max_per_class)
        print(json.dumps({"event": "featurize_valid"}), flush=True)
        x_valid, y_valid = featurize(valid_rows, refs, stats, records, prior0)

        print(json.dumps({"event": "append_target_features"}), flush=True)
        x_train, x_valid, feat_report = append_target_features(
            project,
            x_train,
            x_valid,
            targets_from_rows(train_rows_ordered),
            targets_from_rows(valid_rows),
            args.entity_db,
            args.esm_npz,
            args.esm_pca_dim,
        )
        train_rows_count = len(train_rows)
        valid_rows_count = len(valid_rows)
        ordered_train_rows_count = len(train_rows_ordered)
        drug_records_loaded = len(records)
        if args.save_feature_dir:
            feature_dir = project / args.save_feature_dir
            feature_dir.mkdir(parents=True, exist_ok=True)
            print(json.dumps({"event": "save_cached_features", "dir": str(feature_dir)}), flush=True)
            np.savez(feature_dir / "train_features.npz", x=x_train, y=y_train)
            np.savez(feature_dir / "valid_features.npz", x=x_valid, y=y_valid)
            meta = {
                "train_rows": train_rows_count,
                "valid_rows": valid_rows_count,
                "ordered_train_rows": ordered_train_rows_count,
                "drug_records_loaded": drug_records_loaded,
                "max_per_class": args.max_per_class,
                "folds": args.folds,
                "fast_no_rdk": bool(args.fast_no_rdk),
                "fold_report": fold_report,
                "feature_shape_train": list(x_train.shape),
                "feature_shape_valid": list(x_valid.shape),
                "target_feature_report": feat_report,
            }
            (feature_dir / "feature_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.config_set == "extra":
        available_configs = [
            {"name": "oof_extra_rfbag1600", "n_estimators": 1600, "learning_rate": 0.014, "num_leaves": 159, "reg_lambda": 7.0, "min_child_samples": 55, "subsample": 0.80, "subsample_freq": 1, "colsample_bytree": 0.78},
            {"name": "oof_extra_deep1300", "n_estimators": 1300, "learning_rate": 0.018, "num_leaves": 223, "reg_lambda": 6.0, "min_child_samples": 45, "subsample": 0.86, "subsample_freq": 1, "colsample_bytree": 0.82},
            {"name": "oof_extra_smooth2200", "n_estimators": 2200, "learning_rate": 0.009, "num_leaves": 127, "reg_lambda": 10.0, "min_child_samples": 80, "subsample": 0.92, "subsample_freq": 1, "colsample_bytree": 0.86},
        ]
    else:
        available_configs = [
            {"name": "oof_rfbag1000", "n_estimators": 1000, "learning_rate": 0.02, "num_leaves": 127, "reg_lambda": 6.0, "min_child_samples": 70, "subsample": 0.82, "subsample_freq": 1, "colsample_bytree": 0.82},
            {"name": "oof_smooth1400", "n_estimators": 1400, "learning_rate": 0.014, "num_leaves": 95, "reg_lambda": 8.0, "min_child_samples": 90, "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.9},
        ]
    if args.sweep_models:
        configs = available_configs
        model_selection = "validation_sweep_tuning_only"
    else:
        selected_name = args.model_name or available_configs[0]["name"]
        configs = [cfg for cfg in available_configs if cfg["name"] == selected_name]
        if not configs:
            available_names = ", ".join(cfg["name"] for cfg in available_configs)
            raise ValueError(
                f"unknown --model-name {selected_name!r} for {args.config_set}; "
                f"choose one of: {available_names}"
            )
        model_selection = "fixed_single_model"
    report = {
        "train_rows": train_rows_count,
        "valid_rows": valid_rows_count,
        "ordered_train_rows": ordered_train_rows_count,
        "drug_records_loaded": drug_records_loaded,
        "max_per_class": args.max_per_class,
        "folds": args.folds,
        "fast_no_rdk": bool(args.fast_no_rdk),
        "config_set": args.config_set,
        "model_selection": model_selection,
        "validation_model_selection": bool(args.sweep_models),
        "selected_model_name": None if args.sweep_models else configs[0]["name"],
        "fold_report": fold_report,
        "feature_shape_train": list(x_train.shape),
        "feature_shape_valid": list(x_valid.shape),
        **feat_report,
        "models": {},
    }
    best = None
    for cfg0 in configs:
        cfg = dict(cfg0)
        name = cfg.pop("name")
        clf = lgb.LGBMClassifier(**cfg, objective="binary", n_jobs=args.n_jobs, random_state=20260616)
        print(json.dumps({"event": "fit", "name": name, **cfg}), flush=True)
        clf.fit(x_train, y_train, eval_set=[(x_train, y_train)], eval_metric=["auc", "average_precision"], callbacks=[lgb.log_evaluation(100)])
        pred = clf.predict_proba(x_valid)[:, 1]
        dti_metrics = metric_block(y_valid, pred)
        report["models"][name] = {"params": cfg, "dti": dti_metrics}
        np.savez_compressed(out_dir / f"predictions_{name}.npz", valid_dti=y_valid, valid_dti_pred=pred)
        if (
            best is None
            or (
                dti_metrics["auroc"] is not None
                and (
                    best["dti"]["auroc"] is None
                    or dti_metrics["auroc"] > best["dti"]["auroc"]
                )
            )
        ):
            best = {"name": name, "dti": dti_metrics}
            np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid, valid_dti_pred=pred)
        write_json(out_dir / "metrics.json", {**report, "best": best})
        print(json.dumps({"event": "done", "name": name, **dti_metrics}), flush=True)
    print(json.dumps({**report, "best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
