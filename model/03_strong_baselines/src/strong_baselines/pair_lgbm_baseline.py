"""LightGBM pair-level baseline for fast DTI/DTA upper-bound checks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score

from .pair_tabular_baseline import build_stats, materialize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--output-dir", default="results/step14_pair_lgbm")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--csar", default="data/06_external/step7/csar_nrc_hiq_dta_test.jsonl.gz")
    parser.add_argument("--max-train-rows", type=int, default=0)
    args = parser.parse_args()
    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths = [project / p for p in args.train.split(",") if p]
    print(json.dumps({"event": "build_stats"}, ensure_ascii=False), flush=True)
    stats = build_stats(train_paths)
    print(json.dumps({"event": "materialize_train"}, ensure_ascii=False), flush=True)
    x_train, y_train_dti, y_train_aff = materialize(train_paths, stats, args.max_train_rows)
    print(json.dumps({"event": "materialize_valid"}, ensure_ascii=False), flush=True)
    x_valid, y_valid_dti, y_valid_aff = materialize([project / args.valid], stats)
    print(json.dumps({"event": "materialize_csar"}, ensure_ascii=False), flush=True)
    x_csar, _, y_csar_aff = materialize([project / args.csar], stats)

    metrics = {"train_rows": int(len(y_train_dti)), "valid_rows": int(len(y_valid_dti)), "csar_rows": int(len(y_csar_aff))}
    clf = lgb.LGBMClassifier(
        n_estimators=2500,
        learning_rate=0.025,
        num_leaves=96,
        max_depth=-1,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        objective="binary",
        n_jobs=-1,
        random_state=20260611,
    )
    print(json.dumps({"event": "fit_dti_lgbm"}, ensure_ascii=False), flush=True)
    clf.fit(
        x_train,
        y_train_dti,
        eval_set=[(x_valid, y_valid_dti)],
        eval_metric=["auc", "average_precision"],
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(150)],
    )
    p_valid = clf.predict_proba(x_valid)[:, 1]
    metrics["dti"] = {
        "auroc": float(roc_auc_score(y_valid_dti, p_valid)),
        "auprc": float(average_precision_score(y_valid_dti, p_valid)),
        "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
    }

    pos_train = y_train_aff > 0
    pos_valid = y_valid_aff > 0
    pos_csar = y_csar_aff > 0
    reg = lgb.LGBMRegressor(
        n_estimators=3000,
        learning_rate=0.02,
        num_leaves=96,
        subsample=0.85,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        objective="regression",
        n_jobs=-1,
        random_state=20260612,
    )
    print(json.dumps({"event": "fit_dta_lgbm"}, ensure_ascii=False), flush=True)
    reg.fit(
        x_train[pos_train],
        y_train_aff[pos_train],
        eval_set=[(x_valid[pos_valid], y_valid_aff[pos_valid])],
        eval_metric="rmse",
        callbacks=[lgb.log_evaluation(50), lgb.early_stopping(150)],
    )
    pv = reg.predict(x_valid[pos_valid])
    pc = reg.predict(x_csar[pos_csar])
    metrics["dta"] = {
        "valid_rmse_pos": float(math.sqrt(mean_squared_error(y_valid_aff[pos_valid], pv))),
        "valid_mae_pos": float(mean_absolute_error(y_valid_aff[pos_valid], pv)),
        "csar_rmse": float(math.sqrt(mean_squared_error(y_csar_aff[pos_csar], pc))),
        "csar_mae": float(mean_absolute_error(y_csar_aff[pos_csar], pc)),
        "best_iteration": int(reg.best_iteration_ or reg.n_estimators),
    }
    np.savez_compressed(out_dir / "predictions.npz", valid_dti=y_valid_dti, valid_dti_pred=p_valid, valid_aff=y_valid_aff[pos_valid], valid_aff_pred=pv, csar_aff=y_csar_aff[pos_csar], csar_aff_pred=pc)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
