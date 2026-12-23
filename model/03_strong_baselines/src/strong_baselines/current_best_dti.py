"""Combine the current best DTI base model with source-specific patches.

The default arguments reproduce the step48 internal result when the upstream
prediction files already exist:

base step31 + KIBA step46 + DAVIS step47.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dti_utils import metrics_by_source, quantile_patch_source, read_pair_rows, write_json


DEFAULT_PATCHES = [
    "kiba:results/step46_kiba_oof_svd_lgbm_idcats_extra/source_predictions_cat_regular2000.npz:1.0",
    "davis:results/step47_davis_oof_svd_lgbm_idcats_extra/source_predictions_cat_deep1500.npz:1.0",
]


def parse_patch_spec(spec: str):
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"Patch spec must be source:path:blend, got {spec!r}")
    source, path, blend = parts
    blend_value = float(blend)
    if not 0 <= blend_value <= 1:
        raise ValueError(f"patch blend must be in [0, 1], got {blend_value}")
    return source, path, blend_value


def load_and_validate_split(
    project: Path,
    valid_path: str,
    base_npz,
) -> np.ndarray:
    valid_rows = read_pair_rows(project / valid_path)
    expected_y = np.asarray([r[3] for r in valid_rows], dtype=np.int8)
    expected_sources = np.asarray([r[2] for r in valid_rows], dtype=object)
    actual_y = np.asarray(base_npz["valid_dti"], dtype=np.int8)
    if not np.array_equal(actual_y, expected_y):
        raise RuntimeError(
            "base prediction labels do not align with --valid row order"
        )
    if "valid_source" in base_npz.files:
        actual_sources = np.asarray(base_npz["valid_source"], dtype=object)
        if not np.array_equal(actual_sources, expected_sources):
            raise RuntimeError(
                "base prediction sources do not align with --valid row order"
            )
    return expected_sources


def load_source_scores(path: Path, key: str, expected: np.ndarray) -> np.ndarray:
    with np.load(path) as data:
        if key not in data.files:
            raise KeyError(f"{path} does not contain {key!r}, available keys: {data.files}")
        if "source_y" in data.files and not np.array_equal(data["source_y"], expected):
            raise ValueError(f"{path}: patch labels do not match validation order")
        scores = np.asarray(data[key], dtype=np.float64)
        if scores.shape != expected.shape or not np.isfinite(scores).all():
            raise ValueError(f"{path}: invalid score shape or non-finite patch scores")
        return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--base-pred", default="results/step31_oof_rdk_esm_pca256/predictions.npz")
    parser.add_argument("--output-dir", default="results/current_best_dti")
    parser.add_argument("--patch", action="append", default=[], help="source:path:blend; can be repeated.")
    parser.add_argument("--source-pred-key", default="source_pred")
    args = parser.parse_args()

    project = Path(args.project_dir)
    out_dir = project / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_specs = args.patch or DEFAULT_PATCHES

    with np.load(project / args.base_pred) as base_npz:
        y = np.asarray(base_npz["valid_dti"], dtype=np.int8)
        pred = np.asarray(base_npz["valid_dti_pred"], dtype=np.float64)
        sources = load_and_validate_split(project, args.valid, base_npz)
    if len(y) != len(pred) or len(y) != len(sources):
        raise RuntimeError(
            "base labels, predictions, and validation sources must have "
            f"identical lengths: {len(y)}, {len(pred)}, {len(sources)}"
        )
    if not np.isfinite(pred).all():
        raise ValueError("base predictions contain non-finite values")
    report = {
        "base_pred": args.base_pred,
        "base_metrics": metrics_by_source(y, pred, sources),
        "patches": [],
    }

    patched = pred.copy()
    for spec in patch_specs:
        source, patch_path, blend = parse_patch_spec(spec)
        if not np.any(sources == source):
            raise ValueError(f"unknown patch source {source!r}")
        scores = load_source_scores(project / patch_path, args.source_pred_key, y[sources == source])
        before = metrics_by_source(y, patched, sources)["by_source"].get(source)
        patched = quantile_patch_source(patched, sources, source, scores, blend)
        after_all = metrics_by_source(y, patched, sources)
        report["patches"].append(
            {
                "source": source,
                "path": patch_path,
                "blend": blend,
                "source_before": before,
                "source_after": after_all["by_source"].get(source),
                "overall_after": after_all["overall"],
            }
        )

    final_metrics = metrics_by_source(y, patched, sources)
    report["final"] = final_metrics
    np.savez_compressed(out_dir / "predictions_best.npz", valid_dti=y, valid_dti_pred=patched, valid_source=sources.astype(str))
    write_json(out_dir / "metrics.json", report)
    print(json.dumps({"output_dir": str(out_dir), **final_metrics["overall"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
