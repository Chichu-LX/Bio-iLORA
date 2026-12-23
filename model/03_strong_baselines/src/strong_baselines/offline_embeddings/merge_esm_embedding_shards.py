"""Merge ESM embedding shard npz files into one target embedding file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .embedding_io import load_esm
else:
    from embedding_io import load_esm


def merge_shards(paths: list[Path]) -> tuple[list[str], np.ndarray]:
    by_id: dict[str, np.ndarray] = {}
    dimension = None
    for path in paths:
        vectors, width = load_esm(path)
        if dimension is not None and width != dimension:
            raise ValueError(f"{path}: expected dimension {dimension}, got {width}")
        dimension = width
        for key, value in vectors.items():
            if key in by_id:
                raise ValueError(f"{path}: duplicate target ID across shards: {key!r}")
            if np.max(np.abs(value)) > np.finfo(np.float16).max:
                raise ValueError(f"{path}: target {key!r} exceeds float16 range")
            by_id[key] = value.astype(np.float16)
    if not by_id:
        raise ValueError("no embeddings to merge")
    ids = sorted(by_id)
    return ids, np.stack([by_id[key] for key in ids])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--input-glob", default="data/04_features/embeddings/target_esm2_3b_meanpool.shard*.npz")
    parser.add_argument("--output-npz", default="data/04_features/embeddings/target_esm2_3b_meanpool.npz")
    args = parser.parse_args()

    project = Path(args.project_dir)
    paths = sorted(project.glob(args.input_glob))
    if not paths:
        raise FileNotFoundError(f"no shard files matched {project / args.input_glob}")

    out = project / args.output_npz
    if any(path.resolve() == out.resolve() for path in paths):
        parser.error("output NPZ must not be an input shard")
    target_ids, embeddings = merge_shards(paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, target_ids=np.asarray(target_ids, dtype=str), embeddings=embeddings)
    report = {
        "input_shards": [str(p) for p in paths],
        "output_npz": str(out),
        "merged_targets": len(target_ids),
        "embedding_dim": int(embeddings.shape[1]) if len(embeddings) else 0,
    }
    out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
