"""Merge ESM embedding shard npz files into one target embedding file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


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

    by_id: dict[str, np.ndarray] = {}
    for path in paths:
        data = np.load(path, allow_pickle=True)
        ids = [str(x) for x in data["target_ids"].tolist()]
        emb = data["embeddings"]
        for i, tid in enumerate(ids):
            by_id[tid] = emb[i].astype(np.float16)

    target_ids = sorted(by_id)
    embeddings = np.vstack([by_id[tid] for tid in target_ids]).astype(np.float16)
    out = project / args.output_npz
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, target_ids=np.asarray(target_ids, dtype=object), embeddings=embeddings)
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
