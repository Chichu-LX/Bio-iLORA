"""Validated readers for trusted, locally generated embedding caches."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_embedding_npz(
    path: Path,
    id_key: str,
) -> tuple[dict[str, np.ndarray], int]:
    """Load an embedding cache and reject ambiguous or corrupt schemas.

    Some historical caches store the ID array with NumPy object dtype, hence
    ``allow_pickle=True`` remains necessary for trusted project-generated
    artifacts. Never use this reader for downloaded or otherwise untrusted NPZ
    files.
    """
    with np.load(path, allow_pickle=True) as data:
        if id_key not in data or "embeddings" not in data:
            raise KeyError(f"{path} must contain {id_key!r} and 'embeddings'")
        raw_ids = data[id_key]
        if raw_ids.ndim != 1 or not raw_ids.size:
            raise ValueError(f"{path}: expected nonempty one-dimensional {id_key}")
        ids = [str(value) for value in raw_ids.tolist()]
        if any(not key.strip() for key in ids):
            raise ValueError(f"{path}: blank {id_key}")
        embeddings = data["embeddings"].astype(np.float32, copy=False)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(ids) or not embeddings.shape[1]:
        raise ValueError(
            f"{path}: {id_key}/embeddings shape mismatch "
            f"({len(ids)} ids, shape={embeddings.shape})"
        )
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate {id_key} values are not allowed")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{path}: embeddings contain non-finite values")
    return (
        {entity_id: embeddings[index] for index, entity_id in enumerate(ids)},
        int(embeddings.shape[1]),
    )


def load_esm(path: Path) -> tuple[dict[str, np.ndarray], int]:
    return load_embedding_npz(path, "target_ids")
