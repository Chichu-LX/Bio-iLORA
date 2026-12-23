"""Leakage-safe PCA utilities for frozen entity embeddings."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _validated_vector(
    entity_id: str,
    embeddings: Mapping[str, np.ndarray],
    embedding_dim: int,
) -> np.ndarray | None:
    vector = embeddings.get(entity_id)
    if vector is None:
        return None
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (embedding_dim,):
        raise ValueError(
            f"embedding {entity_id!r} has shape {array.shape}; "
            f"expected ({embedding_dim},)"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"embedding {entity_id!r} contains non-finite values")
    return array


def project_embeddings_train_only(
    train_ids: Sequence[str],
    valid_ids: Sequence[str],
    embeddings: Mapping[str, np.ndarray],
    embedding_dim: int,
    requested_dim: int,
    *,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float | str]]:
    """Fit scaling/PCA on unique training entities and transform both splits.

    Validation IDs never influence the fitted scaler or PCA basis. Missing
    embeddings are represented by an all-zero vector in projected space rather
    than transforming a raw zero through a non-zero training mean.
    """
    if embedding_dim < 1:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
    if requested_dim < 1:
        raise ValueError(f"requested_dim must be positive, got {requested_dim}")
    if not train_ids:
        raise ValueError("cannot fit embedding PCA without training rows")

    fit_ids = sorted(
        {
            str(entity_id)
            for entity_id in train_ids
            if _validated_vector(str(entity_id), embeddings, embedding_dim) is not None
        }
    )
    if len(fit_ids) < 2:
        raise ValueError(
            "embedding PCA requires at least two unique training entities with "
            f"available embeddings; found {len(fit_ids)}"
        )

    fit_matrix = np.vstack(
        [_validated_vector(entity_id, embeddings, embedding_dim) for entity_id in fit_ids]
    ).astype(np.float32)
    if not np.any(np.var(fit_matrix, axis=0) > 0):
        raise ValueError("embedding PCA cannot fit constant training embeddings")
    scaler = StandardScaler()
    fit_scaled = scaler.fit_transform(fit_matrix)
    pca_dim = min(requested_dim, len(fit_ids) - 1, embedding_dim)
    pca = PCA(n_components=pca_dim, random_state=random_state)
    pca.fit(fit_scaled)

    def transform(ids: Sequence[str]) -> tuple[np.ndarray, int]:
        projected = np.zeros((len(ids), pca_dim), dtype=np.float32)
        present_indices: list[int] = []
        present_vectors: list[np.ndarray] = []
        for index, entity_id in enumerate(ids):
            vector = _validated_vector(str(entity_id), embeddings, embedding_dim)
            if vector is not None:
                present_indices.append(index)
                present_vectors.append(vector)
        if present_vectors:
            matrix = np.vstack(present_vectors).astype(np.float32)
            transformed = pca.transform(scaler.transform(matrix)).astype(np.float32)
            projected[np.asarray(present_indices, dtype=np.int64)] = transformed
        return projected, len(ids) - len(present_indices)

    train_projected, missing_train = transform(train_ids)
    valid_projected, missing_valid = transform(valid_ids)
    report: dict[str, int | float | str] = {
        "pca_fit_scope": "unique_training_entities_only",
        "pca_fit_entities": len(fit_ids),
        "pca_dim": pca_dim,
        "pca_explained_variance_ratio_sum": float(
            np.sum(pca.explained_variance_ratio_)
        ),
        "missing_train_rows": missing_train,
        "missing_valid_rows": missing_valid,
        "missing_projection": "zero_vector",
    }
    return train_projected, valid_projected, report
