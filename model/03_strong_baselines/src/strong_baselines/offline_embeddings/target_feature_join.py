"""Join community and leakage-safe ESM features to DTI matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from strong_baselines.lgbm_add_target_community_features import (
    load_target_vectors,
    matrix_for as community_matrix_for,
)
from strong_baselines.offline_embeddings.embedding_pca import (
    project_embeddings_train_only,
)
from strong_baselines.offline_embeddings.embedding_io import load_esm


def targets_from_rows(rows) -> list[str]:
    return [str(row[1]) for row in rows]


def append_target_features(
    project: Path,
    x_train: np.ndarray,
    x_valid: np.ndarray,
    train_targets: list[str],
    valid_targets: list[str],
    entity_db: str,
    esm_npz: str,
    pca_dim: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    all_targets = set(train_targets) | set(valid_targets)
    community = load_target_vectors(project / entity_db, all_targets)
    c_train = community_matrix_for(train_targets, community)
    c_valid = community_matrix_for(valid_targets, community)

    esm, esm_dim = load_esm(project / esm_npz)
    e_train, e_valid, pca_report = project_embeddings_train_only(
        train_targets,
        valid_targets,
        esm,
        esm_dim,
        pca_dim,
        random_state=20260614,
    )
    report = {
        "community_targets_loaded": len(community),
        "esm_dim": esm_dim,
        "esm_pca_dim": pca_report["pca_dim"],
        "esm_pca_explained_variance_ratio_sum": pca_report[
            "pca_explained_variance_ratio_sum"
        ],
        "esm_pca_fit_scope": pca_report["pca_fit_scope"],
        "esm_pca_fit_entities": pca_report["pca_fit_entities"],
        "esm_missing_train_rows": pca_report["missing_train_rows"],
        "esm_missing_valid_rows": pca_report["missing_valid_rows"],
        "esm_missing_projection": pca_report["missing_projection"],
    }
    return (
        np.hstack([x_train, c_train, e_train]).astype(np.float32),
        np.hstack([x_valid, c_valid, e_valid]).astype(np.float32),
        report,
    )
