from __future__ import annotations

import numpy as np
import pytest

from strong_baselines.offline_embeddings.embedding_pca import (
    project_embeddings_train_only,
)


def test_validation_embeddings_do_not_change_training_projection() -> None:
    train_ids = ["a", "b", "c", "a"]
    valid_ids = ["held_out"]
    base = {
        "a": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        "b": np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
        "c": np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        "held_out": np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
    }
    shifted = dict(base)
    shifted["held_out"] = np.asarray([1e6, -1e6, 1e6], dtype=np.float32)

    train_a, _, report_a = project_embeddings_train_only(
        train_ids, valid_ids, base, 3, 2, random_state=7
    )
    train_b, _, report_b = project_embeddings_train_only(
        train_ids, valid_ids, shifted, 3, 2, random_state=7
    )

    np.testing.assert_allclose(train_a, train_b)
    assert report_a["pca_fit_entities"] == 3
    assert report_b["pca_fit_scope"] == "unique_training_entities_only"


def test_missing_embeddings_stay_zero_after_projection() -> None:
    embeddings = {
        "a": np.asarray([1.0, 0.0], dtype=np.float32),
        "b": np.asarray([0.0, 1.0], dtype=np.float32),
    }
    train, valid, report = project_embeddings_train_only(
        ["a", "b", "missing"], ["missing", "b"], embeddings, 2, 1, random_state=3
    )

    np.testing.assert_array_equal(train[2], np.zeros(1, dtype=np.float32))
    np.testing.assert_array_equal(valid[0], np.zeros(1, dtype=np.float32))
    assert report["missing_train_rows"] == 1
    assert report["missing_valid_rows"] == 1


def test_nonfinite_embedding_fails_fast() -> None:
    embeddings = {
        "a": np.asarray([1.0, 0.0], dtype=np.float32),
        "b": np.asarray([np.nan, 1.0], dtype=np.float32),
    }
    with pytest.raises(ValueError, match="non-finite"):
        project_embeddings_train_only(
            ["a", "b"], [], embeddings, 2, 1, random_state=1
        )


def test_csar_training_projection_is_independent_of_test_vectors():
    from strong_baselines.csar_pocket_shell_esm_baseline import pca_esm

    emb = {"a": np.array([0., 1.]), "b": np.array([1., 0.]), "t": np.array([5., 5.])}
    training = ["A", "B", "missing"]
    before, _, report = pca_esm(training, ["T"], emb, 2, 1)
    emb["t"] = np.array([-500., 1000.])
    after, _, _ = pca_esm(training, ["T"], emb, 2, 1)
    np.testing.assert_allclose(before, after)
    assert report["train_missing_esm"] == 1 and before[-1, 0] == 0
