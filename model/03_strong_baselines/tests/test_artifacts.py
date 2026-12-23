import numpy as np
import pytest

from strong_baselines.current_best_dti import load_source_scores
from strong_baselines.offline_embeddings.merge_esm_embedding_shards import merge_shards


def test_merge_rejects_silent_overwrites_and_invalid_vectors(tmp_path):
    first, second = tmp_path / "one.npz", tmp_path / "two.npz"
    np.savez(first, target_ids=["b"], embeddings=[[1., 2.]])
    np.savez(second, target_ids=["a"], embeddings=[[3., 4.]])
    ids, vectors = merge_shards([first, second])
    assert ids == ["a", "b"] and vectors.tolist() == [[3, 4], [1, 2]]
    with pytest.raises(ValueError, match="duplicate"):
        merge_shards([first, first])
    for invalid in ([[1]], [[1, np.nan]], [[1, 100000]]):
        np.savez(second, target_ids=["a"], embeddings=invalid)
        with pytest.raises(ValueError):
            merge_shards([first, second])


def test_patch_must_match_labels_and_be_finite(tmp_path):
    path = tmp_path / "patch.npz"
    y = np.array([0, 1])
    np.savez(path, source_y=y, source_pred=[.1, .9])
    assert load_source_scores(path, "source_pred", y).tolist() == [.1, .9]
    with pytest.raises(ValueError, match="order"):
        load_source_scores(path, "source_pred", y[::-1])
    np.savez(path, source_pred=[.1, np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        load_source_scores(path, "source_pred", y)
