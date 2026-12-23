from __future__ import annotations

import pytest

from strong_baselines.dti_utils import infer_dti


@pytest.mark.parametrize("value", [0.0, -0.5, 4.0])
def test_missing_labels_cannot_be_inferred_from_affinity(value) -> None:
    with pytest.raises(ValueError, match="missing"):
        infer_dti("", value, "pAffinity_median")


def test_infer_dti_rejects_invalid_explicit_label() -> None:
    with pytest.raises(ValueError, match="binary"):
        infer_dti(0.3, 4.0, "pAffinity_median")
