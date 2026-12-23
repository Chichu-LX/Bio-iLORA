from __future__ import annotations

import pytest

from strong_baselines.dti_utils import infer_dti


def test_infer_dti_respects_explicit_measured_provenance() -> None:
    assert infer_dti("", 0.0, "pAffinity_median") == 1
    assert infer_dti("", -0.5, "pAffinity_median") == 1
    assert infer_dti("", 0.0, "dti_binary_no_affinity") == 0


def test_infer_dti_rejects_invalid_explicit_label() -> None:
    with pytest.raises(ValueError, match="binary"):
        infer_dti(0.3, 4.0, "pAffinity_median")
