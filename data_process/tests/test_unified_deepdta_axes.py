from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pytest


BUILDER_PATH = (
    Path(__file__).resolve().parents[1]
    / "04_unified"
    / "build_unified_enhanced_dataset.py"
)


def _load_builder():
    spec = importlib.util.spec_from_file_location("unified_builder_test", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_deepdta(root: Path, matrix: np.ndarray) -> None:
    dataset = root / "davis"
    dataset.mkdir(parents=True)
    (dataset / "ligands_can.txt").write_text(
        json.dumps({"z-drug": "CC", "a-drug": "CO"}),
        encoding="utf-8",
    )
    (dataset / "proteins.txt").write_text(
        json.dumps({"z-protein": "AC", "a-protein": "DE"}),
        encoding="utf-8",
    )
    with (dataset / "Y").open("wb") as handle:
        pickle.dump(matrix, handle)


def test_deepdta_matrix_axes_preserve_json_insertion_order(tmp_path) -> None:
    _write_deepdta(
        tmp_path,
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )
    builder = _load_builder()
    builder.RAW_DIR = tmp_path
    rows = list(builder.iter_deepdta("davis"))
    assert rows[0]["source_pair_id"] == "davis:z-drug:z-protein"
    assert rows[0]["original_affinity"] == pytest.approx(1.0)
    assert rows[-1]["source_pair_id"] == "davis:a-drug:a-protein"
    assert rows[-1]["original_affinity"] == pytest.approx(4.0)


def test_deepdta_matrix_shape_mismatch_fails_fast(tmp_path) -> None:
    _write_deepdta(
        tmp_path,
        np.asarray([[1.0, 2.0]], dtype=np.float32),
    )
    builder = _load_builder()
    builder.RAW_DIR = tmp_path
    with pytest.raises(ValueError, match="matrix shape"):
        list(builder.iter_deepdta("davis"))
