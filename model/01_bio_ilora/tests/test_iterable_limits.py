from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from bio_ilora.dataset import PairGraphIterableDataset


def _row(index: int) -> dict:
    return {
        "pair_graph_schema_version": 2,
        "unified_pair_id": f"pair-{index}",
        "source": "bindingdb",
        "drug_id": f"drug-{index}",
        "target_id": f"target-{index}",
        "dti_label": 1,
        "affinity_label": 7.0,
        "affinity_type": "unified_pAffinity_or_zero",
        "affinity_rule": "pAffinity_median",
        "drug_small_count": 1,
        "protein_small_count": 1,
        "drug_macro_count": 1,
        "protein_macro_count": 1,
        "small_cross_edges": [
            {"ligand_index": 0, "protein_index": 0, "weight": 1.0}
        ],
        "macro_cross_edges": [
            {"ligand_index": 0, "protein_index": 0, "weight": 1.0}
        ],
    }


def _write_rows(path: Path, count: int) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for index in range(count):
            handle.write(json.dumps(_row(index)) + "\n")


def test_max_samples_is_global_across_dataloader_workers(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl.gz"
    _write_rows(path, 20)
    dataset = PairGraphIterableDataset(
        [path],
        max_samples=5,
        allow_hash_prefix_fallback=True,
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=2)

    assert len(list(loader)) == 5


def test_repeat_and_sample_cap_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl.gz"
    _write_rows(path, 1)

    with pytest.raises(ValueError, match="incompatible"):
        PairGraphIterableDataset(
            [path],
            max_samples=1,
            repeat=True,
            allow_hash_prefix_fallback=True,
        )


def test_empty_repeat_cannot_spin_forever(tmp_path):
    path = tmp_path / "pairs.jsonl.gz"
    _write_rows(path, 1)
    dataset = PairGraphIterableDataset([path], repeat=True, exclude_sources=["bindingdb"])
    with pytest.raises(RuntimeError, match="no usable samples"):
        next(iter(dataset))
