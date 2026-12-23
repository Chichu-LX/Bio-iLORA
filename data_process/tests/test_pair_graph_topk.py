from __future__ import annotations

import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    PROJECT_ROOT
    / "data_process"
    / "04_unified"
    / "build_unified_enhanced_dataset.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("unified_builder_topk_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _community(hydrophobic: float) -> dict:
    # [size, donor, acceptor, hydrophobic, aromatic, positive, negative,
    #  polar, halogen, metal]
    return {
        "interaction_vector": [
            1.0,
            0.0,
            0.0,
            hydrophobic,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    }


def test_complementarity_topk_is_applied_per_ligand_community() -> None:
    module = _load_module()
    drug = {"small_communities": [_community(3.0), _community(1.0)]}
    protein = {
        "small_communities": [
            _community(4.0),
            _community(2.0),
            _community(1.0),
        ]
    }

    edges = module.complementarity_edges(
        drug,
        protein,
        scale="small",
        topk=1,
        device="cpu",
    )

    assert len(edges) == 2
    assert {edge["ligand_index"] for edge in edges} == {0, 1}
    assert all(edge["protein_index"] == 0 for edge in edges)
