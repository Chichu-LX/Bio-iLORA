"""End-to-end QA with artificial IDs, vectors and labels. No benchmark data."""
import gzip
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch

from bio_ilora import plan_a

ROOT = Path(__file__).resolve().parents[2]
SPLIT = runpy.run_path(str(ROOT / "data_process/07_split_builders/build_plan_a_splits.py"))


def test_identity():
    mod = runpy.run_path(str(ROOT / "data_process/04_unified/build_unified_enhanced_dataset.py"))
    drug, protein = mod["canonical_drug_key"], mod["canonical_protein_key"]
    assert drug("CCO") == drug("OCC")
    assert drug("C[C@H](O)F") != drug("C[C@@H](O)F")
    assert protein(" ac d\n") == protein("ACD")
    with pytest.raises(ValueError):
        protein("")


def make_pool(folder):
    rng = np.random.default_rng(32)
    digest = SPLIT["digest"]
    edge = [dict(ligand_index=i, protein_index=i, weight=1 + i) for i in range(2)]
    with gzip.open(folder / "summaries.gz", "wt") as summary:
        for side, key in [("drug", "drug_ids"), ("protein", "target_ids")]:
            ids = [f"{side}-{i}" for i in range(100)]
            np.savez(folder / f"{side}.npz", **{key: ids}, embeddings=rng.normal(size=(100, 32)))
            for uid in ids:
                features = [dict(feature_vector=rng.random(10).tolist()) for _ in range(2)]
                summary.write(json.dumps(dict(entity_type=side, entity_id=uid,
                                               small_communities=features, macro_communities=features)) + "\n")
    path = folder / "pool.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for i in range(100):
            for j, label in enumerate([0, 1, None]):
                row = dict(pair_graph_schema_version=2, unified_pair_id=f"{i}-{j}", source="davis",
                           drug_id=f"drug-{i}", target_id=f"protein-{(i+j)%100}",
                           canonical_drug=digest(f"d{i}"), canonical_protein=digest(f"p{(i+j)%100}"),
                           dti_label=label, dti_weight=int(label is not None), dta_weight=1,
                           affinity_label=5.5, affinity_rule="pAffinity_median",
                           drug_small_count=2, drug_macro_count=2, protein_small_count=2, protein_macro_count=2,
                           small_cross_edges=edge, macro_cross_edges=edge)
                f.write(json.dumps(row) + "\n")
                if i == 0 and label == 1:
                    for sampled in [True, False]:
                        duplicate = dict(row, unified_pair_id=f"duplicate-{sampled}", source="other",
                                         dti_label=0, sampled_negative=sampled)
                        f.write(json.dumps(duplicate) + "\n")
    return path


def test_splits(tmp_path):
    src = make_pool(tmp_path)
    out = tmp_path / "splits"
    SPLIT["build"]([src], out, list(SPLIT["MODES"]), 42)
    for mode, key in SPLIT["MODES"].items():
        path = out / mode
        manifest = json.loads((path / "manifest.json").read_text())
        assert manifest["overlap_groups"][key] == manifest["overlap_groups"]["pair"] == 0
        assert manifest["removed_sampled_negatives"] == manifest["conflict_pairs"] == 1
        seen = {}
        for part in SPLIT["FOLDS"]:
            with gzip.open(path / f"{part}.jsonl.gz", "rt") as data:
                for line in data:
                    row = json.loads(line)
                    d, p = row["canonical_drug"], row["canonical_protein"]
                    item = {"pair": (d, p), "drug": d, "protein": p}[key]
                    assert seen.setdefault(item, part) == part
    with pytest.raises(FileExistsError):
        SPLIT["build"]([src], out, ["warm"], 42)


def test_development_matrix(tmp_path):
    src = make_pool(tmp_path)
    splits, runs = tmp_path / "splits", tmp_path / "runs"
    SPLIT["build"]([src], splits, plan_a.SPLITS, 42)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        plan_a.main(["--splits", str(splits), "--summary", str(tmp_path / "summaries.gz"),
                     "--drug", str(tmp_path / "drug.npz"), "--target", str(tmp_path / "protein.npz"),
                     "--output", str(runs), "--arms", "ABCDEFGH", "--seeds", "1", "--device", "cpu",
                     "--steps", "2", "--batch-size", "8", "--width", "16", "--layers", "2"])
    finally:
        torch.set_num_threads(threads)
    records = json.loads((runs / "paired_valid.json").read_text())
    assert len(records) == 2
    for record in records:
        assert set(record["ap"]) == set(plan_a.ARMS)
        path = runs / record["split"] / "1" / "F"
        metrics = json.loads((path / "valid.json").read_text())
        assert metrics["num_samples"] > metrics["num_dti_samples"]
        assert metrics["route_swap_changed"]["mean"] == 1
        assert metrics["dta_measured"] is None
        with np.load(path / "valid.npz") as pred:
            assert (pred["dti_label"][pred["dti_weight"] == 0] == -1).all()
            assert sum(pred["dti_weight"]) == metrics["num_dti_samples"]
