from __future__ import annotations

import csv
import gzip
import importlib.util
from pathlib import Path

import pytest


PREPARE_PATH = (
    Path(__file__).resolve().parents[1]
    / "02_prepare"
    / "prepare_bindingdb_pdbbind.py"
)


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_bindingdb_test",
        PREPARE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bindingdb_pair_aggregation_is_disk_backed_and_rule_preserving(
    tmp_path,
) -> None:
    input_path = tmp_path / "BindingDB_All.tsv"
    fieldnames = [
        "BindingDB Reactant_set_id",
        "Ligand SMILES",
        "Ligand InChI Key",
        "BindingDB MonomerID",
        "Target Name",
        "Target Source Organism According to Curator or DataSource",
        "PDB ID(s) for Ligand-Target Complex",
        "BindingDB Target Chain Sequence 1",
        "Kd (nM)",
        "Ki (nM)",
        "IC50 (nM)",
        "EC50 (nM)",
    ]
    rows = [
        {
            "BindingDB Reactant_set_id": "1",
            "Ligand SMILES": "CC",
            "Ligand InChI Key": "drug-a",
            "Target Name": "target-a",
            "BindingDB Target Chain Sequence 1": "ACDE",
            "Kd (nM)": "10",
        },
        {
            "BindingDB Reactant_set_id": "2",
            "Ligand SMILES": "CC",
            "Ligand InChI Key": "drug-a",
            "Target Name": "target-a",
            "BindingDB Target Chain Sequence 1": "ACDE",
            "Kd (nM)": "10000",
        },
        {
            "BindingDB Reactant_set_id": "3",
            "Ligand SMILES": "CO",
            "Ligand InChI Key": "drug-b",
            "Target Name": "target-b",
            "BindingDB Target Chain Sequence 1": "FGHI",
            "Kd (nM)": ">20000",
        },
    ]
    with input_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    module = _load_prepare_module()
    module.BINDINGDB_TSV = input_path
    module.INTERIM_DIR = tmp_path / "interim"
    module.PROCESSED_DIR = tmp_path / "processed"
    stats = module.clean_bindingdb(chunksize=1)

    with gzip.open(
        module.PROCESSED_DIR / "bindingdb_pair_level.csv.gz",
        "rt",
        encoding="utf-8",
        newline="",
    ) as handle:
        pairs = list(csv.DictReader(handle))
    by_drug = {row["drug_id"]: row for row in pairs}
    assert stats["unique_pairs"] == 2
    assert by_drug["drug-a"]["dti_label"] == "1"
    assert float(by_drug["drug-a"]["pAffinity_median"]) == pytest.approx(6.5)
    assert by_drug["drug-b"]["dti_label"] == "0"
    assert by_drug["drug-b"]["pAffinity_median"] == ""
    assert not (
        module.INTERIM_DIR / "bindingdb_pair_aggregation.sqlite"
    ).exists()
