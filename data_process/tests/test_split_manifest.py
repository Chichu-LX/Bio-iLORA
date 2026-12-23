import gzip
import importlib
import json
import sys

import pytest

splits = importlib.import_module("data_process.07_split_builders.build_step7_splits")


def test_stale_split_requires_explicit_rebuild(tmp_path, monkeypatch):
    path = tmp_path / "graphs.gz"
    with gzip.open(path, "wt") as stream:
        for i in range(100):
            stream.write(json.dumps({"pair_graph_schema_version": 2, "unified_pair_id": str(i),
                                     "dti_label": i % 2}) + "\n")
    cmd = ["split", "--input", str(path), "--output-dir", str(tmp_path), "--seed", "1"]
    monkeypatch.setattr(sys, "argv", cmd)
    splits.main()
    splits.main()
    cmd[-1] = "2"
    with pytest.raises(SystemExit):
        splits.main()
    cmd.append("--overwrite")
    splits.main()
    assert json.loads((tmp_path / "split_stats.json").read_text())["contract"]["seed"] == 2
