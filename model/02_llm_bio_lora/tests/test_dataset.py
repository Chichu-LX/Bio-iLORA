from __future__ import annotations

import json

import pytest

from llm_bio_lora.dataset import load_pair_examples


def _write_rows(tmp_path, rows):
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_dta_supervision_uses_affinity_provenance(tmp_path) -> None:
    path = _write_rows(
        tmp_path,
        [
            {
                "unified_pair_id": "measured",
                "source": "bindingdb",
                "dti_label": 0,
                "affinity_label": 4.5,
                "affinity_rule": "pAffinity_median",
            },
            {
                "unified_pair_id": "binary-positive",
                "source": "yamanishi_08",
                "dti_label": 1,
                "affinity_label": 0,
                "affinity_type": "dti_binary_no_affinity",
                "affinity_rule": "dti_binary_no_affinity",
            },
        ],
    )
    examples = {
        example.pair_id: example
        for example in load_pair_examples(path, seed=7)
    }
    assert examples["measured"].dta_weight == 1.0
    assert examples["binary-positive"].dta_weight == 0.0


def test_missing_dti_label_is_inferred_from_explicit_measurement(tmp_path) -> None:
    path = _write_rows(
        tmp_path,
        [
            {
                "unified_pair_id": "zero-measurement",
                "source": "bindingdb",
                "dti_label": "",
                "affinity_label": 0,
                "affinity_rule": "pAffinity_median",
            }
        ],
    )
    example = load_pair_examples(path)[0]
    assert example.dti_label == 1.0
    assert example.dta_weight == 1.0


def test_balance_requires_both_classes(tmp_path) -> None:
    path = _write_rows(
        tmp_path,
        [
            {
                "unified_pair_id": "positive",
                "dti_label": 1,
                "affinity_label": 0,
                "affinity_rule": "dti_binary_no_affinity",
            }
        ],
    )
    with pytest.raises(ValueError, match="one class is empty"):
        load_pair_examples(path, balance_dti=True)


@pytest.mark.parametrize("balanced", [False, True])
def test_reproducible_reservoir(tmp_path, balanced):
    path = _write_rows(tmp_path, [{"unified_pair_id": str(i), "dti_label": i % 2} for i in range(200)])
    rows = load_pair_examples(path, 12, 42, balanced)
    assert len({x.pair_id for x in rows}) == len(rows) == 12
    assert max(int(x.pair_id) for x in rows) > 12
    assert [x.pair_id for x in rows] == [x.pair_id for x in load_pair_examples(path, 12, 42, balanced)]
    if balanced:
        assert sum(x.dti_label for x in rows) == 6
