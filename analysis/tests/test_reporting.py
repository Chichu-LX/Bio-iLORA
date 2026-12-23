import importlib
import json

import pandas as pd
import pytest

from analysis.aggregate_fair_unified_ablation import aggregate_values, flatten_eval

supplement = importlib.import_module(
    "experiments.12_missing_experiment_supplement.scripts.run_supplement_analysis"
)


def test_aggregation_rejects_missing_results_and_mixed_scopes(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="empty evaluation"):
        flatten_eval(path)
    path.write_text(json.dumps({"num_samples": 2, "dti": {"f1": 0.2, "best_f1_threshold": {"f1": 1}},
                                "dta_measured": {"rmse": None}, "dta_all": {"rmse": 1}}))
    row = flatten_eval(path)
    assert row["fixed_f1"] == 0.2 and row["best_f1"] == 1 and row["rmse"] is None
    with pytest.raises(ValueError, match="dta_subset"):
        aggregate_values([dict(row, seed=1), dict(row, seed=2, dta_subset="dta_all")], [], ["rmse"])


def test_metric_counts_and_duplicate_seed():
    rows = [{"seed": 1, "score": 0.8}, {"seed": 2, "score": None}]
    summary, = aggregate_values(rows, [], ["score"])
    assert summary["score_count"] == 1 and summary["score_std"] is None
    with pytest.raises(ValueError, match="duplicate seed"):
        aggregate_values(rows + rows, [], ["score"])


def predictions():
    return pd.DataFrame({"pair_id": ["01", "02"], "source": ["x", "x"], "dti_label": [1, 0],
                         "dti_prob": [0.7, 0.3], "affinity_label": [0, 0],
                         "affinity_pred": [1., 100.], "dta_weight": [1, 0]})


def test_pair_alignment_and_real_zero():
    frame = predictions()
    merged = supplement.align_predictions(frame, frame.iloc[::-1])
    assert merged["measured"].tolist() == [True, False]
    assert supplement.compute_metrics(frame)["rmse"] == 1
    assert supplement.compute_metrics(frame)["f1"] == 1


@pytest.mark.parametrize("column", ["pair_id", "dti_label", "dta_weight", "affinity_label"])
def test_mismatched_predictions_fail(column):
    frame = predictions()
    other = frame.copy()
    other.loc[0, column] = "missing" if column == "pair_id" else 0 if column != "affinity_label" else 1
    with pytest.raises(ValueError):
        supplement.align_predictions(frame, other)


def test_dti_unknown_still_contributes_to_measured_affinity():
    frame = predictions()
    frame["dti_weight"] = [1, 0]
    frame.loc[1, ["dti_label", "dti_prob", "dta_weight"]] = [-1, 1.0, 1]
    metrics = supplement.compute_metrics(frame)
    assert metrics["f1"] == 1 and metrics["rmse"] > 1
    with pytest.raises(ValueError, match="DTI"):
        supplement.align_predictions(frame, frame.drop(columns="dti_weight"))


def test_dta_only_evaluation_is_accepted(tmp_path):
    path = tmp_path / "csar.json"
    path.write_text(json.dumps({"num_samples": 3, "num_dti_samples": 0, "dti": None,
                                "dta_measured": {"num_samples": 3, "rmse": 1.25}}))
    row = flatten_eval(path)
    assert row["rmse"] == 1.25 and row["n"] == 3 and row["auprc"] is None
