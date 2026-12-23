"""Diagnose train/validation overlap and prior-only baselines for DTI splits."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score


def iter_rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            affinity = float(obj.get("affinity_label") or 0.0)
            label = obj.get("dti_label")
            if label in (None, "") or not float(obj.get("dti_weight", 1)):
                continue
            y = int(float(label))
            yield (
                str(obj.get("drug_id") or ""),
                str(obj.get("target_id") or ""),
                str(obj.get("source") or "unknown"),
                y,
                affinity,
            )


def smoothed_prior(counter: Counter, default: float, alpha: float = 5.0) -> float:
    total = counter[0] + counter[1]
    return (counter[1] + default * alpha) / (total + alpha) if total else default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--train", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--output", default="results/step20_prediction_diagnostics/overlap_report.json")
    args = parser.parse_args()

    project = Path(args.project_dir)
    train_pair: dict[tuple[str, str], int] = {}
    target_counts: Counter = Counter()
    drug_counts: Counter = Counter()
    y_by_target: dict[str, Counter] = defaultdict(Counter)
    y_by_drug: dict[str, Counter] = defaultdict(Counter)

    for drug, target, _source, y, _affinity in iter_rows(project / args.train):
        train_pair[(drug, target)] = y
        target_counts[target] += 1
        drug_counts[drug] += 1
        y_by_target[target][y] += 1
        y_by_drug[drug][y] += 1

    global_pos = sum(c[1] for c in y_by_target.values())
    global_total = sum(sum(c.values()) for c in y_by_target.values())
    global_prior = global_pos / max(global_total, 1)

    n = overlap = overlap_same = known_target = known_drug = cold_both = 0
    source_counts: Counter = Counter()
    overlap_by_source: Counter = Counter()
    y_counts: Counter = Counter()
    ys: list[int] = []
    target_prior: list[float] = []
    drug_prior: list[float] = []
    avg_prior: list[float] = []

    for drug, target, source, y, _affinity in iter_rows(project / args.valid):
        n += 1
        source_counts[source] += 1
        y_counts[y] += 1
        if (drug, target) in train_pair:
            overlap += 1
            overlap_by_source[source] += 1
            overlap_same += int(train_pair[(drug, target)] == y)
        known_target += int(target in target_counts)
        known_drug += int(drug in drug_counts)
        cold_both += int(target not in target_counts and drug not in drug_counts)
        t_prior = smoothed_prior(y_by_target[target], global_prior)
        d_prior = smoothed_prior(y_by_drug[drug], global_prior)
        ys.append(y)
        target_prior.append(t_prior)
        drug_prior.append(d_prior)
        avg_prior.append((t_prior + d_prior) / 2.0)

    report = {
        "valid_rows": n,
        "valid_y": dict(y_counts),
        "valid_source": dict(source_counts),
        "exact_pair_overlap": overlap,
        "exact_pair_overlap_same_label": overlap_same,
        "overlap_by_source": dict(overlap_by_source),
        "known_target_rows": known_target,
        "known_drug_rows": known_drug,
        "cold_both_rows": cold_both,
        "train_targets": len(target_counts),
        "train_drugs": len(drug_counts),
        "target_prior_auc": float(roc_auc_score(ys, target_prior)),
        "target_prior_auprc": float(average_precision_score(ys, target_prior)),
        "drug_prior_auc": float(roc_auc_score(ys, drug_prior)),
        "drug_prior_auprc": float(average_precision_score(ys, drug_prior)),
        "avg_prior_auc": float(roc_auc_score(ys, avg_prior)),
        "avg_prior_auprc": float(average_precision_score(ys, avg_prior)),
    }
    out = project / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

