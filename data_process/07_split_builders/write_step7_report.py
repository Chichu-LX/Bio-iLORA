"""Write a compact markdown report from Step 7 evaluation JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default="results/step7_reliable")
    args = parser.parse_args()
    result_dir = Path(args.result_dir)
    evals = {
        "Internal unified valid": result_dir / "eval_unified_valid.json",
        "Yamanishi_08 warm test": result_dir / "eval_yamanishi_warm_test.json",
        "CSAR NRC-HiQ DTA test": result_dir / "eval_csar_dta_test.json",
    }
    lines = [
        "# Step 7 Reliable Experiment Report",
        "",
        "## Protocol",
        "",
        "- Internal train/validation split: deterministic pair-id hash split from unified BindingDB/PDBbind/DAVIS/KIBA pair graphs.",
        "- DTI benchmark: Yamanishi_08 warm fold 0, following the DTIAM-style positive plus sampled negative protocol.",
        "- DTA external benchmark: CSAR NRC-HiQ Set, used only for final DTA testing.",
        "- Label leakage fix: `affinity_rule_id` is no longer derived from `dti_label`.",
        "",
        "## Metrics",
        "",
        "| Split | N | Pos | Neg | AUROC | AUPRC | Acc@0.5 | F1@0.5 | Best F1 | Best Thr | DTA RMSE(m) | DTA MAE(m) | Pearson(m) | Spearman(m) | CI(m) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, path in evals.items():
        if not path.exists():
            continue
        m = load(path)
        dti = m.get("dti", {})
        best = dti.get("best_f1_threshold", {})
        dta = (
            m.get("dta_measured")
            or m.get("dta_positive_only")
            or m.get("dta_all")
            or {}
        )
        lines.append(
            "| {name} | {n} | {pos} | {neg} | {auroc} | {auprc} | {acc} | {f1} | {best_f1} | {best_thr} | {rmse} | {mae} | {pearson} | {spearman} | {ci} |".format(
                name=name,
                n=m.get("num_samples"),
                pos=m.get("num_positive"),
                neg=m.get("num_negative"),
                auroc=fmt(dti.get("auroc")),
                auprc=fmt(dti.get("auprc")),
                acc=fmt(dti.get("accuracy")),
                f1=fmt(dti.get("f1")),
                best_f1=fmt(best.get("f1")),
                best_thr=fmt(best.get("threshold")),
                rmse=fmt(dta.get("rmse")),
                mae=fmt(dta.get("mae")),
                pearson=fmt(dta.get("pearson")),
                spearman=fmt(dta.get("spearman")),
                ci=fmt(dta.get("ci")),
            )
        )
    lines += [
        "",
        "## Notes",
        "",
        "- `(m)` means DTA metrics are computed only on rows with measured affinity (`dta_weight>0`).",
        "- CSAR has only positive affinity-labelled complexes, so DTI AUROC/AUPRC are not meaningful there.",
        "- Yamanishi is binary-only; both positive and negative rows have `dta_weight=0`, so DTA metrics are not defined for that benchmark.",
        "",
    ]
    out = result_dir / "final_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
