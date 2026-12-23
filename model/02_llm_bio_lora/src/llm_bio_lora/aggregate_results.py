"""Aggregate custom Bio-LoRA 7B control results."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> None:
    base = Path("results/llm_bio_lora_control")
    exp_dir = Path("experiments/11_llm_bio_lora_control")
    table_dir = exp_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for metrics_path in sorted(base.glob("*/metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        meta = payload.get("metadata", {})
        best = payload.get("best") or payload.get("final") or {}
        final = payload.get("final") or {}
        rows.append(
            {
                "model": meta.get("model_label", metrics_path.parent.name),
                "mode": meta.get("mode", ""),
                "custom_lora": meta.get("custom_lora", True),
                "uses_peft": meta.get("uses_peft", False),
                "num_replaced_modules": meta.get("num_replaced_modules", ""),
                "trainable_parameters": meta.get("trainable_parameters", ""),
                "best_step": best.get("step", ""),
                "best_auroc": best.get("auroc", ""),
                "best_auprc": best.get("auprc", ""),
                "best_f1": best.get("f1", ""),
                "best_rmse": best.get("rmse", ""),
                "best_mae": best.get("mae", ""),
                "best_pearson": best.get("pearson", ""),
                "final_auroc": final.get("auroc", ""),
                "final_auprc": final.get("auprc", ""),
                "final_f1": final.get("f1", ""),
                "final_rmse": final.get("rmse", ""),
                "final_mae": final.get("mae", ""),
                "final_pearson": final.get("pearson", ""),
                "n": best.get("n", final.get("n", "")),
                "positive": best.get("positive", final.get("positive", "")),
                "negative": best.get("negative", final.get("negative", "")),
                "result_dir": str(metrics_path.parent),
            }
        )

    out_csv = table_dir / "qwen_llama_custom_bio_lora_control.csv"
    if rows:
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def is_formal(row: dict[str, object]) -> bool:
        model = str(row.get("model", "")).lower()
        return model.startswith("llama_7b") and "smoke" not in model and "fallback" not in model

    formal_rows = [r for r in rows if is_formal(r)]
    nonformal_rows = [r for r in rows if not is_formal(r)]
    qwen_rows = [r for r in rows if "qwen" in str(r["model"]).lower()]
    llama_rows = [r for r in rows if "llama" in str(r["model"]).lower()]
    md = exp_dir / "results.md"
    with md.open("w", encoding="utf-8") as handle:
        handle.write("# Experiment 11: Qwen/LLaMA 7B Custom Bio-LoRA Control\n\n")
        handle.write("本实验使用项目自定义 Bio-LoRA，而不是 PEFT/官方 LoRA。对照组为同样挂载 adapter 但冻结 adapter、只训练任务头的 un-finetuned LoRA。\n\n")
        handle.write(f"- 汇总表：`tables/{out_csv.name}`\n")
        handle.write(f"- 已发现结果目录数：{len(rows)}\n\n")
        if formal_rows:
            handle.write("## Formal LLaMA 7B Result\n\n")
            handle.write("| Model | Mode | Trainable Params | Replaced Modules | AUROC | AUPRC | F1 | RMSE | MAE | Pearson |\n")
            handle.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for r in formal_rows:
                handle.write(
                    f"| {r['model']} | {r['mode']} | {r['trainable_parameters']} | {r['num_replaced_modules']} | "
                    f"{r['best_auroc']} | {r['best_auprc']} | {r['best_f1']} | "
                    f"{r['best_rmse']} | {r['best_mae']} | {r['best_pearson']} |\n"
                )
            handle.write("\n")
        if nonformal_rows:
            handle.write("## Smoke/Legacy Runs\n\n")
            handle.write("以下结果仅用于链路验证或历史记录，不作为正式 LLaMA 7B 对照结论。\n\n")
            handle.write("| Model | Mode | AUROC | AUPRC | F1 | RMSE | MAE | Pearson |\n")
            handle.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
            for r in nonformal_rows:
                handle.write(
                    f"| {r['model']} | {r['mode']} | {r['best_auroc']} | {r['best_auprc']} | {r['best_f1']} | "
                    f"{r['best_rmse']} | {r['best_mae']} | {r['best_pearson']} |\n"
                )
            handle.write("\n")
        handle.write("\n## Interpretation\n\n")
        handle.write("- 如果 `bio_lora` 明显优于 `unfinetuned_lora`，说明生物社区条件化 LoRA adapter 对 7B LLM 适配有贡献。\n")
        handle.write("- 如果二者接近，说明当前结构化 prompt 的冻结 LLM 表征已贡献主要信号，或需要更长训练/更多层 adapter。\n")
        handle.write("- 该实验是 LLM 适配性扩展对照，不替代主模型 Community Transformer Bio-iLORA。\n")

    status = exp_dir / "outputs" / "status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    with status.open("w", encoding="utf-8") as handle:
        json.dump({"rows": len(rows), "qwen_rows": len(qwen_rows), "llama_rows": len(llama_rows), "table": str(out_csv)}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
