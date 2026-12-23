"""Create publication-oriented figures for the LLaMA custom Bio-LoRA control."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]


METRICS_HIGHER_BETTER = ["best_auroc", "best_auprc", "best_f1", "best_pearson"]
METRICS_LOWER_BETTER = ["best_rmse", "best_mae"]
METRIC_LABELS = {
    "best_auroc": "AUROC",
    "best_auprc": "AUPRC",
    "best_f1": "F1",
    "best_rmse": "RMSE",
    "best_mae": "MAE",
    "best_pearson": "Pearson",
}


def _float(value: object) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return float("nan")


def load_rows() -> list[dict[str, str]]:
    table = Path("experiments/11_llm_bio_lora_control/tables/qwen_llama_custom_bio_lora_control.csv")
    with table.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def formal_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        model = row.get("model", "")
        if model.startswith("llama_7b") and "smoke" not in model and "fallback" not in model:
            out.append(row)
    return out


def load_history(result_dir: str) -> list[dict[str, float]]:
    path = Path(result_dir) / "train_history.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def metric_matrix(rows: list[dict[str, str]], fig_dir: Path) -> None:
    models = sorted({row["model"] for row in rows})
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.8), constrained_layout=True)
    if len(models) == 1:
        axes = [axes]
    cmap = plt.get_cmap("viridis")

    for ax, model in zip(axes, models):
        sub = {row["mode"]: row for row in rows if row["model"] == model}
        if not {"bio_lora", "unfinetuned_lora"} <= set(sub):
            continue
        values = []
        labels = []
        for metric in METRICS_HIGHER_BETTER + METRICS_LOWER_BETTER:
            bio = _float(sub["bio_lora"].get(metric))
            base = _float(sub["unfinetuned_lora"].get(metric))
            if metric in METRICS_LOWER_BETTER:
                delta = base - bio
            else:
                delta = bio - base
            values.append(delta)
            labels.append(METRIC_LABELS[metric])
        arr = np.array(values, dtype=float)[None, :]
        vmax = max(0.01, float(np.nanmax(np.abs(arr))))
        im = ax.imshow(arr, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(f"{model}: Bio-LoRA gain")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticks([])
        for j, value in enumerate(values):
            ax.text(j, 0, f"{value:+.3f}", ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(fig_dir / "bio_lora_delta_matrix.png", dpi=300)
    plt.close(fig)


def radar(rows: list[dict[str, str]], fig_dir: Path) -> None:
    models = sorted({row["model"] for row in rows})
    metrics = METRICS_HIGHER_BETTER + METRICS_LOWER_BETTER
    labels = [METRIC_LABELS[m] for m in metrics]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    fig, axes = plt.subplots(1, len(models), subplot_kw={"projection": "polar"}, figsize=(5.2 * len(models), 5.0))
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        sub = [row for row in rows if row["model"] == model and row["mode"] in {"bio_lora", "unfinetuned_lora"}]
        if len(sub) < 2:
            continue
        raw = {row["mode"]: np.array([_float(row.get(m)) for m in metrics], dtype=float) for row in sub}
        stacked = np.vstack(list(raw.values()))
        mins = np.nanmin(stacked, axis=0)
        maxs = np.nanmax(stacked, axis=0)
        denom = np.where(np.abs(maxs - mins) < 1e-12, 1.0, maxs - mins)

        for mode, color in [("unfinetuned_lora", "#7f8c8d"), ("bio_lora", "#7b2cbf")]:
            vals = raw[mode].copy()
            norm = (vals - mins) / denom
            for i, metric in enumerate(metrics):
                if metric in METRICS_LOWER_BETTER:
                    norm[i] = 1.0 - norm[i]
            norm = np.concatenate([norm, norm[:1]])
            ax.plot(angles, norm, label=mode, linewidth=2.2, color=color)
            ax.fill(angles, norm, alpha=0.18, color=color)
        ax.set_title(model)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1)
        ax.set_yticklabels([])
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=False)
    fig.savefig(fig_dir / "bio_lora_metric_radar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def training_trajectories(rows: list[dict[str, str]], fig_dir: Path) -> None:
    rows = [row for row in rows if row["mode"] in {"bio_lora", "unfinetuned_lora"}]
    metrics = [("auroc", "AUROC"), ("auprc", "AUPRC"), ("pearson", "Pearson"), ("mae", "MAE")]
    models = sorted({row["model"] for row in rows})
    for model in models:
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8), constrained_layout=True)
        axes = axes.ravel()
        for ax, (metric, label) in zip(axes, metrics):
            for row, color in [(r, "#7f8c8d" if r["mode"] == "unfinetuned_lora" else "#7b2cbf") for r in rows if r["model"] == model]:
                hist = load_history(row["result_dir"])
                if not hist:
                    continue
                x = [h.get("step", math.nan) for h in hist]
                y = [h.get(metric, math.nan) for h in hist]
                ax.plot(x, y, marker="o", linewidth=2.0, color=color, label=row["mode"])
            ax.set_title(label)
            ax.set_xlabel("optimizer update")
            ax.grid(alpha=0.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        fig.savefig(fig_dir / f"{model}_training_trajectories.png", dpi=300)
        plt.close(fig)


def main() -> None:
    fig_dir = Path("experiments/11_llm_bio_lora_control/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = formal_rows(load_rows())
    if not rows:
        raise SystemExit("no formal LLaMA rows found")
    metric_matrix(rows, fig_dir)
    radar(rows, fig_dir)
    training_trajectories(rows, fig_dir)


if __name__ == "__main__":
    main()
