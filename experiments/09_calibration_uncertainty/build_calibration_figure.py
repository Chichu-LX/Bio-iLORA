#!/usr/bin/env python3
"""Build the paper calibration figure from committed evaluation tables."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments" / "09_calibration_uncertainty"
TABLE_DIR = EXP_DIR / "tables"
OUTPUT = (
    ROOT
    / "for-submission-AAAI"
    / "AAAI-2026-Latex-Unified-main"
    / "figures"
    / "fig_calibration.pdf"
)


def read_metric_table(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if "metric" in rows[0]:
        return {row["metric"]: float(row["value"]) for row in rows}
    return {
        "ECE_10bin": float(rows[0]["ECE_10bin"]),
        "Brier": float(rows[0]["Brier"]),
        "NLL": float(rows[0]["NLL"]),
    }


def read_all_source_bins(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("source", "all") == "all"
        ]
    return (
        np.array([float(row["confidence"]) for row in rows]),
        np.array([float(row["accuracy"]) for row in rows]),
    )


def main() -> None:
    current = read_metric_table(TABLE_DIR / "calibration_metrics.csv")
    bio = read_metric_table(TABLE_DIR / "bio_ilora_calibration_metrics.csv")
    current_x, current_y = read_all_source_bins(TABLE_DIR / "calibration_bins.csv")
    bio_x, bio_y = read_all_source_bins(TABLE_DIR / "bio_ilora_calibration_bins.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
        }
    )
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(6.9, 2.8),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    reliability = axes[0]
    reliability.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1, label="Ideal")
    reliability.plot(
        current_x,
        current_y,
        marker="o",
        markersize=3,
        linewidth=1.5,
        color="#2F6B9A",
        label="Current-best DTI",
    )
    reliability.plot(
        bio_x,
        bio_y,
        marker="s",
        markersize=3,
        linewidth=1.5,
        color="#C44E52",
        label="Bio-iLORA V4 (historical)",
    )
    reliability.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted probability",
        ylabel="Empirical positive rate",
        title="10-bin reliability",
    )
    reliability.grid(alpha=0.2, linewidth=0.5)
    reliability.legend(frameon=False, loc="upper left")

    metric_names = ["ECE", "Brier", "NLL"]
    current_values = [
        current["ECE_10bin"],
        current["Brier"],
        current["NLL"],
    ]
    bio_values = [bio["ECE_10bin"], bio["Brier"], bio["NLL"]]
    positions = np.arange(len(metric_names))
    width = 0.34
    summary = axes[1]
    summary.bar(
        positions - width / 2,
        current_values,
        width,
        color="#2F6B9A",
        label="Current-best DTI",
    )
    summary.bar(
        positions + width / 2,
        bio_values,
        width,
        color="#C44E52",
        label="Bio-iLORA V4 (historical)",
    )
    summary.set_xticks(positions)
    summary.set_xticklabels(metric_names)
    summary.set_ylabel("Lower is better")
    summary.set_title("Predictive calibration")
    summary.grid(axis="y", alpha=0.2, linewidth=0.5)
    summary.legend(frameon=False, loc="upper left")
    figure.tight_layout(pad=0.8, w_pad=1.0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
