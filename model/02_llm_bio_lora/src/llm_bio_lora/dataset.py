"""Dataset utilities for 7B custom Bio-LoRA control experiments."""

from __future__ import annotations

import gzip
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


MEASURED_DTA_RULES = {
    "pAffinity_median",
    "pdbbind_positive_pAffinity",
    "Kd_nM_to_pAffinity",
    "kiba_positive_score",
    "kiba_measured_score",
    "csar_neg_log10_k",
}


def open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def edge_stats(edges: list[dict[str, Any]]) -> tuple[float, float, float]:
    if not edges:
        return 0.0, 0.0, 0.0
    weights = [float(e.get("weight", 0.0)) for e in edges]
    return float(len(edges)), float(sum(weights) / len(weights)), float(max(weights))


def condition_vector(row: dict[str, Any]) -> list[float]:
    small_n, small_mean, small_max = edge_stats(row.get("small_cross_edges") or [])
    macro_n, macro_mean, macro_max = edge_stats(row.get("macro_cross_edges") or [])
    d_small = float(row.get("drug_small_count") or 0)
    p_small = float(row.get("protein_small_count") or 0)
    d_macro = float(row.get("drug_macro_count") or 0)
    p_macro = float(row.get("protein_macro_count") or 0)
    total_comm = d_small + p_small + d_macro + p_macro
    total_edges = small_n + macro_n
    return [
        d_small,
        p_small,
        d_macro,
        p_macro,
        small_n,
        small_mean,
        small_max,
        macro_n,
        macro_mean,
        macro_max,
        d_small / max(p_small, 1.0),
        d_macro / max(p_macro, 1.0),
        small_mean / max(macro_mean, 1.0),
        total_edges / max(total_comm, 1.0),
        (small_max + macro_max) / 2.0,
        1.0,
    ]


def prompt_from_row(row: dict[str, Any]) -> str:
    small_n, small_mean, small_max = edge_stats(row.get("small_cross_edges") or [])
    macro_n, macro_mean, macro_max = edge_stats(row.get("macro_cross_edges") or [])
    return (
        "Predict drug-target interaction and affinity from structured biological community features.\n"
        f"Source: {row.get('source', 'unknown')}.\n"
        f"Drug ID: {row.get('drug_id', 'NA')}. Target ID: {row.get('target_id', 'NA')}.\n"
        f"Ligand communities: small={row.get('drug_small_count', 0)}, macro={row.get('drug_macro_count', 0)}.\n"
        f"Protein communities: small={row.get('protein_small_count', 0)}, macro={row.get('protein_macro_count', 0)}.\n"
        f"Small cross graph: edges={small_n:.0f}, mean_weight={small_mean:.3f}, max_weight={small_max:.3f}.\n"
        f"Macro cross graph: edges={macro_n:.0f}, mean_weight={macro_mean:.3f}, max_weight={macro_max:.3f}.\n"
        "Return calibrated DTI probability and pAffinity."
    )


@dataclass
class PairExample:
    text: str
    condition: list[float]
    dti_label: float
    dti_weight: float
    affinity_label: float
    dta_weight: float
    pair_id: str
    source: str


def load_pair_examples(
    path: str | Path,
    max_examples: int | None = None,
    seed: int = 13,
    balance_dti: bool = False,
) -> list[PairExample]:
    rng = random.Random(seed)
    positives: list[PairExample] = []
    negatives: list[PairExample] = []
    examples: list[PairExample] = []

    if max_examples is not None and max_examples < 0:
        raise ValueError("max_examples must be nonnegative")
    # Reservoir sampling bounds retained prompts even on a multi-million-row split.
    capacity = max_examples
    if balance_dti and capacity is not None:
        capacity //= 2
    seen = [0, 0]
    with open_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            affinity_label = float(row.get("affinity_label") or 0.0)
            affinity_rule = str(row.get("affinity_rule") or "").strip()
            affinity_type = str(row.get("affinity_type") or "").strip()
            raw_dti = row.get("dti_label")
            known = raw_dti not in (None, "") and float(row.get("dti_weight", 1)) > 0
            if balance_dti and not known:
                continue
            dti_label = float(raw_dti) if known else 0.0
            if not math.isfinite(dti_label) or dti_label not in {0.0, 1.0}:
                raise ValueError(f"DTI label must be binary, got {dti_label!r}")
            if not math.isfinite(affinity_label):
                raise ValueError(
                    f"affinity label must be finite, got {affinity_label!r}"
                )
            dta_weight = float(
                affinity_rule in MEASURED_DTA_RULES
                and affinity_type != "dti_binary_no_affinity"
                and row.get("affinity_label") not in (None, "")
                and float(row.get("dta_weight", 1)) > 0
            )
            group = int(dti_label) if balance_dti else 0
            bucket = (positives if group else negatives) if balance_dti else examples
            seen[group] += 1
            index = len(bucket)
            if capacity is not None and index >= capacity:
                index = rng.randrange(seen[group])
                if index >= capacity:
                    continue
            ex = PairExample(
                text=prompt_from_row(row),
                condition=condition_vector(row),
                dti_label=dti_label,
                dti_weight=float(known),
                affinity_label=affinity_label,
                dta_weight=dta_weight,
                pair_id=str(row.get("unified_pair_id") or ""),
                source=str(row.get("source") or ""),
            )
            if index == len(bucket):
                bucket.append(ex)
            else:
                bucket[index] = ex

    if balance_dti:
        if max_examples is None:
            n_each = min(len(positives), len(negatives))
        else:
            n_each = min(max_examples // 2, len(positives), len(negatives))
        if n_each == 0:
            raise ValueError(
                "Cannot balance DTI examples because one class is empty"
            )
        rng.shuffle(positives)
        rng.shuffle(negatives)
        examples = positives[:n_each] + negatives[:n_each]

    rng.shuffle(examples)
    return examples


class PairPromptDataset(Dataset):
    def __init__(self, examples: list[PairExample], tokenizer, max_length: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ex = self.examples[idx]
        toks = self.tokenizer(
            ex.text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )
        return {
            "input_ids": toks["input_ids"],
            "attention_mask": toks["attention_mask"],
            "condition": torch.tensor(ex.condition, dtype=torch.float32),
            "dti_weight": torch.tensor(ex.dti_weight, dtype=torch.float32),
            "dti_label": torch.tensor(ex.dti_label, dtype=torch.float32),
            "affinity_label": torch.tensor(ex.affinity_label, dtype=torch.float32),
            "dta_weight": torch.tensor(ex.dta_weight, dtype=torch.float32),
            "pair_id": ex.pair_id,
            "source": ex.source,
        }


class Collator:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        padded = self.tokenizer.pad(
            {"input_ids": [r["input_ids"] for r in rows], "attention_mask": [r["attention_mask"] for r in rows]},
            padding=True,
            return_tensors="pt",
        )
        return {
            **padded,
            "condition": torch.stack([r["condition"] for r in rows]),
            "dti_weight": torch.stack([r["dti_weight"] for r in rows]),
            "dti_label": torch.stack([r["dti_label"] for r in rows]),
            "affinity_label": torch.stack([r["affinity_label"] for r in rows]),
            "dta_weight": torch.stack([r["dta_weight"] for r in rows]),
            "pair_id": [r["pair_id"] for r in rows],
            "source": [r["source"] for r in rows],
        }
