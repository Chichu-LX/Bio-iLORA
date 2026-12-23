"""Evaluate a Step 7 iLORA fusion checkpoint on real pair graph samples."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from .dataset import PairGraphIterableDataset, collate_community_batch, discover_pair_graph_paths
from .model import (
    ACTIVE_MODEL_VARIANTS,
    PREFIX_MODEL_VARIANTS,
    CommunityTransformerFusion,
    Step7Config,
)


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "model").exists() and (parent / "data").exists():
            return parent
    return Path.cwd()


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def parse_csv_arg(value: str) -> List[str]:
    return [x.strip() for x in str(value or "").split(",") if x.strip()]


def resolve_project_path(project_dir: Path, value: str | Path) -> Path:
    path = Path(str(value).strip()).expanduser()
    return path if path.is_absolute() else project_dir / path


def rank_values(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def pearson(x: List[float], y: List[float]) -> float:
    if len(x) < 2:
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    vx = sum((v - mx) ** 2 for v in x)
    vy = sum((v - my) ** 2 for v in y)
    if vx <= 0 or vy <= 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(vx * vy)


def spearman(x: List[float], y: List[float]) -> float:
    if len(x) < 2:
        return float("nan")
    return pearson(rank_values(x), rank_values(y))


def _validate_ranking(labels: List[int], scores: List[float]) -> None:
    # NaN is unequal to itself, so tie grouping would never advance.
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("classification labels must be binary")
    if not all(map(math.isfinite, scores)):
        raise ValueError("classification scores must be finite")


def auroc(labels: List[int], scores: List[float]) -> float:
    _validate_ranking(labels, scores)
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    pos_rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def auprc(labels: List[int], scores: List[float]) -> float:
    _validate_ranking(labels, scores)
    pos = sum(labels)
    if pos == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    cursor = 0
    while cursor < len(order):
        threshold = scores[order[cursor]]
        group_tp = 0
        group_fp = 0
        while cursor < len(order) and scores[order[cursor]] == threshold:
            if labels[order[cursor]] == 1:
                group_tp += 1
            else:
                group_fp += 1
            cursor += 1
        tp += group_tp
        fp += group_fp
        recall = tp / pos
        precision = tp / max(tp + fp, 1)
        area += precision * (recall - prev_recall)
        prev_recall = recall
    return area


def calibration_metrics(
    labels: List[int],
    probabilities: List[float],
    n_bins: int = 10,
) -> Dict:
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")
    if not labels:
        return {
            "ece": None,
            "brier": None,
            "nll": None,
            "reliability_bins": [],
        }
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("probabilities must be finite and in [0, 1]")
    clipped = [min(max(float(p), 1e-7), 1.0 - 1e-7) for p in probabilities]
    brier = sum((p - y) ** 2 for y, p in zip(labels, probabilities)) / len(labels)
    nll = -sum(
        y * math.log(p) + (1 - y) * math.log(1.0 - p)
        for y, p in zip(labels, clipped)
    ) / len(labels)
    bins: List[Dict] = []
    ece = 0.0
    for bin_idx in range(n_bins):
        lower = bin_idx / n_bins
        upper = (bin_idx + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probabilities)
            if lower <= p < upper or (bin_idx == n_bins - 1 and p == upper)
        ]
        count = len(indices)
        if count:
            mean_confidence = sum(probabilities[i] for i in indices) / count
            empirical_positive_rate = sum(labels[i] for i in indices) / count
            absolute_gap = abs(mean_confidence - empirical_positive_rate)
            ece += count / len(labels) * absolute_gap
        else:
            mean_confidence = None
            empirical_positive_rate = None
            absolute_gap = None
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "empirical_positive_rate": empirical_positive_rate,
                "absolute_gap": absolute_gap,
            }
        )
    return {
        "ece": ece,
        "brier": brier,
        "nll": nll,
        "reliability_bins": bins,
    }


def classification_at_threshold(labels: List[int], scores: List[float], threshold: float) -> Dict[str, float]:
    preds = [1 if p >= threshold else 0 for p in scores]
    tp = sum(int(y == 1 and p == 1) for y, p in zip(labels, preds))
    tn = sum(int(y == 0 and p == 0) for y, p in zip(labels, preds))
    fp = sum(int(y == 0 and p == 1) for y, p in zip(labels, preds))
    fn = sum(int(y == 1 and p == 0) for y, p in zip(labels, preds))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": (tp + tn) / max(len(labels), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def best_f1_threshold(labels: List[int], scores: List[float]) -> Dict[str, float]:
    _validate_ranking(labels, scores)
    if not labels:
        return {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0}
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0:
        return {"threshold": 0.5, "f1": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": neg / max(len(labels), 1)}
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0}
    tp = 0
    fp = 0
    i = 0
    n = len(order)
    while i < n:
        threshold = scores[order[i]]
        while i < n and scores[order[i]] == threshold:
            if labels[order[i]] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / max(pos, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        accuracy = (tp + (neg - fp)) / max(len(labels), 1)
        if f1 > best["f1"]:
            best = {
                "threshold": float(threshold),
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "accuracy": accuracy,
            }
    return best


def concordance_index(y_true: List[float], y_pred: List[float], max_pairs: int = 200000) -> float:
    concordant = 0.0
    comparable = 0
    n = len(y_true)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        pair_iter = ((i, j) for i in range(n) for j in range(i + 1, n))
    else:
        rng = random.Random(20260609)
        pair_iter = ((rng.randrange(n), rng.randrange(n)) for _ in range(max_pairs))
    for i, j in pair_iter:
        if i == j or y_true[i] == y_true[j]:
            continue
        comparable += 1
        diff_true = y_true[i] - y_true[j]
        diff_pred = y_pred[i] - y_pred[j]
        if diff_pred == 0:
            concordant += 0.5
        elif diff_true * diff_pred > 0:
            concordant += 1.0
    if comparable == 0:
        return float("nan")
    return concordant / comparable


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def regression_metrics(y_true: List[float], y_pred: List[float]) -> Dict:
    if len(y_true) != len(y_pred):
        raise ValueError("regression labels and predictions must have the same length")
    if not y_true:
        return {
            "num_samples": 0,
            "rmse": None,
            "mae": None,
            "pearson": None,
            "spearman": None,
            "ci": None,
        }
    if not all(math.isfinite(value) for value in [*y_true, *y_pred]):
        raise ValueError("regression labels and predictions must be finite")
    mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)
    return {
        "num_samples": len(y_true),
        "rmse": math.sqrt(mse),
        "mae": mae,
        "pearson": finite(pearson(y_true, y_pred)),
        "spearman": finite(spearman(y_true, y_pred)),
        "ci": finite(concordance_index(y_true, y_pred)),
    }


def evaluate(args) -> Dict:
    project_dir = find_project_dir()
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    ckpt_path = resolve_project_path(project_dir, args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    raw_config = dict(ckpt.get("config", {}))
    current_version = Step7Config().architecture_version
    checkpoint_version = int(raw_config.get("architecture_version", 1))
    is_legacy = checkpoint_version != current_version
    if is_legacy and not args.allow_legacy_checkpoint:
        raise RuntimeError(
            "Refusing to evaluate a pre-refactor checkpoint. "
            f"checkpoint architecture_version={checkpoint_version}, "
            f"current={current_version}. Re-run training, or pass "
            "--allow-legacy-checkpoint only for explicitly labelled historical diagnostics."
        )
    valid_config_fields = set(Step7Config.__dataclass_fields__)
    unknown_config_fields = sorted(set(raw_config) - valid_config_fields)
    if unknown_config_fields and not is_legacy:
        raise RuntimeError(
            f"Checkpoint has unknown configuration fields: {unknown_config_fields}"
        )
    filtered_config = {
        key: value for key, value in raw_config.items() if key in valid_config_fields
    }
    if filtered_config.get("model_variant") not in ACTIVE_MODEL_VARIANTS:
        raise RuntimeError(
            "The checkpoint uses a retired model variant "
            f"{filtered_config.get('model_variant')!r}; it cannot be mapped to a "
            "current architecture without changing its semantics."
        )
    cfg = Step7Config(**filtered_config)
    drug_embedding_path = (
        resolve_project_path(project_dir, args.drug_embedding_npz)
        if args.drug_embedding_npz
        else None
    )
    target_embedding_path = (
        resolve_project_path(project_dir, args.target_embedding_npz)
        if args.target_embedding_npz
        else None
    )
    uses_prefix = cfg.model_variant in PREFIX_MODEL_VARIANTS
    if (
        uses_prefix
        and not args.allow_hash_prefix_fallback
        and (drug_embedding_path is None or target_embedding_path is None)
    ):
        raise ValueError(
            f"{cfg.model_variant} evaluation requires both embedding caches. "
            "Use --allow-hash-prefix-fallback only for an explicitly labelled "
            "legacy diagnostic."
        )
    model = CommunityTransformerFusion(cfg).to(device)
    if is_legacy:
        missing, unexpected = model.load_state_dict(
            ckpt["model_state"],
            strict=False,
        )
        print(
            json.dumps(
                {
                    "event": "legacy_checkpoint_compatibility",
                    "checkpoint_architecture_version": checkpoint_version,
                    "current_architecture_version": current_version,
                    "unknown_config_fields": unknown_config_fields,
                    "missing_state_keys": missing,
                    "unexpected_state_keys": unexpected,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    else:
        model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    if args.data_paths:
        paths = [
            resolve_project_path(project_dir, value)
            for value in args.data_paths.split(",")
            if value.strip()
        ]
    else:
        paths = discover_pair_graph_paths(
            resolve_project_path(project_dir, args.data_dir)
        )
    if args.shard:
        paths = [p for p in paths if args.shard in p.name]
    if not paths:
        raise FileNotFoundError("No evaluation pair-graph files matched the request")
    missing_paths = [str(path) for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Evaluation files not found: {missing_paths}")
    cfg.check_inputs(args)
    dataset = PairGraphIterableDataset(
        paths,
        max_samples=args.max_samples,
        max_small_per_side=args.max_small_per_side,
        max_macro_per_side=args.max_macro_per_side,
        graph_mode=args.graph_mode,
        include_sources=parse_csv_arg(args.include_sources),
        exclude_sources=parse_csv_arg(args.exclude_sources),
        include_pair_ids_path=resolve_project_path(project_dir, args.include_pair_ids) if args.include_pair_ids else None,
        exclude_pair_ids_path=resolve_project_path(project_dir, args.exclude_pair_ids) if args.exclude_pair_ids else None,
        drug_embedding_npz=drug_embedding_path,
        target_embedding_npz=target_embedding_path,
        frozen_feature_dim=cfg.frozen_feature_dim,
        community_summary_path=resolve_project_path(project_dir, args.community_summary_path) if args.community_summary_path else None,
        community_feature_dim=args.community_feature_dim if args.community_summary_path else max(int(cfg.raw_feature_dim) - 10, 0),
        dta_norm_path=resolve_project_path(project_dir, args.dta_norm_path) if args.dta_norm_path else "",
        strict_communities=cfg.is_v5,
        skip_invalid_rows=args.skip_invalid_rows,
        allow_hash_prefix_fallback=(
            args.allow_hash_prefix_fallback or not uses_prefix
        ),
        repeat=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_community_batch)

    labels: List[int] = []
    probs: List[float] = []
    dti_weights: List[int] = []
    dta_true_all: List[float] = []
    dta_pred_all: List[float] = []
    dta_weight_all: List[float] = []
    dta_true_measured: List[float] = []
    dta_pred_measured: List[float] = []
    source_all: List[str] = []
    pred_rows: List[Dict] = []
    aux_values: Dict[str, List[float]] = {
        "routing_entropy": [],
        "routing_max_prob": [],
        "routing_margin": [],
        "poisson_kl": [],
        "laplace_kl": [],
        "latent_edge_density": [],
        "latent_expected_edge_density": [],
        "latent_density_penalty": [],
        "laplace_location_abs_mean": [],
        "latent_bias_scale": [],
        "observed_edge_density": [],
        "graph_context_norm": [],
        "route_swap_changed": [],
        "latent_weighted_activity": [],
        "latent_location_density": [],
        "latent_sample_nonzero_probability": [],
    }
    embedding_z = []
    embedding_graph = []
    start = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model(batch)
            p = torch.sigmoid(out["dti_logits"] / getattr(args, "temperature", 1.0)).detach().cpu()
            dta = out["dta_pred"].detach().cpu()
            y = batch["dti_label"].detach().cpu()
            yt = batch["dta_label"].detach().cpu()
            supervised = batch["dti_weight"].detach().cpu().tolist()
            dta_weight = batch["dta_weight"].detach().cpu()
            aux_batch = {}
            for name in aux_values:
                if name in out:
                    aux_batch[name] = out[name].detach().cpu().tolist()
                else:
                    aux_batch[name] = [float("nan")] * len(y)
            if args.embeddings_output:
                embedding_z.append(out["z_dp"].detach().cpu())
                embedding_graph.append(out["h_graph"].detach().cpu())
            meta = {
                "unified_pair_id": batch.get("unified_pair_id", [""] * len(y)),
                "source": batch.get("source", [""] * len(y)),
                "affinity_type": batch.get("affinity_type", [""] * len(y)),
                "affinity_rule": batch.get("affinity_rule", [""] * len(y)),
                "drug_id": batch.get("drug_id", [""] * len(y)),
                "target_id": batch.get("target_id", [""] * len(y)),
            }
            for row_i, (yi, pi, ti, pred, weight) in enumerate(
                zip(
                    y.tolist(),
                    p.tolist(),
                    yt.tolist(),
                    dta.tolist(),
                    dta_weight.tolist(),
                )
            ):
                dti_weights.append(int(supervised[row_i]))
                lab = int(yi >= 0.5) if supervised[row_i] else -1
                labels.append(lab)
                probs.append(float(pi))
                source_all.append(str(meta["source"][row_i]))
                dta_true_all.append(float(ti))
                dta_pred_all.append(float(pred))
                dta_weight_all.append(float(weight))
                for name in aux_values:
                    aux_values[name].append(float(aux_batch[name][row_i]))
                if args.predictions_output:
                    pred_rows.append({
                        "unified_pair_id": meta["unified_pair_id"][row_i],
                        "source": meta["source"][row_i],
                        "affinity_type": meta["affinity_type"][row_i],
                        "affinity_rule": meta["affinity_rule"][row_i],
                        "drug_id": meta["drug_id"][row_i],
                        "target_id": meta["target_id"][row_i],
                        "dti_label": lab,
                        "dti_weight": dti_weights[-1],
                        "dti_probability": float(pi),
                        "dta_label": float(ti),
                        "dta_prediction": float(pred),
                        "dta_weight": float(weight),
                        "routing_entropy": float(aux_batch["routing_entropy"][row_i]),
                        "routing_max_prob": float(aux_batch["routing_max_prob"][row_i]),
                        "routing_margin": float(aux_batch["routing_margin"][row_i]),
                        "poisson_kl": float(aux_batch["poisson_kl"][row_i]),
                        "laplace_kl": float(aux_batch["laplace_kl"][row_i]),
                        "latent_edge_density": float(aux_batch["latent_edge_density"][row_i]),
                        "latent_expected_edge_density": float(aux_batch["latent_expected_edge_density"][row_i]),
                        "latent_density_penalty": float(aux_batch["latent_density_penalty"][row_i]),
                        "laplace_location_abs_mean": float(aux_batch["laplace_location_abs_mean"][row_i]),
                        "latent_bias_scale": float(aux_batch["latent_bias_scale"][row_i]),
                        "observed_edge_density": float(aux_batch["observed_edge_density"][row_i]),
                        "graph_context_norm": float(aux_batch["graph_context_norm"][row_i]),
                    })
                if weight > 0:
                    dta_true_measured.append(float(ti))
                    dta_pred_measured.append(float(pred))
            if args.max_samples and len(labels) >= args.max_samples:
                break
    if not labels:
        raise RuntimeError("evaluation dataset produced no samples")
    all_labels, all_probs = labels, probs
    labels = [y for y, w in zip(all_labels, dti_weights) if w]
    probs = [p for p, w in zip(all_probs, dti_weights) if w]
    cls = classification_at_threshold(labels, probs, args.threshold)
    best_cls = best_f1_threshold(labels, probs)
    training = ckpt.get("training_config") or {}
    dta_metrics = regression_metrics(dta_true_measured, dta_pred_measured)
    dta_metrics["excluded_unmeasured_rows"] = len(dta_true_all) - len(
        dta_true_measured
    )
    metrics = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step"),
        "model_variant": cfg.model_variant,
        "model_config": vars(cfg),
        "training_seed": (ckpt.get("training_config") or {}).get("seed"),
        "checkpoint_architecture_version": checkpoint_version,
        "legacy_checkpoint": is_legacy,
        "data_paths": [str(p) for p in paths],
        "max_samples": args.max_samples,
        "trained_with_affinity": bool(training.get("lambda_dta", 1)),
        "dta_normalization_path": (
            str(resolve_project_path(project_dir, args.dta_norm_path))
            if args.dta_norm_path
            else None
        ),
        "num_samples": len(all_labels),
        "num_dti_samples": len(labels),
        "num_dti_unknown": len(all_labels) - len(labels),
        "num_positive": sum(labels),
        "num_negative": len(labels) - sum(labels),
        "elapsed_sec": round(time.time() - start, 2),
        "dti": {
            "threshold": args.threshold,
            **cls,
            "auroc": finite(auroc(labels, probs)),
            "auprc": finite(auprc(labels, probs)),
            "best_f1_threshold": best_cls,
            "positive_rate": sum(labels) / max(len(labels), 1),
            "predicted_positive_rate": (cls["tp"] + cls["fp"]) / max(len(labels), 1),
            "calibration": calibration_metrics(
                labels,
                probs,
                n_bins=args.calibration_bins,
            ),
        } if labels else None,
        "dta_measured": dta_metrics if training.get("lambda_dta", 1) else None,
        "note": "Quick sample evaluation on pair graph artifacts. It is not a strict held-out benchmark unless the selected shard was excluded from training.",
    }
    for name, vals in aux_values.items():
        finite_vals = [v for v in vals if math.isfinite(v)]
        if finite_vals:
            metrics[name] = {
                "mean": sum(finite_vals) / len(finite_vals),
                "min": min(finite_vals),
                "max": max(finite_vals),
            }
    if args.predictions_output:
        pred_path = resolve_project_path(find_project_dir(), args.predictions_output)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        if pred_path.suffix.lower() == ".csv":
            with pred_path.open("w", newline="", encoding="utf-8") as fh:
                fieldnames = [
                    "unified_pair_id",
                    "source",
                    "affinity_type",
                    "affinity_rule",
                    "drug_id",
                    "target_id",
                    "dti_label",
                    "dti_weight",
                    "dti_probability",
                    "dta_label",
                    "dta_prediction",
                    "dta_weight",
                    "routing_entropy",
                    "routing_max_prob",
                    "routing_margin",
                    "poisson_kl",
                    "laplace_kl",
                    "latent_edge_density",
                    "latent_expected_edge_density",
                    "latent_density_penalty",
                    "laplace_location_abs_mean",
                    "latent_bias_scale",
                    "observed_edge_density",
                    "graph_context_norm",
                ]
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(pred_rows)
        else:
            import numpy as np

            np.savez_compressed(
                pred_path,
                unified_pair_id=np.array([r["unified_pair_id"] for r in pred_rows], dtype=str),
                source=np.array([r["source"] for r in pred_rows], dtype=str),
                affinity_type=np.array([r["affinity_type"] for r in pred_rows], dtype=str),
                affinity_rule=np.array([r["affinity_rule"] for r in pred_rows], dtype=str),
                drug_id=np.array([r["drug_id"] for r in pred_rows], dtype=str),
                target_id=np.array([r["target_id"] for r in pred_rows], dtype=str),
                dti_weight=np.array(dti_weights, dtype=np.int8),
                dti_label=np.array([r["dti_label"] for r in pred_rows], dtype=np.int8),
                dti_probability=np.array([r["dti_probability"] for r in pred_rows], dtype=np.float32),
                dta_label=np.array([r["dta_label"] for r in pred_rows], dtype=np.float32),
                dta_prediction=np.array([r["dta_prediction"] for r in pred_rows], dtype=np.float32),
                dta_weight=np.array([r["dta_weight"] for r in pred_rows], dtype=np.float32),
                routing_entropy=np.array([r["routing_entropy"] for r in pred_rows], dtype=np.float32),
                routing_max_prob=np.array([r["routing_max_prob"] for r in pred_rows], dtype=np.float32),
                routing_margin=np.array([r["routing_margin"] for r in pred_rows], dtype=np.float32),
                poisson_kl=np.array([r["poisson_kl"] for r in pred_rows], dtype=np.float32),
                laplace_kl=np.array([r["laplace_kl"] for r in pred_rows], dtype=np.float32),
                latent_edge_density=np.array([r["latent_edge_density"] for r in pred_rows], dtype=np.float32),
                latent_expected_edge_density=np.array([r["latent_expected_edge_density"] for r in pred_rows], dtype=np.float32),
                latent_density_penalty=np.array([r["latent_density_penalty"] for r in pred_rows], dtype=np.float32),
                laplace_location_abs_mean=np.array([r["laplace_location_abs_mean"] for r in pred_rows], dtype=np.float32),
                latent_bias_scale=np.array([r["latent_bias_scale"] for r in pred_rows], dtype=np.float32),
                observed_edge_density=np.array([r["observed_edge_density"] for r in pred_rows], dtype=np.float32),
                graph_context_norm=np.array([r["graph_context_norm"] for r in pred_rows], dtype=np.float32),
            )
        metrics["predictions_output"] = str(pred_path)
    if args.embeddings_output:
        import numpy as np

        emb_path = resolve_project_path(find_project_dir(), args.embeddings_output)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        z = torch.cat(embedding_z, dim=0).numpy() if embedding_z else np.zeros((0, cfg.d_model), dtype=np.float32)
        h = torch.cat(embedding_graph, dim=0).numpy() if embedding_graph else np.zeros((0, cfg.condition_dim), dtype=np.float32)
        np.savez_compressed(
            emb_path,
            z_dp=z.astype(np.float32),
            h_graph=h.astype(np.float32),
            dti_weight=np.array(dti_weights, dtype=np.int8),
            dti_label=np.array(all_labels, dtype=np.int8),
            dti_probability=np.array(all_probs, dtype=np.float32),
            dta_label=np.array(dta_true_all, dtype=np.float32),
            dta_prediction=np.array(dta_pred_all, dtype=np.float32),
            dta_weight=np.array(dta_weight_all, dtype=np.float32),
            source=np.array(source_all, dtype=str),
        )
        metrics["embeddings_output"] = str(emb_path)
    return metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="results/step7_ilora_fusion_real/latest_model.pt")
    parser.add_argument("--data-dir", default="data/03_processed/unified")
    parser.add_argument("--data-paths", default="", help="Comma-separated explicit jsonl.gz pair graph files. Overrides --data-dir.")
    parser.add_argument("--output", default="results/step7_ilora_fusion_real/eval_metrics.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--max-small-per-side", type=int, default=64)
    parser.add_argument("--max-macro-per-side", type=int, default=32)
    parser.add_argument(
        "--graph-mode",
        choices=[
            "full",
            "small_only",
            "macro_only",
            "no_bias",
            "edge_shuffle",
            "semantic_edge_shuffle",
            "community_mismatch",
            "edge_community_mismatch",
        ],
        default="full",
    )
    parser.add_argument("--include-sources", default="", help="Comma-separated source names to include while streaming.")
    parser.add_argument("--exclude-sources", default="", help="Comma-separated source names to exclude while streaming.")
    parser.add_argument("--include-pair-ids", default="", help="Optional newline/comma-first-column pair id allowlist.")
    parser.add_argument("--exclude-pair-ids", default="", help="Optional newline/comma-first-column pair id blocklist.")
    parser.add_argument("--drug-embedding-npz", default="", help="Optional cached ligand embedding npz with drug_ids/embeddings.")
    parser.add_argument("--target-embedding-npz", default="", help="Optional cached protein embedding npz with target_ids/embeddings.")
    parser.add_argument(
        "--allow-hash-prefix-fallback",
        action="store_true",
        help="Diagnostic only: allow missing prefix embeddings to use ID hashes.",
    )
    parser.add_argument("--community-summary-path", default="", help="Optional entity community summary jsonl.gz used to append per-community features.")
    parser.add_argument("--community-feature-dim", type=int, default=0, help="Number of per-community summary features appended to each token.")
    parser.add_argument("--dta-norm-path", default="", help="Path to dta_norm_params.json for per-source DTA normalization.")
    parser.add_argument("--skip-invalid-rows", action="store_true", help="Skip malformed JSONL rows instead of failing fast.")
    parser.add_argument("--allow-legacy-checkpoint", action="store_true", help="Explicitly allow labelled historical diagnostics for a pre-refactor checkpoint.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--shard", default="")
    parser.add_argument("--predictions-output", default="", help="Optional .npz or .csv file for per-sample predictions.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature scaling for DTI probability calibration.")
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--embeddings-output", default="", help="Optional .npz file for z_dp and h_graph embeddings.")
    args = parser.parse_args(argv)
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if args.calibration_bins <= 0:
        parser.error("--calibration-bins must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0 or args.max_samples < 0:
        parser.error("--num-workers and --max-samples must be non-negative")
    if args.max_small_per_side <= 0 or args.max_macro_per_side <= 0:
        parser.error("community caps must be positive")
    metrics = evaluate(args)
    out_path = resolve_project_path(find_project_dir(), args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
