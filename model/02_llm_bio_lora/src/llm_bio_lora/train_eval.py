"""Train/evaluate custom Bio-LoRA adapters on frozen 7B LLMs.

This experiment is a control for the main Community Transformer Bio-iLORA:
the LLM receives structured biological community prompts, while our own
Bio-LoRA adapters are mounted on the final attention projections.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, mean_squared_error, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from .custom_bio_lora import (
    BioLoRAConfig,
    bio_lora_trainable_parameters,
    freeze_bio_lora_adapters,
    inject_bio_lora,
    iter_bio_lora_modules,
    set_bio_lora_condition,
)
from .dataset import Collator, PairPromptDataset, load_pair_examples


class LLMJointPredictor(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        lora_cfg: BioLoRAConfig,
        mode: str,
        dtype: torch.dtype,
        device_map: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.backbone.config.use_cache = False
        replaced = inject_bio_lora(self.backbone, lora_cfg)
        if not replaced:
            raise RuntimeError("No target modules were replaced by Bio-LoRA. Check model architecture/module names.")
        self.replaced_modules = replaced
        hidden_size = int(getattr(self.backbone.config, "hidden_size"))
        self.condition_norm = nn.LayerNorm(lora_cfg.condition_dim)
        self.condition_proj = nn.Sequential(
            nn.Linear(lora_cfg.condition_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.dti_head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size // 4), nn.SiLU(), nn.Linear(hidden_size // 4, 1))
        self.dta_head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size // 4), nn.SiLU(), nn.Linear(hidden_size // 4, 1))

        if mode == "unfinetuned_lora":
            freeze_bio_lora_adapters(self.backbone)
        elif mode != "bio_lora":
            raise ValueError(f"unknown mode: {mode}")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        head_device = next(self.dti_head.parameters()).device
        condition = self.condition_norm(condition.to(head_device).float())
        set_bio_lora_condition(self.backbone, condition)
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs.hidden_states[-1]
        mask = attention_mask.unsqueeze(-1).to(device=hidden.device, dtype=hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        pooled = pooled.to(head_device).float()
        pooled = pooled + self.condition_proj(condition)
        return {
            "dti_logit": self.dti_head(pooled).squeeze(-1),
            "affinity": self.dta_head(pooled).squeeze(-1),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--mode", choices=["bio_lora", "unfinetuned_lora"], required=True)
    parser.add_argument("--train-path", default="data/05_splits/step7/unified_train.jsonl.gz")
    parser.add_argument("--valid-path", default="data/05_splits/step7/unified_valid.jsonl.gz")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-train-examples", type=int, default=40000)
    parser.add_argument("--max-valid-examples", type=int, default=20000)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--head-learning-rate", type=float, default=5e-4)
    parser.add_argument("--lambda-dta", type=float, default=0.05)
    parser.add_argument("--dta-huber-beta", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--last-n-layers", type=int, default=4)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--device-map", default="none", help="Use 'auto' for multi-GPU sharded 14B fallback; default loads on one GPU.")
    parser.add_argument("--balance-dti", action="store_true")
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def compute_metrics(
    y: np.ndarray,
    score: np.ndarray,
    affinity_true: np.ndarray,
    affinity_pred: np.ndarray,
) -> dict[str, float | int | None]:
    prob = 1.0 / (1.0 + np.exp(-np.clip(score, -80.0, 80.0)))
    pred = (prob >= 0.5).astype(int)
    metrics: dict[str, float | int | None] = {}
    if len(np.unique(y)) > 1:
        metrics["auroc"] = float(roc_auc_score(y, prob))
        metrics["auprc"] = float(average_precision_score(y, prob))
    else:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")
    metrics["f1"] = float(f1_score(y, pred, zero_division=0))
    metrics["dta_num_samples"] = int(len(affinity_true))
    if len(affinity_true):
        metrics["rmse"] = float(
            math.sqrt(mean_squared_error(affinity_true, affinity_pred))
        )
        metrics["mae"] = float(mean_absolute_error(affinity_true, affinity_pred))
    else:
        metrics["rmse"] = None
        metrics["mae"] = None
    if (
        len(affinity_true) > 1
        and np.std(affinity_true) > 1e-8
        and np.std(affinity_pred) > 1e-8
    ):
        metrics["pearson"] = float(
            np.corrcoef(affinity_true, affinity_pred)[0, 1]
        )
    else:
        metrics["pearson"] = None
    metrics["n"] = int(len(y))
    metrics["positive"] = int(y.sum())
    metrics["negative"] = int(len(y) - y.sum())
    return metrics


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items() if name in trainable_names}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float | int | None], dict[str, np.ndarray]]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    aff_p: list[np.ndarray] = []
    aff_y: list[np.ndarray] = []
    dti_w: list[np.ndarray] = []
    aff_w: list[np.ndarray] = []
    pair_ids: list[str] = []
    sources: list[str] = []
    for batch in loader:
        pair_ids.extend(batch["pair_id"])
        sources.extend(batch["source"])
        batch = move_batch(batch, device)
        out = model(batch["input_ids"], batch["attention_mask"], batch["condition"])
        logits.append(out["dti_logit"].float().cpu().numpy())
        dti_w.append(batch["dti_weight"].cpu().numpy())
        labels.append(batch["dti_label"].float().cpu().numpy())
        aff_p.append(out["affinity"].float().cpu().numpy())
        aff_y.append(batch["affinity_label"].float().cpu().numpy())
        aff_w.append(batch["dta_weight"].float().cpu().numpy())
    if not labels:
        raise ValueError("validation loader produced no examples")
    y = np.concatenate(labels)
    score = np.concatenate(logits)
    affinity_true = np.concatenate(aff_y)
    affinity_pred = np.concatenate(aff_p)
    affinity_weight = np.concatenate(aff_w)
    measured = affinity_weight > 0
    known = np.concatenate(dti_w) > 0
    metrics = compute_metrics(
        y[known],
        score[known],
        affinity_true[measured],
        affinity_pred[measured],
    )
    arrays = {
        "pair_id": np.array(pair_ids),
        "source": np.array(sources),
        "dti_label": np.where(known, y, -1),
        "dti_weight": known.astype(int),
        "dti_logit": score,
        "dti_prob": 1.0 / (1.0 + np.exp(-np.clip(score, -80.0, 80.0))),
        "affinity_label": affinity_true,
        "affinity_pred": affinity_pred,
        "dta_weight": affinity_weight,
    }
    return metrics, arrays


def save_predictions(out_dir: Path, stem: str, arrays: dict[str, np.ndarray]) -> None:
    np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
    with (out_dir / f"{stem}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", "source", "dti_label", "dti_weight", "dti_prob", "affinity_label", "affinity_pred", "dta_weight"])
        for i in range(len(arrays["dti_label"])):
            writer.writerow([
                arrays["pair_id"][i],
                arrays["source"][i],
                float(arrays["dti_label"][i]),
                int(arrays["dti_weight"][i]),
                float(arrays["dti_prob"][i]),
                float(arrays["affinity_label"][i]),
                float(arrays["affinity_pred"][i]),
                float(arrays["dta_weight"][i]),
            ])


def train() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("--batch-size and --grad-accum must be positive")
    if args.epochs <= 0 or args.max_steps <= 0:
        raise ValueError("--epochs and --max-steps must be positive")
    if args.learning_rate <= 0 or args.head_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    if args.lambda_dta < 0 or args.dta_huber_beta <= 0:
        raise ValueError("--lambda-dta must be non-negative and Huber beta positive")
    if (
        args.rank <= 0
        or args.alpha <= 0
        or args.num_experts <= 0
        or args.last_n_layers <= 0
    ):
        raise ValueError("Bio-LoRA rank/alpha/experts/layers must be positive")
    if not [x.strip() for x in args.target_modules.split(",") if x.strip()]:
        raise ValueError("--target-modules must contain at least one module name")
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_examples = load_pair_examples(args.train_path, args.max_train_examples, args.seed, args.balance_dti)
    valid_examples = load_pair_examples(args.valid_path, args.max_valid_examples, args.seed + 1, False)
    if not train_examples or not valid_examples:
        raise ValueError(
            "training and validation datasets must both contain examples"
        )
    with (out_dir / "data_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "sampling": "reservoir_v1",
                "seed": args.seed,
                "balance_dti": args.balance_dti,
                "train_path": args.train_path,
                "valid_path": args.valid_path,
                "train_examples": len(train_examples),
                "valid_examples": len(valid_examples),
                "balance_dti": args.balance_dti,
                "max_length": args.max_length,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    collator = Collator(tokenizer)
    train_loader = DataLoader(PairPromptDataset(train_examples, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    valid_loader = DataLoader(PairPromptDataset(valid_examples, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    lora_cfg = BioLoRAConfig(
        rank=args.rank,
        alpha=args.alpha,
        num_experts=args.num_experts,
        condition_dim=16,
        last_n_layers=args.last_n_layers,
        target_modules=tuple(x.strip() for x in args.target_modules.split(",") if x.strip()),
    )
    device_map = None if args.device_map == "none" else args.device_map
    model = LLMJointPredictor(args.model_name_or_path, lora_cfg, args.mode, dtype=dtype, device_map=device_map, trust_remote_code=args.trust_remote_code)
    if device_map is None:
        model.to(device)
    else:
        model.condition_norm.to(device)
        model.condition_proj.to(device)
        model.dti_head.to(device)
        model.dta_head.to(device)

    adapter_modules = list(iter_bio_lora_modules(model.backbone))
    trainable = bio_lora_trainable_parameters(model)
    metadata = {
        "model_label": args.model_label,
        "model_name_or_path": args.model_name_or_path,
        "mode": args.mode,
        "custom_lora": True,
        "uses_peft": False,
        "replaced_modules": model.replaced_modules,
        "num_replaced_modules": len(model.replaced_modules),
        "adapter_modules": len(adapter_modules),
        "trainable_parameters": trainable,
        "lora_config": lora_cfg.__dict__,
        "dtype": str(dtype),
        "device": str(device),
        "device_map": args.device_map,
    }
    with (out_dir / "experiment_config.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    head_params = []
    adapter_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".backbone." in f".{name}.":
            adapter_params.append(param)
        else:
            head_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": args.learning_rate},
            {"params": head_params, "lr": args.head_learning_rate},
        ],
        weight_decay=0.01,
    )
    requested_micro_steps = max(
        1,
        int(math.ceil(len(train_loader) * args.epochs)),
    )
    micro_step_budget = min(
        requested_micro_steps,
        args.max_steps * args.grad_accum,
    )
    total_steps = int(math.ceil(micro_step_budget / args.grad_accum))
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)

    history_path = out_dir / "train_history.jsonl"
    history_path.write_text("", encoding="utf-8")
    best_metrics: dict[str, float | int | None] | None = None
    best_auprc = -1.0
    step = 0
    micro_step = 0
    accum_loss = 0.0
    accum_count = 0
    pending_microbatches = 0
    model.train()
    start_time = time.time()
    optimizer.zero_grad(set_to_none=True)
    while micro_step < micro_step_budget:
        for batch in train_loader:
            batch = move_batch(batch, device)
            out = model(batch["input_ids"], batch["attention_mask"], batch["condition"])
            dti_weight = batch["dti_weight"]
            raw_bce = F.binary_cross_entropy_with_logits(out["dti_logit"].float(), batch["dti_label"].float(), reduction="none")
            bce = (raw_bce * dti_weight).sum() / dti_weight.sum().clamp_min(1)
            dta_values = F.smooth_l1_loss(
                out["affinity"].float(),
                batch["affinity_label"].float(),
                reduction="none",
                beta=args.dta_huber_beta,
            )
            dta_weight = batch["dta_weight"].float()
            dta_loss = (
                dta_values * dta_weight
            ).sum() / dta_weight.sum().clamp_min(1.0)
            loss = bce + args.lambda_dta * dta_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at micro-step {micro_step + 1}"
                )
            (loss / args.grad_accum).backward()
            accum_loss += float(loss.detach().cpu())
            accum_count += 1
            micro_step += 1
            pending_microbatches += 1
            final_partial = micro_step >= micro_step_budget
            if pending_microbatches < args.grad_accum and not final_partial:
                continue

            if pending_microbatches < args.grad_accum:
                gradient_rescale = args.grad_accum / pending_microbatches
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(gradient_rescale)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            pending_microbatches = 0
            step += 1
            if step % max(args.eval_every, 1) == 0 or step == total_steps:
                metrics, validation_arrays = evaluate(model, valid_loader, device)
                metrics.update(
                    {
                        "step": step,
                        "micro_step": micro_step,
                        "train_loss_window": accum_loss / max(accum_count, 1),
                        "elapsed_sec": time.time() - start_time,
                    }
                )
                with history_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                auprc = metrics.get("auprc")
                if (
                    isinstance(auprc, float)
                    and math.isfinite(auprc)
                    and auprc > best_auprc
                ):
                    best_auprc = auprc
                    best_metrics = metrics
                    torch.save(
                        {
                            "trainable_state": trainable_state_dict(model),
                            "args": vars(args),
                            "metrics": metrics,
                            "metadata": metadata,
                        },
                        out_dir / "best_model.pt",
                    )
                    if args.save_predictions:
                        save_predictions(out_dir, "predictions_valid_best", validation_arrays)
                accum_loss = 0.0
                accum_count = 0
                model.train()
            if micro_step >= micro_step_budget:
                break

    final_metrics, arrays = evaluate(model, valid_loader, device)
    final_metrics.update({"step": step, "micro_step": micro_step, "elapsed_sec": time.time() - start_time})
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"final": final_metrics, "best": best_metrics or final_metrics, "metadata": metadata}, handle, ensure_ascii=False, indent=2)
    if best_metrics is None:
        torch.save(
            {
                "trainable_state": trainable_state_dict(model),
                "args": vars(args),
                "metrics": final_metrics,
                "metadata": metadata,
            },
            out_dir / "best_model.pt",
        )
    if args.save_predictions:
        save_predictions(out_dir, "predictions_valid", arrays)
        if best_metrics is None:
            save_predictions(out_dir, "predictions_valid_best", arrays)
    print(json.dumps({"final": final_metrics, "best": best_metrics or final_metrics, "output_dir": str(out_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    train()
