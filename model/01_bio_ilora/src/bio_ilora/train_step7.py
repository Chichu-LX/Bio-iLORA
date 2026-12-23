"""Train or smoke-test Step 7 iLORA fusion backbone."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from tempfile import NamedTemporaryFile
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, random_split

from .dataset import (
    FORCED_ZERO_AFFINITY_RULE_ID,
    PairGraphIterableDataset,
    SyntheticCommunityDataset,
    collate_community_batch,
    discover_pair_graph_paths,
)
from . import edge_routing
from .model import ACTIVE_MODEL_VARIANTS, CommunityTransformerFusion, PREFIX_MODEL_VARIANTS, Step7Config


def find_project_dir() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "model").exists() and (parent / "data").exists():
            return parent
    return Path.cwd()


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank0() -> bool:
    return not is_dist() or dist.get_rank() == 0


def setup_distributed(args):
    if "RANK" not in os.environ:
        return torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return torch.device(f"cuda:{local_rank}")


def cleanup_distributed() -> None:
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def parse_csv_arg(value: str) -> list[str]:
    return [x.strip() for x in str(value or "").split(",") if x.strip()]


def resolve_project_path(project_dir: Path, value: str | Path) -> Path:
    path = Path(str(value).strip()).expanduser()
    return path if path.is_absolute() else project_dir / path


def resolve_optional_project_path(
    project_dir: Path,
    value: str,
) -> Path | None:
    return resolve_project_path(project_dir, value) if value else None


def reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if is_dist():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / dist.get_world_size()
    return value


def set_seed(seed: int) -> None:
    if seed <= 0:
        return
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def effective_dta_weight(batch: dict[str, torch.Tensor], negative_weight: float) -> torch.Tensor:
    forced_zero = batch["affinity_rule_id"].eq(FORCED_ZERO_AFFINITY_RULE_ID)
    return torch.where(
        forced_zero,
        torch.full_like(batch["dta_weight"], float(negative_weight)),
        batch["dta_weight"],
    )


def masked_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """DDP averages gradients, so each rank contributes world_size / total_weight."""
    count = weights.sum().detach()
    if is_dist():
        dist.all_reduce(count)
    scale = dist.get_world_size() if is_dist() else 1
    return (values * weights).sum() * scale / torch.where(count > 0, count, torch.ones_like(count))


def dta_loss_values(pred: torch.Tensor, target: torch.Tensor, loss_type: str, huber_beta: float) -> torch.Tensor:
    if loss_type == "huber":
        return torch.nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=huber_beta)
    return (pred - target) ** 2


def latent_regularization(
    out: dict[str, torch.Tensor],
    poisson_weight: float = 1.0,
    laplace_weight: float = 0.1,
    density_weight: float = 0.01,
) -> torch.Tensor:
    if "poisson_kl" in out and "laplace_kl" in out:
        density = out.get(
            "latent_density_penalty",
            torch.zeros_like(out["poisson_kl"]),
        ).mean()
        return poisson_weight * out["poisson_kl"].mean() + laplace_weight * out["laplace_kl"].mean() + density_weight * density
    device = out["dti_logits"].device
    return torch.zeros((), dtype=out["dti_logits"].dtype, device=device)


def train_smoke(args) -> None:
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    raw_feature_dim = args.raw_feature_dim if args.raw_feature_dim > 0 else (20 if args.model_variant == edge_routing.VARIANT else 10)
    cfg = Step7Config(
        raw_feature_dim=raw_feature_dim,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        num_lora_experts=args.num_lora_experts,
        latent_graph_dim=args.latent_graph_dim,
        model_variant=args.model_variant,
        entity_prefix_dropout=args.entity_prefix_dropout,
        route_mode=args.route_mode,
        route_width=args.route_width,
        standardize_endpoints=args.standardize_endpoints,
        disable_observed_attention=args.disable_observed_attention,
        source_blind=args.source_blind,
        disable_degree_features=args.disable_degree_features,
        latent_edge_threshold=args.latent_edge_threshold,
        latent_density_target=args.latent_density_target,
        latent_bias_scale_init=args.latent_bias_scale_init,
    )
    dataset = SyntheticCommunityDataset(size=args.samples, max_tokens=args.max_tokens, feature_dim=cfg.raw_feature_dim)
    train_size = int(len(dataset) * 0.8)
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_community_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_community_batch)
    model = CommunityTransformerFusion(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = to_device(batch, device)
            out = model(batch)
            loss_dti = masked_mean(bce(out["dti_logits"], batch["dti_label"]), batch["dti_weight"])
            weight = effective_dta_weight(batch, args.dta_negative_weight)
            loss_dta = masked_mean(dta_loss_values(out["dta_pred"], batch["dta_label"], args.dta_loss, args.dta_huber_beta), weight)
            loss_latent = latent_regularization(out, args.latent_poisson_weight, args.latent_laplace_weight, args.latent_density_weight)
            loss = args.lambda_dti * loss_dti + args.lambda_dta * loss_dta + args.lambda_latent * loss_latent
            optim.zero_grad()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite smoke-training loss: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += float(loss.item())
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = to_device(batch, device)
                out = model(batch)
                loss_dti = masked_mean(bce(out["dti_logits"], batch["dti_label"]), batch["dti_weight"])
                weight = effective_dta_weight(batch, args.dta_negative_weight)
                loss_dta = masked_mean(dta_loss_values(out["dta_pred"], batch["dta_label"], args.dta_loss, args.dta_huber_beta), weight)
                loss_latent = latent_regularization(out, args.latent_poisson_weight, args.latent_laplace_weight, args.latent_density_weight)
                val_total += float((args.lambda_dti * loss_dti + args.lambda_dta * loss_dta + args.lambda_latent * loss_latent).item())
        row = {"epoch": epoch, "train_loss": total / max(len(train_loader), 1), "val_loss": val_total / max(len(val_loader), 1)}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out_dir = resolve_project_path(find_project_dir(), args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": cfg.__dict__,
            "training_config": vars(args),
        },
        out_dir / "smoke_model.pt",
    )
    print(json.dumps({"status": "ok", "out_dir": str(out_dir)}, indent=2), flush=True)


def _atomic_save(payload: dict, destination: Path) -> None:
    """Keep the previous checkpoint readable even if serialization fails."""
    with NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".pt") as f:
        tmp = Path(f.name)
    try:
        torch.save(payload, tmp)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def save_checkpoint(args, model, optim, cfg: Step7Config, out_dir: Path, step: int, history: list[dict]) -> None:
    if not rank0():
        return
    raw_model = model.module if hasattr(model, "module") else model
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_save(
        {
            "step": step,
            "model_state": raw_model.state_dict(),
            "optimizer_state": optim.state_dict(),
            "config": cfg.__dict__,
            "training_config": vars(args),
            "history": history,
        },
        out_dir / f"checkpoint_step_{step:08d}.pt",
    )
    (out_dir / "train_history.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in history) + "\n",
        encoding="utf-8",
    )
    _atomic_save(
        {
            "model_state": raw_model.state_dict(),
            "config": cfg.__dict__,
            "training_config": vars(args),
            "step": step,
        },
        out_dir / "latest_model.pt",
    )


def model_parameter_report(model: nn.Module) -> dict[str, int | float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "trainable_ratio": float(trainable / max(total, 1)),
    }


def train_real(args) -> None:
    set_seed(args.seed)
    device = setup_distributed(args)
    if is_dist() and (not args.repeat_data or args.max_steps <= 0):
        raise ValueError(
            "Distributed iterable training requires --repeat-data and a positive "
            "--max-steps so every rank performs the same number of backward calls."
        )
    project_dir = find_project_dir()
    if args.data_paths:
        paths = [
            resolve_project_path(project_dir, value)
            for value in args.data_paths.split(",")
            if value.strip()
        ]
        data_location = ", ".join(str(path) for path in paths)
    else:
        data_dir = resolve_project_path(project_dir, args.data_dir)
        paths = discover_pair_graph_paths(data_dir)
        data_location = str(data_dir)
    if not paths:
        raise FileNotFoundError(f"No pair graph shards found at {data_location}")
    missing_paths = [str(path) for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Pair graph files not found: {missing_paths}")
    if rank0():
        print(json.dumps({"event": "data_paths", "paths": [str(p) for p in paths]}, ensure_ascii=False), flush=True)

    raw_feature_dim = args.raw_feature_dim if args.raw_feature_dim > 0 else 10 + (args.community_feature_dim if args.community_summary_path else 0)
    cfg = Step7Config(
        raw_feature_dim=raw_feature_dim,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        dropout=args.dropout,
        num_lora_experts=args.num_lora_experts,
        latent_graph_dim=args.latent_graph_dim,
        model_variant=args.model_variant,
        entity_prefix_dropout=args.entity_prefix_dropout,
        route_mode=args.route_mode,
        route_width=args.route_width,
        standardize_endpoints=args.standardize_endpoints,
        disable_observed_attention=args.disable_observed_attention,
        source_blind=args.source_blind,
        disable_degree_features=args.disable_degree_features,
        latent_edge_threshold=args.latent_edge_threshold,
        latent_density_target=args.latent_density_target,
        latent_bias_scale_init=args.latent_bias_scale_init,
    )
    drug_embedding_path = resolve_optional_project_path(
        project_dir, args.drug_embedding_npz
    )
    target_embedding_path = resolve_optional_project_path(
        project_dir, args.target_embedding_npz
    )
    uses_prefix = cfg.model_variant in PREFIX_MODEL_VARIANTS
    if (
        uses_prefix
        and not args.allow_hash_prefix_fallback
        and (drug_embedding_path is None or target_embedding_path is None)
    ):
        raise ValueError(
            f"{cfg.model_variant} requires both --drug-embedding-npz and "
            "--target-embedding-npz for a paper-aligned run. Use "
            "--allow-hash-prefix-fallback only for an explicitly labelled "
            "diagnostic."
        )
    cfg.check_inputs(args)
    dataset = PairGraphIterableDataset(
        paths,
        max_samples=args.max_samples,
        max_small_per_side=args.max_small_per_side,
        max_macro_per_side=args.max_macro_per_side,
        repeat=args.repeat_data,
        graph_mode=args.graph_mode,
        include_sources=parse_csv_arg(args.include_sources),
        dta_norm_path=resolve_optional_project_path(project_dir, args.dta_norm_path) or "",
        exclude_sources=parse_csv_arg(args.exclude_sources),
        include_pair_ids_path=resolve_optional_project_path(project_dir, args.include_pair_ids),
        exclude_pair_ids_path=resolve_optional_project_path(project_dir, args.exclude_pair_ids),
        drug_embedding_npz=drug_embedding_path,
        target_embedding_npz=target_embedding_path,
        frozen_feature_dim=cfg.frozen_feature_dim,
        community_summary_path=resolve_optional_project_path(project_dir, args.community_summary_path),
        community_feature_dim=args.community_feature_dim if args.community_summary_path else 0,
        strict_communities=cfg.is_v5,
        dti_only=args.lambda_dta == 0,
        skip_invalid_rows=args.skip_invalid_rows,
        allow_hash_prefix_fallback=(
            args.allow_hash_prefix_fallback or not uses_prefix
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_community_batch,
        persistent_workers=args.num_workers > 0,
    )
    model = CommunityTransformerFusion(cfg).to(device)
    if rank0():
        report = {
            "event": "model_parameters",
            "model_variant": args.model_variant,
            "seed": args.seed,
            **model_parameter_report(model),
        }
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if is_dist():
        model = DistributedDataParallel(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=args.find_unused_parameters,
        )
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_step = 0
    history: list[dict] = []
    if args.resume:
        resume_path = resolve_project_path(project_dir, args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        checkpoint_version = int(ckpt.get("config", {}).get("architecture_version", 1))
        if checkpoint_version != cfg.architecture_version:
            raise RuntimeError(
                "Refusing to resume an incompatible checkpoint: "
                f"checkpoint architecture_version={checkpoint_version}, "
                f"current={cfg.architecture_version}."
            )
        if cfg.is_v5 and Step7Config(**ckpt["config"]) != cfg:
            raise RuntimeError("V5 resume requires identical model and control settings")
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(ckpt["model_state"], strict=True)
        if "optimizer_state" in ckpt:
            optim.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0))
        history = list(ckpt.get("history", []))
        if rank0():
            print(json.dumps({"event": "resumed", "path": str(resume_path), "start_step": start_step}, ensure_ascii=False), flush=True)
    if args.max_steps and start_step >= args.max_steps:
        if rank0():
            print(
                json.dumps(
                    {
                        "status": "already_complete",
                        "mode": "train-real",
                        "step": start_step,
                        "max_steps": args.max_steps,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        cleanup_distributed()
        return
    bce = nn.BCEWithLogitsLoss(reduction="none")
    out_dir = resolve_project_path(project_dir, args.output_dir)
    start = time.time()
    model.train()
    optim.zero_grad(set_to_none=True)

    step = start_step
    accum_loss = 0.0
    accum_dti = 0.0
    accum_dta = 0.0
    accum_latent = 0.0
    accum_count = 0
    pending_microbatches = 0
    samples_seen_since_resume = 0
    supervised = torch.zeros(2, device=device, dtype=torch.long)
    num_passes = 1 if args.repeat_data else args.epochs
    batches = itertools.chain.from_iterable(loader for _ in range(num_passes))
    for batch in batches:
        step += 1
        batch = to_device(batch, device)
        samples_seen_since_resume += int(batch["dti_label"].numel())
        out = model(batch)
        loss_dti = masked_mean(bce(out["dti_logits"], batch["dti_label"]), batch["dti_weight"])
        weight = effective_dta_weight(batch, args.dta_negative_weight)
        loss_dta = masked_mean(dta_loss_values(out["dta_pred"], batch["dta_label"], args.dta_loss, args.dta_huber_beta), weight)
        supervised += torch.stack([(batch["dti_weight"] > 0).sum(), (weight > 0).sum()])
        loss_latent = latent_regularization(out, args.latent_poisson_weight, args.latent_laplace_weight, args.latent_density_weight)
        loss = args.lambda_dti * loss_dti + args.lambda_dta * loss_dta + args.lambda_latent * loss_latent
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
        (loss / args.grad_accum).backward()
        pending_microbatches += 1
        if pending_microbatches == args.grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            optim.zero_grad(set_to_none=True)
            pending_microbatches = 0
        with torch.no_grad():
            loss_mean = reduce_mean(loss.detach())
            dti_mean = reduce_mean(loss_dti.detach())
            dta_mean = reduce_mean(loss_dta.detach())
            latent_mean = reduce_mean(loss_latent.detach())
        accum_loss += float(loss_mean.item())
        accum_dti += float(dti_mean.item())
        accum_dta += float(dta_mean.item())
        accum_latent += float(latent_mean.item())
        accum_count += 1
        if step % args.log_every == 0 or step == args.max_steps:
            row = {
                "step": step,
                "loss": accum_loss / max(accum_count, 1),
                "loss_dti": accum_dti / max(accum_count, 1),
                "loss_dta": accum_dta / max(accum_count, 1),
                "loss_latent": accum_latent / max(accum_count, 1),
                "samples_seen_since_resume_per_rank": samples_seen_since_resume,
                "dti_rows_per_rank": int(supervised[0]) if args.lambda_dti else 0,
                "dta_rows_per_rank": int(supervised[1]) if args.lambda_dta else 0,
                "elapsed_sec": round(time.time() - start, 2),
                "resumed_from_step": start_step,
                "world_size": dist.get_world_size() if is_dist() else 1,
                "seed": args.seed,
                "dta_loss": args.dta_loss,
                "dta_negative_weight": args.dta_negative_weight,
            }
            history.append(row)
            if rank0():
                print(json.dumps(row, ensure_ascii=False), flush=True)
            accum_loss = accum_dti = accum_dta = accum_latent = 0.0
            accum_count = 0
        if step % args.save_every == 0 and pending_microbatches == 0:
            save_checkpoint(args, model, optim, cfg, out_dir, step, history)
        if args.max_steps and step >= args.max_steps:
            break
    if step == start_step:
        raise RuntimeError("training dataset produced no batches")
    if pending_microbatches:
        gradient_rescale = args.grad_accum / pending_microbatches
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(gradient_rescale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optim.step()
    save_checkpoint(args, model, optim, cfg, out_dir, step, history)
    if rank0():
        print(json.dumps({"status": "ok", "mode": "train-real", "steps": step, "out_dir": str(out_dir)}, ensure_ascii=False), flush=True)
    cleanup_distributed()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "train-real"], default="smoke")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-dir", default="data/03_processed/unified")
    parser.add_argument("--data-paths", default="", help="Comma-separated explicit jsonl.gz pair graph files. Overrides --data-dir.")
    parser.add_argument("--output-dir", default="results/step7_ilora_fusion_real")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32)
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
    parser.add_argument("--repeat-data", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help=(
            "Number of complete data passes for finite train-real streams "
            "(and smoke epochs). Repeated streams are controlled by --max-steps."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-lora-experts", type=int, default=4)
    parser.add_argument("--latent-graph-dim", type=int, default=64)
    parser.add_argument("--raw-feature-dim", type=int, default=0, help="Raw community token dim. If 0, infer from community summary settings.")
    parser.add_argument(
        "--model-variant",
        choices=sorted(ACTIVE_MODEL_VARIANTS),
        default="v4_routing_ilora",
    )
    parser.add_argument("--route-mode", choices=edge_routing.MODES, default="paired")
    parser.add_argument("--standardize-endpoints", action="store_true")
    parser.add_argument("--route-width", type=int, default=32)
    parser.add_argument("--disable-observed-attention", action="store_true")
    parser.add_argument("--source-blind", action="store_true")
    parser.add_argument("--disable-degree-features", action="store_true")
    parser.add_argument("--find-unused-parameters", action="store_true")
    parser.add_argument("--lambda-dti", type=float, default=0.5)
    parser.add_argument("--lambda-dta", type=float, default=0.5)
    parser.add_argument("--lambda-latent", type=float, default=1e-3)
    parser.add_argument("--latent-poisson-weight", type=float, default=1.0)
    parser.add_argument("--latent-laplace-weight", type=float, default=0.1)
    parser.add_argument("--latent-density-weight", type=float, default=0.01)
    parser.add_argument("--latent-edge-threshold", type=float, default=0.25)
    parser.add_argument("--latent-density-target", type=float, default=0.20)
    parser.add_argument("--latent-bias-scale-init", type=float, default=0.25)
    parser.add_argument("--dta-loss", choices=["mse", "huber"], default="huber")
    parser.add_argument("--dta-huber-beta", type=float, default=1.0)
    parser.add_argument("--dta-negative-weight", type=float, default=0.0, help="DTA loss weight for DTI-negative forced-zero rows; the paper configuration is 0.")
    parser.add_argument("--drug-embedding-npz", default="", help="Optional cached ligand embedding npz with drug_ids/embeddings.")
    parser.add_argument("--target-embedding-npz", default="", help="Optional cached protein embedding npz with target_ids/embeddings.")
    parser.add_argument(
        "--allow-hash-prefix-fallback",
        action="store_true",
        help=(
            "Allow deterministic ID-hash vectors when a prefix embedding is "
            "missing. Diagnostic only; paper-aligned real runs require complete "
            "frozen embedding caches."
        ),
    )
    parser.add_argument("--community-summary-path", default="", help="Optional entity community summary jsonl.gz used to append per-community features.")
    parser.add_argument("--community-feature-dim", type=int, default=0, help="Number of per-community summary features appended to each token.")
    parser.add_argument("--dta-norm-path", default="", help="Path to dta_norm_params.json for per-source DTA normalization.")
    parser.add_argument("--entity-prefix-dropout", type=float, default=0.0, help="Dropout applied to frozen drug/protein prefix embeddings during training.")
    parser.add_argument("--skip-invalid-rows", action="store_true", help="Skip malformed JSONL rows instead of failing fast.")
    args = parser.parse_args(argv)
    if args.d_model <= 0 or args.heads <= 0 or args.d_model % args.heads != 0:
        parser.error("--d-model must be positive and divisible by --heads")
    if args.layers <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        parser.error("--layers, --batch-size, and --epochs must be positive")
    if args.num_workers < 0 or args.max_samples < 0 or args.max_steps < 0:
        parser.error("--num-workers, --max-samples, and --max-steps must be non-negative")
    if args.max_small_per_side <= 0 or args.max_macro_per_side <= 0:
        parser.error("community caps must be positive")
    if args.grad_accum <= 0 or args.log_every <= 0 or args.save_every <= 0:
        parser.error("--grad-accum, --log-every, and --save-every must be positive")
    if args.dta_huber_beta <= 0:
        parser.error("--dta-huber-beta must be positive")
    if args.latent_edge_threshold < 0:
        parser.error("--latent-edge-threshold must be non-negative")
    if not 0 <= args.latent_density_target <= 1:
        parser.error("--latent-density-target must be in [0, 1]")
    if args.latent_bias_scale_init <= 0:
        parser.error("--latent-bias-scale-init must be positive")
    finite_nonnegative = {
        "--lambda-dti": args.lambda_dti,
        "--lambda-dta": args.lambda_dta,
        "--lambda-latent": args.lambda_latent,
        "--latent-poisson-weight": args.latent_poisson_weight,
        "--latent-laplace-weight": args.latent_laplace_weight,
        "--latent-density-weight": args.latent_density_weight,
        "--dta-negative-weight": args.dta_negative_weight,
        "--entity-prefix-dropout": args.entity_prefix_dropout,
    }
    invalid = [
        name
        for name, value in finite_nonnegative.items()
        if not math.isfinite(value) or value < 0
    ]
    if invalid:
        parser.error(f"arguments must be finite and non-negative: {invalid}")
    if args.mode == "train-real" and args.repeat_data and args.max_steps <= 0:
        parser.error("--repeat-data requires a positive --max-steps")
    if args.mode == "smoke":
        train_smoke(args)
    else:
        train_real(args)


if __name__ == "__main__":
    main()
