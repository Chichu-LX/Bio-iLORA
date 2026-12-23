"""Project-owned Bio-LoRA adapters for frozen 7B LLM controls.

This module intentionally does not depend on PEFT.  The adapter is a small
mixture of low-rank updates whose expert weights are conditioned on biological
pair/community features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class BioLoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    num_experts: int = 4
    condition_dim: int = 16
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    last_n_layers: int = 4


class BioLoRALinear(nn.Module):
    """Frozen linear layer plus bio-conditioned LoRA expert mixture.

    Given a frozen projection W0, the update is

        y = x W0^T + sum_e r_e(c) * scale * B_e A_e x

    where c is a drug-target community condition vector and r_e(c) is a
    softmax routing distribution over adapter experts.
    """

    def __init__(self, base: nn.Linear, cfg: BioLoRAConfig) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"BioLoRALinear expects nn.Linear, got {type(base)!r}")
        if cfg.rank <= 0 or cfg.num_experts <= 0 or cfg.condition_dim <= 0:
            raise ValueError(
                "rank, num_experts, and condition_dim must be positive"
            )
        if cfg.alpha <= 0 or not 0 <= cfg.dropout < 1:
            raise ValueError("alpha must be positive and dropout must be in [0, 1)")

        self.base = base
        self.cfg = cfg
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = cfg.alpha / max(cfg.rank, 1)
        self.dropout = nn.Dropout(cfg.dropout)
        device = base.weight.device
        dtype = base.weight.dtype
        self.register_buffer("_condition", torch.zeros(1, cfg.condition_dim), persistent=False)

        self.lora_a = nn.Parameter(torch.empty(cfg.num_experts, cfg.rank, self.in_features, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.empty(cfg.num_experts, self.out_features, cfg.rank, device=device, dtype=dtype))
        self.router = nn.Sequential(
            nn.Linear(cfg.condition_dim, max(32, cfg.condition_dim * 2), device=device, dtype=dtype),
            nn.SiLU(),
            nn.Linear(max(32, cfg.condition_dim * 2), cfg.num_experts, device=device, dtype=dtype),
        )
        self.reset_parameters()
        for p in self.base.parameters():
            p.requires_grad_(False)

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)
        for module in self.router:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def set_condition(self, condition: torch.Tensor) -> None:
        self._condition = condition

    def route_weights(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        cond = self._condition
        if cond.ndim == 1:
            cond = cond.unsqueeze(0)
        if cond.shape[0] == 1 and batch_size > 1:
            cond = cond.expand(batch_size, -1)
        if cond.shape != (batch_size, self.cfg.condition_dim):
            raise ValueError(
                f"Bio-LoRA condition shape {tuple(cond.shape)} does not match "
                f"({batch_size}, {self.cfg.condition_dim})"
            )
        cond = cond.to(device=device, dtype=dtype)
        return F.softmax(self.router(cond), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_y = self.base(x)
        if self.cfg.rank <= 0:
            return base_y

        dropped = self.dropout(x)
        # expert_mid: [experts, batch, seq, rank]
        expert_mid = torch.einsum("bsi,eri->ebsr", dropped, self.lora_a)
        # expert_out: [experts, batch, seq, out]
        expert_out = torch.einsum("ebsr,eor->ebso", expert_mid, self.lora_b)
        weights = self.route_weights(x.shape[0], x.device, x.dtype)
        update = torch.einsum("be,ebso->bso", weights, expert_out)
        return base_y + update * self.scale


def _get_parent_module(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _layer_index_from_name(name: str) -> int | None:
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def inject_bio_lora(model: nn.Module, cfg: BioLoRAConfig) -> list[str]:
    """Replace selected Linear projections with BioLoRALinear.

    Only the final ``cfg.last_n_layers`` transformer blocks are modified.  This
    keeps the experiment runnable on 24 GB GPUs while still testing adapter
    adaptation in the high-level semantic layers.
    """

    for param in model.parameters():
        param.requires_grad_(False)

    layer_ids = [idx for name, _ in model.named_modules() if (idx := _layer_index_from_name(name)) is not None]
    max_layer = max(layer_ids) if layer_ids else None
    min_selected = -1 if max_layer is None else max_layer - cfg.last_n_layers + 1

    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        short_name = name.rsplit(".", 1)[-1]
        if short_name not in cfg.target_modules:
            continue
        layer_idx = _layer_index_from_name(name)
        if layer_idx is not None and layer_idx < min_selected:
            continue
        parent, child_name = _get_parent_module(model, name)
        setattr(parent, child_name, BioLoRALinear(module, cfg))
        replaced.append(name)
    return replaced


def iter_bio_lora_modules(model: nn.Module) -> Iterable[BioLoRALinear]:
    for module in model.modules():
        if isinstance(module, BioLoRALinear):
            yield module


def set_bio_lora_condition(model: nn.Module, condition: torch.Tensor) -> None:
    for module in iter_bio_lora_modules(model):
        module.set_condition(condition)


def freeze_bio_lora_adapters(model: nn.Module) -> None:
    for module in iter_bio_lora_modules(model):
        for param in module.parameters():
            param.requires_grad_(False)


def bio_lora_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
