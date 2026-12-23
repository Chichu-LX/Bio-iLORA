"""Dynamic LoRA layers for the Community Transformer Fusion Backbone."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class DynamicLoRALinear(nn.Module):
    """Pair-conditioned LoRA for a linear projection.

    The base linear layer is kept explicit. Matrix B is shared and trainable;
    matrix A is generated from the pair graph embedding for each batch item.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1,
        condition_dim: int = 256,
        bias: bool = True,
        freeze_base: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = alpha / max(rank, 1)
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.B = nn.Parameter(torch.empty(out_features, rank))
        self.hyper_a = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, rank * in_features),
        )
        nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        nn.init.zeros_(self.hyper_a[-1].weight)
        nn.init.zeros_(self.hyper_a[-1].bias)
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Forward.

        Args:
            x: [B, N, in_features]
            condition: [B, condition_dim]
        """
        base_out = self.base(x)
        x_drop = self.dropout(x)
        A = self.hyper_a(condition).view(x.shape[0], self.rank, self.in_features)
        low = torch.einsum("bni,bri->bnr", x_drop, A)
        update = torch.einsum("bnr,or->bno", low, self.B) * self.scaling
        return base_out + update


class StaticLoRALinear(nn.Module):
    """Static LoRA baseline for ablation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1,
        bias: bool = True,
        freeze_base: bool = False,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.A = nn.Parameter(torch.zeros(rank, in_features))
        self.B = nn.Parameter(torch.empty(out_features, rank))
        self.scaling = alpha / max(rank, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.dropout(x), self.A), self.B) * self.scaling
        return self.base(x) + update


class RoutingLoRALinear(nn.Module):
    """Mixture-of-LoRA experts routed by the pair/community condition."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.1,
        condition_dim: int = 256,
        num_experts: int = 4,
        bias: bool = True,
        freeze_base: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.num_experts = num_experts
        self.scaling = alpha / max(rank, 1)
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.zeros(num_experts, rank, in_features))
        self.B = nn.Parameter(torch.empty(num_experts, out_features, rank))
        self.router = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, num_experts),
        )
        nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_drop = self.dropout(x)
        route = torch.softmax(self.router(condition), dim=-1)
        self.last_route = route.detach()
        low = torch.einsum("bni,eri->bner", x_drop, self.A)
        # Gate before projecting to avoid an expert-by-output activation.
        weighted = low * route[:, None, :, None]
        mixed = torch.einsum("bner,eor->bno", weighted, self.B) * self.scaling
        return base_out + mixed
