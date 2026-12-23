"""Observed bipartite edge controls for the multiscale router."""
from __future__ import annotations

import torch
from torch import nn


VARIANT = "v5_edge_routing_ilora"
MODES = ("none", "static", "stats", "marginal", "paired", "swap")
ENDPOINT_MODES = {"marginal", "paired", "swap"}


def swap_mass(weights: torch.Tensor) -> torch.Tensor:
    """Move equal mass between opposite corners of one 2x2 rectangle per graph.

    Deterministic stress test. Choose the largest edge, then the largest
    disjoint edge. A star has no valid switch. Ties follow flattened order.
    """
    b, n, _ = weights.shape
    idx = torch.arange(b, device=weights.device)
    first = weights.flatten(1).argmax(1)
    i, j = first // n, first % n
    nodes = torch.arange(n, device=weights.device)
    disjoint = (nodes[None, :, None] != i[:, None, None]) & (nodes[None, None, :] != j[:, None, None])
    other = (weights * disjoint).flatten(1).argmax(1)
    k, l = other // n, other % n
    mass = weights[idx, k, l] * disjoint[idx, k, l]
    result = weights.clone()
    result[idx, i, j] -= mass
    result[idx, k, l] -= mass
    result[idx, i, l] += mass
    result[idx, k, j] += mass
    return result


class EndpointSummary(nn.Module):
    """Use community features only, without side, position, degree or source IDs."""

    def __init__(self, feature_dim: int, width: int, mode: str, standardize: bool = False):
        super().__init__()
        if mode not in ENDPOINT_MODES or feature_dim <= 0:
            raise ValueError("endpoint routing needs semantic features and a valid mode")
        self.mode = mode
        self.standardize = standardize
        self.drug = nn.ModuleList(nn.Linear(feature_dim, width) for _ in range(2))
        self.protein = nn.ModuleList(nn.Linear(feature_dim, width) for _ in range(2))

    @staticmethod
    def standardize_nodes(values, mask):
        """Center each projected channel over valid nodes on one side.

        No observed edge or batch statistics enter this transform. Singleton
        sides retain their projection, since there is no pairing contrast.
        """
        w = mask.unsqueeze(-1).to(values.dtype)
        count = w.sum(1, keepdim=True)
        mean = (w * values).sum(1, keepdim=True) / count.clamp_min(1)
        centered = (values - mean) * w
        variance = centered.square().sum(1, keepdim=True) / count.clamp_min(1)
        normalized = centered * torch.rsqrt(variance + 1e-5)
        return torch.where(count > 1, normalized, values * w)

    def forward(self, batch):
        raw, side = batch["tokens"], batch["token_side"]
        features = raw[..., 10:]
        observed = batch["graph_bias"]
        parts = []
        changed = torch.zeros(raw.shape[0], device=raw.device, dtype=torch.bool)
        for scale in range(2):
            valid = batch["attention_mask"].bool() & raw[..., 2 + scale].eq(1)
            ligand = valid & side.eq(0)
            target = valid & side.eq(1)
            edges = ligand.unsqueeze(2) & target.unsqueeze(1)
            weights = observed.clamp_min(0).masked_fill(~edges, 0)
            if self.mode == "swap":
                switched = swap_mass(weights)
                changed |= (switched != weights).flatten(1).any(1)
                weights = switched
            total = weights.sum((1, 2), keepdim=True)
            weights = weights / torch.where(total > 0, total, torch.ones_like(total))
            u, v = self.drug[scale](features), self.protein[scale](features)
            if self.standardize:
                u = self.standardize_nodes(u, ligand)
                v = self.standardize_nodes(v, target)
            if self.mode == "marginal":
                left = (weights.sum(2).unsqueeze(-1) * u).sum(1)
                right = (weights.sum(1).unsqueeze(-1) * v).sum(1)
                summary = left * right
            else:
                # Contract over protein first, avoiding a B x N x N x width tensor.
                summary = (u * torch.bmm(weights, v)).sum(1)
            parts.extend([summary, total.view(-1, 1).eq(0).to(raw.dtype)])
        return torch.cat(parts, dim=-1), changed.float()
