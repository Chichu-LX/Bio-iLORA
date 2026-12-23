"""Community Transformer Fusion Backbone for Step 7."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from . import edge_routing
from .dynamic_lora import DynamicLoRALinear, RoutingLoRALinear, StaticLoRALinear


ACTIVE_MODEL_VARIANTS = {
    "v1_baseline",
    "v2_prefix_frozen",
    "v3_latent_ilora",
    "v4_routing_ilora",
    edge_routing.VARIANT,
    "static_lora",
    "token_pooled_dynamic_lora",
}
PREFIX_MODEL_VARIANTS = {
    "v2_prefix_frozen",
    "v3_latent_ilora",
    "v4_routing_ilora",
    edge_routing.VARIANT,
    "static_lora",
    "token_pooled_dynamic_lora",
}


@dataclass
class Step7Config:
    architecture_version: int = 3
    raw_feature_dim: int = 10
    frozen_feature_dim: int = 32
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    dropout: float = 0.1
    lora_rank: int = 8
    lora_alpha: int = 16
    condition_dim: int = 256
    num_sources: int = 8
    num_affinity_types: int = 8
    num_affinity_rules: int = 16
    num_lora_experts: int = 4
    latent_graph_dim: int = 64
    latent_edge_eps: float = 1e-6
    latent_laplace_prior_b: float = 1.0
    latent_edge_threshold: float = 0.25
    latent_density_target: float = 0.20
    latent_bias_scale_init: float = 0.25
    model_variant: str = "v4_routing_ilora"
    entity_prefix_dropout: float = 0.0
    route_mode: str = "paired"
    route_width: int = 32
    standardize_endpoints: bool = False
    disable_observed_attention: bool = False
    source_blind: bool = False
    disable_degree_features: bool = False

    @property
    def is_v5(self):
        return self.model_variant == edge_routing.VARIANT

    def check_inputs(self, args) -> None:
        if not self.is_v5:
            return
        if not args.community_summary_path or args.community_feature_dim != self.raw_feature_dim - 10:
            raise ValueError("V5 requires original summaries and matching --community-feature-dim")
        if args.allow_hash_prefix_fallback or args.skip_invalid_rows or args.graph_mode != "full":
            raise ValueError("V5 requires complete prefixes, strict input checking and full observed graphs")
        if getattr(args, "dta_negative_weight", 0):
            raise ValueError("forced-zero rows cannot supervise V5 affinity regression")

    def __post_init__(self) -> None:
        if self.is_v5:
            if self.raw_feature_dim <= 10 or self.route_width <= 0:
                raise ValueError("V5 requires semantic community features and a positive route width")
            if self.route_mode not in edge_routing.MODES:
                raise ValueError(f"invalid route_mode: {self.route_mode}")
        elif self.standardize_endpoints or self.route_mode != "paired" or self.disable_observed_attention or self.source_blind or self.disable_degree_features:
            raise ValueError("controlled routing switches require the V5 variant")
        positive_fields = {
            "architecture_version": self.architecture_version,
            "raw_feature_dim": self.raw_feature_dim,
            "frozen_feature_dim": self.frozen_feature_dim,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "lora_rank": self.lora_rank,
            "condition_dim": self.condition_dim,
            "num_sources": self.num_sources,
            "num_affinity_types": self.num_affinity_types,
            "num_affinity_rules": self.num_affinity_rules,
            "num_lora_experts": self.num_lora_experts,
            "latent_graph_dim": self.latent_graph_dim,
        }
        invalid = [name for name, value in positive_fields.items() if value <= 0]
        if invalid:
            raise ValueError(f"configuration fields must be positive: {invalid}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.model_variant not in ACTIVE_MODEL_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant={self.model_variant!r}; "
                f"choose one of {sorted(ACTIVE_MODEL_VARIANTS)}"
            )
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if not 0 <= self.entity_prefix_dropout < 1:
            raise ValueError("entity_prefix_dropout must be in [0, 1)")
        if self.latent_edge_eps <= 0 or self.latent_laplace_prior_b <= 0:
            raise ValueError("latent epsilon and Laplace prior scale must be positive")
        if self.latent_edge_threshold < 0:
            raise ValueError("latent_edge_threshold must be non-negative")
        if not 0 <= self.latent_density_target <= 1:
            raise ValueError("latent_density_target must be in [0, 1]")
        if self.latent_bias_scale_init <= 0:
            raise ValueError("latent_bias_scale_init must be positive")


class GraphConditionEncoder(nn.Module):
    """Pool token and graph-bias information into h_graph."""

    def __init__(self, d_model: int, condition_dim: int, extra_dim: int = 0) -> None:
        super().__init__()
        width = d_model + 4 + extra_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )

    def forward(self, tokens, mask, graph_bias, endpoints=None):
        mask_f = mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        pooled = (tokens * mask_f).sum(dim=1) / denom
        bias_mask = mask.float().unsqueeze(1) * mask.float().unsqueeze(2)
        safe_count = bias_mask.sum(dim=(1, 2)).clamp_min(1.0)
        bias_mean = (graph_bias * bias_mask).sum(dim=(1, 2)) / safe_count
        bias_variance = (
            (graph_bias - bias_mean[:, None, None]).square() * bias_mask
        ).sum(dim=(1, 2)) / safe_count
        graph_stats = torch.stack(
            [
                bias_mean,
                (graph_bias.abs() * bias_mask).amax(dim=(1, 2)),
                (
                    (graph_bias.abs() > 1e-8).float() * bias_mask
                ).sum(dim=(1, 2))
                / safe_count,
                bias_variance.clamp_min(0).sqrt(),
            ],
            dim=-1,
        )
        parts = [pooled, graph_stats]
        if endpoints is not None:
            parts.append(endpoints)
        return self.proj(torch.cat(parts, dim=-1))


class TokenConditionEncoder(nn.Module):
    """Pool only sequence/community tokens into a LoRA condition.

    This is the strict token-pooled dynamic LoRA ablation: it keeps a dynamic
    low-rank adapter but removes direct graph-bias statistics from the
    condition vector.
    """

    def __init__(self, d_model: int, condition_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.float().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        pooled = (tokens * mask_f).sum(dim=1) / denom
        return self.proj(pooled)


class GraphAwareDynamicAttention(nn.Module):
    """Self-attention with graph bias and dynamic LoRA on q/v projections."""

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = DynamicLoRALinear(cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.dropout, cfg.condition_dim)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = DynamicLoRALinear(cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.dropout, cfg.condition_dim)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: torch.Tensor,
        graph_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._shape(self.q_proj(x, condition))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x, condition))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if graph_bias is not None:
            scores = scores + graph_bias.unsqueeze(1)
        key_mask = attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.shape)
        return self.o_proj(out)


class GraphAwareStaticLoRAAttention(nn.Module):
    """Self-attention with graph bias and static LoRA on q/v projections."""

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = StaticLoRALinear(cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.dropout)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = StaticLoRALinear(cfg.d_model, cfg.d_model, cfg.lora_rank, cfg.lora_alpha, cfg.dropout)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: torch.Tensor,
        graph_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del condition
        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if graph_bias is not None:
            scores = scores + graph_bias.unsqueeze(1)
        key_mask = attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.shape)
        return self.o_proj(out)


class GraphAwareRoutingAttention(nn.Module):
    """Self-attention with graph bias and routed LoRA experts on q/v."""

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = RoutingLoRALinear(
            cfg.d_model,
            cfg.d_model,
            cfg.lora_rank,
            cfg.lora_alpha,
            cfg.dropout,
            cfg.condition_dim,
            cfg.num_lora_experts,
        )
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = RoutingLoRALinear(
            cfg.d_model,
            cfg.d_model,
            cfg.lora_rank,
            cfg.lora_alpha,
            cfg.dropout,
            cfg.condition_dim,
            cfg.num_lora_experts,
        )
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: torch.Tensor,
        graph_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._shape(self.q_proj(x, condition))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x, condition))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if graph_bias is not None:
            scores = scores + graph_bias.unsqueeze(1)
        key_mask = attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.shape)
        return self.o_proj(out)


class GraphAwareStandardAttention(nn.Module):
    """Self-attention with graph bias and ordinary trainable projections."""

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: torch.Tensor,
        graph_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del condition
        q = self._shape(self.q_proj(x))
        k = self._shape(self.k_proj(x))
        v = self._shape(self.v_proj(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if graph_bias is not None:
            scores = scores + graph_bias.unsqueeze(1)
        key_mask = attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(x.shape)
        return self.o_proj(out)


class LatentEdgeEncoder(nn.Module):
    """Variational sparse bipartite interaction graph.

    The Poisson rate is obtained from the documented Gaussian proxy. A
    reparameterized Laplace posterior supplies signed edge amplitudes, and a
    soft-threshold operator produces exact zero edges. Only ligand--protein
    community pairs are valid latent edges; CLS and prefix tokens are excluded.
    """

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        self.eps = cfg.latent_edge_eps
        self.laplace_prior_b = cfg.latent_laplace_prior_b
        self.q_mu = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.k_mu = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.q_delta = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.k_delta = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.q_prior = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.k_prior = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.q_location = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.k_location = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.q_scale = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.k_scale = nn.Linear(cfg.d_model, cfg.latent_graph_dim)
        self.edge_threshold = float(cfg.latent_edge_threshold)
        self.density_target = float(cfg.latent_density_target)
        if self.edge_threshold < 0:
            raise ValueError("latent_edge_threshold must be non-negative")
        if not 0 <= self.density_target <= 1:
            raise ValueError("latent_density_target must be in [0, 1]")
        if self.laplace_prior_b <= 0:
            raise ValueError("latent_laplace_prior_b must be positive")
        scale_init = max(float(cfg.latent_bias_scale_init), self.eps)
        inverse_softplus = math.log(math.expm1(scale_init))
        self.bias_scale_raw = nn.Parameter(torch.tensor(inverse_softplus))

    @staticmethod
    def _symmetrize(value: torch.Tensor) -> torch.Tensor:
        return 0.5 * (value + value.transpose(1, 2))

    @staticmethod
    def _laplace_cdf(value: float, location: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        standardized = (torch.as_tensor(value, dtype=location.dtype, device=location.device) - location) / scale
        tail = 0.5 * torch.exp(-standardized.abs())
        return torch.where(
            standardized < 0,
            tail,
            1.0 - tail,
        )

    @staticmethod
    def poisson_gaussian_rate(
        gaussian_mean: torch.Tensor,
        gaussian_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Positive stationary point of KL[N(lambda, lambda) || N(mu, delta^2)]."""
        term = 2.0 * gaussian_mean - 1.0
        return (
            term + torch.sqrt(term.square() + 8.0 * gaussian_scale.square())
        ) / 4.0

    @staticmethod
    def laplace_kl_to_zero_prior(
        location: torch.Tensor,
        scale: torch.Tensor,
        prior_scale: float,
    ) -> torch.Tensor:
        """KL[Laplace(location, scale) || Laplace(0, prior_scale)]."""
        abs_location = location.abs()
        return (
            math.log(prior_scale)
            - scale.log()
            - 1.0
            + (
                abs_location
                + scale * torch.exp(-abs_location / scale)
            )
            / prior_scale
        )

    @staticmethod
    def _symmetric_laplace_rsample(location: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        distribution = torch.distributions.Laplace(location, scale)
        raw = distribution.rsample()
        upper = torch.triu(raw, diagonal=1)
        return upper + upper.transpose(1, 2)

    def _bipartite_mask(self, mask: torch.Tensor, token_side: torch.Tensor) -> torch.Tensor:
        valid_token = mask.bool() & token_side.ge(0)
        ligand = valid_token & token_side.eq(0)
        protein = valid_token & token_side.eq(1)
        cross = (ligand.unsqueeze(2) & protein.unsqueeze(1)) | (
            protein.unsqueeze(2) & ligand.unsqueeze(1)
        )
        return cross.to(dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        token_side: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        valid = self._bipartite_mask(mask, token_side).to(dtype=x.dtype)
        q_mu = self.q_mu(x)
        k_mu = self.k_mu(x)
        mu_raw = torch.matmul(q_mu, k_mu.transpose(1, 2)) / math.sqrt(q_mu.shape[-1])
        posterior_mu = F.softplus(self._symmetrize(mu_raw)) + self.eps

        q_delta = self.q_delta(x)
        k_delta = self.k_delta(x)
        delta_raw = torch.matmul(q_delta, k_delta.transpose(1, 2)) / math.sqrt(q_delta.shape[-1])
        posterior_delta = F.softplus(self._symmetrize(delta_raw)) + self.eps

        # Positive minimizer of KL[N(lambda, lambda) || N(mu, delta^2)].
        posterior_rate = self.poisson_gaussian_rate(
            posterior_mu,
            posterior_delta,
        )
        posterior_rate = posterior_rate.clamp_min(self.eps)

        q_prior = self.q_prior(x)
        k_prior = self.k_prior(x)
        prior_raw = torch.matmul(q_prior, k_prior.transpose(1, 2)) / math.sqrt(q_prior.shape[-1])
        prior_rate = F.softplus(self._symmetrize(prior_raw)) + self.eps

        q_location = self.q_location(x)
        k_location = self.k_location(x)
        location_raw = torch.matmul(q_location, k_location.transpose(1, 2)) / math.sqrt(q_location.shape[-1])
        laplace_location = torch.tanh(self._symmetrize(location_raw))

        q_scale = self.q_scale(x)
        k_scale = self.k_scale(x)
        scale_raw = torch.matmul(q_scale, k_scale.transpose(1, 2)) / math.sqrt(q_scale.shape[-1])
        laplace_scale = F.softplus(self._symmetrize(scale_raw)) + self.eps

        poisson_kl = prior_rate - posterior_rate + posterior_rate * (posterior_rate.log() - prior_rate.log())
        abs_location = laplace_location.abs()
        laplace_kl = self.laplace_kl_to_zero_prior(
            laplace_location,
            laplace_scale,
            self.laplace_prior_b,
        )

        if self.training:
            edge_sample = self._symmetric_laplace_rsample(
                laplace_location, laplace_scale
            )
        else:
            edge_sample = laplace_location
        sparse_weight = edge_sample.sign() * F.relu(
            edge_sample.abs() - self.edge_threshold
        )
        poisson_nonzero_prob = -torch.expm1(-posterior_rate)
        bias_scale = F.softplus(self.bias_scale_raw)
        latent_bias = (
            bias_scale * poisson_nonzero_prob * sparse_weight * valid
        )

        inactive_prob = self._laplace_cdf(
            self.edge_threshold, laplace_location, laplace_scale
        ) - self._laplace_cdf(
            -self.edge_threshold, laplace_location, laplace_scale
        )
        # The Poisson term scales the edge continuously. It is not a Bernoulli draw.
        nonzero_probability = (1.0 - inactive_prob).clamp(0, 1)
        weighted_activity = poisson_nonzero_prob * nonzero_probability
        denom = valid.sum(dim=(1, 2)).clamp_min(1.0)
        expected_density = (
            weighted_activity * valid
        ).sum(dim=(1, 2)) / denom
        density_penalty = F.relu(expected_density - self.density_target).square()
        aux = {
            "poisson_rate_mean": (posterior_rate * valid).sum(dim=(1, 2)) / denom,
            "poisson_prior_rate_mean": (prior_rate * valid).sum(dim=(1, 2)) / denom,
            "poisson_kl": (poisson_kl * valid).sum(dim=(1, 2)) / denom,
            "laplace_location_abs_mean": (abs_location * valid).sum(dim=(1, 2)) / denom,
            "laplace_scale_mean": (laplace_scale * valid).sum(dim=(1, 2)) / denom,
            "laplace_kl": (laplace_kl * valid).sum(dim=(1, 2)) / denom,
            "latent_edge_density": ((sparse_weight != 0).float() * valid).sum(dim=(1, 2)) / denom,
            "latent_expected_edge_density": expected_density,  # historical alias
            "latent_weighted_activity": expected_density,
            "latent_sample_nonzero_probability": (nonzero_probability * valid).sum((1, 2)) / denom,
            "latent_location_density": ((abs_location > self.edge_threshold) * valid).sum((1, 2)) / denom,
            "latent_density_penalty": density_penalty,
            "latent_edge_sparsity": ((sparse_weight == 0).float() * valid).sum(dim=(1, 2)) / denom,
            "latent_bias_scale": bias_scale.expand(x.shape[0]),
        }
        return latent_bias, aux


class FusionBlock(nn.Module):
    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        if cfg.model_variant in {"v3_latent_ilora", "token_pooled_dynamic_lora"}:
            self.attn = GraphAwareDynamicAttention(cfg)
        elif cfg.model_variant == "v4_routing_ilora" or (cfg.is_v5 and cfg.route_mode not in {"none", "static"}):
            self.attn = GraphAwareRoutingAttention(cfg)
        elif cfg.model_variant == "static_lora" or (cfg.is_v5 and cfg.route_mode == "static"):
            self.attn = GraphAwareStaticLoRAAttention(cfg)
        else:
            self.attn = GraphAwareStandardAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 4),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model * 4, cfg.d_model),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, condition: torch.Tensor, attention_mask: torch.Tensor, graph_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), condition, attention_mask, graph_bias))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class CommunityTransformerFusion(nn.Module):
    """Community fusion backbone.

    Variants:
    - v1_baseline: graph-aware Transformer without LoRA or prefix tokens.
    - v2_prefix_frozen: v1 plus frozen entity feature prefix tokens.
    - v3_latent_ilora: v2-style prefix plus latent Poisson/Laplace graph and dynamic LoRA.
    - v4_routing_ilora: v3 latent graph plus routed LoRA experts.
    - static_lora: v2-style prefix plus graph-biased attention with static LoRA.
    - token_pooled_dynamic_lora: dynamic LoRA conditioned on token pooling only.
    """

    def __init__(self, cfg: Step7Config) -> None:
        super().__init__()
        if cfg.model_variant not in ACTIVE_MODEL_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant={cfg.model_variant!r}; "
                f"choose one of {sorted(ACTIVE_MODEL_VARIANTS)}"
            )
        self.cfg = cfg
        self.uses_prefix = cfg.model_variant in PREFIX_MODEL_VARIANTS
        self.uses_graph_condition = cfg.model_variant in {
            "v3_latent_ilora",
            "v4_routing_ilora",
        } or (cfg.is_v5 and cfg.route_mode not in {"none", "static"})
        self.token_proj = nn.Linear(cfg.raw_feature_dim, cfg.d_model)
        self.frozen_feature_proj = (
            nn.Sequential(
                nn.LayerNorm(cfg.frozen_feature_dim),
                nn.Linear(cfg.frozen_feature_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            if self.uses_prefix
            else None
        )
        self.community_prefix = (
            nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            if self.uses_prefix
            else None
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.source_emb = nn.Embedding(cfg.num_sources, cfg.d_model)
        self.affinity_type_emb = nn.Embedding(cfg.num_affinity_types, cfg.d_model)
        self.endpoints = (
            edge_routing.EndpointSummary(cfg.raw_feature_dim - 10, cfg.route_width, cfg.route_mode, cfg.standardize_endpoints)
            if cfg.is_v5 and cfg.route_mode in edge_routing.ENDPOINT_MODES else None
        )
        extra_dim = 2 * (cfg.route_width + 1) if self.endpoints is not None else 0
        self.condition_encoder = (
            GraphConditionEncoder(cfg.d_model, cfg.condition_dim, extra_dim)
            if self.uses_graph_condition
            else None
        )
        self.token_condition_encoder = (
            TokenConditionEncoder(cfg.d_model, cfg.condition_dim)
            if cfg.model_variant == "token_pooled_dynamic_lora"
            else None
        )
        self.latent_edge_encoder = (
            LatentEdgeEncoder(cfg)
            if cfg.model_variant in {"v3_latent_ilora", "v4_routing_ilora"}
            else None
        )
        self.entity_prefix_dropout = nn.Dropout(cfg.entity_prefix_dropout)
        self.layers = nn.ModuleList([FusionBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.dti_head = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model // 2), nn.GELU(), nn.Linear(cfg.d_model // 2, 1))
        self.dta_head = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model // 2), nn.GELU(), nn.Linear(cfg.d_model // 2, 1))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raw = batch["tokens"]
        if self.cfg.source_blind or self.cfg.disable_degree_features:
            raw = raw.clone()
            if self.cfg.source_blind:
                raw[..., 9] = 0
            if self.cfg.disable_degree_features:
                raw[..., 6:9] = 0
        tokens = self.token_proj(raw)
        b = tokens.shape[0]
        meta = (
            self.source_emb(batch["source_id"]).unsqueeze(1)
            + self.affinity_type_emb(batch["affinity_type_id"]).unsqueeze(1)
        )
        if self.cfg.source_blind:
            meta = meta * 0
        cls = self.cls.expand(b, -1, -1) + meta
        if self.uses_prefix:
            if self.frozen_feature_proj is None or self.community_prefix is None:
                raise RuntimeError("prefix modules are not initialized")
            frozen_prefix = torch.stack(
                [
                    self.frozen_feature_proj(batch["drug_hash_features"]),
                    self.frozen_feature_proj(batch["target_hash_features"]),
                ],
                dim=1,
            )
            frozen_prefix = self.entity_prefix_dropout(frozen_prefix)
            community_prefix = self.community_prefix.expand(b, -1, -1) + meta
            x = torch.cat([cls, community_prefix, frozen_prefix, tokens], dim=1)
            prefix_mask = torch.ones(b, 4, dtype=batch["attention_mask"].dtype, device=tokens.device)
            mask = torch.cat([prefix_mask, batch["attention_mask"]], dim=1)
            token_side = torch.cat(
                [
                    torch.full(
                        (b, 4),
                        -1,
                        dtype=batch["token_side"].dtype,
                        device=tokens.device,
                    ),
                    batch["token_side"],
                ],
                dim=1,
            )
            graph_bias = F.pad(batch["graph_bias"], (4, 0, 4, 0), value=0.0)
        else:
            x = torch.cat([cls, tokens], dim=1)
            mask = torch.cat([torch.ones(b, 1, dtype=batch["attention_mask"].dtype, device=tokens.device), batch["attention_mask"]], dim=1)
            token_side = torch.cat(
                [
                    torch.full(
                        (b, 1),
                        -1,
                        dtype=batch["token_side"].dtype,
                        device=tokens.device,
                    ),
                    batch["token_side"],
                ],
                dim=1,
            )
            graph_bias = F.pad(batch["graph_bias"], (1, 0, 1, 0), value=0.0)
        valid_token = mask.bool() & token_side.ge(0)
        observed_cross_mask = (
            (token_side.eq(0).unsqueeze(2) & token_side.eq(1).unsqueeze(1))
            | (token_side.eq(1).unsqueeze(2) & token_side.eq(0).unsqueeze(1))
        ) & valid_token.unsqueeze(2) & valid_token.unsqueeze(1)
        observed_cross_count = observed_cross_mask.sum(dim=(1, 2)).clamp_min(1)
        observed_edge_density = (
            (graph_bias.abs() > 1e-8) & observed_cross_mask
        ).sum(dim=(1, 2)).to(x.dtype) / observed_cross_count.to(x.dtype)
        aux: Dict[str, torch.Tensor] = {}
        if self.latent_edge_encoder is not None:
            latent_bias, aux = self.latent_edge_encoder(x, mask, token_side)
            graph_bias = graph_bias + latent_bias
        if self.cfg.model_variant == "token_pooled_dynamic_lora":
            if self.token_condition_encoder is None:
                raise RuntimeError("token condition encoder is not initialized")
            condition = self.token_condition_encoder(x, mask)
        elif self.uses_graph_condition:
            if self.condition_encoder is None:
                raise RuntimeError("graph condition encoder is not initialized")
            endpoints = None
            if self.endpoints is not None:
                endpoints, aux["route_swap_changed"] = self.endpoints(batch)
            condition = self.condition_encoder(x, mask, graph_bias, endpoints)
        else:
            condition = torch.zeros(
                b,
                self.cfg.condition_dim,
                dtype=x.dtype,
                device=x.device,
            )
        attention_bias = None if self.cfg.disable_observed_attention else graph_bias
        for layer in self.layers:
            x = layer(x, condition, mask, attention_bias)
        cls_out = self.norm(x[:, 0])
        out = {
            "z_dp": cls_out,
            "h_graph": condition,
            "dti_logits": self.dti_head(cls_out).squeeze(-1),
            "dta_pred": self.dta_head(cls_out).squeeze(-1),
            "observed_edge_density": observed_edge_density,
            "graph_context_norm": condition.norm(dim=-1),
        }
        routes = []
        for layer in self.layers:
            attn = getattr(layer, "attn", None)
            for proj_name in ("q_proj", "v_proj"):
                route = getattr(getattr(attn, proj_name, None), "last_route", None)
                if route is not None:
                    routes.append(route)
        if routes:
            route_stack = torch.stack(routes, dim=0).mean(dim=0)
            entropy = -(route_stack.clamp_min(1e-12) * route_stack.clamp_min(1e-12).log()).sum(dim=-1)
            top2 = route_stack.topk(k=min(2, route_stack.shape[-1]), dim=-1).values
            out["routing_entropy"] = entropy
            out["routing_max_prob"] = route_stack.max(dim=-1).values
            if top2.shape[-1] >= 2:
                out["routing_margin"] = top2[:, 0] - top2[:, 1]
            else:
                out["routing_margin"] = torch.ones_like(entropy)
        out.update(aux)
        return out
