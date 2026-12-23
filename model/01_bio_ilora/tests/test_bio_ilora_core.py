from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from bio_ilora.dataset import (
    AFFINITY_RULE_MAP,
    FrozenFeatureProvider,
    SyntheticCommunityDataset,
    collate_community_batch,
    pair_graph_to_sample,
)
from bio_ilora.evaluate_step7 import auprc, calibration_metrics, regression_metrics
from bio_ilora.model import (
    ACTIVE_MODEL_VARIANTS,
    CommunityTransformerFusion,
    LatentEdgeEncoder,
    Step7Config,
)
from bio_ilora.train_step7 import effective_dta_weight, latent_regularization


def tiny_config(variant: str = "v4_routing_ilora", **overrides) -> Step7Config:
    values = {
        "d_model": 32,
        "condition_dim": 32,
        "n_heads": 4,
        "n_layers": 1,
        "latent_graph_dim": 8,
        "lora_rank": 4,
        "num_lora_experts": 2,
        "model_variant": variant,
        "dropout": 0.0,
    }
    values.update(overrides)
    return Step7Config(**values)


def test_poisson_gaussian_rate_satisfies_stationary_equation() -> None:
    mu = torch.tensor([0.2, 1.0, 3.5], dtype=torch.float64)
    delta = torch.tensor([0.3, 0.7, 2.0], dtype=torch.float64)
    rate = LatentEdgeEncoder.poisson_gaussian_rate(mu, delta)
    residual = 2.0 * rate.square() + (1.0 - 2.0 * mu) * rate - delta.square()
    assert torch.all(rate > 0)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-12)


def test_laplace_kl_is_zero_at_prior_and_nonnegative() -> None:
    location = torch.tensor([0.0, 0.5, -1.5], dtype=torch.float64)
    scale = torch.tensor([1.0, 0.7, 2.0], dtype=torch.float64)
    kl = LatentEdgeEncoder.laplace_kl_to_zero_prior(location, scale, 1.0)
    assert kl[0].item() == pytest.approx(0.0, abs=1e-12)
    assert torch.all(kl >= -1e-12)


def test_laplace_cdf_is_finite_for_extreme_standardized_values() -> None:
    location = torch.tensor([-1.0, 1.0])
    scale = torch.tensor([1e-6, 1e-6])
    cdf = LatentEdgeEncoder._laplace_cdf(0.25, location, scale)
    assert torch.isfinite(cdf).all()
    assert torch.all((0 <= cdf) & (cdf <= 1))


def test_bipartite_mask_excludes_prefix_padding_and_same_side_pairs() -> None:
    encoder = LatentEdgeEncoder(tiny_config())
    mask = torch.tensor([[1, 1, 1, 1, 0]])
    token_side = torch.tensor([[-1, 0, 0, 1, -1]])
    cross = encoder._bipartite_mask(mask, token_side)
    expected = torch.zeros(1, 5, 5)
    expected[0, 1, 3] = expected[0, 3, 1] = 1
    expected[0, 2, 3] = expected[0, 3, 2] = 1
    assert torch.equal(cross, expected)


def test_eval_soft_threshold_produces_exact_zero_edges() -> None:
    encoder = LatentEdgeEncoder(tiny_config(latent_edge_threshold=0.25))
    torch.nn.init.zeros_(encoder.q_location.weight)
    torch.nn.init.zeros_(encoder.q_location.bias)
    torch.nn.init.zeros_(encoder.k_location.weight)
    torch.nn.init.zeros_(encoder.k_location.bias)
    encoder.eval()
    x = torch.randn(1, 4, 32)
    mask = torch.ones(1, 4, dtype=torch.long)
    token_side = torch.tensor([[0, 0, 1, 1]])
    latent_bias, aux = encoder(x, mask, token_side)
    assert torch.count_nonzero(latent_bias).item() == 0
    assert aux["latent_edge_density"].item() == 0.0


def test_expected_density_penalty_has_location_and_scale_gradients() -> None:
    torch.manual_seed(7)
    encoder = LatentEdgeEncoder(
        tiny_config(latent_density_target=0.0, latent_edge_threshold=0.25)
    )
    x = torch.randn(2, 6, 32)
    mask = torch.ones(2, 6, dtype=torch.long)
    token_side = torch.tensor([[0, 0, 0, 1, 1, 1]]).expand(2, -1)
    _, aux = encoder(x, mask, token_side)
    aux["latent_density_penalty"].mean().backward()
    location_grad = sum(
        parameter.grad.abs().sum().item()
        for module in (encoder.q_location, encoder.k_location)
        for parameter in module.parameters()
        if parameter.grad is not None
    )
    scale_grad = sum(
        parameter.grad.abs().sum().item()
        for module in (encoder.q_scale, encoder.k_scale)
        for parameter in module.parameters()
        if parameter.grad is not None
    )
    assert location_grad > 0
    assert scale_grad > 0


def test_affinity_rule_and_raw_dti_label_are_not_overwritten_by_normalization() -> None:
    row = {
        "pair_graph_schema_version": 2,
        "source": "bindingdb",
        "affinity_type": "unified_pAffinity_or_zero",
        "affinity_label": 6.0,
        "dti_label": None,
        "drug_id": "drug-a",
        "target_id": "target-a",
    }
    sample = pair_graph_to_sample(
        row,
        dta_norm={"bindingdb": {"mean": 10.0, "std": 2.0}},
    )
    assert sample["dti_weight"].item() == 0.0
    assert sample["dta_label"].item() == pytest.approx(-2.0)
    assert sample["affinity_rule_id"] == AFFINITY_RULE_MAP["pAffinity_median"]

    negative = pair_graph_to_sample(
        {
            **row,
            "affinity_label": 0.0,
            "dti_label": 0,
            "affinity_rule": "dti_negative_forced_zero",
        }
    )
    assert negative["affinity_rule_id"] == AFFINITY_RULE_MAP["dti_negative_forced_zero"]
    assert negative["dta_weight"].item() == 0.0

    binary_positive = pair_graph_to_sample(
        {
            **row,
            "affinity_label": 0.0,
            "dti_label": 1,
            "affinity_type": "dti_binary_no_affinity",
            "affinity_rule": "dti_binary_no_affinity",
        }
    )
    assert (
        binary_positive["affinity_rule_id"]
        == AFFINITY_RULE_MAP["dti_binary_no_affinity"]
    )
    assert binary_positive["dta_weight"].item() == 0.0

    measured_zero = pair_graph_to_sample(
        {
            **row,
            "affinity_label": 0.0,
            "dti_label": None,
            "affinity_rule": "pAffinity_median",
        }
    )
    assert measured_zero["dti_weight"].item() == 0.0
    assert measured_zero["dta_weight"].item() == 1.0

    unknown_zero = pair_graph_to_sample(
        {
            **row,
            "affinity_label": 0.0,
            "dti_label": None,
            "affinity_type": "unknown",
            "affinity_rule": "unknown",
        }
    )
    assert unknown_zero["dta_weight"].item() == 0.0


def test_invalid_cross_edge_indices_fail_fast() -> None:
    with pytest.raises(ValueError, match="outside the declared bipartite"):
        pair_graph_to_sample(
            {
                "pair_graph_schema_version": 2,
                "source": "bindingdb",
                "drug_id": "drug-a",
                "target_id": "target-a",
                "dti_label": 1,
                "affinity_label": 6.0,
                "affinity_rule": "pAffinity_median",
                "drug_small_count": 1,
                "protein_small_count": 1,
                "small_cross_edges": [
                    {"ligand_index": -1, "protein_index": 0, "weight": 1.0}
                ],
            }
        )


def test_stale_pair_graph_schema_is_rejected() -> None:
    with pytest.raises(ValueError, match="schema is stale"):
        pair_graph_to_sample(
            {
                "source": "bindingdb",
                "drug_id": "drug-a",
                "target_id": "target-a",
                "dti_label": 1,
                "affinity_label": 6.0,
                "affinity_rule": "pAffinity_median",
            }
        )


def test_invalid_model_configuration_fails_before_construction() -> None:
    with pytest.raises(ValueError, match="divisible"):
        Step7Config(d_model=30, n_heads=8)


def test_affinity_rule_is_audit_metadata_not_predictor_input() -> None:
    torch.manual_seed(17)
    batch = next(
        iter(
            DataLoader(
                SyntheticCommunityDataset(size=2, max_tokens=10),
                batch_size=2,
                collate_fn=collate_community_batch,
            )
        )
    )
    model = CommunityTransformerFusion(tiny_config("v4_routing_ilora"))
    model.eval()
    with torch.no_grad():
        first = model(batch)["dti_logits"]
        changed = dict(batch)
        changed["affinity_rule_id"] = torch.full_like(
            batch["affinity_rule_id"],
            AFFINITY_RULE_MAP["dti_negative_forced_zero"],
        )
        second = model(changed)["dti_logits"]
    assert torch.equal(first, second)


def test_latent_regularization_uses_differentiable_density_penalty() -> None:
    out = {
        "dti_logits": torch.zeros(1),
        "poisson_kl": torch.tensor([2.0]),
        "laplace_kl": torch.tensor([3.0]),
        "latent_edge_density": torch.tensor([100.0]),
        "latent_density_penalty": torch.tensor([4.0]),
    }
    value = latent_regularization(
        out,
        poisson_weight=1.0,
        laplace_weight=0.1,
        density_weight=0.01,
    )
    assert value.item() == pytest.approx(2.34)


def test_forced_zero_override_does_not_drop_measured_rows() -> None:
    batch = {
        "dta_weight": torch.tensor([1.0, 0.0, 0.0]),
        "dti_label": torch.tensor([0.0, 0.0, 1.0]),
        "affinity_rule_id": torch.tensor(
            [
                AFFINITY_RULE_MAP["pAffinity_median"],
                AFFINITY_RULE_MAP["dti_negative_forced_zero"],
                AFFINITY_RULE_MAP["dti_binary_no_affinity"],
            ]
        ),
    }
    weight = effective_dta_weight(batch, negative_weight=0.2)
    assert torch.equal(weight, torch.tensor([1.0, 0.2, 0.0]))


def test_prefix_embedding_cache_fails_on_missing_id_in_strict_mode(tmp_path) -> None:
    drug_path = tmp_path / "drug.npz"
    target_path = tmp_path / "target.npz"
    np.savez(
        drug_path,
        drug_ids=np.asarray(["drug-a"]),
        embeddings=np.asarray([[1.0, 2.0]], dtype=np.float32),
    )
    np.savez(
        target_path,
        target_ids=np.asarray(["target-a"]),
        embeddings=np.asarray([[3.0, 4.0]], dtype=np.float32),
    )
    provider = FrozenFeatureProvider(
        drug_path,
        target_path,
        output_dim=2,
        allow_hash_fallback=False,
    )
    assert len(provider.drug_features("drug-a")) == 2
    with pytest.raises(KeyError, match="missing drug embedding"):
        provider.drug_features("missing")


@pytest.mark.parametrize("variant", sorted(ACTIVE_MODEL_VARIANTS))
def test_all_active_variants_forward_backward_without_unused_parameters(
    variant: str,
) -> None:
    torch.manual_seed(11)
    dim = 20 if variant == "v5_edge_routing_ilora" else 10
    dataset = SyntheticCommunityDataset(size=4, max_tokens=10, feature_dim=dim)
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=2,
                collate_fn=collate_community_batch,
            )
        )
    )
    model = CommunityTransformerFusion(tiny_config(variant, raw_feature_dim=dim))
    output = model(batch)
    loss = output["dti_logits"].square().mean() + output["dta_pred"].square().mean()
    if "poisson_kl" in output:
        loss = loss + 1e-3 * (
            output["poisson_kl"].mean()
            + output["laplace_kl"].mean()
            + output["latent_density_penalty"].mean()
        )
    loss.backward()
    assert math.isfinite(loss.item())
    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_calibration_metrics_known_values() -> None:
    metrics = calibration_metrics(
        labels=[0, 0, 1, 1],
        probabilities=[0.1, 0.2, 0.8, 0.9],
        n_bins=2,
    )
    assert metrics["ece"] == pytest.approx(0.15)
    assert metrics["brier"] == pytest.approx(0.025)
    assert metrics["nll"] == pytest.approx(
        -(math.log(0.9) + math.log(0.8) + math.log(0.8) + math.log(0.9)) / 4
    )
    assert sum(row["count"] for row in metrics["reliability_bins"]) == 4


def test_regression_metrics_do_not_fabricate_empty_dta_result() -> None:
    empty = regression_metrics([], [])
    assert empty["num_samples"] == 0
    assert empty["rmse"] is None

    measured = regression_metrics([1.0, 3.0], [2.0, 2.0])
    assert measured["num_samples"] == 2
    assert measured["rmse"] == pytest.approx(1.0)
    assert measured["mae"] == pytest.approx(1.0)


def test_auprc_is_invariant_to_label_order_inside_ties() -> None:
    scores = [0.9, 0.5, 0.5, 0.1]
    first = auprc([1, 1, 0, 0], scores)
    second = auprc([1, 0, 1, 0], scores)
    assert first == pytest.approx(second)


def test_invalid_ranking_scores_and_exact_calibration():
    from bio_ilora.evaluate_step7 import auroc, best_f1_threshold

    for metric in (auroc, auprc, best_f1_threshold):
        with pytest.raises(ValueError, match="finite"):
            metric([0, 1], [float("nan"), 1])
        with pytest.raises(ValueError, match="length"):
            metric([0], [0.1, 0.2])
    report = calibration_metrics([0, 1], [0.0, 1.0])
    assert report["brier"] == report["ece"] == 0
    assert math.isfinite(report["nll"])


def test_failed_save_preserves_checkpoint(tmp_path, monkeypatch):
    from bio_ilora.train_step7 import _atomic_save

    path = tmp_path / "model.pt"
    _atomic_save({"step": 1}, path)

    def fail(payload, temp):
        temp.write_bytes(b"partial")
        raise OSError("full disk")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        _atomic_save({"step": 2}, path)
    assert torch.load(path, weights_only=True)["step"] == 1
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("llm", [False, True])
def test_rank_space_routing_matches_full_expert_outputs_and_gradients(llm):
    from bio_ilora.dynamic_lora import RoutingLoRALinear
    from llm_bio_lora.custom_bio_lora import BioLoRAConfig, BioLoRALinear

    torch.manual_seed(13)
    x = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
    cond = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    if llm:
        layer = BioLoRALinear(torch.nn.Linear(7, 11), BioLoRAConfig(
            rank=3, num_experts=2, condition_dim=4, dropout=0.0)).double()
        layer.set_condition(cond)
        a, b, scale = layer.lora_a, layer.lora_b, layer.scale
    else:
        layer = RoutingLoRALinear(7, 11, rank=3, num_experts=2, condition_dim=4, dropout=0.0).double()
        a, b, scale = layer.A, layer.B, layer.scaling
    with torch.no_grad():
        a.normal_()
        b.normal_()
    actual = layer(x) if llm else layer(x, cond)
    route = torch.softmax(layer.router(cond), dim=-1)
    mid = torch.einsum("bni,eri->bner", x, a)
    full = torch.einsum("bner,eor->bneo", mid, b)
    expected = layer.base(x) + torch.einsum("be,bneo->bno", route, full) * scale
    torch.testing.assert_close(actual, expected)
    inputs = [x, cond, a, b, *layer.router.parameters()]
    for g, ref in zip(torch.autograd.grad(actual.square().sum(), inputs),
                      torch.autograd.grad(expected.square().sum(), inputs)):
        torch.testing.assert_close(g, ref)
