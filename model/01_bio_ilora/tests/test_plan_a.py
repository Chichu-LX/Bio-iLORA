"""Mechanism tests use constructed feature vectors, never benchmark scores."""
import json

import pytest
import torch

from bio_ilora.dataset import CommunityFeatureProvider, pair_graph_to_sample, collate_community_batch
from bio_ilora.edge_routing import EndpointSummary, swap_mass, VARIANT
from bio_ilora.model import CommunityTransformerFusion, Step7Config
from bio_ilora.train_step7 import masked_mean


def graph(crossed=False):
    tokens = torch.zeros(1, 6, 11)
    tokens[0, :4, 2] = 1
    tokens[0, 4:, 3] = 1
    tokens[0, :, 10] = torch.tensor([1., -1., 1., -1., 3., 5.])
    edges = torch.zeros(1, 6, 6)
    edges[0, :2, 2:4] = 1 - torch.eye(2) if crossed else torch.eye(2)
    edges[0, 4, 5] = 0.4
    return dict(tokens=tokens, token_side=torch.tensor([[0, 0, 1, 1, 0, 1]]),
                attention_mask=torch.ones(1, 6, dtype=torch.long),
                graph_bias=edges + edges.transpose(1, 2), source_id=torch.tensor([1]),
                affinity_type_id=torch.tensor([1]), drug_hash_features=torch.zeros(1, 32),
                target_hash_features=torch.zeros(1, 32))


def model(mode, **kwargs):
    torch.manual_seed(21)
    return CommunityTransformerFusion(Step7Config(
        model_variant=VARIANT, route_mode=mode, raw_feature_dim=11, d_model=16,
        n_heads=2, n_layers=2, route_width=8, condition_dim=16, **kwargs)).eval()


def test_controlled_condition_and_attention():
    paired, marginal = model("paired"), model("marginal")
    marginal.load_state_dict(paired.state_dict())
    for net in [model("stats"), marginal]:
        torch.testing.assert_close(net(graph())["h_graph"], net(graph(True))["h_graph"])
    original = paired(graph())
    switched = paired(graph(True))
    assert not torch.allclose(original["h_graph"], switched["h_graph"])
    no_bias = model("paired", disable_observed_attention=True)
    without = no_bias(graph())
    torch.testing.assert_close(original["h_graph"], without["h_graph"])
    assert not torch.allclose(original["z_dp"], without["z_dp"])
    disturbed = model("swap")(graph())
    torch.testing.assert_close(disturbed["h_graph"], switched["h_graph"])
    assert disturbed["route_swap_changed"].item() == 1
    original["h_graph"].sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in paired.endpoints.parameters())


def test_endpoint_formula_padding_and_absent_edges():
    enc = EndpointSummary(1, 1, "paired")
    for layer in list(enc.drug) + list(enc.protein):
        torch.nn.init.ones_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    batch = graph()
    assert enc(batch)[0].tolist() == [[1., 0., 15., 0.]]
    assert enc(graph(True))[0].tolist() == [[-1., 0., 15., 0.]]
    batch["attention_mask"][0, 5] = 0
    assert enc(batch)[0].tolist() == [[1., 0., 0., 1.]]
    batch["graph_bias"].zero_()
    assert enc(batch)[0].tolist() == [[0., 1., 0., 1.]]


def test_reindexing_and_weighted_switch():
    batch = graph()
    net = model("paired")
    original = net(batch)["h_graph"]
    order = [4, 2, 1, 5, 0, 3]
    for key in ["tokens", "attention_mask", "token_side"]:
        batch[key] = batch[key][:, order]
    batch["graph_bias"] = batch["graph_bias"][:, order][:, :, order]
    torch.testing.assert_close(original, net(batch)["h_graph"])
    w = torch.tensor([[[1., 0.], [0., 0.25]], [[0., 0.], [0.3, 0.1]]])
    swapped = swap_mass(w)
    assert not torch.equal(w[0], swapped[0])
    assert torch.equal(w[1], swapped[1])
    for axis in (1, 2):
        torch.testing.assert_close(w.sum(axis), swapped.sum(axis))


def test_source_blind():
    net = model("paired", source_blind=True)
    batch = graph()
    baseline = net(batch)["z_dp"]
    batch["tokens"][..., 9] = 0.9
    batch["source_id"] += 2
    batch["affinity_type_id"] += 1
    torch.testing.assert_close(baseline, net(batch)["z_dp"])


def test_supervision_gradients_and_zero_count():
    row = dict(pair_graph_schema_version=2, dti_label=None, affinity_label=5.52,
               affinity_rule="pAffinity_median")
    batch = collate_community_batch([pair_graph_to_sample(row),
                                    pair_graph_to_sample(dict(row, dti_label=0, affinity_label=None))])
    logits = torch.ones(2, requires_grad=True)
    affinity = torch.ones(2, requires_grad=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch["dti_label"], reduction="none")
    loss = masked_mean(bce, batch["dti_weight"]) + masked_mean(
        (affinity - batch["dta_label"]).square(), batch["dta_weight"])
    loss.backward()
    assert logits.grad[0] == affinity.grad[1] == 0
    assert logits.grad[1] != 0 and affinity.grad[0] != 0
    assert masked_mean(logits, torch.zeros(2)).item() == 0
    with pytest.raises(ValueError, match="dti_weight"):
        pair_graph_to_sample(dict(row, dti_weight=1))


def test_strict_semantics(tmp_path):
    path = tmp_path / "features.jsonl"
    path.write_text(json.dumps(dict(entity_type="drug", entity_id="x",
                                    small_communities=[dict(feature_vector=[0.2])])))
    with pytest.raises(ValueError, match="community vector"):
        CommunityFeatureProvider(path, 3, strict=True)
    with pytest.raises(KeyError, match="community vector"):
        CommunityFeatureProvider(path, 1, strict=True).get("drug", "x", "macro", 0)


def test_standardization_uses_only_valid_nodes_and_no_edge_information():
    values = torch.tensor([[[1.], [3.], [900.]]])
    valid = torch.tensor([[True, True, False]])
    result = EndpointSummary.standardize_nodes(values, valid)
    torch.testing.assert_close(result, torch.tensor([[[-1.], [1.], [0.]]]), atol=1e-5, rtol=0)
    for mode in ["marginal", "paired"]:
        net = model(mode, standardize_endpoints=True)
        equal = torch.allclose(net(graph())["h_graph"], net(graph(True))["h_graph"])
        assert equal == (mode == "marginal")


def test_group_bootstrap_pairs_training_seeds_without_replicating_rows():
    from bio_ilora.paired_ap import bootstrap
    labels = [0, 1, 1, 0]
    groups = ["a", "a", "b", "b"]
    first = [[0., 1., 1., 0.], [1., 0., 0., 1.]]
    report = bootstrap(labels, groups, first, first[::-1], repetitions=25)
    assert report["n_groups"] == 2 and report["n_examples"] == 4
    assert report["seed_deltas"] == [0.5, -0.5]
    assert report["percentile_95"] == [0., 0.]
