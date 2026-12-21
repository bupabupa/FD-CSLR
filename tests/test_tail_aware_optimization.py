import torch
import torch.nn.functional as F

from modules.dynamic_cost import DynamicCostWeights
from modules.prototype import CTCPrototypeHead
from modules.rdb import RDB
from modules.tail_calibration import TailCTCAdjuster


def test_tail_calibration_is_identity_at_zero_and_boosts_tail_classes():
    logits = torch.randn(5, 2, 5, requires_grad=True)
    log_prior = torch.log(torch.tensor([0.50, 0.25, 0.15, 0.08, 0.02]))
    adjuster = TailCTCAdjuster(num_classes=5)

    zero = adjuster(logits, log_prior, tau=0.0)
    torch.testing.assert_close(zero["logits"], logits)
    torch.testing.assert_close(zero["bias"], torch.zeros(5))

    adjusted = adjuster(logits, log_prior, tau=0.4)
    assert adjusted["bias"][0].item() == 0.0
    assert adjusted["bias"][-1].item() > adjusted["bias"][1].item()
    assert torch.isfinite(adjusted["logits"]).all()

    log_probs = logits.detach().log_softmax(dim=-1)
    normalized = adjuster(
        log_probs,
        log_prior,
        tau=0.4,
        input_is_log_probs=True,
    )["logits"]
    torch.testing.assert_close(
        normalized.exp().sum(dim=-1),
        torch.ones_like(normalized[..., 0]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_dynamic_cost_weights_are_bounded_and_update_from_posteriors():
    base = torch.tensor([1.0, 1.0, 1.5, 2.0])
    module = DynamicCostWeights(
        base,
        momentum=0.5,
        strength=0.5,
        max_weight=2.5,
        blank_id=0,
    )
    logits = torch.randn(4, 2, 4)
    gamma = torch.softmax(torch.randn(4, 2, 4), dim=-1)
    confidence = torch.ones(4, 2)
    module.update(logits, gamma, confidence)
    weights = module.weights()
    assert weights.shape == base.shape
    assert torch.isfinite(weights).all()
    assert torch.all(weights >= 1.0)
    assert torch.all(weights <= 2.5)
    assert weights[0].item() == base[0].item()
    diagnostics = module.diagnostics()
    assert 0.0 <= diagnostics["difficulty"].min().item() <= 1.0
    assert 0.0 <= diagnostics["difficulty"].max().item() <= 1.0


def test_prototype_geometry_loss_is_finite_and_reaches_features():
    torch.manual_seed(3)
    head = CTCPrototypeHead(
        num_classes=4,
        feature_dim=8,
        confidence=0.0,
        min_weight=0.0,
    )
    features = torch.randn(5, 2, 8, requires_grad=True)
    gamma = torch.softmax(torch.randn(5, 2, 4), dim=-1)
    support = torch.tensor([0.0, 1.0, 1.0, 1.0])
    with torch.no_grad():
        head.prototypes.copy_(torch.randn_like(head.prototypes))
        head.support.copy_(support)
    loss = head.geometry_loss(
        features,
        gamma,
        torch.ones(5, 2),
        margin=0.2,
        tail_priority=0.5,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum().item() > 0


def test_tail_aware_rdb_prioritizes_rare_prototypes_without_unbounded_shift():
    torch.manual_seed(5)
    features = torch.randn(4, 1, 4, requires_grad=True)
    prototypes = torch.randn(4, 4)
    support = torch.tensor([10.0, 1.0, 100.0, 5.0])
    gamma = torch.softmax(torch.randn(4, 1, 4), dim=-1)
    confidence = torch.ones(4, 1)
    module = RDB(
        feature_dim=4,
        max_strength=0.2,
        tail_aware=True,
        tail_strength=0.5,
    )
    with torch.no_grad():
        module.output.weight.normal_(0.0, 0.05)
    output = module(
        features,
        prototypes,
        support,
        gamma,
        confidence,
        lengths=torch.tensor([4]),
    )
    assert output["tail_priority"].shape == (4, 1)
    assert output["effective_strength"].max().item() <= module.max_strength
    assert output["tail_weight"].min().item() >= 1.0
    assert torch.isfinite(output["features"]).all()
    output["features"].sum().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
