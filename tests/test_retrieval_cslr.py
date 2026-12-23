import numpy as np
import torch

from modules.memory_decoder import CrossFrameMemoryDecoder
from modules.retrieval_head import RetrievalHead
from modules.tconv import TemporalConv
from retrieval_network import TemporalTransformer


def _gloss_dict(num_classes):
    return {
        "GLOSS{}".format(index): (index + 1,)
        for index in range(num_classes - 1)
    }


def test_retrieval_head_is_classifier_free_and_differentiable():
    torch.manual_seed(11)
    head = RetrievalHead(
        num_classes=5,
        feature_dim=8,
        gloss_dict=_gloss_dict(5),
        retrieval_slots=2,
        temperature=0.2,
        text_tail_bias=0.5,
    )
    features = torch.randn(6, 2, 8, requires_grad=True)
    output = head(features)
    assert output["logits"].shape == (6, 2, 5)
    assert output["visual_similarity"].shape == (6, 2, 4, 2)
    assert output["text_similarity"].shape == (6, 2, 4)
    assert not hasattr(head, "classifier")
    assert torch.isfinite(output["logits"]).all()
    output["logits"].logsumexp(dim=-1).mean().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert head.visual_memory.grad is not None
    assert head.visual_memory.grad.abs().sum().item() > 0
    assert head.text_projection.weight.grad is not None
    assert head.text_projection.weight.grad.abs().sum().item() > 0


def test_retrieval_tail_gate_uses_prior(tmp_path):
    prior = np.array([1000.0, 900.0, 100.0, 10.0, 1.0], dtype=np.float32)
    prior_path = tmp_path / "prior.npy"
    np.save(prior_path, prior)
    head = RetrievalHead(
        num_classes=5,
        feature_dim=8,
        gloss_dict=_gloss_dict(5),
        text_tail_bias=1.0,
        class_prior_path=str(prior_path),
    )
    gate = head.text_gate()
    assert gate[-1].item() > gate[0].item()
    assert gate.shape == (4,)


def test_temporal_transformer_masks_padding_and_preserves_shape():
    torch.manual_seed(13)
    model = TemporalTransformer(
        hidden_size=16,
        num_layers=1,
        nhead=4,
        dropout=0.0,
    )
    features = torch.randn(7, 2, 16, requires_grad=True)
    lengths = torch.tensor([7, 3])
    output = model(features, lengths)
    assert output.shape == features.shape
    assert torch.isfinite(output).all()
    torch.testing.assert_close(
        output[3:, 1],
        torch.zeros_like(output[3:, 1]),
    )
    output.sum().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()


def test_temporal_conv_without_fixed_classifier_returns_no_logits():
    module = TemporalConv(
        input_size=8,
        hidden_size=8,
        conv_type=0,
        num_classes=-1,
    )
    features = torch.randn(2, 8, 12)
    output = module(features, torch.tensor([12, 10]))
    assert output["conv_logits"] is None
    assert output["visual_feat"].shape == (10, 2, 8)


def test_cross_frame_memory_decoder_uses_memory_and_masks_padding():
    torch.manual_seed(17)
    decoder = CrossFrameMemoryDecoder(
        hidden_size=16,
        num_memory_tokens=4,
        num_layers=1,
        nhead=4,
        dropout=0.0,
    )
    with torch.no_grad():
        decoder.output_projection.weight.normal_(0.0, 0.05)
    features = torch.randn(7, 2, 16, requires_grad=True)
    output = decoder(features, torch.tensor([7, 3]))
    assert output["features"].shape == features.shape
    assert output["memory"].shape == (2, 4, 16)
    assert output["memory_attention"].shape == (2, 4, 7)
    assert 0.0 < output["gate"].item() < 1.0
    torch.testing.assert_close(
        output["features"][3:, 1],
        torch.zeros_like(output["features"][3:, 1]),
    )
    output["features"].sum().backward()
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert decoder.memory_queries.grad is not None
    assert decoder.memory_queries.grad.abs().sum().item() > 0
