import torch

from modules.r3d_encoder import R3DVideoEncoder


def test_r3d_encoder_preserves_sequence_output_and_masks_padding():
    torch.manual_seed(23)
    encoder = R3DVideoEncoder(
        hidden_size=16,
        pretrained=False,
        input_size=16,
        preserve_temporal=True,
    )
    video = torch.randn(2, 8, 3, 16, 16, requires_grad=True)
    output = encoder(video, torch.tensor([8, 1]))
    assert output["features"].shape == (2, 2, 16)
    assert output["feat_len"].tolist() == [2, 1]
    assert output["features"][1, 1].abs().sum().item() == 0.0
    assert torch.isfinite(output["features"]).all()
    output["features"].sum().backward()
    assert video.grad is not None
    assert torch.isfinite(video.grad).all()


def test_r3d_encoder_supports_stock_temporal_stride():
    encoder = R3DVideoEncoder(
        hidden_size=16,
        pretrained=False,
        input_size=16,
        preserve_temporal=False,
    )
    encoder.eval()
    video = torch.randn(1, 8, 3, 16, 16)
    output = encoder(video, torch.tensor([8]))
    assert output["features"].shape == (1, 1, 16)
    assert output["feat_len"].tolist() == [1]
