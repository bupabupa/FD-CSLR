import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18


class R3DVideoEncoder(nn.Module):
    """Video-level R3D-18 encoder with a temporal-preserving option.

    The stock R3D-18 downsamples time by 8x. For CTC sequence recognition we
    optionally keep the final stage's temporal stride at one, yielding a 4x
    temporal reduction while retaining the pretrained spatial/3D filters.
    """

    def __init__(
        self,
        hidden_size=1024,
        pretrained=True,
        input_size=112,
        preserve_temporal=True,
    ):
        super().__init__()
        hidden_size = int(hidden_size)
        input_size = int(input_size)
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if input_size < 1:
            raise ValueError("input_size must be positive")
        weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
        backbone = r3d_18(weights=weights)
        backbone.fc = nn.Identity()
        backbone.avgpool = nn.Identity()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.preserve_temporal = bool(preserve_temporal)
        if self.preserve_temporal:
            # Keep the final stage at temporal stride one. Spatial strides
            # remain unchanged, so the pretrained spatial filters are reused.
            first_block = self.backbone.layer4[0]
            first_block.conv1[0].stride = (
                1,
                first_block.conv1[0].stride[1],
                first_block.conv1[0].stride[2],
            )
            if first_block.downsample is not None:
                first_block.downsample[0].stride = (
                    1,
                    first_block.downsample[0].stride[1],
                    first_block.downsample[0].stride[2],
                )
        self.projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, hidden_size),
        )

    def forward(self, video, lengths=None):
        if video.ndim != 5:
            raise ValueError("video must have shape [B,T,C,H,W]")
        if video.size(1) < 1:
            raise ValueError("video must contain at least one frame")
        batch_size, time_steps = video.shape[:2]
        if lengths is None:
            lengths = video.new_full(
                (batch_size,),
                time_steps,
                dtype=torch.long,
            )
        lengths = torch.as_tensor(
            lengths,
            device=video.device,
            dtype=torch.long,
        ).reshape(-1)
        if lengths.numel() != batch_size:
            raise ValueError("lengths must have one value per batch item")
        if (lengths < 0).any() or (lengths > time_steps).any():
            raise ValueError("lengths must be between zero and T")

        inputs = video.permute(0, 2, 1, 3, 4).to(dtype=torch.float32)
        valid = (
            torch.arange(time_steps, device=video.device).view(1, -1)
            < lengths.view(-1, 1)
        )
        inputs = inputs * valid[:, None, :, None, None].to(inputs.dtype)
        if inputs.shape[-2] != self.input_size or inputs.shape[-1] != self.input_size:
            inputs = F.interpolate(
                inputs,
                size=(time_steps, self.input_size, self.input_size),
                mode="trilinear",
                align_corners=False,
            )

        x = self.backbone.stem(inputs)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        # [B,512,T',H',W'] -> [T',B,hidden_size]
        features = x.mean(dim=(3, 4)).permute(2, 0, 1)
        features = self.projection(features)
        output_lengths = (
            (lengths + 3).div(4, rounding_mode="floor")
            if self.preserve_temporal
            else (lengths + 7).div(8, rounding_mode="floor")
        )
        output_lengths = output_lengths.clamp(
            min=1,
            max=features.size(0),
        )
        output_mask = (
            torch.arange(features.size(0), device=features.device).view(-1, 1)
            < output_lengths.view(1, -1)
        )
        features = features.masked_fill(
            ~output_mask.unsqueeze(-1),
            0.0,
        )
        return {
            "features": features,
            "feat_len": output_lengths.cpu(),
        }
