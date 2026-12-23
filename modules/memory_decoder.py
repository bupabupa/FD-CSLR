import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossFrameMemoryDecoder(nn.Module):
    """Sequence-level memory bottleneck with frame-to-memory decoding.

    A small set of learned memory queries first attends over all valid frames
    to build a compressed cross-frame memory. Each frame then cross-attends to
    that memory through a residual decoder, allowing rare or ambiguous glosses
    to aggregate evidence from other parts of the same video.
    """

    def __init__(
        self,
        hidden_size,
        num_memory_tokens=16,
        num_layers=1,
        nhead=8,
        dropout=0.1,
        gate_init=0.1,
    ):
        super().__init__()
        hidden_size = int(hidden_size)
        num_memory_tokens = int(num_memory_tokens)
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if num_memory_tokens < 1:
            raise ValueError("num_memory_tokens must be positive")
        if nhead < 1 or hidden_size % nhead != 0:
            nhead = 8 if hidden_size % 8 == 0 else 4 if hidden_size % 4 == 0 else 1
        if not math.isfinite(float(gate_init)) or not 0.0 <= float(gate_init) <= 1.0:
            raise ValueError("gate_init must be between zero and one")

        self.hidden_size = hidden_size
        self.num_memory_tokens = num_memory_tokens
        self.memory_queries = nn.Parameter(
            torch.randn(num_memory_tokens, hidden_size) * 0.02
        )
        self.memory_key_projection = nn.Linear(
            hidden_size,
            hidden_size,
            bias=False,
        )
        self.memory_norm = nn.LayerNorm(hidden_size)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=2 * hidden_size,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=int(num_layers),
            norm=nn.LayerNorm(hidden_size),
        )
        self.output_projection = nn.Linear(
            hidden_size,
            hidden_size,
            bias=True,
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        gate = min(max(float(gate_init), 1e-4), 1.0 - 1e-4)
        self.gate_logit = nn.Parameter(
            torch.tensor(math.log(gate / (1.0 - gate)))
        )

    def memory_gate(self):
        return torch.sigmoid(self.gate_logit)

    def forward(self, features, lengths=None):
        if features.ndim != 3 or features.size(-1) != self.hidden_size:
            raise ValueError(
                "features must have shape [T,B,hidden_size]"
            )
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        time_steps, batch_size, _ = features.shape
        if lengths is None:
            lengths = features.new_full(
                (batch_size,),
                time_steps,
                dtype=torch.long,
            )
        lengths = torch.as_tensor(
            lengths,
            device=features.device,
            dtype=torch.long,
        ).reshape(-1)
        if lengths.numel() != batch_size:
            raise ValueError("lengths must have one value per batch item")
        if (lengths < 0).any() or (lengths > time_steps).any():
            raise ValueError("lengths must be between zero and T")
        valid = (
            torch.arange(time_steps, device=features.device).view(1, -1)
            < lengths.view(-1, 1)
        )

        frame_tokens = features.transpose(0, 1)
        key_tokens = self.memory_key_projection(frame_tokens)
        key_tokens = key_tokens.masked_fill(
            ~valid.unsqueeze(-1),
            0.0,
        )
        queries = self.memory_queries.unsqueeze(0).expand(
            batch_size,
            -1,
            -1,
        )
        scores = torch.einsum(
            "bmd,btd->bmt",
            queries,
            key_tokens,
        ) / math.sqrt(float(self.hidden_size))
        scores = scores.masked_fill(
            ~valid.unsqueeze(1),
            -1e9,
        )
        attention = torch.softmax(scores, dim=-1)
        memory = torch.einsum(
            "bmt,btd->bmd",
            attention,
            frame_tokens,
        )
        memory = self.memory_norm(memory + queries)
        decoded = self.decoder(
            frame_tokens,
            memory,
            tgt_key_padding_mask=~valid,
        )
        decoded = self.decoder.norm(decoded)
        update = self.output_projection(decoded)
        gate = self.memory_gate().to(
            device=features.device,
            dtype=features.dtype,
        )
        update = torch.tanh(update) * gate
        update = update.masked_fill(~valid.unsqueeze(-1), 0.0)
        output = torch.where(
            valid.unsqueeze(-1),
            frame_tokens + update,
            torch.zeros_like(frame_tokens),
        )
        return {
            "features": output.transpose(0, 1),
            "memory": memory,
            "memory_attention": attention,
            "gate": gate,
        }
