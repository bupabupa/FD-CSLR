import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.text_prototype import build_lexical_embeddings


class RetrievalHead(nn.Module):
    """Open-class retrieval head for continuous sign language recognition.

    Non-blank classes are represented by a bank of visual prototype slots and
    a frozen lexical text-prototype bank. Frame queries retrieve both banks;
    the tail-aware text gate lets low-support classes lean more heavily on
    linguistic anchors. There is no fixed linear classifier over hidden
    features.
    """

    def __init__(
        self,
        num_classes,
        feature_dim,
        gloss_dict,
        text_embedding_dim=256,
        text_ngram_min=3,
        text_ngram_max=5,
        retrieval_slots=2,
        temperature=0.1,
        text_gate_init=0.0,
        text_tail_bias=0.5,
        confidence_threshold=0.1,
        class_prior_path=None,
    ):
        super().__init__()
        num_classes = int(num_classes)
        feature_dim = int(feature_dim)
        retrieval_slots = int(retrieval_slots)
        if num_classes < 2:
            raise ValueError("num_classes must include blank and one gloss")
        if feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if retrieval_slots < 1:
            raise ValueError("retrieval_slots must be positive")
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(float(text_tail_bias)) or float(text_tail_bias) < 0.0:
            raise ValueError("text_tail_bias must be finite and non-negative")
        if not 0.0 <= float(confidence_threshold) <= 1.0:
            raise ValueError("confidence_threshold must be between zero and one")

        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.retrieval_slots = retrieval_slots
        self.temperature = float(temperature)
        self.text_tail_bias = float(text_tail_bias)
        self.confidence_threshold = float(confidence_threshold)

        lexical = build_lexical_embeddings(
            gloss_dict,
            num_classes,
            int(text_embedding_dim),
            ngram_min=int(text_ngram_min),
            ngram_max=int(text_ngram_max),
        )
        self.register_buffer("lexical_embeddings", lexical)
        self.text_projection = nn.Linear(
            int(text_embedding_dim),
            feature_dim,
            bias=False,
        )
        nn.init.xavier_uniform_(self.text_projection.weight)

        self.visual_memory = nn.Parameter(
            torch.zeros(num_classes, retrieval_slots, feature_dim)
        )
        self.blank_logit = nn.Parameter(torch.zeros(()))
        self.text_gate_logit = nn.Parameter(
            torch.tensor(float(text_gate_init))
        )
        self.register_buffer(
            "tail_signal",
            torch.zeros(num_classes),
        )
        if class_prior_path:
            prior_path = Path(class_prior_path)
            if not prior_path.is_file():
                raise FileNotFoundError(
                    "class prior does not exist: {}".format(prior_path)
                )
            prior = np.load(prior_path).astype(np.float32).reshape(-1)
            if prior.size != num_classes:
                raise ValueError(
                    "class prior must contain one value per class"
                )
            prior = np.clip(prior, 1e-8, None)
            prior = prior / prior.sum()
            nonblank = torch.from_numpy(
                np.log(prior[1:]).astype(np.float32)
            )
            nonblank = nonblank - nonblank.mean()
            scale = nonblank.abs().max().clamp_min(1e-6)
            signal = (-nonblank / scale).clamp(-1.0, 1.0)
            self.tail_signal[1:].copy_(signal)

        # Start visual slots from the text memory. This makes every tail
        # class identifiable at initialization without training a classifier.
        with torch.no_grad():
            text_prototypes = self._text_prototypes()
            self.visual_memory[1:, 0].copy_(text_prototypes)
            if retrieval_slots > 1:
                noise = torch.randn(
                    num_classes - 1,
                    retrieval_slots - 1,
                    feature_dim,
                    device=self.visual_memory.device,
                    dtype=self.visual_memory.dtype,
                )
                self.visual_memory[1:, 1:].copy_(
                    text_prototypes.unsqueeze(1)
                    + 0.01 * noise
                )

    def _text_prototypes(self):
        return F.normalize(
            self.text_projection(self.lexical_embeddings[1:]),
            dim=-1,
            eps=1e-6,
        )

    def text_gate(self):
        logits = (
            self.text_gate_logit
            + self.text_tail_bias * self.tail_signal[1:]
        )
        return torch.sigmoid(logits)

    def _retrieve(self, features):
        if features.ndim != 3 or features.size(-1) != self.feature_dim:
            raise ValueError(
                "features must have shape [T,B,feature_dim]"
            )
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        query = F.normalize(features, dim=-1, eps=1e-6)
        memory = F.normalize(
            self.visual_memory[1:],
            dim=-1,
            eps=1e-6,
        )
        visual_slots = torch.einsum(
            "tbd,csd->tbcs",
            query,
            memory,
        ) / self.temperature
        visual_similarity = visual_slots.max(dim=-1).values
        text_similarity = torch.einsum(
            "tbd,cd->tbc",
            query,
            self._text_prototypes(),
        ) / self.temperature
        gate = self.text_gate().to(
            device=query.device,
            dtype=query.dtype,
        ).view(1, 1, -1)
        nonblank = (1.0 - gate) * visual_similarity + gate * text_similarity
        blank = self.blank_logit.to(
            device=query.device,
            dtype=query.dtype,
        ).expand(*nonblank.shape[:-1], 1)
        logits = torch.cat([blank, nonblank], dim=-1)
        top_two = logits.detach().log_softmax(dim=-1).topk(
            2, dim=-1
        ).values
        confidence = top_two[..., 0] - top_two[..., 1]
        return {
            "logits": logits,
            "visual_similarity": visual_slots,
            "visual_score": visual_similarity,
            "text_similarity": text_similarity,
            "text_gate": gate,
            "confidence": confidence,
            "text_prototypes": self._text_prototypes(),
        }

    def forward(self, features):
        return self._retrieve(features)

    def alignment_loss(
        self,
        retrieval_logits,
        gamma,
        confidence,
    ):
        if retrieval_logits.shape != gamma.shape:
            raise ValueError("retrieval logits and gamma must match")
        valid_gamma = gamma
        mass = valid_gamma.sum(dim=-1)
        log_probs = retrieval_logits.masked_fill(
            ~torch.isfinite(retrieval_logits),
            -1e4,
        ).log_softmax(dim=-1)
        normalized = valid_gamma / mass.clamp_min(1e-8).unsqueeze(-1)
        per_frame = -(normalized * log_probs).sum(dim=-1)
        mask = (confidence >= self.confidence_threshold) & (mass > 0.0)
        if not mask.any():
            return retrieval_logits.sum() * 0.0
        tail_weight = (
            normalized * self.tail_signal.view(1, 1, -1).to(normalized.dtype)
        ).sum(dim=-1)
        weight = (1.0 + self.text_tail_bias * tail_weight).clamp_min(0.1)
        return (
            per_frame[mask] * weight[mask]
        ).sum() / weight[mask].sum().clamp_min(1e-8)

    def text_alignment_loss(self):
        visual = F.normalize(
            self.visual_memory[1:, 0],
            dim=-1,
            eps=1e-6,
        )
        text = self._text_prototypes()
        return (1.0 - F.cosine_similarity(
            visual,
            text,
            dim=-1,
            eps=1e-6,
        )).clamp_min(0.0).mean()

    def memory_regularization(self):
        return self.visual_memory[1:].square().mean()
