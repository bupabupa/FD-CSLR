import math

import torch
import torch.nn as nn


class DynamicCostWeights(nn.Module):
    """Bounded class weights updated from posterior class difficulty.

    The static frequency weights remain an anchor. During training the module
    tracks a bias-corrected EMA of per-class posterior NLL, so classes that
    remain difficult receive a larger, but bounded, cost. All state is
    non-persistent to keep legacy checkpoint loading unchanged.
    """

    def __init__(
        self,
        base_weights,
        momentum=0.9,
        strength=0.5,
        max_weight=3.0,
        blank_id=0,
        confidence_threshold=0.05,
    ):
        super().__init__()
        base_weights = torch.as_tensor(
            base_weights,
            dtype=torch.float32,
        ).reshape(-1)
        if base_weights.numel() < 2:
            raise ValueError("base_weights must include blank and one class")
        if not torch.isfinite(base_weights).all() or torch.any(base_weights <= 0):
            raise ValueError("base_weights must be finite and positive")
        momentum = float(momentum)
        strength = float(strength)
        max_weight = float(max_weight)
        confidence_threshold = float(confidence_threshold)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if not math.isfinite(strength) or strength < 0.0:
            raise ValueError("strength must be finite and non-negative")
        if not math.isfinite(max_weight) or max_weight < 1.0:
            raise ValueError("max_weight must be finite and at least one")
        if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between zero and one")
        self.blank_id = int(blank_id)
        if not 0 <= self.blank_id < base_weights.numel():
            raise ValueError("blank_id is outside base_weights")
        self.momentum = momentum
        self.strength = strength
        self.max_weight = max_weight
        self.confidence_threshold = confidence_threshold
        self.register_buffer(
            "base_weights",
            base_weights.clamp_min(1e-8),
            persistent=False,
        )
        self.register_buffer(
            "difficulty",
            torch.zeros_like(base_weights),
            persistent=False,
        )
        self.register_buffer(
            "updates",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def update(self, logits, gamma, confidence=None):
        if gamma.shape != logits.shape:
            raise ValueError("gamma must match logits")
        if not torch.isfinite(gamma).all():
            raise ValueError("gamma must be finite")
        log_probs = logits.detach().log_softmax(dim=-1)
        weights = gamma.detach().to(dtype=log_probs.dtype)
        if confidence is not None:
            if confidence.shape != logits.shape[:2]:
                raise ValueError("confidence must have shape [T, B]")
            weights = weights * (
                confidence.to(device=logits.device, dtype=weights.dtype)
                >= self.confidence_threshold
            ).unsqueeze(-1)
        mass = weights.sum(dim=(0, 1))
        observed_nll = -(weights * log_probs).sum(dim=(0, 1)) / mass.clamp_min(1e-8)
        valid = mass >= 1e-4
        valid[self.blank_id] = False
        if not valid.any():
            return
        center = observed_nll[valid].mean()
        spread = observed_nll[valid].std(unbiased=False).clamp_min(1e-6)
        observed = torch.sigmoid((observed_nll - center) / spread)
        observed = torch.where(valid, observed, torch.zeros_like(observed))
        next_weight = self.momentum * self.difficulty + (1.0 - self.momentum) * observed
        self.updates.add_(1)
        count = int(self.updates.item())
        denominator = 1.0 - self.momentum ** count
        if denominator > 1e-8:
            next_weight = next_weight / denominator
        self.difficulty.copy_(next_weight.clamp(0.0, 1.0))

    def weights(self):
        active = torch.ones_like(self.difficulty)
        active[self.blank_id] = 0.0
        dynamic = self.base_weights * (
            1.0 + self.strength * self.difficulty * active
        )
        dynamic = dynamic.clamp_max(self.max_weight)
        if self.blank_id < dynamic.numel():
            dynamic[self.blank_id] = self.base_weights[self.blank_id]
        return dynamic

    def diagnostics(self):
        weights = self.weights()
        return {
            "weights": weights,
            "max": weights.max(),
            "mean": weights.mean(),
            "difficulty": self.difficulty,
        }
