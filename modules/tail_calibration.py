import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TailCTCAdjuster(nn.Module):
    """Posterior-level prior adjustment for long-tailed CTC decoding.

    The adjustment uses a centered, bounded inverse-frequency signal. It has
    no trainable parameters, so existing checkpoints remain directly
    compatible when the module is enabled. ``tau=0`` is an exact identity.
    """

    def __init__(self, num_classes, blank_id=0, eps=1e-8):
        super().__init__()
        self.num_classes = int(num_classes)
        self.blank_id = int(blank_id)
        self.eps = float(eps)
        if self.num_classes < 2:
            raise ValueError("num_classes must include blank and one class")
        if not 0 <= self.blank_id < self.num_classes:
            raise ValueError("blank_id is outside the class range")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError("eps must be finite and positive")

    def tail_signal(self, class_log_prior):
        prior = torch.as_tensor(
            class_log_prior,
            dtype=torch.float32,
            device=class_log_prior.device
            if torch.is_tensor(class_log_prior)
            else None,
        ).reshape(-1)
        if prior.numel() != self.num_classes:
            raise ValueError("class_log_prior must match num_classes")
        nonblank = torch.cat(
            [prior[:self.blank_id], prior[self.blank_id + 1:]]
        ).to(dtype=torch.float32)
        nonblank = nonblank - nonblank.mean()
        scale = nonblank.abs().max().clamp_min(self.eps)
        # Lower-prior classes receive positive bias; higher-prior classes
        # receive negative bias. The signal is bounded in [-1, 1].
        signal = (-nonblank / scale).clamp(-1.0, 1.0)
        output = torch.zeros(
            self.num_classes,
            dtype=signal.dtype,
            device=signal.device,
        )
        nonblank_ids = torch.arange(
            self.num_classes,
            device=signal.device,
        ) != self.blank_id
        output[nonblank_ids] = signal
        return output

    def forward(
        self,
        logits,
        class_log_prior,
        tau,
        input_is_log_probs=False,
    ):
        if logits.ndim < 1 or logits.size(-1) != self.num_classes:
            raise ValueError("logits must have num_classes in the last dimension")
        tau = float(tau)
        if not math.isfinite(tau) or tau < 0.0:
            raise ValueError("tau must be finite and non-negative")
        signal = self.tail_signal(class_log_prior).to(
            device=logits.device,
            dtype=logits.dtype,
        )
        bias = tau * signal
        adjusted = logits + bias
        if input_is_log_probs:
            adjusted = F.log_softmax(adjusted, dim=-1)
        return {
            "logits": adjusted,
            "bias": bias,
            "signal": signal,
            "tau": logits.new_tensor(tau),
        }
