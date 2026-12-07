"""Supervised momentum-contrast model from the feature-learning notebook."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class SupMoCo(nn.Module):
    """MoCo v2 encoders with label-matched negatives in the memory queue."""

    def __init__(
        self,
        num_cl: int = 3,
        dim: int = 128,
        queue_size: int = 4096,
        momentum: float = 0.999,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.num_cl = num_cl
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.encoder_q = self._encoder(dim)
        self.encoder_k = self._encoder(dim)
        for query, key in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            key.data.copy_(query.data)
            key.requires_grad = False
        queue = torch.randn(dim, queue_size)
        self.register_buffer("queue", nn.functional.normalize(queue, dim=0))
        self.register_buffer("queue_labels", torch.full((num_cl, queue_size), -2, dtype=torch.long))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @staticmethod
    def _encoder(dim: int) -> nn.Module:
        encoder = models.resnet50(weights=None, zero_init_residual=True)
        encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        encoder.fc = nn.Sequential(nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, dim))
        return encoder

    @torch.no_grad()
    def _update_key_encoder(self) -> None:
        for query, key in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            key.data.mul_(self.momentum).add_(query.data, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _enqueue(self, keys: torch.Tensor, labels: torch.Tensor) -> None:
        batch = keys.shape[0]
        pointer = int(self.queue_ptr.item())
        indices = (torch.arange(batch, device=keys.device) + pointer) % self.queue_size
        self.queue[:, indices] = keys.T
        self.queue_labels[:, indices] = labels.T
        self.queue_ptr[0] = (pointer + batch) % self.queue_size

    def forward(
        self, query_images: torch.Tensor, key_images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = nn.functional.normalize(self.encoder_q(query_images), dim=1)
        with torch.no_grad():
            self._update_key_encoder()
            key = nn.functional.normalize(self.encoder_k(key_images), dim=1)
        positive = torch.einsum("nc,nc->n", query, key).unsqueeze(1)
        negative = torch.einsum("nc,ck->nk", query, self.queue.detach().clone())
        logits = torch.cat([positive, negative], dim=1) / self.temperature
        label_matches = labels.T.unsqueeze(2) == self.queue_labels.unsqueeze(1)
        positive_mask = torch.ones(
            (self.num_cl, labels.shape[0], 1), dtype=torch.bool, device=labels.device
        )
        masks = torch.cat([positive_mask, label_matches], dim=2)
        self._enqueue(key, labels)
        return logits, masks


class SupConQueueLoss(nn.Module):
    """Average log loss across the positive key and label-matched queued keys."""

    def forward(self, logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        log_prob = torch.log_softmax(logits, dim=1).unsqueeze(0)
        positive_count = masks.sum(dim=2).clamp_min(1)
        masked_log_prob = torch.where(masks, log_prob, torch.zeros_like(log_prob))
        return (-(masked_log_prob.sum(dim=2) / positive_count)).mean()
