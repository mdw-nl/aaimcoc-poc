"""Gated attention multiple-instance-learning head for slide-level classification.

The architecture follows Lu et al. 2021 (CLAM, single-branch variant): a projection of every
patch embedding to 512 dimensions, a gated attention module that scores each patch, a slide
classifier on the attention-weighted mean, and per-class instance classifiers that are trained on
the most and least attended patches as a clustering constraint. Module and parameter names match
the reference implementation's state-dict keys so checkpoints trained with it load here.
"""

import torch
import torch.nn.functional as F
from torch import nn

HIDDEN_DIM = 512
ATTENTION_DIM = 256


class GatedAttention(nn.Module):
    """Score each patch with a tanh branch gated by a sigmoid branch."""

    def __init__(self, in_dim: int, attention_dim: int, dropout: float) -> None:
        """Build the two gating branches and the scoring layer."""
        super().__init__()
        self.attention_a = nn.Sequential(
            nn.Linear(in_dim, attention_dim), nn.Tanh(), nn.Dropout(dropout)
        )
        self.attention_b = nn.Sequential(
            nn.Linear(in_dim, attention_dim), nn.Sigmoid(), nn.Dropout(dropout)
        )
        self.attention_c = nn.Linear(attention_dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unnormalised attention logits of shape ``(n, 1)`` and the input."""
        scores = self.attention_c(self.attention_a(h) * self.attention_b(h))
        return scores, h


class ClamSB(nn.Module):
    """Single-branch attention-MIL classifier over one slide's patch embeddings."""

    def __init__(
        self,
        embed_dim: int = 1536,
        n_classes: int = 2,
        dropout: float = 0.25,
        k_sample: int = 8,
    ) -> None:
        """Create the projection, attention, slide and instance classifiers."""
        super().__init__()
        self.n_classes = n_classes
        self.k_sample = k_sample
        self.attention_net = nn.Sequential(
            nn.Linear(embed_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(dropout),
            GatedAttention(HIDDEN_DIM, ATTENTION_DIM, dropout),
        )
        self.classifiers = nn.Linear(HIDDEN_DIM, n_classes)
        self.instance_classifiers = nn.ModuleList(
            [nn.Linear(HIDDEN_DIM, 2) for _ in range(n_classes)]
        )

    @property
    def embed_dim(self) -> int:
        """Input feature width this head was built for."""
        return self.attention_net[0].in_features

    def forward(
        self, features: torch.Tensor, label: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Classify one slide.

        Args:
            features: patch embeddings, shape ``(n_patches, embed_dim)``.
            label: slide label as a 0-d long tensor; when given, the instance loss is computed.

        Returns:
            logits ``(1, n_classes)``, attention weights ``(1, n_patches)`` after softmax, and the
            instance loss (zero when no label is given).
        """
        scores, h = self.attention_net(features)
        attention = F.softmax(scores.transpose(1, 0), dim=1)
        instance_loss = scores.new_zeros(())
        if label is not None:
            instance_loss = self._instance_loss(attention, h, int(label.item()))
        slide_embedding = attention @ h
        logits = self.classifiers(slide_embedding)
        return logits, attention, instance_loss

    def _instance_loss(self, attention: torch.Tensor, h: torch.Tensor, label: int) -> torch.Tensor:
        """Cross-entropy on the top-k (positive) and bottom-k (negative) attended patches."""
        n_patches = h.shape[0]
        k = min(self.k_sample, n_patches // 2) if n_patches >= 2 else 0
        if k == 0:
            return attention.new_zeros(())
        top_index = torch.topk(attention, k, dim=1)[1].flatten()
        bottom_index = torch.topk(-attention, k, dim=1)[1].flatten()
        instances = torch.cat([h[top_index], h[bottom_index]], dim=0)
        targets = torch.cat([instances.new_ones(k), instances.new_zeros(k)]).long()
        predictions = self.instance_classifiers[label](instances)
        return F.cross_entropy(predictions, targets)


def embed_dim_of(state_dict: dict[str, torch.Tensor]) -> int:
    """Read the input width from a head's state dict."""
    return int(state_dict["attention_net.0.weight"].shape[1])


def expected_state_dict_keys(n_classes: int = 2) -> list[str]:
    """The key set a compatible checkpoint must contain, for validation and tests."""
    keys = [
        "attention_net.0.weight",
        "attention_net.0.bias",
        "attention_net.3.attention_a.0.weight",
        "attention_net.3.attention_a.0.bias",
        "attention_net.3.attention_b.0.weight",
        "attention_net.3.attention_b.0.bias",
        "attention_net.3.attention_c.weight",
        "attention_net.3.attention_c.bias",
        "classifiers.weight",
        "classifiers.bias",
    ]
    for index in range(n_classes):
        keys += [f"instance_classifiers.{index}.weight", f"instance_classifiers.{index}.bias"]
    return keys
