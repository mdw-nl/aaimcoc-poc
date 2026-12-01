"""Local training and evaluation of the attention-MIL head on one node's slides."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from v6_aaimcoc.data import Slide, label_of, load_features, sampling_weights
from v6_aaimcoc.model import ClamSB


@dataclass(frozen=True)
class Metrics:
    """Slide-level metrics over one set of slides."""

    n: int
    loss: float
    accuracy: float
    auc: float | None

    def as_dict(self) -> dict[str, float | int | None]:
        """JSON-ready form."""
        return {"n": self.n, "loss": self.loss, "accuracy": self.accuracy, "auc": self.auc}


def binary_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Area under the ROC curve from the rank statistic, or ``None`` if one class is absent."""
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    order = np.argsort(np.concatenate([positives, negatives]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    sorted_scores = np.concatenate([positives, negatives])[order]
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        ranks[order[index : end + 1]] = (index + end) / 2.0 + 1.0
        index = end + 1
    rank_sum = ranks[: len(positives)].sum()
    u_statistic = rank_sum - len(positives) * (len(positives) + 1) / 2.0
    return float(u_statistic / (len(positives) * len(negatives)))


def train_epoch(
    model: ClamSB,
    slides: list[Slide],
    optimizer: torch.optim.Optimizer,
    bag_weight: float,
    generator: torch.Generator,
) -> float:
    """Train for one pass of class-balanced sampling and return the mean loss."""
    model.train()
    weights = sampling_weights(slides, model.n_classes)
    order = torch.multinomial(weights, len(slides), replacement=True, generator=generator)
    total_loss = 0.0
    for index in order.tolist():
        slide = slides[index]
        features = load_features(slide.path)
        label = torch.tensor(label_of(slide), dtype=torch.long)
        optimizer.zero_grad()
        logits, _, instance_loss = model(features, label)
        bag_loss = F.cross_entropy(logits, label.view(1))
        loss = bag_weight * bag_loss + (1.0 - bag_weight) * instance_loss
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(slides))


def evaluate(model: ClamSB, slides: list[Slide]) -> Metrics:
    """Compute loss, accuracy and AUC over slides without updating the model."""
    model.eval()
    if not slides:
        return Metrics(n=0, loss=float("nan"), accuracy=float("nan"), auc=None)
    scores: list[float] = []
    labels: list[int] = []
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for slide in slides:
            truth = label_of(slide)
            features = load_features(slide.path)
            logits, _, _ = model(features)
            label = torch.tensor([truth], dtype=torch.long)
            total_loss += float(F.cross_entropy(logits, label).item())
            probabilities = F.softmax(logits, dim=1)[0]
            scores.append(float(probabilities[1].item()) if model.n_classes == 2 else 0.0)
            labels.append(truth)
            correct += int(int(torch.argmax(probabilities).item()) == truth)
    auc = binary_auc(np.asarray(scores), np.asarray(labels)) if model.n_classes == 2 else None
    return Metrics(
        n=len(slides),
        loss=total_loss / len(slides),
        accuracy=correct / len(slides),
        auc=auc,
    )


def predict_probabilities(model: ClamSB, slides: list[Slide]) -> list[list[float]]:
    """Class probabilities per slide, in manifest order, without touching the labels."""
    model.eval()
    rows: list[list[float]] = []
    with torch.no_grad():
        for slide in slides:
            logits, _, _ = model(load_features(slide.path))
            rows.append([float(x) for x in F.softmax(logits, dim=1)[0].tolist()])
    return rows
