"""Measure classifier loss, accuracy, and macro F1 on the validation split."""

from itertools import batched
from typing import NamedTuple

from sklearn.metrics import f1_score
import torch
from torch import nn

from pipeline.data_normalization import iter_normalized_pairs


class ValidationMetrics(NamedTuple):
    """Mean cross-entropy, accuracy, and macro F1 for one validation pass."""

    loss: float
    accuracy: float
    macro_f1: float


@torch.inference_mode()
def evaluate_batches(model, batches) -> ValidationMetrics:
    """Score a classifier on a stream of normalized validation batches.

    Args:
        model: Classifier that returns one logit per class.
        batches: Iterable of image and label tensors on the model device.

    Returns:
        Mean cross-entropy per image, accuracy, and macro F1 across all
        model classes. Accuracy and macro F1 are fractions from 0 to 1.

    Raises:
        ValueError: If the iterable contains no images.
    """
    model.eval()
    losses = []
    actual = []
    predicted = []

    for images, labels in batches:
        scores = model(images)
        losses.append(nn.functional.cross_entropy(scores, labels, reduction="sum"))
        actual.append(labels)
        predicted.append(scores.argmax(dim=1))

    if not losses:
        raise ValueError("Validation requires at least one image.")
    actual = torch.cat(actual).tolist()
    predicted = torch.cat(predicted).tolist()
    correct = sum(label == prediction for label, prediction in zip(actual, predicted, strict=True))
    macro_f1 = f1_score(actual, predicted, labels=range(scores.shape[1]), average="macro", zero_division=0)
    return ValidationMetrics(sum(torch.stack(losses).tolist()) / len(actual), correct / len(actual), float(macro_f1))


def evaluate_validation(model, frame, mean, std, *, batch_size=64) -> ValidationMetrics:
    """Evaluate the model on every image in the validation frame.

    Args:
        model: Classifier that returns one logit per class.
        frame: Validation image paths and integer class labels.
        mean: Per-channel means fitted on the training split.
        std: Per-channel standard deviations fitted on the training split.
        batch_size: Maximum number of images evaluated together.

    Returns:
        Mean cross-entropy per image, accuracy, and macro F1.

    Raises:
        ValueError: If the validation frame is empty or the batch size is invalid.
        OSError: If a validation image cannot be opened or decoded.
    """
    device = next(model.parameters()).device
    pairs = iter_normalized_pairs(frame, mean, std)

    def batches():
        """Yield normalized image and label tensors on the model device."""
        for batch in batched(pairs, batch_size):
            images, labels = zip(*batch)
            yield torch.stack(images).to(device), torch.tensor(labels, dtype=torch.long, device=device)

    return evaluate_batches(model, batches())


def validate(model, frame, mean, std, *, batch_size=64) -> tuple[float, float]:
    """Return validation loss and accuracy as a pair.

    Args:
        model: Classifier that returns one logit per class.
        frame: Validation image paths and integer class labels.
        mean: Per-channel means fitted on the training split.
        std: Per-channel standard deviations fitted on the training split.
        batch_size: Maximum number of images evaluated together.

    Returns:
        Mean cross-entropy per image and accuracy as a fraction from 0 to 1.

    Raises:
        ValueError: If the validation frame is empty or the batch size is invalid.
        OSError: If a validation image cannot be opened or decoded.
    """
    metrics = evaluate_validation(model, frame, mean, std, batch_size=batch_size)
    return metrics.loss, metrics.accuracy
