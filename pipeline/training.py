"""Train the traffic sign classifier and record batch metrics."""

from collections.abc import Callable
from itertools import batched

import torch
from torch import nn
from tqdm import tqdm

from pipeline.data_normalization import iter_normalized_pairs


def train_batches(model, optimizer, batches, *, record_batches=True, on_gradient=None):
    """Update the classifier once per batch and return its mean training loss.

    Args:
        model: Classifier that returns one logit per class.
        optimizer: Optimizer used to update the model.
        batches: Iterable of image and label tensors on the model device.
        record_batches: Keep per-batch loss and gradient norm measurements.
        on_gradient: Optional callback for the recorded gradient norms.

    Returns:
        Mean cross-entropy per image and the recorded batch metrics.

    Raises:
        ValueError: If the iterable contains no images.
    """
    model.train()
    history = []
    losses = []
    sizes = []

    for images, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        scores = model(images)
        loss = nn.functional.cross_entropy(scores, labels)
        loss.backward()

        if record_batches:
            grad_norms = [
                parameter.grad.detach().norm()
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            grad_norm = torch.stack(grad_norms).norm().item()
        optimizer.step()

        sizes.append(len(labels))
        if record_batches:
            history.append({"loss": loss.item(), "grad_norm": grad_norm})
            if on_gradient is not None:
                on_gradient(grad_norm)
        else:
            losses.append(loss.detach())

    if not sizes:
        raise ValueError("Training requires at least one image.")
    # Sweeps read the device losses once per epoch to avoid synchronizing every step.
    batch_losses = [batch["loss"] for batch in history] if record_batches else torch.stack(losses).tolist()
    total_loss = sum(loss * size for loss, size in zip(batch_losses, sizes, strict=True))
    return total_loss / sum(sizes), history


def train_one_epoch(
    model, optimizer, frame, mean, std, *,
    batch_size=64, seed=42, on_gradient: Callable[[float], None] | None = None,
):
    """Run one training pass and record loss and gradients.

    Args:
        model: Classifier that returns one logit per class.
        optimizer: Optimizer that updates the model parameters.
        frame: Training image paths and integer class labels.
        mean: Per-channel means fitted on the training split.
        std: Per-channel standard deviations fitted on the training split.
        batch_size: Maximum number of examples processed in one step.
        seed: Seed for shuffling the training rows.
        on_gradient: Optional callback for each batch's global L2 gradient norm,
            measured after backpropagation and before the weight update.

    Returns:
        Mean cross-entropy per image and a list of batch loss and gradient metrics.

    Raises:
        ValueError: If the training frame is empty or the batch size is invalid.
        OSError: If a training image cannot be decoded or a callback output cannot be saved.
    """
    if frame.empty:
        raise ValueError("Training requires at least one image.")

    device = next(model.parameters()).device
    shuffled = frame.sample(frac=1, random_state=seed)
    pairs = iter_normalized_pairs(shuffled, mean, std)

    with tqdm(total=len(frame), desc="Training", unit="img") as progress:
        def batches():
            """Yield normalized tensors and advance the progress display."""
            for batch in batched(pairs, batch_size):
                images, labels = zip(*batch)
                yield torch.stack(images).to(device), torch.tensor(labels, dtype=torch.long, device=device)
                progress.update(len(batch))

        return train_batches(model, optimizer, batches(), on_gradient=on_gradient)
