"""Define a compact classifier for 32 x 32 RGB traffic sign images."""

import torch
from torch import Tensor, nn


class MixedPool(nn.Module):
    """Blend average and max pooling over each 2 × 2 window."""

    def __init__(self, max_fraction: float) -> None:
        """Set the fraction of the pooled output contributed by the maximum.

        Args:
            max_fraction: Weight on the maximum in each window.
        """
        super().__init__()
        self.max_fraction = max_fraction

    def forward(self, images: Tensor) -> Tensor:
        """Downsample each feature map by blending its local averages and maxima.

        Args:
            images: Batch of convolutional feature maps in channel-first order.

        Returns:
            Feature maps at half the spatial resolution.
        """
        average = nn.functional.avg_pool2d(images, 2)
        maximum = nn.functional.max_pool2d(images, 2)
        return torch.lerp(average, maximum, self.max_fraction)


def build_model(*, pooling_mix: float = 1.0, kernel_size: int = 3, channel_width: int = 32) -> nn.Sequential:
    """Build a CNN with one raw output score per sign class.

    Args:
        pooling_mix: Fraction of max pooling used in the first pooling layer.
        kernel_size: Odd spatial size of the first convolution.
        channel_width: Number of channels in the second convolution.

    Returns:
        A model accepting batches of 32 × 32 RGB images.

    Raises:
        ValueError: If a fraction, kernel size, or channel width is invalid.
    """
    if not 0 <= pooling_mix <= 1:
        raise ValueError("Pooling mix must be between 0 and 1.")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")
    if channel_width <= 0:
        raise ValueError("Channel width must be positive.")

    if pooling_mix == 1:
        pool = nn.MaxPool2d(2)
    elif pooling_mix == 0:
        pool = nn.AvgPool2d(2)
    else:
        pool = MixedPool(pooling_mix)

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.ReLU(),
        pool,

        nn.Conv2d(16, channel_width, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Flatten(),
        nn.Linear(channel_width * 8 * 8, 43),
    )
