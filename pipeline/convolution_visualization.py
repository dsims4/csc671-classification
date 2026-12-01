"""Show exactly what a trained filter does to a traffic sign photo."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
from torch.nn import functional as F

from pipeline.data_ingestion import DATASET_DIR
from pipeline.data_preparation import load_image, prepare_dataframes
from pipeline.experiment import RESULTS_DIR
from pipeline.model import build_model


def show_grid(axis, values, color_limit: float) -> None:
    """Draw a signed grid and label individual entries when they fit."""
    axis.imshow(values, cmap="RdBu_r", vmin=-color_limit, vmax=color_limit, interpolation="nearest")
    if values.shape[0] <= 5:
        coordinates = torch.cartesian_prod(*(torch.arange(size) for size in values.shape)).tolist()
        for (row, col), value in zip(coordinates, values.flatten().tolist(), strict=True):
            color = "white" if abs(value) > 0.65 * color_limit else "#142b30"
            axis.text(col, row, f"{value:+.2f}", ha="center", va="center", color=color, fontsize=10)


@torch.inference_mode()
def plot_convolution(checkpoint_path: Path, output_dir: Path, image_path: Path | None = None) -> None:
    """Save a worked filter example and the actual first-layer feature maps."""
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    settings = saved.get("model_settings", {})
    model = build_model(**settings)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    class_id = None
    if image_path is None:
        _, validation, _ = prepare_dataframes(DATASET_DIR, seed=saved.get("split_seed", saved["seed"]))
        stop_signs = validation.loc[validation["class_id"] == 14]
        if stop_signs.empty:
            stop_signs = validation
        sample = stop_signs.iloc[len(stop_signs) // 2]
        image_path, class_id = sample["image_path"], int(sample["class_id"])

    image = load_image(image_path)
    rgb = image.permute(1, 2, 0)
    mean, std = saved["mean"][:, None, None], saved["std"][:, None, None]
    normalized = (image.to(torch.float32).div(255.0) - mean) / std
    conv, relu, pool = model[:3]
    response = conv(normalized.unsqueeze(0))
    activated = relu(response)
    pooled = pool(activated)
    filter_id = int(activated[0].flatten(1).var(dim=1, correction=0).argmax())
    response, activated, pooled = (tensor[0, filter_id] for tensor in (response, activated, pooled))
    height, width = response.shape
    size = conv.kernel_size[0]
    radius = size // 2
    margin = min(radius, (min(height, width) - 1) // 2)
    interior = response[margin:height - margin, margin:width - margin]
    row, col = divmod(int(interior.argmax()), interior.shape[1])
    row, col = row + margin, col + margin
    padded = F.pad(normalized, (radius,) * 4)
    patch = padded[:, row:row + size, col:col + size]
    weights = conv.weight[filter_id]
    channel_terms = (patch * weights).sum(dim=(1, 2))
    bias = conv.bias[filter_id]
    pixel = response[row, col]
    torch.testing.assert_close(channel_terms.sum() + bias, pixel, atol=2e-5, rtol=2e-5)
    limit = max(float(response.abs().max()), 1e-6)
    positive_limit = max(float(activated.max()), 1e-6)
    output_dir.mkdir(parents=True, exist_ok=True)

    paper = "#fbf8f0"
    highlight = "#ffb000"
    figure = plt.figure(figsize=(12, 4.6), layout="constrained", facecolor=paper)
    grid = figure.add_gridspec(2, 4, height_ratios=(1, 0.19))
    panels = [figure.add_subplot(grid[0, i]) for i in range(4)]
    panels[0].imshow(rgb, interpolation="nearest")
    panels[0].add_patch(Rectangle((col - radius - 0.5, row - radius - 0.5), size, size,
                                  fill=False, edgecolor=highlight, linewidth=2.5))
    show_grid(panels[1], patch[0], max(float(patch[0].abs().max()), 1e-6))
    show_grid(panels[2], weights[0], max(float(weights[0].abs().max()), 1e-6))
    panels[3].imshow(response, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    panels[3].add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1,
                                  fill=False, edgecolor=highlight, linewidth=2))
    titles = ("1   Pick a window", "2   Read the red pixels", "3   Multiply by the red weights", "4   Write one output value")
    for axis, title in zip(panels, titles, strict=True):
        axis.set_title(title, fontsize=12, color="#142b30")
        axis.set_axis_off()
    bottom = figure.add_subplot(grid[1, :])
    bottom.axis("off")
    red, green, blue = channel_terms.tolist()
    bottom.text(0.5, 0.56, f"Red {red:+.3f}   +   green ({green:+.3f})   +   blue ({blue:+.3f})"
                f"   +   bias ({float(bias):+.3f})   =   {float(pixel):+.3f}",
                ha="center", va="center", fontsize=15, color="#142b30")
    figure.savefig(output_dir / "convolution-window.png", dpi=160)
    plt.close(figure)

    mix = settings.get("pooling_mix", 1.0)
    pool_label = {0.0: "Average pooling", 1.0: "Max pooling"}.get(mix, f"{mix:.0%} max pooling")
    figure, axes = plt.subplots(1, 4, figsize=(12, 4.2), layout="constrained", facecolor=paper)
    axes[0].imshow(rgb, interpolation="nearest")
    axes[1].imshow(response, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    axes[2].imshow(activated, cmap="viridis", vmin=0, vmax=positive_limit, interpolation="nearest")
    axes[3].imshow(pooled, cmap="viridis", vmin=0, vmax=positive_limit, interpolation="nearest")
    labels = (
        ("Input photo", f"{width} × {height} pixels"),
        ("Convolution", "Blue is negative, red is positive"),
        ("After ReLU", "Negative values become zero"),
        (pool_label, f"{pooled.shape[1]} × {pooled.shape[0]} values"),
    )
    for axis, (title, detail) in zip(axes, labels, strict=True):
        axis.set_title(title, fontsize=15, color="#142b30")
        axis.text(0.5, -0.10, detail, ha="center", va="top", transform=axis.transAxes, fontsize=10.5)
        axis.set_axis_off()
    figure.savefig(output_dir / "feature-maps.png", dpi=160)
    plt.close(figure)

    report = {
        "image": str(image_path),
        "class_id": class_id,
        "checkpoint": str(checkpoint_path),
        "epoch": saved["epoch"],
        "first_kernel_size": size,
        "filter_index": filter_id,
        "row": row,
        "column": col,
        "normalized_rgb_window": patch.tolist(),
        "rgb_filter_weights": weights.tolist(),
        "rgb_contributions": channel_terms.tolist(),
        "bias": float(bias),
        "output_value": float(pixel),
    }
    (output_dir / "convolution.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved the convolution walkthrough to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--image", type=Path, help="Use this photo instead of the default validation example.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "convolution")
    args = parser.parse_args()
    plot_convolution(args.checkpoint, args.output_dir, args.image)


if __name__ == "__main__":
    main()
