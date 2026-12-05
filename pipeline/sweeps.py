"""Compare CNN design choices using fixed data and paired training seeds."""

import argparse
from itertools import batched
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from environment import get_device
from pipeline.data_ingestion import DATASET_DIR
from pipeline.data_normalization import fit_normalization, iter_normalized_pairs
from pipeline.data_preparation import IMAGE_SIZE, prepare_dataframes
from pipeline.experiment import ARTIFACTS_DIR, RESULTS_DIR
from pipeline.model import build_model
from pipeline.training import train_batches
from pipeline.validation import evaluate_batches


BASELINE = {"pooling_mix": 1.0, "kernel_size": 3, "channel_width": 32, "learning_rate": 0.01}
SWEEPS = {
    "pooling": (
        "pooling_mix", "Max pooling in the first layer",
        (0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0),
    ),
    "kernel": ("kernel_size", "First convolution kernel size", tuple(range(1, 20, 2))),
    "width": ("channel_width", "Second convolution channels", (8, 12, 16, 20, 24, 32, 40, 48, 56, 64)),
    "learning-rate": (
        "learning_rate", "SGD learning rate",
        (0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2),
    ),
}
EPOCHS = 200
SEEDS = (42, 142, 242)
SPLIT_SEED = 42
BATCH_SIZE = 64
SHUFFLE_PROTOCOL = "independent-seed-epoch-v1"


def cache_images(frame, mean, std, device):
    """Load one split into normalized tensors once for use across trials.

    Args:
        frame: Split containing image paths and integer class labels.
        mean: RGB means fitted on the training split.
        std: RGB standard deviations fitted on the training split.
        device: Device used to train and score the models.

    Returns:
        Image and label tensors in the input row order on the given device.

    Raises:
        OSError: If any image cannot be read.
    """
    width, height = IMAGE_SIZE
    images = torch.empty((len(frame), 3, height, width), dtype=torch.float32)
    labels = torch.empty(len(frame), dtype=torch.long)
    for start, batch in enumerate(batched(iter_normalized_pairs(frame, mean, std), BATCH_SIZE)):
        pixels, class_ids = zip(*batch)
        offset = start * BATCH_SIZE
        images[offset:offset + len(batch)] = torch.stack(pixels)
        labels[offset:offset + len(batch)] = torch.tensor(class_ids, dtype=torch.long)
    return images.to(device), labels.to(device)


def batches(data, order=None):
    """Split cached images and labels into batches of the same size.

    Args:
        data: Image and label tensors in their original row order.
        order: Optional permutation of row positions for training.

    Returns:
        An iterator of aligned image and label tensors.
    """
    images, labels = data
    if order is not None:
        images = images.index_select(0, order)
        labels = labels.index_select(0, order)
    return zip(images.split(BATCH_SIZE), labels.split(BATCH_SIZE), strict=True)


def write_metrics(path: Path, metrics: dict) -> None:
    """Replace the metrics file only after writing a complete JSON document.

    Args:
        path: Destination for the metrics.
        metrics: Finite measurements and settings to serialize.

    Raises:
        OSError: If the destination cannot be written.
    """
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_trial(path: Path, epochs: int) -> dict:
    """Load a trial produced with the same epoch budget and shuffle protocol."""
    trial = json.loads(path.read_text(encoding="utf-8"))
    if trial.get("epoch_budget") != epochs or trial.get("shuffle_protocol") != SHUFFLE_PROTOCOL:
        raise ValueError(
            f"{path} uses a different epoch budget or shuffle protocol. "
            "Start the comparison in a fresh trial directory."
        )
    return trial


def run_trial(settings, seed, orders, train, validation, mean, std, work_dir):
    """Train one setting and save its validation history and best checkpoint.

    Args:
        settings: Pooling mix, first kernel, second width, and SGD learning rate.
        seed: Initialization seed paired with the baseline.
        orders: Training permutations for this seed in epoch order.
        train: Cached training images and labels.
        validation: Cached validation images and labels.
        mean: Training RGB means saved with the checkpoint.
        std: Training RGB standard deviations saved with the checkpoint.
        work_dir: Directory for trial outputs and reuse after interruption.

    Returns:
        Trial settings, parameter count, and per-epoch validation measurements.

    Raises:
        OSError: If a checkpoint or metrics file cannot be written.
    """
    trial_name = "-".join(f"{value:g}" for value in settings.values())
    folder = work_dir / trial_name / str(seed)
    record_path = folder / "metrics.json"
    if record_path.is_file():
        return read_trial(record_path, len(orders))
    folder.mkdir(parents=True, exist_ok=True)

    model_settings = {name: value for name, value in settings.items() if name != "learning_rate"}
    torch.manual_seed(seed)
    baseline = build_model()
    torch.manual_seed(seed)
    model = build_model(**model_settings)
    for layer, original in zip(model, baseline, strict=True):
        original_weights = original.state_dict()
        weights = layer.state_dict()
        # Match whole layers with identical shapes while keeping fan-in initialization for changed layers.
        if original_weights and all(weights[name].shape == value.shape for name, value in original_weights.items()):
            layer.load_state_dict(original_weights)

    model.to(train[0].device)
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"])
    trial = {
        "seed": seed,
        "settings": settings,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epoch_budget": len(orders),
        "shuffle_protocol": SHUFFLE_PROTOCOL,
        "epochs": [],
    }
    best_loss = float("inf")
    print(f"Training {trial_name}, seed {seed}", flush=True)
    for epoch, order in enumerate(orders, start=1):
        started = perf_counter()
        train_loss, _ = train_batches(model, optimizer, batches(train, order), record_batches=False)
        metrics = evaluate_batches(model, batches(validation))
        elapsed = perf_counter() - started
        if not isfinite(train_loss) or not isfinite(metrics.loss):
            trial["stopped_epoch"] = epoch
            print(f"  Epoch {epoch} stopped with non-finite loss", flush=True)
            break

        trial["epochs"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": metrics.loss,
            "validation_accuracy": metrics.accuracy,
            "validation_macro_f1": metrics.macro_f1,
            "epoch_seconds": elapsed,
        })
        print(f"  Epoch {epoch}: loss {metrics.loss:.4f}, F1 {metrics.macro_f1:.4f}, {elapsed:.1f}s", flush=True)
        if metrics.loss < best_loss:
            best_loss = metrics.loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_settings": model_settings,
                "epoch": epoch,
                "validation_loss": metrics.loss,
                "validation_macro_f1": metrics.macro_f1,
                "mean": mean,
                "std": std,
                "split_seed": SPLIT_SEED,
                "seed": seed,
                "batch_size": BATCH_SIZE,
                "learning_rate": settings["learning_rate"],
            }, folder / "model.pt")

    write_metrics(record_path, trial)
    return trial


def save_sweep(factor, label, levels, trials, device, work_dir):
    """Write the finished sweep metrics and one figure per validation measure.

    Args:
        factor: Short name used for the results folder.
        label: Human-readable experimental factor on the horizontal axis.
        levels: Factor settings in their plotted order.
        trials: Lists of paired seed results, one list per setting.
        device: Training device used for this sweep.
        work_dir: Directory containing the trial checkpoints.

    Raises:
        OSError: If results or figures cannot be saved.
    """
    import matplotlib.pyplot as plt

    settings_key = SWEEPS[factor][0]
    baseline = next(group for level, group in zip(levels, trials, strict=True) if level == BASELINE[settings_key])
    baseline_loss = {
        trial["seed"]: trial["epochs"][-1]["validation_loss"]
        for trial in baseline if len(trial["epochs"]) == EPOCHS
    }
    configurations = []
    for level, group in zip(levels, trials, strict=True):
        complete = {trial["seed"]: trial["epochs"][-1] for trial in group if len(trial["epochs"]) == EPOCHS}
        means = {
            measure: fmean(epoch[measure] for epoch in complete.values()) if complete else None
            for measure in ("validation_loss", "validation_accuracy", "validation_macro_f1")
        }
        differences = {
            seed: complete[seed]["validation_loss"] - reference
            for seed, reference in baseline_loss.items() if seed in complete
        }
        configurations.append({
            "setting": level,
            "parameters": group[0]["parameters"],
            "mean": means,
            "paired_loss_change": differences,
            "trials": group,
        })

    destination = RESULTS_DIR / factor
    destination.mkdir(parents=True, exist_ok=True)
    for filename, metric, ylabel in (
        ("loss.png", "validation_loss", "Validation cross-entropy"),
        ("accuracy.png", "validation_accuracy", "Validation accuracy"),
        ("f1.png", "validation_macro_f1", "Validation macro F1"),
    ):
        figure, axes = plt.subplots(figsize=(9, 5), layout="constrained")
        for level, group in zip(levels, trials, strict=True):
            values = [trial["epochs"][-1][metric] for trial in group if len(trial["epochs"]) == EPOCHS]
            axes.scatter([level] * len(values), values, color="tab:blue", alpha=0.55)
        means = [config["mean"][metric] for config in configurations]
        axes.plot(levels, [np.nan if value is None else value for value in means], marker="o", label="Seed mean")
        reference = means[levels.index(BASELINE[settings_key])]
        if reference is not None:
            axes.axhline(reference, color="0.45", linestyle="--", label="Baseline mean")
        if factor == "learning-rate":
            axes.set_xscale("log")
        axes.set(xlabel=label, ylabel=ylabel, title=f"{ylabel} after {EPOCHS} epochs")
        tick_labels = [f"{level:.0%}" for level in levels] if factor == "pooling" else [
            f"{level:g}" for level in levels
        ]
        axes.set_xticks(levels, labels=tick_labels)
        if factor in {"pooling", "learning-rate"}:
            for tick in axes.get_xticklabels():
                tick.set_rotation(35)
                tick.set_horizontalalignment("right")
        axes.legend()
        temporary = destination / f".{filename}"
        figure.savefig(temporary, dpi=160)
        plt.close(figure)
        temporary.replace(destination / filename)

    write_metrics(destination / "metrics.json", {
        "factor": settings_key,
        "baseline": BASELINE,
        "epochs": EPOCHS,
        "seeds": SEEDS,
        "split_seed": SPLIT_SEED,
        "batch_size": BATCH_SIZE,
        "shuffle_protocol": SHUFFLE_PROTOCOL,
        "device": str(device),
        "trials_directory": str(work_dir),
        "configurations": configurations,
    })
    print(f"Finished {factor}: {destination}", flush=True)


def trial_directory(value: str) -> Path:
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Work directory does not exist: {path}")
    try:
        for record in path.glob("*/*/metrics.json"):
            read_trial(record, EPOCHS)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return path


def add_sweep_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the factor selection and resume options to a command."""
    parser.add_argument("--factor", choices=SWEEPS, help="Run only this factor.")
    parser.add_argument("--resume", type=trial_directory, help="Reuse completed trials in this work directory.")


def run_sweeps(factor: str | None = None, resume: Path | None = None) -> None:
    """Run the full comparison or one factor, reusing any completed trials in resume."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = resume or Path(mkdtemp(prefix=".sweeps-", dir=ARTIFACTS_DIR))
    print(f"Trial data: {work_dir}", flush=True)

    device = get_device()
    training_frame, validation_frame, _ = prepare_dataframes(DATASET_DIR, seed=SPLIT_SEED)
    mean, std = fit_normalization(training_frame)
    train = cache_images(training_frame, mean, std, device)
    validation = cache_images(validation_frame, mean, std, device)
    print(f"Prepared {len(training_frame):,} training and {len(validation_frame):,} validation images on {device}", flush=True)

    orders = {
        seed: [
            # Keep orders paired within each seed without reusing streams across seeds.
            torch.tensor(np.random.default_rng([seed, epoch]).permutation(len(training_frame)), device=device)
            for epoch in range(EPOCHS)
        ]
        for seed in SEEDS
    }
    for name in (factor,) if factor else SWEEPS:
        settings_key, label, levels = SWEEPS[name]
        print(f"Starting {name}", flush=True)
        trials = [
            [
                run_trial(BASELINE | {settings_key: level}, seed, orders[seed], train, validation, mean, std, work_dir)
                for seed in SEEDS
            ]
            for level in levels
        ]
        save_sweep(name, label, levels, trials, device, work_dir)


def main() -> None:
    """Run the comparison suite from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_arguments(parser)
    args = parser.parse_args()
    run_sweeps(args.factor, args.resume)


if __name__ == "__main__":
    main()
