"""Train and validate the traffic sign classifier."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from environment import get_device
from pipeline.data_ingestion import DATASET_DIR
from pipeline.data_normalization import fit_normalization
from pipeline.data_preparation import prepare_dataframes
from pipeline.experiment import ARTIFACTS_DIR, RESULTS_DIR
from pipeline.model import build_model
from pipeline.training import train_one_epoch
from pipeline.validation import evaluate_validation


def train(epochs: int, run_dir: Path, *, live_gradients: bool = False) -> Path:
    """Train the classifier and write the epoch history and best checkpoint.

    Args:
        epochs: Number of passes through the training split.
        run_dir: Directory where training outputs are saved.
        live_gradients: Refresh the gradient plot during training.

    Returns:
        The path to the checkpoint selected by validation loss.

    Raises:
        OSError: If a dataset image cannot be read or an output cannot be saved.
    """
    seed = 42
    batch_size = 64
    learning_rate = 0.01
    torch.manual_seed(seed)
    device = get_device()

    print(f"Preparing data on {device}...", flush=True)
    train, validation, _ = prepare_dataframes(DATASET_DIR, seed=seed)
    print(f"Calculating RGB statistics from {len(train):,} training signs...", flush=True)
    mean, std = fit_normalization(train)

    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    checkpoint = run_dir / "model.pt"
    history = []
    gradient_plot = None

    if live_gradients:
        from pipeline.visualization import LiveGradientPlot

        gradient_plot = LiveGradientPlot(run_dir)
        print(f"Live gradient plot:   {run_dir / 'gradient.png'}", flush=True)

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}", flush=True)
        started = perf_counter()
        train_loss, batches = train_one_epoch(
            model, optimizer, train, mean, std,
            batch_size=batch_size, seed=seed + epoch - 1,
            on_gradient=gradient_plot.record if gradient_plot is not None else None,
        )

        if gradient_plot is not None:
            gradient_plot.refresh()

        print(f"Scoring {len(validation):,} validation signs...", flush=True)
        validation_metrics = evaluate_validation(
            model, validation, mean, std, batch_size=batch_size,
        )
        elapsed = perf_counter() - started

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_metrics.loss,
            "validation_accuracy": validation_metrics.accuracy,
            "validation_macro_f1": validation_metrics.macro_f1,
            "epoch_seconds": elapsed,
            "batches": batches,
        }
        history.append(metrics)
        (run_dir / "training.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8",
        )

        print(f"Training loss:        {train_loss:.4f}")
        print(f"Validation loss:      {validation_metrics.loss:.4f}")
        print(f"Validation accuracy:  {validation_metrics.accuracy:.2%}")
        print(f"Validation macro F1:  {validation_metrics.macro_f1:.4f}")
        print(f"Epoch time:           {elapsed:.1f} seconds")

        if validation_metrics.loss < best_loss:
            best_loss = validation_metrics.loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_loss": validation_metrics.loss,
                "validation_macro_f1": validation_metrics.macro_f1,
                "mean": mean,
                "std": std,
                "seed": seed,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            }, checkpoint)
            print(f"Saved checkpoint:    {checkpoint}", flush=True)
    return checkpoint


def run_suite(epochs: int, *, live_gradients: bool = False) -> None:
    """Train, evaluate, and publish the latest suite outputs.

    Args:
        epochs: Number of passes through the training split.
        live_gradients: Refresh the gradient plot during training.

    Raises:
        OSError: If a dataset or results file cannot be read or written.
    """
    from pipeline.testing import evaluate_test
    from pipeline.visualization import plot_run

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".suite-", dir=ARTIFACTS_DIR) as directory:
        run_dir = Path(directory)
        checkpoint = train(epochs, run_dir, live_gradients=live_gradients)
        evaluate_test(checkpoint)
        plot_run(run_dir)

        # Stage all outputs first so a failed training or test run leaves the last suite available.
        RESULTS_DIR.mkdir(exist_ok=True)
        for output in run_dir.iterdir():
            output.replace(RESULTS_DIR / output.name)
    print(f"Results saved to {RESULTS_DIR}")


def main() -> None:
    """Train the classifier, with optional test evaluation and slide plots.

    The --suite flag replaces the outputs in artifacts/results after training,
    testing, and plotting complete. The --live-gradients flag refreshes the
    gradient plot every 50 batches on a graphical Matplotlib backend.

    Raises:
        SystemExit: If the command-line arguments are invalid.
        OSError: If a dataset image cannot be read or an output cannot be saved.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--live-gradients", action="store_true", help="Refresh a gradient plot during training.")
    parser.add_argument("--suite", action="store_true", help="Train, test, and replace the saved results and plots.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    if args.suite:
        run_suite(args.epochs, live_gradients=args.live_gradients)
    else:
        run_dir = ARTIFACTS_DIR / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
        run_dir.mkdir(parents=True)
        train(args.epochs, run_dir, live_gradients=args.live_gradients)


if __name__ == "__main__":
    main()
