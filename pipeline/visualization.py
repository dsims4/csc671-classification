"""Plot learning curves and classification results."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _save_plot(figure: Figure, output: Path) -> None:
    """Save a standalone PNG and release the figure.

    Args:
        figure: Matplotlib figure to save.
        output: Destination PNG path.

    Raises:
        OSError: If the output cannot be written.
    """
    try:
        figure.savefig(output, dpi=160)
    finally:
        plt.close(figure)
    print(f"Saved {output}")


def _test_metrics_path(run_dir: Path) -> Path:
    """Find the test metrics for a current suite or an earlier run.

    Args:
        run_dir: Directory containing a saved run.

    Returns:
        The short test.json path or the earlier test_metrics.json path.
    """
    current = run_dir / "test.json"
    return current if current.is_file() else run_dir / "test_metrics.json"


def _draw_gradients(ax: Axes, grad_norms: Sequence[float]) -> None:
    """Draw the global gradient norm in training batch order.

    Args:
        ax: Matplotlib axes to draw on.
        grad_norms: Global L2 norms from successive training batches.
    """
    steps = range(1, len(grad_norms) + 1)
    ax.plot(steps, grad_norms, linewidth=0.7, marker="o" if len(grad_norms) == 1 else None)
    ax.set(xlabel="Training batch", ylabel="Global L2 gradient norm")


class LiveGradientPlot:
    """Keep a gradient window and its saved PNG updated throughout a run."""

    def __init__(self, run_dir: Path) -> None:
        """Create the figure and open a window on graphical backends.

        Args:
            run_dir: Existing directory for the training run.
        """
        self._output = run_dir / "gradient.png"
        self._gradient_norms: list[float] = []
        self._drawn_batches = 0
        self._figure, self._axes = plt.subplots(figsize=(9, 4), layout="constrained")
        self._graphical = self._figure.canvas.required_interactive_framework is not None
        if self._graphical:
            self._axes.set_title("Waiting for the first training batch")
            plt.show(block=False)

    def record(self, grad_norm: float) -> None:
        """Record a batch norm and refresh the figure at the plotting interval.

        Args:
            grad_norm: Global L2 norm measured after backpropagation.

        Raises:
            OSError: If a scheduled PNG snapshot cannot be saved.
        """
        self._gradient_norms.append(grad_norm)
        batch = len(self._gradient_norms)
        if batch == 1 or batch % 50 == 0:
            self.refresh()
        elif self._graphical and plt.fignum_exists(self._figure.number):
            # Service the window between plot updates while training owns the main thread.
            self._figure.canvas.flush_events()

    def refresh(self) -> None:
        """Save any new batches and redraw the live figure if the window is open.

        Raises:
            OSError: If the plot cannot be written or published.
        """
        batch = len(self._gradient_norms)
        if batch == self._drawn_batches:
            return

        self._axes.clear()
        _draw_gradients(self._axes, self._gradient_norms)
        self._axes.set_title(f"Gradient norm through training batch {batch:,}")

        temporary = self._output.with_suffix(".tmp")
        # Replace the previous plot only after the full PNG has been written.
        self._figure.savefig(temporary, format="png", dpi=160)
        temporary.replace(self._output)
        self._drawn_batches = batch

        if self._graphical and plt.fignum_exists(self._figure.number):
            self._figure.canvas.draw_idle()
            self._figure.canvas.flush_events()


def plot_training(run_dir: Path) -> None:
    """Save separate loss, validation accuracy, and gradient figures.

    Args:
        run_dir: Directory with training.json or earlier per-epoch JSON files.

    Raises:
        SystemExit: If the directory contains no epoch files.
        OSError: If an input file cannot be read or the figure cannot be saved.
        json.JSONDecodeError: If an epoch file contains invalid JSON.
    """
    history = run_dir / "training.json"
    if history.is_file():
        records = json.loads(history.read_text(encoding="utf-8"))
    else:
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in run_dir.glob("epoch-*.json")
        ]
    if not records:
        raise SystemExit(f"No training history found in {run_dir}")

    records.sort(key=lambda record: record["epoch"])
    epochs = [record["epoch"] for record in records]
    train_loss = [record["train_loss"] for record in records]
    val_loss = [record["validation_loss"] for record in records]
    best = min(records, key=lambda record: record["validation_loss"])
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(epochs, train_loss, marker="o", label="Training")
    ax.plot(epochs, val_loss, marker="o", label="Validation")
    ax.axvline(best["epoch"], color="0.45", linestyle="--", label=f"Selected epoch {best['epoch']}")
    ax.set(xlabel="Epoch", ylabel="Mean cross-entropy loss", xticks=epochs)
    ax.legend()
    _save_plot(fig, run_dir / "loss.png")

    accuracy = [100 * record["validation_accuracy"] for record in records]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(epochs, accuracy, marker="o", color="tab:green")
    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", xticks=epochs, ylim=(0, 100))
    _save_plot(fig, run_dir / "validation-accuracy.png")

    grad_norms = [batch["grad_norm"] for record in records for batch in record["batches"]]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    _draw_gradients(ax, grad_norms)
    _save_plot(fig, run_dir / "gradient.png")


def plot_confusion_matrix(run_dir: Path) -> None:
    """Plot row-normalized test predictions and print the most common errors.

    Args:
        run_dir: Existing directory with the official test metrics JSON file.

    Raises:
        OSError: If the metrics cannot be read or the figure cannot be saved.
        json.JSONDecodeError: If the test metrics contain invalid JSON.
    """
    import numpy as np

    results = json.loads(_test_metrics_path(run_dir).read_text(encoding="utf-8"))
    counts = np.array(results["confusion_matrix"])
    class_ids = results["class_ids"]

    # Each row shows how the model classified one actual sign class.
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = 100 * counts / np.maximum(row_totals, 1)

    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    positions = range(len(class_ids))
    ax.set_xticks(positions, labels=class_ids, rotation=90, fontsize=7)
    ax.set_yticks(positions, labels=class_ids, fontsize=7)
    ax.set_xlabel("Predicted sign class")
    ax.set_ylabel("Actual sign class")
    ax.set_title("Traffic sign classification on the official test set")
    fig.colorbar(heatmap, ax=ax, label="Percent of actual class")

    _save_plot(fig, run_dir / "confusion.png")

    errors = counts.copy()
    np.fill_diagonal(errors, 0)
    print("Most frequent mistakes by image count:")
    for index in np.argsort(errors.ravel())[::-1][:5]:
        actual, predicted = np.unravel_index(index, errors.shape)
        count = errors[actual, predicted]
        if count == 0:
            break
        print(f"Actual {class_ids[actual]} predicted as {class_ids[predicted]}: "
              f"{count} images ({percentages[actual, predicted]:.1f}% of that class)")


def plot_test_results(run_dir: Path) -> None:
    """Save separate test loss, accuracy, and per-class F1 figures.

    Args:
        run_dir: Existing directory with the official test metrics JSON file.

    Raises:
        OSError: If the metrics cannot be read or the figure cannot be saved.
        json.JSONDecodeError: If the test metrics contain invalid JSON.
    """
    results = json.loads(_test_metrics_path(run_dir).read_text(encoding="utf-8"))
    batch_losses = results["batch_losses"]
    mean_loss = results["mean_loss"]

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.plot(range(1, len(batch_losses) + 1), batch_losses, linewidth=1, label="Batch mean")
    ax.axhline(mean_loss, color="tab:orange", linestyle="--", label=f"Mean per image ({mean_loss:.3f})")
    ax.set(xlabel="Test batch", ylabel="Cross-entropy loss", title="Official test loss")
    ax.legend()
    _save_plot(fig, run_dir / "test-loss.png")

    correct = results["correct"]
    test_images = results["test_images"]
    incorrect = test_images - correct
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    ax.barh(0, correct, height=0.35, color="tab:blue", label=f"Correct ({correct:,})")
    ax.barh(0, incorrect, height=0.35, left=correct, color="tab:orange", label=f"Incorrect ({incorrect:,})")
    ax.set(
        xlabel="Test images", xlim=(0, test_images), ylim=(-0.5, 0.35),
        yticks=[], title=f"{results['accuracy']:.2%} test accuracy",
    )
    ax.legend(loc="lower center", ncol=2, frameon=False)
    _save_plot(fig, run_dir / "accuracy.png")

    class_ids = results["class_ids"]
    report = results["classification_report"]
    class_f1 = [report[str(class_id)]["f1-score"] for class_id in class_ids]
    macro_f1 = results["macro_f1"]
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.bar(class_ids, class_f1)
    ax.axhline(macro_f1, color="tab:orange", linestyle="--", label=f"Macro F1 ({macro_f1:.3f})")
    ax.set(xlabel="Sign class ID", ylabel="F1 score", title="F1 by sign class", ylim=(0, 1.03), xticks=class_ids)
    ax.legend(loc="upper left")
    _save_plot(fig, run_dir / "f1.png")


def plot_run(run_dir: Path) -> None:
    """Save standalone figures for the available metrics in a run.

    Args:
        run_dir: Directory containing training history and optional test metrics.

    Raises:
        SystemExit: If the run contains no training history.
        OSError: If a metrics file cannot be read or a figure cannot be saved.
        json.JSONDecodeError: If a metrics file contains invalid JSON.
    """
    plot_training(run_dir)
    if _test_metrics_path(run_dir).is_file():
        plot_confusion_matrix(run_dir)
        plot_test_results(run_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot a saved classification run.")
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir
    plot_run(run_dir)
