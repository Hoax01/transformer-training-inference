"""Plot training and validation evidence from a PA1 metrics CSV."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pa1-matplotlib-config")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="CSV written by src/train.py")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("report_assets/training_curves.png"),
    )
    args = parser.parse_args()

    steps: list[int] = []
    train_losses: list[float] = []
    validation_steps: list[int] = []
    validation_losses: list[float] = []
    learning_rates: list[float] = []
    gradient_norms: list[float] = []
    with args.metrics.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            step = int(row["completed_steps"])
            steps.append(step)
            train_losses.append(float(row["train_loss"]))
            learning_rates.append(float(row["learning_rate"]))
            gradient_norms.append(float(row["gradient_norm"]))
            if row["validation_loss"]:
                validation_steps.append(step)
                validation_losses.append(float(row["validation_loss"]))
    if not steps:
        raise ValueError(f"no metric rows found in {args.metrics}")

    figure, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(steps, train_losses, label="Training cross-entropy", alpha=0.8)
    if validation_steps:
        axes[0].plot(
            validation_steps,
            validation_losses,
            marker="o",
            label="Validation cross-entropy",
        )
    axes[0].set_xlabel("Completed optimizer updates")
    axes[0].set_ylabel("Cross-entropy (nats/token)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(steps, learning_rates, label="Learning rate")
    axes[1].set_xlabel("Completed optimizer updates")
    axes[1].set_ylabel("Learning rate")
    axes[1].grid(True, alpha=0.25)
    right_axis = axes[1].twinx()
    right_axis.plot(steps, gradient_norms, color="tab:red", alpha=0.65, label="Pre-clip gradient norm")
    right_axis.set_ylabel("Pre-clip gradient norm")
    lr_handles, lr_labels = axes[1].get_legend_handles_labels()
    norm_handles, norm_labels = right_axis.get_legend_handles_labels()
    axes[1].legend(lr_handles + norm_handles, lr_labels + norm_labels, loc="best")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
