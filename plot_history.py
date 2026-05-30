"""
plot_history.py — Visualise training curves after running train.py.

Run:
    python plot_history.py

Saves training_curves.png inside the models/ folder.
"""

import os
import sys
import pickle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import MODEL_DIR

HIST_PATH = os.path.join(MODEL_DIR, "history.pkl")
OUT_PATH  = os.path.join(MODEL_DIR, "training_curves.png")


def main() -> None:
    if not os.path.exists(HIST_PATH):
        sys.exit(
            f"\nERROR: {HIST_PATH} not found.\n"
            "Run train.py first to generate training history."
        )

    with open(HIST_PATH, "rb") as f:
        h = pickle.load(f)

    epochs = range(1, len(h["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Melodia — Training Curves", fontsize=13, fontweight="bold")

    # ── Loss ──
    ax = axes[0]
    ax.plot(epochs, h["loss"],     label="Train loss",      color="#1D9E75", linewidth=1.8)
    ax.plot(epochs, h["val_loss"], label="Val loss",   color="#5DCAA5", linewidth=1.8, linestyle="--")
    best_ep = int(h["val_loss"].index(min(h["val_loss"]))) + 1
    ax.axvline(best_ep, color="#9FE1CB", linewidth=1, linestyle=":")
    ax.text(best_ep + 0.3, ax.get_ylim()[1] * 0.95, f"Best: epoch {best_ep}",
            fontsize=8, color="#0F6E56")
    ax.set_title("Loss (categorical crossentropy)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.grid(axis="y", alpha=0.3)

    # ── Accuracy ──
    ax = axes[1]
    if "accuracy" in h:
        ax.plot(epochs, h["accuracy"],     label="Train acc", color="#1D9E75", linewidth=1.8)
        ax.plot(epochs, h["val_accuracy"], label="Val acc",   color="#5DCAA5", linewidth=1.8, linestyle="--")
        ax.set_title("Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"✔  Saved training curves to: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
