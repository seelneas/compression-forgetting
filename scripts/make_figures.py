from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# Results are percentages. Unstructured pruning keeps the original dense
# model size, so its stored checkpoint size remains about 42.79 MB.
models = [
    "Baseline",
    "INT8 PTQ",
    "Distilled",
    "Structured\n10%",
    "Structured\n20%",
    "Structured\n30%",
]

plantvillage_accuracy = [98.37, 98.23, 98.65, 98.42, 97.82, 97.11]
plantdoc_accuracy = [25.22, 26.09, 28.70, 26.96, 26.96, 23.48]
model_size_mb = [42.78, 11.0, 6.07, 33.60, 26.73, 20.22]


def save_accuracy_figure():
    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, plantvillage_accuracy, width, label="PlantVillage")
    ax.bar(x + width / 2, plantdoc_accuracy, width, label="PlantDoc")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Classification Accuracy by Compression Method")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    path = FIGURES_DIR / "accuracy_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def save_size_figure():
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, model_size_mb)

    ax.set_ylabel("Model-only size (MB)")
    ax.set_title("Model Size by Compression Method")
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, model_size_mb):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    path = FIGURES_DIR / "model_size_comparison.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    save_accuracy_figure()
    save_size_figure()