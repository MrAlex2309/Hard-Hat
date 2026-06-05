"""
utils/visualize.py
------------------
Visualization helpers: plot training metrics, sample predictions, class distribution.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd


CLASS_NAMES  = ["helmet", "head", "person"]
CLASS_COLORS_MPL = ["#32CD32", "#FF3333", "#FFA500"]


# ── Training Metrics ──────────────────────────────────────────────────────────

def plot_training_curves(results_csv: str = "runs/detect/train/results.csv",
                         save_path: str = "runs/detect/train/training_curves.png"):
    """Parse YOLOv8 results.csv and plot training/validation loss + mAP curves."""
    csv_path = Path(results_csv)
    if not csv_path.exists():
        print(f"[WARN] results.csv not found at {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("YOLOv8 Training Curves — Hard Hat Detection", fontsize=14, fontweight="bold")
    plt.rcParams["axes.spines.top"]   = False
    plt.rcParams["axes.spines.right"] = False

    epoch = df["epoch"]

    plots = [
        (axes[0, 0], "train/box_loss",  "Box Loss (Train)",      "#E74C3C"),
        (axes[0, 1], "train/cls_loss",  "Class Loss (Train)",    "#E67E22"),
        (axes[0, 2], "train/dfl_loss",  "DFL Loss (Train)",      "#9B59B6"),
        (axes[1, 0], "metrics/mAP50",   "mAP@0.50",              "#2ECC71"),
        (axes[1, 1], "metrics/mAP50-95","mAP@0.50:0.95",         "#1ABC9C"),
        (axes[1, 2], "metrics/precision","Precision",             "#3498DB"),
    ]

    for ax, col, title, color in plots:
        if col in df.columns:
            ax.plot(epoch, df[col], color=color, linewidth=2)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Epoch")
            ax.grid(True, alpha=0.3)
        else:
            ax.set_title(f"{title} (N/A)", fontsize=10, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Training curves saved to: {save_path}")
    plt.close()


# ── Class Distribution ─────────────────────────────────────────────────────────

def plot_class_distribution(labels_dir: str = "dataset_yolo/labels/train",
                             save_path: str = "runs/class_distribution.png"):
    """Count class occurrences in YOLO label files and plot a bar chart."""
    labels_path = Path(labels_dir)
    if not labels_path.exists():
        print(f"[WARN] Labels directory not found: {labels_path}")
        return

    counts = [0] * len(CLASS_NAMES)
    for label_file in labels_path.glob("*.txt"):
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    if 0 <= cls_id < len(counts):
                        counts[cls_id] += 1

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASS_NAMES, counts, color=CLASS_COLORS_MPL, edgecolor="white", linewidth=0.8)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                str(count), ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Class Distribution in Training Set", fontsize=13, fontweight="bold")
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Number of Instances", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Class distribution chart saved to: {save_path}")
    plt.close()

    print("\nClass distribution:")
    for name, count in zip(CLASS_NAMES, counts):
        print(f"  {name:>8}: {count:>6} instances")


# ── Sample Predictions Grid ────────────────────────────────────────────────────

def plot_prediction_grid(image_paths: list, model, conf: float = 0.35,
                          save_path: str = "runs/predictions_grid.png",
                          n_cols: int = 3):
    """Run inference on a list of images and show a grid of predictions."""
    if not image_paths:
        print("[WARN] No images provided for prediction grid.")
        return

    n   = min(len(image_paths), 9)
    imgs = image_paths[:n]
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, img_path in enumerate(imgs):
        results = model(img_path, conf=conf, verbose=False)
        # Use YOLOv8 built-in plot
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        axes[idx].imshow(annotated_rgb)
        axes[idx].set_title(Path(img_path).name, fontsize=8)
        axes[idx].axis("off")

    # Hide unused axes
    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Sample Predictions", fontsize=13, fontweight="bold")
    legend_patches = [
        mpatches.Patch(color=c, label=n)
        for c, n in zip(CLASS_COLORS_MPL, CLASS_NAMES)
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Prediction grid saved to: {save_path}")
    plt.close()