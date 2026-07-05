from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


VOC_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (64, 0, 0), (0, 64, 0), (0, 0, 64),
    (64, 64, 0), (64, 0, 64), (0, 64, 64), (192, 0, 0), (0, 192, 0),
]


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    score_threshold: float = 0.3,
) -> np.ndarray:
    """Draw bounding boxes on image."""
    img = image.copy()

    for i, (box, label) in enumerate(zip(boxes, labels)):
        if scores is not None and scores[i] < score_threshold:
            continue

        x1, y1, x2, y2 = map(int, box)
        color = VOC_COLORS[int(label) % len(VOC_COLORS)]

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        text = class_names[int(label)] if class_names else str(int(label))
        if scores is not None:
            text += f" {scores[i]:.2f}"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(img, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


def plot_training_curves(
    histories: Dict[str, Dict],
    save_dir: str,
):
    """Plot loss curves for all models on one figure."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves", fontsize=14)

    for model_name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=model_name)
        axes[1].plot(epochs, history["val_loss"], label=model_name)

    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves -> {save_dir / 'training_curves.png'}")


def plot_metrics_comparison(
    metrics: Dict[str, Dict],
    save_dir: str,
):
    """Bar chart comparing mAP, precision, recall, F1 across models."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model_names = list(metrics.keys())
    metric_keys = ["mAP50", "precision", "recall", "f1"]
    metric_labels = ["mAP@0.5", "Precision", "Recall", "F1"]

    x = np.arange(len(model_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (key, label) in enumerate(zip(metric_keys, metric_labels)):
        values = [metrics[m].get(key, 0.0) for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=label)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("Detection Metrics Comparison")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics comparison -> {save_dir / 'metrics_comparison.png'}")


def plot_per_class_ap(
    metrics: Dict[str, Dict],
    class_names: List[str],
    save_dir: str,
):
    """Heatmap of per-class AP for each model."""
    save_dir = Path(save_dir)

    model_names = list(metrics.keys())
    n_classes = len(class_names)

    data = np.zeros((len(model_names), n_classes))
    for i, model_name in enumerate(model_names):
        per_class = metrics[model_name].get("per_class_ap", {})
        for cls_idx, ap in per_class.items():
            if cls_idx < n_classes:
                data[i, cls_idx] = ap

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(data, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="AP")

    ax.set_xticks(range(n_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names)
    ax.set_title("Per-Class AP by Model")

    for i in range(len(model_names)):
        for j in range(n_classes):
            ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", fontsize=6)

    plt.tight_layout()
    plt.savefig(save_dir / "per_class_ap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved per-class AP -> {save_dir / 'per_class_ap.png'}")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str,
    save_dir: str,
):
    """
    Plot a single model's confusion matrix (row-normalized) as a heatmap.
    cm is expected to be (num_classes+1) x (num_classes+1), with the last
    row/column representing the "background" bucket (see
    src.evaluation.metrics.compute_confusion_matrix).
    """
    save_dir = Path(save_dir)
    labels = list(class_names) + ["background"]

    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Доля от истинного класса")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(f"Confusion Matrix — {model_name}")

    plt.tight_layout()
    out_path = save_dir / f"confusion_matrix_{model_name}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix -> {out_path}")


def save_metrics_table(metrics: Dict[str, Dict], save_dir: str):
    """Save metrics as CSV."""
    import pandas as pd
    save_dir = Path(save_dir)

    rows = []
    for model_name, m in metrics.items():
        rows.append({
            "Model": model_name,
            "mAP@0.5": round(m.get("mAP50", 0), 4),
            "Precision": round(m.get("precision", 0), 4),
            "Recall": round(m.get("recall", 0), 4),
            "F1": round(m.get("f1", 0), 4),
        })

    df = pd.DataFrame(rows).sort_values("mAP@0.5", ascending=False)
    df.to_csv(save_dir / "metrics_table.csv", index=False)
    print(df.to_string(index=False))
    return df
