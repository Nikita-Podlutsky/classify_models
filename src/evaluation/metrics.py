from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torchvision.ops import box_iou


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute Average Precision via 11-point interpolation."""
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        p = precision[recall >= t]
        ap += (np.max(p) if p.size > 0 else 0.0)
    return ap / 11.0


def evaluate_detections(
    all_predictions: List[Dict],
    all_targets: List[Dict],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> Dict:
    """
    Compute mAP, per-class AP, precision, recall, F1.

    all_predictions: list of dicts with keys 'boxes', 'labels', 'scores'
    all_targets:     list of dicts with keys 'boxes', 'labels'
    """
    # Per-class: collect all detections and ground truths
    class_preds = {c: [] for c in range(num_classes)}  # [(score, tp/fp), ...]
    class_gt_count = {c: 0 for c in range(num_classes)}

    for preds, targets in zip(all_predictions, all_targets):
        pred_boxes = preds["boxes"]    # [N, 4]
        pred_labels = preds["labels"]  # [N]
        pred_scores = preds["scores"]  # [N]

        gt_boxes = targets["boxes"]    # [M, 4]
        gt_labels = targets["labels"]  # [M]

        # Track which GT boxes are matched
        matched_gt = set()

        # Sort predictions by score descending
        if len(pred_scores) > 0:
            order = torch.argsort(pred_scores, descending=True)
            pred_boxes = pred_boxes[order]
            pred_labels = pred_labels[order]
            pred_scores = pred_scores[order]

        for i in range(len(pred_labels)):
            cls = pred_labels[i].item()
            score = pred_scores[i].item()

            # Find GT boxes of same class
            gt_mask = gt_labels == cls
            gt_cls_boxes = gt_boxes[gt_mask]
            gt_cls_indices = torch.where(gt_mask)[0]

            tp = 0
            if len(gt_cls_boxes) > 0:
                ious = box_iou(pred_boxes[i:i+1], gt_cls_boxes)[0]
                best_iou, best_j = ious.max(0) if len(ious) > 0 else (torch.tensor(0.0), torch.tensor(0))

                if best_iou >= iou_threshold:
                    gt_idx = gt_cls_indices[best_j].item()
                    if gt_idx not in matched_gt:
                        matched_gt.add(gt_idx)
                        tp = 1

            class_preds[cls].append((score, tp))

        # Count GT per class
        for cls in gt_labels.tolist():
            if 0 <= cls < num_classes:
                class_gt_count[cls] += 1

    # Compute AP per class
    aps = {}
    all_tp = 0
    all_fp = 0
    all_gt = sum(class_gt_count.values())

    for cls in range(num_classes):
        preds_cls = class_preds[cls]
        n_gt = class_gt_count[cls]

        if n_gt == 0:
            continue

        # Sort by score
        preds_cls.sort(key=lambda x: -x[0])
        scores, tps = zip(*preds_cls) if preds_cls else ([], [])

        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum([1 - t for t in tps])

        recall_curve = tp_cum / (n_gt + 1e-9)
        precision_curve = tp_cum / (tp_cum + fp_cum + 1e-9)

        aps[cls] = compute_ap(recall_curve, precision_curve)
        all_tp += tp_cum[-1] if len(tp_cum) > 0 else 0
        all_fp += fp_cum[-1] if len(fp_cum) > 0 else 0

    mAP = np.mean(list(aps.values())) if aps else 0.0
    precision = all_tp / (all_tp + all_fp + 1e-9)
    recall = all_tp / (all_gt + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return {
        "mAP50": float(mAP),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "per_class_ap": {int(k): float(v) for k, v in aps.items()},
    }


def compute_confusion_matrix(
    all_predictions: List[Dict],
    all_targets: List[Dict],
    num_classes: int,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.5,
) -> np.ndarray:
    """
    (num_classes+1) x (num_classes+1) confusion matrix.
    Rows = true class, columns = predicted class.
    The extra row/column (index num_classes) represents "background":
      - cm[true_cls, background]  -> false negatives (missed detections)
      - cm[background, pred_cls]  -> false positives (spurious detections)
    """
    n = num_classes + 1
    bg = num_classes
    cm = np.zeros((n, n), dtype=np.int64)

    for preds, targets in zip(all_predictions, all_targets):
        keep = preds["scores"] >= score_threshold
        pred_boxes = preds["boxes"][keep]
        pred_labels = preds["labels"][keep]

        gt_boxes = targets["boxes"]
        gt_labels = targets["labels"]

        matched_gt = set()

        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            ious = box_iou(pred_boxes, gt_boxes)
        else:
            ious = torch.zeros((len(pred_boxes), len(gt_boxes)))

        for i in range(len(pred_labels)):
            if len(gt_boxes) > 0:
                best_iou, best_j = ious[i].max(0)
                best_j = best_j.item()
            else:
                best_iou, best_j = torch.tensor(0.0), 0

            if best_iou >= iou_threshold and best_j not in matched_gt:
                matched_gt.add(best_j)
                true_cls = gt_labels[best_j].item()
                cm[true_cls, pred_labels[i].item()] += 1
            else:
                # False positive: predicted an object where there isn't one
                # (or the matching GT box was already claimed by a higher-score pred)
                cm[bg, pred_labels[i].item()] += 1

        for j in range(len(gt_labels)):
            if j not in matched_gt:
                # False negative: GT object was never detected
                cm[gt_labels[j].item(), bg] += 1

    return cm


@torch.no_grad()
def run_evaluation(
    model: torch.nn.Module,
    dataloader,
    num_classes: int,
    device: torch.device,
    score_threshold: float = 0.05,
) -> Dict:
    """
    Run full evaluation loop for torchvision-style detection models.
    """
    model.eval()
    all_predictions = []
    all_targets = []

    for images, targets in dataloader:
        images = images.to(device)

        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            # Filter by score threshold
            keep = out["scores"] >= score_threshold
            all_predictions.append({
                "boxes": out["boxes"][keep].cpu(),
                "labels": out["labels"][keep].cpu() - 1,  # remove background offset
                "scores": out["scores"][keep].cpu(),
            })
            all_targets.append({
                "boxes": tgt["boxes"].cpu(),
                "labels": tgt["labels"].cpu(),
            })

    metrics = evaluate_detections(all_predictions, all_targets, num_classes)
    cm = compute_confusion_matrix(all_predictions, all_targets, num_classes)
    metrics["confusion_matrix"] = cm.tolist()  # JSON-serializable
    return metrics
