"""
Exact segmentation evaluation metrics, threshold tuning, and morphological post-processing.

Computes accumulated dataset-level confusion matrix metrics:
- Background (Ocean):  IoU, F1, Precision, Recall, Accuracy
- Foreground (Oil):    IoU, F1, Precision, Recall, Accuracy
- Overall:             Accuracy, mIoU, Macro F1, Cohen's Kappa
- Boundary:            Boundary F1 (BF1, 2-px tolerance) — crucial for slick edges!
"""

from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np


def morphological_postprocess(
    mask_bin: np.ndarray,
    open_kernel: int = 3,
    close_kernel: int = 5,
    min_area: int = 64,
) -> np.ndarray:
    """Removes isolated speckle false alarms (opening/min-area) & fills tiny slick holes (closing)."""
    m = (mask_bin > 0).astype(np.uint8)
    if open_kernel > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    if close_kernel > 0:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        cleaned = np.zeros_like(m)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == lbl] = 1
        m = cleaned
    return m


def _boundary_pixels(mask_bin: np.ndarray) -> np.ndarray:
    m = (mask_bin > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(m, k, iterations=1)
    return (m - eroded) > 0


def image_boundary_f1(gt_bin: np.ndarray, pred_bin: np.ndarray, tol: int = 2) -> float:
    """Per-image Boundary F1 score with pixel dilation tolerance."""
    gt_b = _boundary_pixels(gt_bin)
    pred_b = _boundary_pixels(pred_bin)
    n_gt = int(gt_b.sum())
    n_pred = int(pred_b.sum())
    if n_gt == 0 and n_pred == 0:
        return 1.0
    if n_gt == 0 or n_pred == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tol * 2 + 1, tol * 2 + 1))
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), k) > 0
    pred_dil = cv2.dilate(pred_b.astype(np.uint8), k) > 0
    prec = float((pred_b & gt_dil).sum()) / n_pred
    rec = float((gt_b & pred_dil).sum()) / n_gt
    if prec + rec == 0.0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


class SegmentationMetrics:
    """Accumulates TP/FP/TN/FN across an entire split (positive class = oil spill = 1)."""

    def __init__(self):
        self.tp = 0.0
        self.fp = 0.0
        self.tn = 0.0
        self.fn = 0.0
        self.bf1_scores: List[float] = []

    def update(self, gt_bin: np.ndarray, pred_bin: np.ndarray, compute_bf1: bool = True):
        gt = (gt_bin > 0).astype(np.uint8)
        pr = (pred_bin > 0).astype(np.uint8)
        self.tp += float(np.logical_and(gt == 1, pr == 1).sum())
        self.fp += float(np.logical_and(gt == 0, pr == 1).sum())
        self.tn += float(np.logical_and(gt == 0, pr == 0).sum())
        self.fn += float(np.logical_and(gt == 1, pr == 0).sum())
        if compute_bf1:
            if gt.ndim == 2:
                self.bf1_scores.append(image_boundary_f1(gt, pr))
            else:
                for g_i, p_i in zip(gt, pr):
                    self.bf1_scores.append(image_boundary_f1(g_i, p_i))

    def compute(self) -> Dict[str, float]:
        eps = 1e-12
        tp, fp, tn, fn = self.tp, self.fp, self.tn, self.fn
        total = tp + fp + tn + fn + eps

        # Oil spill (foreground, class 1)
        fg_prec = tp / (tp + fp + eps)
        fg_rec = tp / (tp + fn + eps)
        fg_f1 = 2.0 * fg_prec * fg_rec / (fg_prec + fg_rec + eps)
        fg_iou = tp / (tp + fp + fn + eps)
        fg_acc = fg_rec

        # Ocean background (class 0)
        bg_prec = tn / (tn + fn + eps)
        bg_rec = tn / (tn + fp + eps)
        bg_f1 = 2.0 * bg_prec * bg_rec / (bg_prec + bg_rec + eps)
        bg_iou = tn / (tn + fp + fn + eps)
        bg_acc = bg_rec

        oa = (tp + tn) / total
        miou = 0.5 * (fg_iou + bg_iou)
        macro_f1 = 0.5 * (fg_f1 + bg_f1)

        # Cohen's Kappa
        pe = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / (total * total)
        kappa = (oa - pe) / (1.0 - pe + eps)

        bf1 = float(np.mean(self.bf1_scores)) if self.bf1_scores else 0.0

        return {
            "mIoU": miou * 100.0,
            "Macro_F1": macro_f1 * 100.0,
            "Accuracy": oa * 100.0,
            "Kappa": kappa * 100.0,
            "Boundary_F1": bf1 * 100.0,
            # Foreground (Oil Spill)
            "IoU_FG": fg_iou * 100.0,
            "F1_FG": fg_f1 * 100.0,
            "Precision_FG": fg_prec * 100.0,
            "Recall_FG": fg_rec * 100.0,
            "Acc_FG": fg_acc * 100.0,
            # Background (Ocean)
            "IoU_BG": bg_iou * 100.0,
            "F1_BG": bg_f1 * 100.0,
            "Precision_BG": bg_prec * 100.0,
            "Recall_BG": bg_rec * 100.0,
            "Acc_BG": bg_acc * 100.0,
        }


def sweep_best_threshold(
    probs_list: List[np.ndarray],
    gts_list: List[np.ndarray],
    thresholds: Iterable[float] = np.linspace(0.35, 0.65, 13),
    metric_key: str = "mIoU",
) -> Tuple[float, Dict[str, float]]:
    """Finds optimal probability threshold strictly on the validation set."""
    best_th = 0.5
    best_res: Dict[str, float] = {}
    best_val = -1.0
    for th in thresholds:
        meter = SegmentationMetrics()
        for p, g in zip(probs_list, gts_list):
            meter.update(g, (p >= th).astype(np.uint8), compute_bf1=False)
        res = meter.compute()
        if res[metric_key] > best_val:
            best_val = res[metric_key]
            best_th = float(th)
            best_res = res
    return best_th, best_res


def format_metrics_block(metrics: Dict[str, float], title: str = "EVALUATION RESULTS") -> str:
    lines = [
        "=" * 62,
        f"  {title}",
        "=" * 62,
        "  Background (Ocean):",
        f"    Accuracy  : {metrics['Acc_BG']:.2f}%",
        f"    Precision : {metrics['Precision_BG']:.2f}%",
        f"    Recall    : {metrics['Recall_BG']:.2f}%",
        f"    F1        : {metrics['F1_BG']:.2f}%",
        f"    IoU       : {metrics['IoU_BG']:.2f}%",
        "  Oil Spill (Foreground):",
        f"    Accuracy  : {metrics['Acc_FG']:.2f}%",
        f"    Precision : {metrics['Precision_FG']:.2f}%",
        f"    Recall    : {metrics['Recall_FG']:.2f}%",
        f"    F1        : {metrics['F1_FG']:.2f}%",
        f"    IoU       : {metrics['IoU_FG']:.2f}%",
        "  Overall:",
        f"    Accuracy    : {metrics['Accuracy']:.2f}%",
        f"    Mean IoU    : {metrics['mIoU']:.2f}%",
        f"    Macro F1    : {metrics['Macro_F1']:.2f}%",
        f"    Boundary F1 : {metrics['Boundary_F1']:.2f}%",
        f"    Kappa       : {metrics['Kappa']:.2f}%",
        "=" * 62,
    ]
    return "\n".join(lines)
