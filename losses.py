"""
Numerically stable logits-space loss functions for SAR oil spill segmentation.

All losses accept raw logits (NO pre-applied sigmoid!), permanently eliminating
the double-sigmoid bug from the original repository.

Includes:
- DiceBCELoss:         Baseline BCEWithLogits + Soft Dice (smooth=1e-5, no NaN!)
- FocalDiceLoss:       Focal-BCEWithLogits + Soft Dice
- LovaszHingeLoss:     Direct surrogate for IoU (Jaccard) optimization
- BoundaryF1Loss:      Additive morphological-gradient Boundary F1 loss
                       (fixes multiplicative bug in original boundary_bce_loss2.py)
- HybridOilSpillLoss:  Combined Focal-BCE + Dice + Lovasz-Hinge + Boundary-F1
                       + optional SSIM + optional training-only Auxiliary Edge loss
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract_boundary_mask(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Computes binary contour mask via morphological gradient (dilation - erosion)."""
    pad = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-5, per_image: bool = True) -> torch.Tensor:
    if per_image:
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims)
        score = (2.0 * inter + smooth) / (denom + smooth)
        return 1.0 - score.mean()
    inter = (probs * targets).sum()
    denom = probs.sum() + targets.sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Binary focal loss computed directly from raw logits."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * ((1.0 - pt) ** gamma) * bce
    return loss.mean()


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge_loss(logits: torch.Tensor, targets: torch.Tensor, per_image: bool = True) -> torch.Tensor:
    """Lovasz-Hinge loss directly optimizing binary IoU (Berman et al., CVPR 2018)."""
    if per_image:
        losses = []
        for logit, label in zip(logits, targets):
            losses.append(_lovasz_hinge_flat(logit.reshape(-1), label.reshape(-1)))
        return torch.stack(losses).mean()
    return _lovasz_hinge_flat(logits.reshape(-1), targets.reshape(-1))


def _lovasz_hinge_flat(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad)


def boundary_f1_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    theta0: int = 3,
    theta: int = 5,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Differentiable Boundary-F1 loss (Kervadec/Wang style, fixed additive form)."""
    n, c, _, _ = probs.shape
    gt_b = extract_boundary_mask(targets, kernel_size=theta0)
    pred_b = extract_boundary_mask(probs, kernel_size=theta0)

    gt_b_ext = F.max_pool2d(gt_b, kernel_size=theta, stride=1, padding=theta // 2)
    pred_b_ext = F.max_pool2d(pred_b, kernel_size=theta, stride=1, padding=theta // 2)

    gt_b = gt_b.view(n, c, -1)
    pred_b = pred_b.view(n, c, -1)
    gt_b_ext = gt_b_ext.view(n, c, -1)
    pred_b_ext = pred_b_ext.view(n, c, -1)

    prec = (pred_b * gt_b_ext).sum(dim=2) / (pred_b.sum(dim=2) + smooth)
    rec = (pred_b_ext * gt_b).sum(dim=2) / (gt_b.sum(dim=2) + smooth)

    # Skip empty-boundary images cleanly (keep grad zero)
    has_fg = (gt_b.sum(dim=2) > 0).float()
    bf1 = (2.0 * prec * rec) / (prec + rec + smooth)
    loss = (1.0 - bf1) * has_fg
    denom = has_fg.sum().clamp(min=1.0)
    return loss.sum() / denom


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, edge_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = soft_dice_loss(torch.sigmoid(logits), targets)
        return self.bce_weight * bce + self.dice_weight * dice


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, focal_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, edge_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        focal = focal_bce_with_logits(logits, targets, alpha=self.alpha, gamma=self.gamma)
        dice = soft_dice_loss(torch.sigmoid(logits), targets)
        return self.focal_weight * focal + self.dice_weight * dice


class HybridOilSpillLoss(nn.Module):
    """Combined physics- & boundary-aware loss for SAR oil spill segmentation."""

    def __init__(
        self,
        focal_weight: float = 0.6,
        dice_weight: float = 0.6,
        lovasz_weight: float = 0.25,
        boundary_weight: float = 0.25,
        aux_edge_weight: float = 0.2,
        alpha: float = 0.75,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight
        self.boundary_weight = boundary_weight
        self.aux_edge_weight = aux_edge_weight
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        edge_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        total = torch.zeros((), device=logits.device, dtype=logits.dtype)

        if self.focal_weight > 0:
            total = total + self.focal_weight * focal_bce_with_logits(
                logits, targets, alpha=self.alpha, gamma=self.gamma
            )
        if self.dice_weight > 0:
            total = total + self.dice_weight * soft_dice_loss(probs, targets)
        if self.lovasz_weight > 0:
            total = total + self.lovasz_weight * lovasz_hinge_loss(logits, targets)
        if self.boundary_weight > 0:
            total = total + self.boundary_weight * boundary_f1_loss(probs, targets)
        if edge_logits is not None and self.aux_edge_weight > 0:
            gt_edge = extract_boundary_mask(targets, kernel_size=3)
            edge_bce = focal_bce_with_logits(edge_logits, gt_edge, alpha=0.85, gamma=2.0)
            edge_dice = soft_dice_loss(torch.sigmoid(edge_logits), gt_edge)
            total = total + self.aux_edge_weight * (edge_bce + edge_dice)

        return total


def build_loss(name: str, alpha: Optional[float] = None, **kwargs) -> nn.Module:
    key = name.lower()
    if key == "dice_bce":
        return DiceBCELoss(**kwargs)
    if key == "focal_dice":
        if alpha is not None:
            kwargs["alpha"] = alpha
        return FocalDiceLoss(**kwargs)
    if key == "hybrid":
        if alpha is not None:
            kwargs["alpha"] = alpha
        return HybridOilSpillLoss(**kwargs)
    if key == "enhanced":
        # Matches V6 enhanced loss (Focal + Dice + Boundary)
        return HybridOilSpillLoss(
            focal_weight=0.7,
            dice_weight=0.7,
            lovasz_weight=0.0,
            boundary_weight=0.3,
            aux_edge_weight=0.2,
            alpha=0.75 if alpha is None else alpha,
        )
    raise ValueError(f"Unknown loss '{name}'. Available: dice_bce, focal_dice, enhanced, hybrid")
