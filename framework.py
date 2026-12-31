"""
Unified CPU/CUDA training engine for CBDNet & SpecWave-CBDNet.

Fixes all bugs in original framework.py:
- Automatic CPU / CUDA device detection (no hardcoded .cuda() or DataParallel!)
- No deprecated torch.autograd.Variable
- Proper validation loop & early stopping on Val mIoU (NOT train loss!)
- Supports Adam / AdamW, CosineAnnealingLR with linear warmup, gradient clipping
- TensorBoard scalar logging (loss, Val mIoU, Val F1, IoU_FG, IoU_BG, Boundary F1, LR, HCB alpha)
- Logs HCB learned fusion weight (static alpha or mean validation dynamic alpha)
- Supports drop-at-inference auxiliary edge supervision cleanly
"""

import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from metrics import SegmentationMetrics, format_metrics_block, morphological_postprocess


class ModelEMA:
    """Exponential Moving Average of model weights (improves generalization & stability)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        # Gentle decay ramp early in training so random/new heads adapt quickly
        d = self.decay * (1.0 - math.exp(-self.updates / 20.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay down to min_lr."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int = 5, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.total_epochs = max(1, total_epochs)
        self.warmup_epochs = min(warmup_epochs, max(0, total_epochs - 1))
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch: int) -> float:
        # epoch is 1-indexed
        if self.warmup_epochs > 0 and epoch <= self.warmup_epochs:
            scale = float(epoch) / float(self.warmup_epochs)
            lrs = [base * scale for base in self.base_lrs]
        else:
            progress = float(epoch - self.warmup_epochs) / float(max(1, self.total_epochs - self.warmup_epochs))
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lrs = [self.min_lr + (base - self.min_lr) * cosine for base in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg["lr"] = lr
        return lrs[0]


def predict_with_tta(model: nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    """8-view dihedral D4 Test-Time Augmentation (flips + 90° rotations), returns mean probabilities."""
    probs_sum = torch.zeros(
        (imgs.size(0), 1, imgs.size(2), imgs.size(3)), device=imgs.device, dtype=imgs.dtype
    )
    for k in range(4):
        rot = torch.rot90(imgs, k, dims=(2, 3))
        p = torch.sigmoid(model(rot))
        probs_sum += torch.rot90(p, -k, dims=(2, 3))

        rot_f = torch.flip(rot, dims=(3,))
        p_f = torch.sigmoid(model(rot_f))
        probs_sum += torch.rot90(torch.flip(p_f, dims=(3,)), -k, dims=(2, 3))
    return probs_sum / 8.0


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: torch.device = torch.device("cpu"),
    threshold: float = 0.5,
    use_tta: bool = False,
    use_postproc: bool = False,
    compute_bf1: bool = True,
    collect_probs: bool = False,
) -> Dict:
    model.eval()
    if hasattr(model, "reset_stats"):
        model.reset_stats()

    meter = SegmentationMetrics()
    total_loss = 0.0
    n_batches = 0
    probs_list: List[np.ndarray] = []
    gts_list: List[np.ndarray] = []
    ids_list: List[str] = []

    with torch.no_grad():
        for batch in loader:
            imgs, masks, sample_ids = batch
            imgs = imgs.to(device)
            masks = masks.to(device)

            if use_tta:
                probs = predict_with_tta(model, imgs)
                if criterion is not None:
                    logits = model(imgs)
                    loss_val = float(criterion(logits, masks).item())
                    total_loss += loss_val
                    n_batches += 1
            else:
                logits = model(imgs)
                if criterion is not None:
                    total_loss += float(criterion(logits, masks).item())
                    n_batches += 1
                probs = torch.sigmoid(logits)

            probs_np = probs.squeeze(1).cpu().numpy()
            masks_np = masks.squeeze(1).cpu().numpy()

            for p_i, g_i, sid in zip(probs_np, masks_np, sample_ids):
                pred_bin = (p_i >= threshold).astype(np.uint8)
                if use_postproc:
                    pred_bin = morphological_postprocess(pred_bin)
                meter.update(g_i, pred_bin, compute_bf1=compute_bf1)
                if collect_probs:
                    probs_list.append(p_i)
                    gts_list.append((g_i > 0.5).astype(np.uint8))
                    ids_list.append(sid)

    metrics = meter.compute()
    out = {
        "loss": (total_loss / n_batches) if n_batches > 0 else 0.0,
        "metrics": metrics,
        "fusion_info": model.get_fusion_info() if hasattr(model, "get_fusion_info") else None,
        "wavelet_stats": model.get_wavelet_stats() if hasattr(model, "get_wavelet_stats") else {},
    }
    if collect_probs:
        out["probs_list"] = probs_list
        out["gts_list"] = gts_list
        out["ids_list"] = ids_list
    return out


class Trainer:
    """Clean trainer handling optimization, validation early stopping, logging & checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        exp_name: str,
        out_dir: str = "outputs",
        optimizer_name: str = "adamw",
        scheduler_name: str = "cosine",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        total_epochs: int = 60,
        warmup_epochs: int = 5,
        patience: int = 12,
        grad_clip: float = 1.0,
        use_ema: bool = False,
        ema_decay: float = 0.995,
        use_amp: bool = True,
        device: Optional[torch.device] = None,
        use_tensorboard: bool = True,
    ):
        self.device = device if device is not None else get_device()
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.exp_name = exp_name
        self.total_epochs = total_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.use_amp else None
        self.ema = ModelEMA(self.model, decay=ema_decay) if use_ema else None

        self.run_dir = Path(out_dir) / exp_name
        self.ckpt_path = self.run_dir / "best_model.pt"
        self.history_path = self.run_dir / "history.json"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        if optimizer_name.lower() == "adamw":
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name.lower() == "adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        self.scheduler_name = scheduler_name.lower()
        if self.scheduler_name == "cosine":
            self.scheduler = WarmupCosineScheduler(self.optimizer, total_epochs, warmup_epochs=warmup_epochs)
        else:
            self.scheduler = None

        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tb")) if use_tensorboard else None
        self.history: List[Dict] = []

    def _train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        for imgs, masks, _ in loader:
            imgs = imgs.to(self.device)
            masks = masks.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                out = self.model(imgs, return_aux=True)
                if isinstance(out, tuple):
                    logits, edge_logits = out
                    loss = self.criterion(logits, masks, edge_logits=edge_logits)
                else:
                    loss = self.criterion(out, masks)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            if self.ema is not None:
                self.ema.update(self.model)

            total_loss += float(loss.item())
            n_batches += 1
        return total_loss / max(1, n_batches)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, verbose: bool = True) -> Dict:
        best_miou = -1.0
        best_epoch = 0
        best_val_metrics: Dict[str, float] = {}
        best_fusion_info = None
        no_improve = 0
        t_start = time.time()

        for epoch in range(1, self.total_epochs + 1):
            ep_t0 = time.time()
            cur_lr = self.scheduler.step(epoch) if self.scheduler is not None else self.optimizer.param_groups[0]["lr"]

            train_loss = self._train_one_epoch(train_loader)
            eval_model = self.ema.ema if self.ema is not None else self.model
            val_out = evaluate_loader(
                eval_model, val_loader, criterion=self.criterion, device=self.device, compute_bf1=True
            )
            vm = val_out["metrics"]
            val_loss = val_out["loss"]
            fusion_info = val_out["fusion_info"]

            record = {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mIoU": vm["mIoU"],
                "val_Macro_F1": vm["Macro_F1"],
                "val_IoU_FG": vm["IoU_FG"],
                "val_IoU_BG": vm["IoU_BG"],
                "val_Accuracy": vm["Accuracy"],
                "val_Boundary_F1": vm["Boundary_F1"],
                "epoch_sec": time.time() - ep_t0,
            }
            if fusion_info is not None:
                record["hcb_alpha"] = fusion_info["effective_alpha"]
            self.history.append(record)

            if self.writer is not None:
                self.writer.add_scalar("Loss/Train", train_loss, epoch)
                self.writer.add_scalar("Loss/Val", val_loss, epoch)
                self.writer.add_scalar("Val/mIoU", vm["mIoU"], epoch)
                self.writer.add_scalar("Val/Macro_F1", vm["Macro_F1"], epoch)
                self.writer.add_scalar("Val/IoU_FG", vm["IoU_FG"], epoch)
                self.writer.add_scalar("Val/IoU_BG", vm["IoU_BG"], epoch)
                self.writer.add_scalar("Val/Boundary_F1", vm["Boundary_F1"], epoch)
                self.writer.add_scalar("Train/LR", cur_lr, epoch)
                if fusion_info is not None:
                    self.writer.add_scalar("Model/HCB_Alpha", fusion_info["effective_alpha"], epoch)

            improved = vm["mIoU"] > best_miou
            if improved:
                best_miou = vm["mIoU"]
                best_epoch = epoch
                best_val_metrics = vm
                best_fusion_info = fusion_info
                no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": eval_model.state_dict(),
                        "val_metrics": vm,
                        "fusion_info": fusion_info,
                        "used_ema": self.ema is not None,
                    },
                    self.ckpt_path,
                )
            else:
                no_improve += 1

            if verbose:
                alpha_str = f" | alpha={fusion_info['effective_alpha']:.3f}" if fusion_info else ""
                mark = " *" if improved else ""
                print(
                    f"[{self.exp_name}] Ep {epoch:03d}/{self.total_epochs:03d} | "
                    f"LR {cur_lr:.2e} | tr {train_loss:.4f} | va {val_loss:.4f} | "
                    f"mIoU {vm['mIoU']:.2f}% | IoU_FG {vm['IoU_FG']:.2f}% | F1 {vm['Macro_F1']:.2f}% | "
                    f"P {vm['Precision_FG']:.2f}% | R {vm['Recall_FG']:.2f}% | Acc {vm['Accuracy']:.2f}% | "
                    f"BF1 {vm['Boundary_F1']:.2f}%{alpha_str} | {record['epoch_sec']:.1f}s{mark}"
                )

            if self.patience > 0 and no_improve >= self.patience:
                if verbose:
                    print(f"[{self.exp_name}] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        if self.writer is not None:
            self.writer.close()

        # Reload best checkpoint
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])

        summary = {
            "exp_name": self.exp_name,
            "best_epoch": best_epoch,
            "stopped_epoch": self.history[-1]["epoch"],
            "total_time_sec": time.time() - t_start,
            "best_val_metrics": best_val_metrics,
            "fusion_info": best_fusion_info,
            "ckpt_path": str(self.ckpt_path),
        }
        if verbose:
            print(format_metrics_block(best_val_metrics, title=f"BEST VAL — {self.exp_name} (Ep {best_epoch})"))
            if best_fusion_info is not None:
                print(
                    f"  HCB ({best_fusion_info['mode']}): alpha={best_fusion_info['effective_alpha']:.4f} "
                    f"(Local Dblock: {best_fusion_info['local_pct']:.1f}% | Global ASPP: {best_fusion_info['global_pct']:.1f}%)"
                )
        return summary
