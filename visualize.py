"""
Publication-quality visualization suite for SpecWave-CBDNet:
- Training curve plots (Train/Val loss, Val mIoU, Val F1, HCB alpha trajectory)
- Qualitative segmentation panels: SAR | GT | Prediction | Error Map (TP/FP/FN)
- Failure case gallery (lowest IoU samples)
- WDSG Haar wavelet gate & attention heatmap overlays
"""

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.experiments import EXPERIMENTS
from data import SOSDataset, discover_pairs, infer_oil_pixel_polarity
from framework import get_device
from networks import build_model
from networks.modules import WDSG


def plot_training_history(history_json: str, out_png: str):
    with open(history_json, "r", encoding="utf-8") as f:
        hist = json.load(f)
    ep = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(1, 3 if "hcb_alpha" in hist[0] else 2, figsize=(14 if "hcb_alpha" in hist[0] else 10, 4))

    axes[0].plot(ep, [h["train_loss"] for h in hist], label="Train Loss")
    axes[0].plot(ep, [h["val_loss"] for h in hist], label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, [h["val_mIoU"] for h in hist], label="Val mIoU (%)")
    axes[1].plot(ep, [h["val_Macro_F1"] for h in hist], label="Val Macro F1 (%)")
    axes[1].plot(ep, [h["val_Boundary_F1"] for h in hist], label="Val Boundary F1 (%)")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if "hcb_alpha" in hist[0]:
        axes[2].plot(ep, [h["hcb_alpha"] for h in hist], color="purple", label="HCB alpha (local weight)")
        axes[2].axhline(0.5, linestyle="--", color="gray", linewidth=1)
        axes[2].set_ylim(0.0, 1.0)
        axes[2].set_title("Learned HCB Fusion Weight")
        axes[2].set_xlabel("Epoch")
        axes[2].legend()
        axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def make_error_overlay(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Green=TP, Red=FP (false alarm/look-alike), Blue=FN (missed oil)."""
    h, w = gt.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    tp = (gt == 1) & (pred == 1)
    fp = (gt == 0) & (pred == 1)
    fn = (gt == 1) & (pred == 0)
    rgb[tp] = [46, 204, 113]
    rgb[fp] = [231, 76, 60]
    rgb[fn] = [52, 152, 219]
    return rgb


def generate_qualitative_and_wavelet_figs(exp: str, ckpt_path: str, test_dir: str, out_dir: str, max_samples: int = 6):
    cfg = EXPERIMENTS[exp]
    device = get_device()
    model = build_model(cfg["arch"], **cfg["model_kwargs"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()

    pairs = discover_pairs(test_dir)
    oil_px = int(infer_oil_pixel_polarity(pairs)["suggested_oil_pixel_value"])
    ds = SOSDataset(pairs, img_size=256, is_train=False, norm_mode=cfg["norm_mode"], oil_pixel_value=oil_px)
    loader = DataLoader(ds, batch_size=1, shuffle=False)

    scored = []
    with torch.no_grad():
        for x, y, sid in loader:
            x = x.to(device)
            prob = torch.sigmoid(model(x)).squeeze().cpu().numpy()
            gt = (y.squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            pred = (prob >= 0.5).astype(np.uint8)
            inter = np.logical_and(gt == 1, pred == 1).sum()
            union = np.logical_or(gt == 1, pred == 1).sum()
            iou = float(inter / union) if union > 0 else 1.0
            img_disp = np.clip((x.squeeze().cpu().numpy().transpose(1, 2, 0) + 1.6) / 3.2, 0.0, 1.0)
            ll_map = None
            if hasattr(model, "dec2") and isinstance(model.dec2.gate, WDSG) and model.dec2.gate.last_ll_mask is not None:
                ll_map = model.dec2.gate.last_ll_mask.squeeze().cpu().numpy()
            scored.append((iou, sid[0], img_disp, gt, pred, ll_map))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Sort best -> worst
    scored.sort(key=lambda t: t[0], reverse=True)
    best = scored[:max_samples]
    worst = scored[-max_samples:][::-1]

    for tag, subset in (("best_cases", best), ("failure_cases", worst)):
        cols = 5 if any(s[5] is not None for s in subset) else 4
        fig, axes = plt.subplots(len(subset), cols, figsize=(3.2 * cols, 3.0 * len(subset)))
        if len(subset) == 1:
            axes = axes[None, :]
        for r, (iou, sid, img, gt, pred, ll_map) in enumerate(subset):
            axes[r, 0].imshow(img)
            axes[r, 0].set_title(f"{sid}\nIoU={iou*100:.1f}%")
            axes[r, 1].imshow(gt, cmap="gray")
            axes[r, 1].set_title("Ground Truth")
            axes[r, 2].imshow(pred, cmap="gray")
            axes[r, 2].set_title("Prediction")
            axes[r, 3].imshow(make_error_overlay(gt, pred))
            axes[r, 3].set_title("Error (G=TP R=FP B=FN)")
            if cols == 5:
                if ll_map is not None:
                    axes[r, 4].imshow(ll_map, cmap="inferno")
                axes[r, 4].set_title("WDSG LL Gate")
            for c in range(cols):
                axes[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{exp}_{tag}.png", dpi=180)
        plt.close(fig)
    print(f"[SAVED] Qualitative & failure-case galleries saved to {out}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=str, default="")
    p.add_argument("--out_png", type=str, default="training_curves.png")
    p.add_argument("--exp", type=str, default="")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--test_dir", type=str, default="")
    p.add_argument("--out_dir", type=str, default="figures")
    args = p.parse_args()
    if args.history:
        plot_training_history(args.history, args.out_png)
        print(f"[SAVED] {args.out_png}")
    if args.exp and args.ckpt and args.test_dir:
        generate_qualitative_and_wavelet_figs(args.exp, args.ckpt, args.test_dir, args.out_dir)


if __name__ == "__main__":
    main()
