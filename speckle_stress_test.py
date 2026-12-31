"""
Speckle-Robustness Stress Test for SAR Oil Spill Segmentation.

Injects controlled multiplicative coherent speckle noise (I_noisy = I * (1 + N(0, sigma^2)))
at test time across sigma in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25] to rigorously evaluate
whether wavelet speckle-denoising skip gates (WDSG) degrade more slowly than spatial
AttentionGate / plain skip baselines under harsh sea-state speckle!

Outputs:
- results/speckle_stress_<tag>.csv
- figures/speckle_stress_<tag>.png
"""

import argparse
import csv
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.experiments import EXPERIMENTS
from data import SOSDataset, discover_pairs, normalize_sar_image
from framework import get_device
from metrics import SegmentationMetrics
from networks import build_model


class NoisyTestDataset(SOSDataset):
    def __init__(self, pairs, img_size=256, norm_mode="cbdnet", oil_pixel_value=255, sigma=0.0, seed=42):
        super().__init__(pairs, img_size=img_size, is_train=False, aug_mode="basic", norm_mode=norm_mode, oil_pixel_value=oil_pixel_value)
        self.sigma = sigma
        self.seed = seed

    def __getitem__(self, idx):
        sample_id, img_path, mask_path = self.pairs[idx]
        import cv2
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (self.img_size, self.img_size):
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        bin_mask = (mask < 128).astype(np.float32) if self.oil_pixel_value == 0 else (mask >= 128).astype(np.float32)
        img_01 = img.astype(np.float32) / 255.0

        if self.sigma > 0:
            rng = np.random.RandomState(self.seed + idx)
            noise = rng.normal(0.0, self.sigma, size=img_01.shape[:2]).astype(np.float32)
            img_01 = np.clip(img_01 * (1.0 + noise[..., None]), 0.0, 1.0)

        img_norm = normalize_sar_image(img_01, mode=self.norm_mode)
        return (
            torch.from_numpy(img_norm.transpose(2, 0, 1).copy()).float(),
            torch.from_numpy(bin_mask[None, ...].copy()).float(),
            sample_id,
        )


def eval_model_at_sigma(model, pairs, norm_mode, oil_px, sigma, batch_size, device, threshold=0.5):
    ds = NoisyTestDataset(pairs, norm_mode=norm_mode, oil_pixel_value=oil_px, sigma=sigma)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    meter = SegmentationMetrics()
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            probs = torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy()
            gts = y.squeeze(1).numpy()
            for p, g in zip(probs, gts):
                meter.update(g, (p >= threshold).astype(np.uint8), compute_bf1=False)
    return meter.compute()


def main():
    p = argparse.ArgumentParser(description="Multiplicative speckle-noise stress test.")
    p.add_argument("--models", nargs="+", required=True, help="Format: exp_name=ckpt_path[:label]")
    p.add_argument("--test_dir", type=str, required=True)
    p.add_argument("--sigmas", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    p.add_argument("--oil_pixel_value", type=int, default=255)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--tag", type=str, default="palsar")
    args = p.parse_args()

    device = get_device()
    pairs = discover_pairs(args.test_dir)
    rows: List[dict] = []

    plt.figure(figsize=(7.5, 4.8))
    for spec in args.models:
        exp_part, rest = spec.split("=", 1)
        if ":" in rest and not (len(rest) > 2 and rest[1] == ":"):
            ckpt_path, label = rest.rsplit(":", 1)
        else:
            ckpt_path, label = rest, exp_part
        cfg = EXPERIMENTS[exp_part]
        model = build_model(cfg["arch"], **cfg["model_kwargs"])
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["model_state_dict"]
        if "center.global_path.pool.2.running_mean" in sd and hasattr(model, "center") and hasattr(model.center, "global_path"):
            pl = model.center.global_path.pool[2]
            if isinstance(pl, torch.nn.GroupNorm):
                model.center.global_path.pool[2] = torch.nn.BatchNorm2d(pl.num_channels)
        model.load_state_dict(sd)
        model = model.to(device).eval()

        mious, f1s = [], []
        for s in args.sigmas:
            res = eval_model_at_sigma(model, pairs, cfg["norm_mode"], args.oil_pixel_value, s, args.batch_size, device)
            print(f"[{label}] sigma={s:.2f} | mIoU={res['mIoU']:.2f}% | FG_F1={res['F1_FG']:.2f}% | IoU_FG={res['IoU_FG']:.2f}%")
            mious.append(res["mIoU"])
            f1s.append(res["F1_FG"])
            rows.append({"Model": label, "Exp": exp_part, "Sigma": s, "mIoU": res["mIoU"], "F1_FG": res["F1_FG"], "IoU_FG": res["IoU_FG"]})
        plt.plot(args.sigmas, mious, marker="o", linewidth=2, label=label)

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    csv_path = Path(f"results/speckle_stress_{args.tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.title(f"Speckle Robustness Stress Test ({args.tag.upper()})")
    plt.xlabel("Multiplicative Speckle Noise Level (σ)")
    plt.ylabel("mIoU (%)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    fig_path = Path(f"figures/speckle_stress_{args.tag}.png")
    plt.savefig(fig_path, dpi=220)
    plt.close()
    print(f"[SAVED] {csv_path} & {fig_path}")


if __name__ == "__main__":
    main()
