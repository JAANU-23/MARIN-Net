"""
Unified CLI training script for CBDNet & SpecWave-CBDNet on SOS (PALSAR / Sentinel-1).

Example:
  python train.py --exp B7_SpecWave_CBDNet_Full --data_dir datasets/train/palsar --epochs 60 --batch_size 8
  python train.py --exp A0_Orig_CBDNet_DiceBCE_Adam --data_dir datasets/train/sentinel --epochs 60
"""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from configs.experiments import EXPERIMENTS
from data import SOSDataset, compute_auto_focal_alpha, discover_pairs, infer_oil_pixel_polarity, split_train_val
from framework import Trainer, get_device, seed_everything
from losses import build_loss
from networks import build_model
from profiler import profile_model


def main():
    parser = argparse.ArgumentParser(description="Train SpecWave-CBDNet or baseline models on SAR oil spill data.")
    parser.add_argument("--exp", type=str, default="M3_MARIN_Net_v2_Full", choices=sorted(EXPERIMENTS.keys()))
    parser.add_argument("--data_dir", type=str, required=True, help="Path to train folder (e.g., datasets/train/palsar)")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--tag", type=str, default="", help="Optional suffix (e.g., palsar or sentinel)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--auto_alpha", action="store_true", help="Auto-balance Focal alpha from training fg ratio")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0, help="Use 0 on Windows CPU, 2 on Colab/Linux GPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oil_pixel_value", type=int, default=-1, help="0, 255, or -1 to auto-detect")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no_tb", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = EXPERIMENTS[args.exp]
    run_name = f"{args.exp}_{args.tag}" if args.tag else args.exp

    pairs = discover_pairs(args.data_dir)
    oil_px = args.oil_pixel_value
    if oil_px == -1:
        pol = infer_oil_pixel_polarity(pairs)
        oil_px = int(pol["suggested_oil_pixel_value"])
        print(
            f"[INFO] Auto-detected mask polarity: fraction(<128)={pol['fraction_lt_128']:.3f} -> "
            f"oil_pixel_value={oil_px} (override with --oil_pixel_value 0 or 255 if needed)"
        )

    train_pairs, val_pairs = split_train_val(pairs, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[INFO] Dataset '{args.data_dir}': {len(train_pairs)} train / {len(val_pairs)} val pairs")

    train_ds = SOSDataset(
        train_pairs, img_size=args.img_size, is_train=True, aug_mode=cfg["aug_mode"], norm_mode=cfg["norm_mode"], oil_pixel_value=oil_px
    )
    val_ds = SOSDataset(
        val_pairs, img_size=args.img_size, is_train=False, aug_mode="basic", norm_mode=cfg["norm_mode"], oil_pixel_value=oil_px
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=(len(train_ds) > args.batch_size),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(cfg["arch"], **cfg["model_kwargs"])
    prof = profile_model(model, input_size=(1, 3, args.img_size, args.img_size), warmup=3, runs=10, measure_latency=True)
    print(
        f"[PROFILE] {run_name}: {prof['params_M']:.3f} M params | {prof['flops_G']:.3f} GFLOPs | "
        f"{prof['size_MB']:.2f} MB | CPU {prof['cpu_ms_mean']:.1f} ± {prof['cpu_ms_std']:.1f} ms/img"
    )

    focal_alpha = None
    if args.auto_alpha:
        focal_alpha = compute_auto_focal_alpha(train_pairs, oil_pixel_value=oil_px)
        print(f"[INFO] Auto class-balanced Focal alpha={focal_alpha:.3f}")
    criterion = build_loss(cfg["loss"], alpha=focal_alpha)
    lr = args.lr if args.lr is not None else cfg["lr"]

    trainer = Trainer(
        model=model,
        criterion=criterion,
        exp_name=run_name,
        out_dir=args.out_dir,
        optimizer_name=cfg["optimizer"],
        scheduler_name=cfg["scheduler"],
        lr=lr,
        weight_decay=args.weight_decay,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        use_ema=cfg.get("ema", False),
        use_amp=not args.no_amp,
        device=get_device(args.device),
        use_tensorboard=not args.no_tb,
    )
    summary = trainer.fit(train_loader, val_loader, verbose=True)
    summary["profile"] = prof
    summary["config"] = cfg
    summary["seed"] = args.seed
    summary["oil_pixel_value"] = oil_px

    sum_path = Path(args.out_dir) / run_name / "train_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVED] Summary written to {sum_path}")


if __name__ == "__main__":
    main()
