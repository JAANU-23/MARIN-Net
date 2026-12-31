"""
Unified evaluation script supporting:
- In-domain test evaluation (PALSAR -> PALSAR, Sentinel-1 -> Sentinel-1)
- Cross-sensor zero-shot evaluation (PALSAR -> Sentinel-1 or Sentinel-1 -> PALSAR)
- Optional validation-set threshold tuning (never tunes on test!)
- Optional 8-view D4 TTA & morphological post-processing
- Saves predicted masks, JSON summary, and optional qualitative visualizations

Example:
  python test.py --exp B7_SpecWave_CBDNet_Full --ckpt outputs/B7_SpecWave_CBDNet_Full_palsar/best_model.pt \
      --test_dir datasets/test/sentinel --val_dir datasets/train/palsar --tta --postproc --tune_threshold
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from configs.experiments import EXPERIMENTS
from data import SOSDataset, discover_pairs, infer_oil_pixel_polarity, split_train_val
from framework import evaluate_loader, get_device
from metrics import format_metrics_block, morphological_postprocess, sweep_best_threshold
from networks import build_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained SAR oil spill segmentation model.")
    parser.add_argument("--exp", type=str, required=True, choices=sorted(EXPERIMENTS.keys()))
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--test_dir", type=str, required=True, help="Path to test folder (flat or sat/ + gt/)")
    parser.add_argument("--val_dir", type=str, default=None, help="Optional train folder to tune threshold strictly on val split")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tune_threshold", action="store_true")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--postproc", action="store_true")
    parser.add_argument("--oil_pixel_value", type=int, default=-1)
    parser.add_argument("--save_preds", action="store_true")
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = EXPERIMENTS[args.exp]
    device = get_device(args.device)

    model = build_model(cfg["arch"], **cfg["model_kwargs"])
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"]
    # Backward compatibility for checkpoints trained with BatchNorm2d in ASPP global pool
    if "center.global_path.pool.2.running_mean" in sd and hasattr(model, "center") and hasattr(model.center, "global_path"):
        pool_layer = model.center.global_path.pool[2]
        if isinstance(pool_layer, torch.nn.GroupNorm):
            model.center.global_path.pool[2] = torch.nn.BatchNorm2d(pool_layer.num_channels)
            print("[INFO] Legacy checkpoint detected: using BatchNorm2d in ASPPLite.pool for exact weight match.")
    model.load_state_dict(sd)
    model = model.to(device).eval()

    test_pairs = discover_pairs(args.test_dir)
    oil_px = args.oil_pixel_value
    if oil_px == -1:
        oil_px = int(infer_oil_pixel_polarity(test_pairs)["suggested_oil_pixel_value"])

    threshold = args.threshold
    if args.tune_threshold:
        if not args.val_dir:
            raise ValueError("--tune_threshold requires --val_dir so threshold is NEVER tuned on the test set.")
        val_all = discover_pairs(args.val_dir)
        _, val_pairs = split_train_val(val_all, val_ratio=args.val_ratio, seed=args.seed)
        val_ds = SOSDataset(val_pairs, img_size=args.img_size, is_train=False, norm_mode=cfg["norm_mode"], oil_pixel_value=oil_px)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        val_out = evaluate_loader(model, val_loader, device=device, use_tta=args.tta, compute_bf1=False, collect_probs=True)
        threshold, val_th_res = sweep_best_threshold(val_out["probs_list"], val_out["gts_list"])
        print(f"[INFO] Tuned threshold on val split: {threshold:.3f} (val mIoU={val_th_res['mIoU']:.2f}%)")

    test_ds = SOSDataset(test_pairs, img_size=args.img_size, is_train=False, norm_mode=cfg["norm_mode"], oil_pixel_value=oil_px)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    test_out = evaluate_loader(
        model,
        test_loader,
        device=device,
        threshold=threshold,
        use_tta=args.tta,
        use_postproc=args.postproc,
        compute_bf1=True,
        collect_probs=args.save_preds,
    )

    title = f"TEST ({Path(args.test_dir).name}) — {args.exp} | th={threshold:.2f} | TTA={args.tta} | Morph={args.postproc}"
    print(format_metrics_block(test_out["metrics"], title=title))
    if test_out["fusion_info"] is not None:
        fi = test_out["fusion_info"]
        print(f"  HCB ({fi['mode']}): alpha={fi['effective_alpha']:.4f} (Local {fi['local_pct']:.1f}% | Global {fi['global_pct']:.1f}%)")
    if test_out["wavelet_stats"]:
        print("  WDSG wavelet gate stats:")
        for k, v in test_out["wavelet_stats"].items():
            print(f"    {k}: hh_tau={v['hh_tau_mean']:.4f}, ll={v['ll_gate_mean']:.3f}, lh={v['lh_gate_mean']:.3f}, hl={v['hl_gate_mean']:.3f}")

    if args.save_preds:
        pred_dir = Path(args.ckpt).parent / f"preds_{Path(args.test_dir).name}"
        pred_dir.mkdir(parents=True, exist_ok=True)
        for prob, sid in zip(test_out["probs_list"], test_out["ids_list"]):
            m = (prob >= threshold).astype(np.uint8)
            if args.postproc:
                m = morphological_postprocess(m)
            # Match original polarity when writing PNG masks
            out_val = (1 - m) * 255 if oil_px == 0 else m * 255
            cv2.imwrite(str(pred_dir / f"{sid}_mask.png"), out_val.astype(np.uint8))
        print(f"[SAVED] Predictions written to {pred_dir}")

    result = {
        "exp": args.exp,
        "ckpt": args.ckpt,
        "test_dir": args.test_dir,
        "threshold": threshold,
        "tta": args.tta,
        "postproc": args.postproc,
        "oil_pixel_value": oil_px,
        "metrics": test_out["metrics"],
        "fusion_info": test_out["fusion_info"],
        "wavelet_stats": test_out["wavelet_stats"],
    }
    out_json = args.out_json or str(Path(args.ckpt).parent / f"eval_{Path(args.test_dir).name}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[SAVED] Evaluation JSON written to {out_json}")


if __name__ == "__main__":
    main()
