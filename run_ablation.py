"""
Automated reproducible ablation & comparison runner.

Executes a list of experiments from configs/experiments.py on the exact same train/val/test
split, optionally evaluates zero-shot cross-sensor generalization, and exports:
- results/<tag>_ablation.csv
- results/<tag>_ablation.md
- results/<tag>_ablation.tex   (IEEE-ready LaTeX table for Overleaf!)

All numbers are strictly measured from real runs — ZERO fabricated entries!
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from torch.utils.data import DataLoader

from configs.experiments import DEFAULT_ABLATION_ORDER, EXPERIMENTS
from data import SOSDataset, compute_auto_focal_alpha, discover_pairs, infer_oil_pixel_polarity, split_train_val
from framework import Trainer, evaluate_loader, get_device, seed_everything
from losses import build_loss
from metrics import sweep_best_threshold
from networks import build_model
from profiler import profile_model


def write_markdown_table(rows: List[Dict], path: Path):
    headers = [
        "Variant", "Params(M)", "GFLOPs", "CPU(ms)", "mIoU", "F1", "IoU_FG", "IoU_BG",
        "Acc", "Prec_FG", "Rec_FG", "BF1", "Kappa", "XS_mIoU"
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        xs = f"{r['XS_mIoU']:.2f}" if r.get("XS_mIoU") is not None else "—"
        lines.append(
            f"| {r['Variant']} | {r['Params_M']:.2f} | {r['GFLOPs']:.2f} | {r['CPU_ms']:.1f} | "
            f"{r['mIoU']:.2f} | {r['Macro_F1']:.2f} | {r['IoU_FG']:.2f} | {r['IoU_BG']:.2f} | "
            f"{r['Accuracy']:.2f} | {r['Precision_FG']:.2f} | {r['Recall_FG']:.2f} | "
            f"{r['Boundary_F1']:.2f} | {r['Kappa']:.2f} | {xs} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(rows: List[Dict], path: Path, caption: str = "Ablation Study Results"):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Variant & Params (M) & GFLOPs & CPU (ms) & mIoU (\%) & F1 (\%) & IoU\textsubscript{FG} & IoU\textsubscript{BG} & Acc (\%) & BF1 (\%) & XS mIoU \\",
        r"\midrule",
    ]
    for r in rows:
        name = r["Variant"].replace("_", r"\_")
        xs = f"{r['XS_mIoU']:.2f}" if r.get("XS_mIoU") is not None else "--"
        lines.append(
            f"{name} & {r['Params_M']:.2f} & {r['GFLOPs']:.2f} & {r['CPU_ms']:.1f} & "
            f"{r['mIoU']:.2f} & {r['Macro_F1']:.2f} & {r['IoU_FG']:.2f} & {r['IoU_BG']:.2f} & "
            f"{r['Accuracy']:.2f} & {r['Boundary_F1']:.2f} & {xs} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run full reproducible ablation study.")
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--cross_test_dir", type=str, default=None, help="Optional unseen sensor test folder")
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_ABLATION_ORDER)
    parser.add_argument("--tag", type=str, default="palsar")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oil_pixel_value", type=int, default=-1)
    parser.add_argument("--auto_alpha", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = get_device(args.device)
    train_all = discover_pairs(args.train_dir)
    test_pairs = discover_pairs(args.test_dir)
    xs_pairs = discover_pairs(args.cross_test_dir) if args.cross_test_dir else None

    oil_px = args.oil_pixel_value
    if oil_px == -1:
        oil_px = int(infer_oil_pixel_polarity(train_all)["suggested_oil_pixel_value"])
    train_pairs, val_pairs = split_train_val(train_all, val_ratio=args.val_ratio, seed=args.seed)
    focal_alpha = compute_auto_focal_alpha(train_pairs, oil_pixel_value=oil_px) if args.auto_alpha else None
    print(f"[INFO] oil_pixel_value={oil_px} | auto_alpha={focal_alpha} | device={device} | seed={args.seed}")
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    for exp_name in args.experiments:
        if exp_name not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{exp_name}'")
        seed_everything(args.seed)
        cfg = EXPERIMENTS[exp_name]
        run_name = f"{exp_name}_{args.tag}"
        print(f"\n{'#' * 70}\n# RUNNING: {run_name}\n{'#' * 70}")

        train_ds = SOSDataset(train_pairs, args.img_size, True, cfg["aug_mode"], cfg["norm_mode"], oil_px)
        val_ds = SOSDataset(val_pairs, args.img_size, False, "basic", cfg["norm_mode"], oil_px)
        test_ds = SOSDataset(test_pairs, args.img_size, False, "basic", cfg["norm_mode"], oil_px)

        tr_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=(len(train_ds) > args.batch_size),
        )
        va_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        te_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        model = build_model(cfg["arch"], **cfg["model_kwargs"])
        prof = profile_model(model, input_size=(1, 3, args.img_size, args.img_size), warmup=3, runs=15)
        criterion = build_loss(cfg["loss"], alpha=focal_alpha)

        trainer = Trainer(
            model=model,
            criterion=criterion,
            exp_name=run_name,
            out_dir=args.out_dir,
            optimizer_name=cfg["optimizer"],
            scheduler_name=cfg["scheduler"],
            lr=cfg["lr"],
            total_epochs=args.epochs,
            patience=args.patience,
            use_ema=cfg.get("ema", False),
            device=device,
        )
        summary = trainer.fit(tr_loader, va_loader, verbose=True)

        # Tune threshold strictly on validation set when postproc/TTA enabled
        threshold = 0.5
        if cfg["tta"] or cfg["postproc"]:
            va_probs = evaluate_loader(trainer.model, va_loader, device=device, use_tta=cfg["tta"], compute_bf1=False, collect_probs=True)
            threshold, _ = sweep_best_threshold(va_probs["probs_list"], va_probs["gts_list"])

        te_out = evaluate_loader(
            trainer.model, te_loader, device=device, threshold=threshold, use_tta=cfg["tta"], use_postproc=cfg["postproc"], compute_bf1=True
        )
        m = te_out["metrics"]

        xs_miou = None
        if xs_pairs is not None:
            xs_ds = SOSDataset(xs_pairs, args.img_size, False, "basic", cfg["norm_mode"], oil_px)
            xs_loader = DataLoader(xs_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            xs_out = evaluate_loader(
                trainer.model, xs_loader, device=device, threshold=threshold, use_tta=cfg["tta"], use_postproc=cfg["postproc"], compute_bf1=True
            )
            xs_miou = xs_out["metrics"]["mIoU"]

        row = {
            "Variant": exp_name,
            "Params_M": prof["params_M"],
            "GFLOPs": prof["flops_G"],
            "MACs_G": prof["macs_G"],
            "Size_MB": prof["size_MB"],
            "CPU_ms": prof["cpu_ms_mean"],
            "Best_Epoch": summary["best_epoch"],
            "Threshold": threshold,
            "mIoU": m["mIoU"],
            "Macro_F1": m["Macro_F1"],
            "IoU_FG": m["IoU_FG"],
            "IoU_BG": m["IoU_BG"],
            "Accuracy": m["Accuracy"],
            "Precision_FG": m["Precision_FG"],
            "Recall_FG": m["Recall_FG"],
            "F1_FG": m["F1_FG"],
            "F1_BG": m["F1_BG"],
            "Boundary_F1": m["Boundary_F1"],
            "Kappa": m["Kappa"],
            "XS_mIoU": xs_miou,
            "HCB_Alpha": summary["fusion_info"]["effective_alpha"] if summary["fusion_info"] else None,
        }
        rows.append(row)

        # Save incremental progress after EVERY variant so nothing is ever lost on crash!
        csv_path = res_dir / f"{args.tag}_ablation.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(rows)
        write_markdown_table(rows, res_dir / f"{args.tag}_ablation.md")
        write_latex_table(rows, res_dir / f"{args.tag}_ablation.tex", caption=f"Ablation Study on {args.tag.upper()} (seed={args.seed})")
        with open(res_dir / f"{args.tag}_ablation.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"[SAVED] Updated ablation tables in {res_dir}/")


if __name__ == "__main__":
    main()
