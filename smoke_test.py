"""
End-to-end verification & complexity benchmark script.

Runs on synthetic SAR-like patches purely to:
1. Verify every model architecture's forward pass, backward pass, shapes, and DWT exactness
2. Measure REAL parameters (M), MACs/GFLOPs, weight size (MB), and CPU inference latency (ms/img)
3. Verify the full Trainer + Evaluator + TTA + Threshold Sweep + Visualization loop end-to-end

IMPORTANT: This script does NOT produce real research accuracy numbers — it clearly marks
every synthetic run as [SMOKE TEST ONLY]. Real paper numbers MUST come from running
train.py / run_ablation.py on the actual Deep-SAR Oil Spill (SOS) PALSAR & Sentinel-1 datasets!
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from configs.experiments import EXPERIMENTS
from data import SyntheticSARDataset
from framework import Trainer, evaluate_loader, seed_everything
from losses import build_loss
from networks import build_model
from networks.modules import HaarDWT2d, HaarIDWT2d
from profiler import profile_model
from visualize import plot_training_history


def verify_haar_wavelet():
    dwt, idwt = HaarDWT2d(), HaarIDWT2d()
    for shape in [(2, 16, 64, 64), (2, 16, 33, 47)]:  # even AND odd spatial sizes!
        x = torch.randn(*shape)
        ll, lh, hl, hh, hw = dwt(x)
        rec = idwt(ll, lh, hl, hh, hw)
        err = float((x - rec).abs().max().item())
        assert err < 1e-5, f"Haar DWT/IDWT reconstruction error too high for {shape}: {err}"
    print("[PASS] Haar DWT/IDWT exact orthonormal reconstruction (even & odd dims, max err < 1e-5).")


def benchmark_all_models():
    print("\n" + "=" * 88)
    print("  REAL COMPLEXITY & CPU LATENCY BENCHMARK (256x256, batch=1, FP32, aux head dropped)")
    print("=" * 88)
    print(f"  {'Experiment':<38} {'Params(M)':>10} {'MACs(G)':>9} {'GFLOPs':>9} {'MB':>7} {'CPU(ms)':>10}")
    print("-" * 88)

    rows = []
    # Profile unique key configs to be quick yet thorough
    to_profile = [
        "A0_Orig_CBDNet_DiceBCE_Adam",
        "A1_Orig_CBDNet_V5_HCB",
        "A2_Orig_CBDNet_V6_HCB_LTB_AG",
        "C_UNet",
        "C_DLinkNet34",
        "C_DeepLabV3_R34",
        "B1_LiteCBD_DiceBCE_Adam",
        "B4a_LiteCBD_HCB_Static",
        "B4b_LiteCBD_HCB_Dynamic",
        "B5_LiteCBD_DynHCB_LTB",
        "B6_LiteCBD_DynHCB_LTB_WDSG",
        "B7_SpecWave_CBDNet_Full",
    ]
    for name in to_profile:
        cfg = EXPERIMENTS[name]
        kw = dict(cfg["model_kwargs"])
        if "pretrained" in kw:
            kw["pretrained"] = False  # offline deterministic profiling
        model = build_model(cfg["arch"], **kw)

        # Verify forward pass + aux head + backward pass
        x = torch.randn(2, 3, 256, 256)
        y = (torch.rand(2, 1, 256, 256) > 0.7).float()
        model.train()
        out = model(x, return_aux=True)
        loss_fn = build_loss(cfg["loss"])
        if isinstance(out, tuple):
            logits, edge_logits = out
            assert logits.shape == (2, 1, 256, 256), f"Bad logits shape: {logits.shape}"
            assert edge_logits.shape == (2, 1, 256, 256), f"Bad edge shape: {edge_logits.shape}"
            loss = loss_fn(logits, y, edge_logits=edge_logits)
        else:
            assert out.shape == (2, 1, 256, 256), f"Bad logits shape: {out.shape}"
            loss = loss_fn(out, y)
        assert torch.isfinite(loss), f"Non-finite loss for {name}"
        loss.backward()

        prof = profile_model(model, input_size=(1, 3, 256, 256), warmup=3, runs=8, measure_latency=True)
        print(
            f"  {name:<38} {prof['params_M']:>10.3f} {prof['macs_G']:>9.3f} "
            f"{prof['flops_G']:>9.3f} {prof['size_MB']:>7.2f} {prof['cpu_ms_mean']:>10.1f}"
        )
        rows.append({"Experiment": name, **prof})
    print("=" * 88)

    Path("results").mkdir(exist_ok=True)
    with open("results/complexity_benchmark_cpu.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("[SAVED] Real hardware complexity profile -> results/complexity_benchmark_cpu.json")


def run_synthetic_pipeline_check():
    print("\n[SMOKE TEST ONLY — SYNTHETIC DATA] Verifying full train/val/TTA/plot pipeline...")
    seed_everything(42)
    tr_ds = SyntheticSARDataset(num_samples=8, img_size=256, seed=1)
    va_ds = SyntheticSARDataset(num_samples=4, img_size=256, seed=2)
    tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=4, shuffle=False)

    cfg = EXPERIMENTS["B7_SpecWave_CBDNet_Full"]
    model = build_model(cfg["arch"], **cfg["model_kwargs"])
    criterion = build_loss(cfg["loss"])
    trainer = Trainer(
        model=model,
        criterion=criterion,
        exp_name="_smoke_test_specwave",
        out_dir="outputs",
        optimizer_name=cfg["optimizer"],
        scheduler_name=cfg["scheduler"],
        lr=1e-3,
        total_epochs=2,
        warmup_epochs=1,
        patience=5,
        use_tensorboard=False,
    )
    summary = trainer.fit(tr_loader, va_loader, verbose=True)
    tta_out = evaluate_loader(trainer.model, va_loader, device=trainer.device, use_tta=True, use_postproc=True)
    assert 0.0 <= tta_out["metrics"]["mIoU"] <= 100.0
    plot_training_history("outputs/_smoke_test_specwave/history.json", "outputs/_smoke_test_specwave/smoke_curves.png")
    print("[PASS] Full end-to-end Trainer + WDSG + DynamicHCB + LTB + AuxEdge + TTA + Morph + Plot verified!")


if __name__ == "__main__":
    verify_haar_wavelet()
    benchmark_all_models()
    run_synthetic_pipeline_check()
