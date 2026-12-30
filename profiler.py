"""
Dependency-free PyTorch model complexity & CPU latency profiler.

Measures:
- Total & trainable parameters (M)
- Approximate MACs & GFLOPs (Conv2d, ConvTranspose2d, Linear, MultiheadAttention)
- Model weight footprint (MB, FP32)
- Warmed-up CPU inference latency (ms/image, mean ± std)

Note: FLOPs convention used here: 1 MAC = 2 FLOPs (multiply + add), explicitly reported
alongside MACs so comparisons with published papers are completely transparent!
"""

import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_macs(model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 256, 256)) -> int:
    """Estimates multiply-accumulate operations (MACs) using forward hooks."""
    total_macs = [0]
    hooks = []

    def conv_hook(module, inp, out):
        out_t = out[0] if isinstance(out, (tuple, list)) else out
        b, c_out, h_out, w_out = out_t.shape
        k_h, k_w = module.kernel_size
        c_in = module.in_channels // module.groups
        macs = b * c_out * h_out * w_out * (c_in * k_h * k_w)
        total_macs[0] += macs

    def deconv_hook(module, inp, out):
        inp_t = inp[0]
        b, c_in, h_in, w_in = inp_t.shape
        k_h, k_w = module.kernel_size
        c_out = module.out_channels // module.groups
        macs = b * c_in * h_in * w_in * (c_out * k_h * k_w)
        total_macs[0] += macs

    def linear_hook(module, inp, out):
        inp_t = inp[0]
        num_tokens = inp_t.numel() // module.in_features
        total_macs[0] += num_tokens * module.in_features * module.out_features

    def mha_hook(module, inp, out):
        q = inp[0]
        if q.dim() == 3:
            if module.batch_first:
                b, n, d = q.shape
            else:
                n, b, d = q.shape
            # Q, K, V projections + O projection + QK^T + AV
            proj_macs = 4 * b * n * d * d
            attn_macs = 2 * b * n * n * d
            total_macs[0] += proj_macs + attn_macs

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.ConvTranspose2d):
            hooks.append(m.register_forward_hook(deconv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(mha_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(input_size, device=device)
    with torch.no_grad():
        _ = model(x)
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return int(total_macs[0])


def benchmark_latency_cpu(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 256, 256),
    warmup: int = 5,
    runs: int = 20,
) -> Tuple[float, float]:
    """Returns (mean_ms, std_ms) on CPU with proper warmup."""
    was_training = model.training
    model.eval()
    x = torch.randn(input_size, device="cpu")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    if was_training:
        model.train()
    return float(np.mean(times)), float(np.std(times))


def profile_model(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 256, 256),
    warmup: int = 5,
    runs: int = 20,
    measure_latency: bool = True,
) -> Dict[str, float]:
    """Profiles an inference-mode model copy (drops aux head if export_inference_copy exists)."""
    inf_model = model.export_inference_copy() if hasattr(model, "export_inference_copy") else model
    inf_model = inf_model.to("cpu").eval()
    total_params, trainable_params = count_params(inf_model)
    macs = estimate_macs(inf_model, input_size=input_size)
    size_mb = total_params * 4.0 / (1024.0 * 1024.0)
    lat_mean, lat_std = (0.0, 0.0)
    if measure_latency:
        lat_mean, lat_std = benchmark_latency_cpu(inf_model, input_size=input_size, warmup=warmup, runs=runs)
    return {
        "params_M": total_params / 1e6,
        "trainable_M": trainable_params / 1e6,
        "macs_G": macs / 1e9,
        "flops_G": (2.0 * macs) / 1e9,
        "size_MB": size_mb,
        "cpu_ms_mean": lat_mean,
        "cpu_ms_std": lat_std,
    }
