"""
MARIN-Net v2: Lightweight Pretrained Multi-scale Adaptive Radar-Invariant Network.

Combines:
- ImageNet-pretrained EfficientNet-B0 encoder (~4.0M backbone, ~0.8 GFLOPs)
  -> Massive accuracy/Precision/Boundary boost over random-init scratch encoders
     on 2,500-3,500 SAR training scenes, while remaining ~6x smaller than CBDNet!
- Zero-initialized learnable Instance-Norm residual adapters on early stages (H/4, H/8)
  -> Preserves 100% of pretrained ImageNet features at epoch 0 while smoothly learning
     sensor-invariant backscatter normalization for L-band (PALSAR) <-> C-band (Sentinel-1).
- DynamicHCB bottleneck (per-channel adaptive Dblock-Lite vs ASPP-Lite with GroupNorm)
- LTB-Lite (Pre-LN Transformer bridge at 8x8 bottleneck)
- WDSG (Haar Wavelet-Decoupled Speckle-Resilient Skip Gates with HH soft-shrinkage)
- Drop-at-inference Auxiliary Contour Head (0 test-time overhead!)

Always outputs raw logits.
"""

import copy
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .modules import AuxEdgeHead, ConvBNAct, DSConv, DblockLite, HCB, LTB, WDSG
from .speclite_cbdnet import LiteDecoderBlock


def _load_efficientnet_b0(pretrained: bool):
    if not pretrained:
        return models.efficientnet_b0(weights=None)
    try:
        return models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    except Exception:
        print("[WARN] Could not download EfficientNet-B0 pretrained weights; using random init.")
        return models.efficientnet_b0(weights=None)


class LearnableINAdapter(nn.Module):
    """Zero-initialized learnable blend between pretrained BN features and InstanceNorm.

    out = x + tanh(gate) * (IN(x) - x)
    At epoch 0, gate = 0 -> exact identity (preserves ImageNet pretrained statistics!).
    During training, learns channel-wise cross-sensor style normalization smoothly.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.in_norm = nn.InstanceNorm2d(channels, affine=True, eps=1e-5)
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.gate) * (self.in_norm(x) - x)


class MARINNetV2(nn.Module):
    """Pretrained EfficientNet-B0 + Learnable IN + DynamicHCB + LTB-Lite + WDSG + AuxEdge."""

    def __init__(
        self,
        num_classes: int = 1,
        num_channels: int = 3,
        pretrained: bool = True,
        proj_ch: int = 256,
        use_ibn: bool = True,
        bottleneck: str = "hcb_dynamic",
        use_ltb: bool = True,
        ltb_heads: int = 4,
        skip_mode: str = "wdsg",
        use_aux_edge: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.bottleneck_type = bottleneck
        self.skip_mode = skip_mode
        self.use_aux_edge = use_aux_edge

        eff = _load_efficientnet_b0(pretrained=pretrained)
        feats = eff.features

        if num_channels != 3:
            old_conv = feats[0][0]
            feats[0][0] = nn.Conv2d(
                num_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )

        # EfficientNet-B0 pyramid stages for 256x256 input:
        self.stage0 = nn.Sequential(feats[0], feats[1])  # H/2  (128x128), 16 ch
        self.stage1 = feats[2]                            # H/4  (64x64),   24 ch
        self.stage2 = feats[3]                            # H/8  (32x32),   40 ch
        self.stage3 = nn.Sequential(feats[4], feats[5])   # H/16 (16x16),  112 ch
        self.stage4 = nn.Sequential(feats[6], feats[7], feats[8])  # H/32 (8x8), 1280 ch

        c_s, c1, c2, c3, c4_raw = 16, 24, 40, 112, 1280

        # Zero-init cross-sensor InstanceNorm residual adapters (early style stages)
        self.in_adapt0 = LearnableINAdapter(c_s) if use_ibn else nn.Identity()
        self.in_adapt1 = LearnableINAdapter(c1) if use_ibn else nn.Identity()
        self.in_adapt2 = LearnableINAdapter(c2) if use_ibn else nn.Identity()

        # Compress deep 1280-ch EfficientNet stage to lean proj_ch (256)
        self.bot_proj = ConvBNAct(c4_raw, proj_ch, kernel_size=1)

        if bottleneck == "dblock_lite":
            self.center = DblockLite(proj_ch)
        elif bottleneck == "hcb_static":
            self.center = HCB(proj_ch, lite=True, mode="static")
        elif bottleneck == "hcb_dynamic":
            self.center = HCB(proj_ch, lite=True, mode="dynamic")
        else:
            raise ValueError(f"Unknown bottleneck: {bottleneck}")

        self.ltb = (
            LTB(proj_ch, num_heads=ltb_heads, mlp_ratio=2.0, dropout=dropout, base_grid=8)
            if use_ltb
            else None
        )

        # Decoder with selectable skip gate ('add' | 'att_gate' | 'wdsg')
        self.dec4 = LiteDecoderBlock(proj_ch, c3, 128, skip_mode=skip_mode)
        self.dec3 = LiteDecoderBlock(128, c2, 64, skip_mode=skip_mode)
        self.dec2 = LiteDecoderBlock(64, c1, 48, skip_mode=skip_mode)
        self.dec1 = LiteDecoderBlock(48, c_s, 32, skip_mode=skip_mode)

        self.head = nn.Sequential(
            DSConv(32, 32, kernel_size=3),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(32, num_classes, kernel_size=1),
        )

        # Drop-at-inference auxiliary edge prediction head (0 test-time cost!)
        self.aux_edge_head = AuxEdgeHead(c1, c2, mid=24) if use_aux_edge else None

    def reset_stats(self):
        if isinstance(self.center, HCB):
            self.center.reset_stats()

    def get_fusion_info(self) -> Optional[Dict[str, float]]:
        if isinstance(self.center, HCB):
            return self.center.get_fusion_info()
        return None

    def get_wavelet_stats(self) -> Dict[str, Dict[str, float]]:
        stats = {}
        for name, block in (("dec4", self.dec4), ("dec3", self.dec3), ("dec2", self.dec2), ("dec1", self.dec1)):
            if isinstance(block.gate, WDSG) and block.gate.last_stats is not None:
                stats[name] = block.gate.last_stats
        return stats

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        out_size = x.shape[2:]

        s = self.in_adapt0(self.stage0(x))   # H/2,  16 ch
        e1 = self.in_adapt1(self.stage1(s))  # H/4,  24 ch
        e2 = self.in_adapt2(self.stage2(e1)) # H/8,  40 ch
        e3 = self.stage3(e2)                 # H/16, 112 ch
        e4 = self.bot_proj(self.stage4(e3))  # H/32, proj_ch

        z = self.center(e4)
        if self.ltb is not None:
            z = self.ltb(z)

        d4 = self.dec4(z, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, s)

        logits = self.head(F.interpolate(d1, size=out_size, mode="bilinear", align_corners=False))

        if return_aux and self.aux_edge_head is not None:
            edge_logits = self.aux_edge_head(e1, e2, out_size)
            return logits, edge_logits
        return logits

    def export_inference_copy(self) -> "MARINNetV2":
        m = copy.deepcopy(self)
        m.aux_edge_head = None
        m.use_aux_edge = False
        m.eval()
        return m
