# coding=utf-8
"""
Refactored CBDNet (Zhu et al., IEEE TGRS 2021) + V5/V6 architectural variants.
https://doi.org/10.1016/j.isprsjprs.2020.07.011

Bug fixes vs original repo:
- Removed F.sigmoid(out) from forward() so models ALWAYS output raw logits
  (eliminates double-sigmoid bug and enables numerically stable BCEWithLogitsLoss).
- Added pretrained=False fallback so offline/CPU initialization never crashes.
- Supports bottleneck='dblock' | 'hcb_static' | 'hcb_dynamic', use_ltb, skip_mode='add'|'att_gate'.
"""

from functools import partial
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .modules import AttentionGate, Dblock, HCB, LTB, scSE

nonlinearity = partial(F.relu, inplace=True)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, n_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.deconv2 = nn.ConvTranspose2d(
            in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1
        )
        self.norm2 = nn.BatchNorm2d(in_channels // 4)
        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nonlinearity(self.norm1(self.conv1(x)))
        x = nonlinearity(self.norm2(self.deconv2(x)))
        x = nonlinearity(self.norm3(self.conv3(x)))
        return x


def _load_resnet34(pretrained: bool):
    """Handles both newer torchvision weights API and offline environments."""
    if not pretrained:
        return models.resnet34(weights=None)
    try:
        return models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    except Exception:
        print("[WARN] Could not download ResNet-34 pretrained weights; using random init.")
        return models.resnet34(weights=None)


class CBDNet(nn.Module):
    """Original CBDNet with optional V5 (HCB) and V6 (HCB + LTB + AttentionGate) upgrades."""

    def __init__(
        self,
        num_classes: int = 1,
        num_channels: int = 3,
        pretrained: bool = False,
        bottleneck: str = "dblock",
        use_ltb: bool = False,
        skip_mode: str = "add",
    ):
        super().__init__()
        filters = [64, 128, 256, 512]
        resnet = _load_resnet34(pretrained=pretrained)
        if num_channels != 3:
            self.firstconv = nn.Conv2d(num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        else:
            self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool

        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.scSEAtt1 = scSE(filters[0])
        self.scSEAtt2 = scSE(filters[1])
        self.scSEAtt3 = scSE(filters[2])
        self.scSEAtt4 = scSE(filters[3])

        if bottleneck == "dblock":
            self.center = Dblock(filters[3])
        elif bottleneck == "hcb_static":
            self.center = HCB(filters[3], lite=False, mode="static")
        elif bottleneck == "hcb_dynamic":
            self.center = HCB(filters[3], lite=False, mode="dynamic")
        else:
            raise ValueError(f"Unknown bottleneck: {bottleneck}")

        self.ltb = LTB(filters[3], num_heads=8, mlp_ratio=2.0, dropout=0.1, base_grid=8) if use_ltb else None

        self.skip_mode = skip_mode
        if skip_mode == "att_gate":
            self.ag3 = AttentionGate(g_ch=filters[2], x_ch=filters[2])
            self.ag2 = AttentionGate(g_ch=filters[1], x_ch=filters[1])
            self.ag1 = AttentionGate(g_ch=filters[0], x_ch=filters[0])
        else:
            self.ag3 = self.ag2 = self.ag1 = None

        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])

        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

    def reset_stats(self):
        if isinstance(self.center, HCB):
            self.center.reset_stats()

    def get_fusion_info(self) -> Optional[Dict[str, float]]:
        if isinstance(self.center, HCB):
            return self.center.get_fusion_info()
        return None

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        out_size = x.shape[2:]
        x = self.firstmaxpool(self.firstrelu(self.firstbn(self.firstconv(x))))
        e1 = self.scSEAtt1(self.encoder1(x))
        e2 = self.scSEAtt2(self.encoder2(e1))
        e3 = self.scSEAtt3(self.encoder3(e2))
        e4 = self.scSEAtt4(self.encoder4(e3))

        z = self.center(e4)
        if self.ltb is not None:
            z = self.ltb(z)

        d4_up = self.decoder4(z)
        s3 = self.ag3(d4_up, e3) if self.ag3 is not None else e3
        d4 = d4_up + s3

        d3_up = self.decoder3(d4)
        s2 = self.ag2(d3_up, e2) if self.ag2 is not None else e2
        d3 = d3_up + s2

        d2_up = self.decoder2(d3)
        s1 = self.ag1(d2_up, e1) if self.ag1 is not None else e1
        d2 = d2_up + s1

        d1 = self.decoder1(d2)

        out = nonlinearity(self.finaldeconv1(d1))
        out = nonlinearity(self.finalconv2(out))
        logits = self.finalconv3(out)
        if logits.shape[2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits  # Raw logits — NO sigmoid!
