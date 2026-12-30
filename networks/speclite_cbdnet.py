"""
SpecWave-CBDNet: Lightweight Sensor-Invariant Spectral-Wavelet CBDNet.

Modular flags allow clean, controlled ablation from a slim baseline (B1) all the way
to the full proposed architecture (B7/B8):
- Depthwise-separable inverted-residual encoder [32, 64, 128, 256] + slim decoder
- use_ibn:       Instance-Batch Normalization in early stages (cross-sensor L/C-band invariance)
- bottleneck:    'dblock_lite' | 'hcb_static' | 'hcb_dynamic'
- use_ltb:       Lightweight Pre-LN Transformer Bridge at 8x8 bottleneck
- skip_mode:     'add' | 'att_gate' | 'wdsg' (Haar Wavelet-Decoupled Speckle-Resilient Skip Gate)
- use_aux_edge:  Drop-at-inference auxiliary contour head (training only, 0 test cost)

ALWAYS outputs raw logits (double-sigmoid bug permanently eliminated).
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import (
    AttentionGate,
    AuxEdgeHead,
    ConvBNAct,
    DSConv,
    DblockLite,
    HCB,
    InvertedResBlock,
    LTB,
    WDSG,
)


class LiteDecoderBlock(nn.Module):
    """CPU-friendly bilinear upsample + skip fusion + depthwise-separable refinement."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, skip_mode: str = "add"):
        super().__init__()
        self.skip_mode = skip_mode
        if skip_mode == "wdsg" and skip_ch > 0:
            self.gate = WDSG(x_ch=skip_ch, g_ch=in_ch)
        elif skip_mode == "att_gate" and skip_ch > 0:
            self.gate = AttentionGate(g_ch=in_ch, x_ch=skip_ch)
        else:
            self.gate = None

        fuse_in = in_ch + skip_ch
        self.fuse = nn.Sequential(
            ConvBNAct(fuse_in, out_ch, kernel_size=1),
            DSConv(out_ch, out_ch, kernel_size=3),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            x_up = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            if self.gate is not None:
                skip = self.gate(x, skip)
            x = torch.cat([x_up, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.fuse(x)


class SpecWaveCBDNet(nn.Module):
    """Lightweight SAR oil spill segmentation network (target ~1.2M-2.2M params)."""

    def __init__(
        self,
        num_classes: int = 1,
        num_channels: int = 3,
        base_channels: int = 32,
        use_ibn: bool = True,
        use_ca: bool = True,
        bottleneck: str = "hcb_dynamic",
        use_ltb: bool = True,
        ltb_heads: int = 4,
        skip_mode: str = "wdsg",
        use_aux_edge: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.bottleneck_type = bottleneck
        self.skip_mode = skip_mode
        self.use_aux_edge = use_aux_edge

        # Stem: H/2
        self.stem = nn.Sequential(
            ConvBNAct(num_channels, c1, kernel_size=3, stride=2, use_ibn=use_ibn),
            DSConv(c1, c1, kernel_size=3, use_ibn=use_ibn),
        )
        # Encoder Stage 1: H/4 (early sensor-style features -> optional IBN)
        self.enc1 = nn.Sequential(
            InvertedResBlock(c1, c1, stride=2, expand_ratio=2, use_ibn=use_ibn, use_ca=use_ca),
            InvertedResBlock(c1, c1, stride=1, expand_ratio=2, use_ca=use_ca),
        )
        # Encoder Stage 2: H/8
        self.enc2 = nn.Sequential(
            InvertedResBlock(c1, c2, stride=2, expand_ratio=2, use_ibn=use_ibn, use_ca=use_ca),
            InvertedResBlock(c2, c2, stride=1, expand_ratio=2, use_ca=use_ca),
        )
        # Encoder Stage 3: H/16
        self.enc3 = nn.Sequential(
            InvertedResBlock(c2, c3, stride=2, expand_ratio=3, use_ca=use_ca),
            InvertedResBlock(c3, c3, stride=1, expand_ratio=3, use_ca=use_ca),
        )
        # Encoder Stage 4: H/32 (8x8 for 256x256 input)
        self.enc4 = nn.Sequential(
            InvertedResBlock(c3, c4, stride=2, expand_ratio=3, use_ca=use_ca),
            InvertedResBlock(c4, c4, stride=1, expand_ratio=3, use_ca=use_ca),
        )

        # Bottleneck
        if bottleneck == "dblock_lite":
            self.center = DblockLite(c4)
        elif bottleneck == "hcb_static":
            self.center = HCB(c4, lite=True, mode="static")
        elif bottleneck == "hcb_dynamic":
            self.center = HCB(c4, lite=True, mode="dynamic")
        else:
            raise ValueError(f"Unknown bottleneck: {bottleneck}")

        # Lightweight Transformer Bridge at H/32
        self.ltb = LTB(c4, num_heads=ltb_heads, mlp_ratio=2.0, dropout=dropout, base_grid=8) if use_ltb else None

        # Decoder with selectable skip gating (add / att_gate / wdsg)
        self.dec4 = LiteDecoderBlock(c4, c3, c3, skip_mode=skip_mode)
        self.dec3 = LiteDecoderBlock(c3, c2, c2, skip_mode=skip_mode)
        self.dec2 = LiteDecoderBlock(c2, c1, c1, skip_mode=skip_mode)
        # Final skip with stem (H/2) keeps crisp oil spill boundaries
        self.dec1 = LiteDecoderBlock(c1, c1, c1, skip_mode="add" if skip_mode == "add" else skip_mode)

        self.head = nn.Sequential(
            DSConv(c1, c1, kernel_size=3),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(c1, num_classes, kernel_size=1),
        )

        # Auxiliary contour head (training only — dropped at inference!)
        self.aux_edge_head = AuxEdgeHead(c1, c2, mid=max(16, c1 // 2)) if use_aux_edge else None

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

        s = self.stem(x)    # H/2, c1
        e1 = self.enc1(s)   # H/4, c1
        e2 = self.enc2(e1)  # H/8, c2
        e3 = self.enc3(e2)  # H/16, c3
        e4 = self.enc4(e3)  # H/32, c4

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

    def export_inference_copy(self) -> "SpecWaveCBDNet":
        """Returns a copy with aux_edge_head removed for exact inference profiling/deployment."""
        import copy
        m = copy.deepcopy(self)
        m.aux_edge_head = None
        m.use_aux_edge = False
        m.eval()
        return m
