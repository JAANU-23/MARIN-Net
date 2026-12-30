"""
Reusable lightweight, SAR-physics-aware building blocks for SpecWave-CBDNet.

Includes:
- Depthwise-separable & inverted residual blocks (CPU-efficient backbone)
- IBN2d (Instance-Batch Normalization for cross-sensor PALSAR <-> Sentinel-1 invariance)
- Coordinate Attention (directional attention for elongated oil slick filaments)
- HaarDWT2d / HaarIDWT2d (exact orthonormal, parameter-free 2D Haar wavelet transform)
- WDSG (Wavelet-Decoupled Speckle-Resilient Skip Gate) — Novelty #1
- Static HCB / HCB-Lite & DynamicHCB-Lite (adaptive local/global context fusion) — Novelty #2
- LTB-Lite (Lightweight Pre-LN Transformer Bridge with 2D positional embedding)
- AttentionGate (classic Attention U-Net skip gate for V6 recreation)
- AuxEdgeHead (drop-at-inference boundary supervision branch) — Novelty #3
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalization & Core Efficient Convolutions
# ---------------------------------------------------------------------------

class IBN2d(nn.Module):
    """Instance-Batch Normalization.

    Applies InstanceNorm to the first half of channels to suppress sensor-specific
    backscatter intensity/contrast shifts (L-band PALSAR vs C-band Sentinel-1)
    and BatchNorm to the remaining channels to preserve discriminative slick contrast.
    """

    def __init__(self, channels: int, ratio: float = 0.5):
        super().__init__()
        self.half = max(1, int(round(channels * ratio)))
        self.rest = channels - self.half
        self.in_norm = nn.InstanceNorm2d(self.half, affine=True, eps=1e-5)
        self.bn_norm = nn.BatchNorm2d(self.rest) if self.rest > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bn_norm is None:
            return self.in_norm(x)
        x1, x2 = torch.split(x, [self.half, self.rest], dim=1)
        return torch.cat([self.in_norm(x1), self.bn_norm(x2)], dim=1)


def make_norm(channels: int, use_ibn: bool = False) -> nn.Module:
    return IBN2d(channels) if use_ibn else nn.BatchNorm2d(channels)


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        use_ibn: bool = False,
        act: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = (kernel_size // 2) * dilation
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride, padding, dilation=dilation, groups=groups, bias=False
        )
        self.norm = make_norm(out_ch, use_ibn=use_ibn)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DSConv(nn.Module):
    """Depthwise-separable convolution block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        use_ibn: bool = False,
        act: bool = True,
    ):
        super().__init__()
        padding = (kernel_size // 2) * dilation
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size, stride, padding, dilation=dilation, groups=in_ch, bias=False
        )
        self.dw_norm = nn.BatchNorm2d(in_ch)
        self.dw_act = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.pw_norm = make_norm(out_ch, use_ibn=use_ibn)
        self.pw_act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw_act(self.dw_norm(self.dw(x)))
        x = self.pw_act(self.pw_norm(self.pw(x)))
        return x


class InvertedResBlock(nn.Module):
    """MobileNetV2-style inverted residual block with optional IBN and Coordinate Attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 2,
        dilation: int = 1,
        use_ibn: bool = False,
        use_ca: bool = False,
    ):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(in_ch, hidden, kernel_size=1))
        layers.append(
            ConvBNAct(
                hidden,
                hidden,
                kernel_size=3,
                stride=stride,
                dilation=dilation,
                groups=hidden,
            )
        )
        if use_ca:
            layers.append(CoordinateAttention(hidden))
        layers.append(ConvBNAct(hidden, out_ch, kernel_size=1, use_ibn=use_ibn, act=False))
        self.block = nn.Sequential(*layers)

        if not self.use_res:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.block(x) + self.shortcut(x))


# ---------------------------------------------------------------------------
# Attention Modules (scSE, Coordinate Attention, Attention Gate)
# ---------------------------------------------------------------------------

class sSE(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv(x))


class cSE(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 2):
        super().__init__()
        mid = max(4, in_channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, mid, kernel_size=1, bias=False)
        self.fc2 = nn.Conv2d(mid, in_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc2(F.relu(self.fc1(self.pool(x)), inplace=True))
        return x * torch.sigmoid(z)


class scSE(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.cSE = cSE(in_channels)
        self.sSE = sSE(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cSE(x) + self.sSE(x)


class CoordinateAttention(nn.Module):
    """Directional H/W attention well suited to elongated, anisotropic SAR oil slicks."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                      # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)
        y = torch.cat([x_h, x_w], dim=2)                       # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class AttentionGate(nn.Module):
    """Decoder-guided additive attention gate for skip connections (V6 baseline)."""

    def __init__(self, g_ch: int, x_ch: int, inter_ch: Optional[int] = None):
        super().__init__()
        if inter_ch is None:
            inter_ch = max(16, x_ch // 2)
        self.w_g = nn.Sequential(
            nn.Conv2d(g_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(x_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.last_mask: Optional[torch.Tensor] = None

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        psi = self.psi(F.relu(self.w_g(g) + self.w_x(x), inplace=True))
        self.last_mask = psi.detach()
        return x * psi


# ---------------------------------------------------------------------------
# Novelty #1: Haar Wavelet-Decoupled Speckle-Resilient Skip Gate (WDSG)
# ---------------------------------------------------------------------------

class HaarDWT2d(nn.Module):
    """Parameter-free orthonormal 2D Haar Discrete Wavelet Transform.

    Automatically pads odd spatial dimensions and returns original (H, W) so IDWT
    performs exact shape-preserving reconstruction.
    """

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh, (h, w)


class HaarIDWT2d(nn.Module):
    """Exact inverse of HaarDWT2d."""

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        orig_hw: Tuple[int, int],
    ) -> torch.Tensor:
        b, c, h2, w2 = ll.shape
        x00 = (ll + lh + hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll - lh - hl + hh) * 0.5
        out = ll.new_empty(b, c, h2 * 2, w2 * 2)
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11
        h, w = orig_hw
        if out.shape[2] != h or out.shape[3] != w:
            out = out[:, :, :h, :w]
        return out


class WDSG(nn.Module):
    """Wavelet-Decoupled Speckle-Resilient Skip Gate (Novelty #1).

    Domain motivation (SAR oil spill physics):
    - Multiplicative coherent speckle concentrates heavily in diagonal high-frequency (HH)
      wavelet sub-bands, whereas true oil-slick bodies dominate LL and thin elongated slick
      filaments/edges dominate directional LH/HL sub-bands.
    - Applies learnable per-channel BayesShrink-inspired soft-thresholding on HH to
      suppress SAR speckle inside the skip connection.
    - Uses decoder semantic context to produce spatial gates for LL (slick vs look-alike)
      and LH/HL (true spill boundaries vs clutter), with a residual identity path so
      gradients flow effortlessly.
    """

    def __init__(self, x_ch: int, g_ch: int, init_thresh_logit: float = -3.0):
        super().__init__()
        self.dwt = HaarDWT2d()
        self.idwt = HaarIDWT2d()

        # Learnable per-channel soft-shrinkage threshold for HH speckle sub-band
        self.hh_tau_raw = nn.Parameter(torch.full((1, x_ch, 1, 1), init_thresh_logit))
        # Learnable attenuation weight for denoised HH residual
        self.hh_scale = nn.Parameter(torch.full((1, x_ch, 1, 1), 0.5))

        mid = max(16, x_ch // 2)
        self.g_proj = nn.Sequential(
            nn.Conv2d(g_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
        )
        # Gate for low-frequency LL body features
        self.ll_gate = nn.Sequential(
            nn.Conv2d(x_ch + mid, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 1, 1, bias=False),
            nn.Sigmoid(),
        )
        # Directional gate for LH/HL boundary & filament features
        self.hf_gate = nn.Sequential(
            nn.Conv2d(x_ch * 2 + mid, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 2, 1, bias=False),
            nn.Sigmoid(),
        )
        # Lightweight directional refinement on reconstructed skip feature
        self.ca = CoordinateAttention(x_ch, reduction=4)
        self.last_stats: Optional[Dict[str, float]] = None
        self.last_ll_mask: Optional[torch.Tensor] = None
        self.last_hf_mask: Optional[torch.Tensor] = None

    def _soft_shrink(self, h: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.hh_tau_raw)
        return torch.sign(h) * F.relu(torch.abs(h) - tau)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh, orig_hw = self.dwt(x)
        g_ds = F.interpolate(self.g_proj(g), size=ll.shape[2:], mode="bilinear", align_corners=False)

        # 1) Low-frequency slick-body gating (suppresses low-wind / open-water look-alikes)
        m_ll = self.ll_gate(torch.cat([ll, g_ds], dim=1))
        ll_f = ll * m_ll

        # 2) Directional LH/HL edge & filament gating
        m_hf = self.hf_gate(torch.cat([lh, hl, g_ds], dim=1))
        m_lh, m_hl = m_hf[:, 0:1], m_hf[:, 1:2]
        lh_f = lh * m_lh
        hl_f = hl * m_hl

        # 3) Diagonal HH speckle soft-shrinkage
        hh_f = self._soft_shrink(hh) * torch.sigmoid(self.hh_scale)

        out = self.idwt(ll_f, lh_f, hl_f, hh_f, orig_hw)
        out = self.ca(out)

        if not self.training:
            self.last_ll_mask = m_ll.detach()
            self.last_hf_mask = m_hf.detach()
            tau_mean = float(F.softplus(self.hh_tau_raw).mean().item())
            self.last_stats = {
                "hh_tau_mean": tau_mean,
                "ll_gate_mean": float(m_ll.mean().item()),
                "lh_gate_mean": float(m_lh.mean().item()),
                "hl_gate_mean": float(m_hl.mean().item()),
            }
        return out


# ---------------------------------------------------------------------------
# Bottlenecks: Original Dblock, Lite Dblock, Static HCB, Dynamic HCB-Lite
# ---------------------------------------------------------------------------

class Dblock(nn.Module):
    """Original CBDNet dilated bottleneck (kept for fair baseline reproduction)."""

    def __init__(self, channel: int):
        super().__init__()
        self.dilate1 = nn.Conv2d(channel, channel, kernel_size=3, dilation=1, padding=1)
        self.dilate2 = nn.Conv2d(channel, channel, kernel_size=3, dilation=2, padding=2)
        self.dilate3 = nn.Conv2d(channel, channel, kernel_size=3, dilation=4, padding=4)
        self.dilate4 = nn.Conv2d(channel, channel, kernel_size=3, dilation=8, padding=8)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = F.relu(self.dilate1(x), inplace=True)
        d2 = F.relu(self.dilate2(d1), inplace=True)
        d3 = F.relu(self.dilate3(d2), inplace=True)
        d4 = F.relu(self.dilate4(d3), inplace=True)
        return x + d1 + d2 + d3 + d4


class DblockLite(nn.Module):
    """Depthwise-separable multi-dilation residual bottleneck (CPU-friendly)."""

    def __init__(self, channels: int, dilations: Tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList(
            [DSConv(channels, channels, kernel_size=3, dilation=d) for d in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        h = x
        for branch in self.branches:
            h = branch(h)
            out = out + h
        return out


class ASPPLite(nn.Module):
    """Lightweight depthwise-separable ASPP tuned for 8x8 / 16x16 SAR bottlenecks."""

    def __init__(self, channels: int, dilations: Tuple[int, ...] = (1, 2, 4, 6)):
        super().__init__()
        branch_ch = max(32, channels // 4)
        self.b0 = ConvBNAct(channels, branch_ch, kernel_size=1)
        self.branches = nn.ModuleList(
            [DSConv(channels, branch_ch, kernel_size=3, dilation=d) for d in dilations]
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch_ch, 1, bias=False),
            nn.GroupNorm(min(8, branch_ch), branch_ch),
            nn.SiLU(inplace=True),
        )
        total_ch = branch_ch * (len(dilations) + 2)
        self.proj = ConvBNAct(total_ch, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [self.b0(x)] + [b(x) for b in self.branches]
        gp = F.interpolate(self.pool(x), size=x.shape[2:], mode="bilinear", align_corners=False)
        feats.append(gp)
        return self.proj(torch.cat(feats, dim=1))


class HCB(nn.Module):
    """Hybrid Context Bottleneck: Dblock + parallel ASPP fused with learnable weight alpha.

    Supports both:
    - mode='static': single scalar alpha (recreates user's V5 contribution directly)
    - mode='dynamic': scene- & channel-adaptive gate alpha(x) (Novelty #2 upgrade)
    """

    def __init__(
        self,
        channels: int,
        lite: bool = True,
        mode: str = "dynamic",
        init_alpha: float = 0.5,
    ):
        super().__init__()
        if mode not in ("static", "dynamic"):
            raise ValueError(f"HCB mode must be 'static' or 'dynamic', got {mode}")
        self.mode = mode
        self.local_path = DblockLite(channels) if lite else Dblock(channels)
        self.global_path = ASPPLite(channels, dilations=(1, 2, 4) if lite else (1, 2, 4, 6))

        if mode == "static":
            init_alpha = min(max(init_alpha, 1e-3), 1.0 - 1e-3)
            init_logit = math.log(init_alpha / (1.0 - init_alpha))
            self.alpha_raw = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.gate = None
        else:
            hidden = max(16, channels // 4)
            self.alpha_raw = None
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            )
            # Start balanced (sigmoid(0) = 0.5)
            nn.init.zeros_(self.gate[-1].bias)

        self.refine = ConvBNAct(channels, channels, kernel_size=1) if lite else nn.Identity()
        self.last_alpha: Optional[float] = None
        self._alpha_sum = 0.0
        self._alpha_count = 0

    def reset_stats(self):
        self._alpha_sum = 0.0
        self._alpha_count = 0

    def get_fusion_info(self) -> Dict[str, float]:
        if self.mode == "static":
            a = float(torch.sigmoid(self.alpha_raw).item())
            return {
                "mode": "static",
                "raw_alpha_logit": float(self.alpha_raw.item()),
                "effective_alpha": a,
                "local_pct": a * 100.0,
                "global_pct": (1.0 - a) * 100.0,
            }
        mean_a = self._alpha_sum / self._alpha_count if self._alpha_count > 0 else (self.last_alpha or 0.5)
        return {
            "mode": "dynamic",
            "effective_alpha": float(mean_a),
            "local_pct": float(mean_a * 100.0),
            "global_pct": float((1.0 - mean_a) * 100.0),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_local = self.local_path(x)
        f_global = self.global_path(x)
        if self.mode == "static":
            alpha = torch.sigmoid(self.alpha_raw)
            self.last_alpha = float(alpha.detach().item())
            fused = alpha * f_local + (1.0 - alpha) * f_global
        else:
            alpha = torch.sigmoid(self.gate(torch.cat([f_local, f_global], dim=1)))
            a_val = float(alpha.detach().mean().item())
            self.last_alpha = a_val
            if not self.training:
                self._alpha_sum += a_val
                self._alpha_count += 1
            fused = alpha * f_local + (1.0 - alpha) * f_global
        return self.refine(fused)


# ---------------------------------------------------------------------------
# Lightweight Transformer Bridge (LTB-Lite)
# ---------------------------------------------------------------------------

class LTB(nn.Module):
    """Lightweight Pre-LN Transformer Bridge operating at the deep 8x8 bottleneck.

    Includes learnable 2D-interpolated positional embeddings so variable input sizes
    work seamlessly without shape crashes.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        base_grid: int = 8,
    ):
        super().__init__()
        self.channels = channels
        self.base_grid = base_grid
        self.pos_embed = nn.Parameter(torch.zeros(1, channels, base_grid, base_grid))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )
        self.last_attn: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pos = self.pos_embed
        if pos.shape[2:] != (h, w):
            pos = F.interpolate(pos, size=(h, w), mode="bilinear", align_corners=False)
        tokens = (x + pos).flatten(2).transpose(1, 2)  # (B, H*W, C)

        qkv_in = self.norm1(tokens)
        attn_out, attn_weights = self.attn(
            qkv_in, qkv_in, qkv_in, need_weights=not self.training, average_attn_weights=True
        )
        if not self.training and attn_weights is not None:
            self.last_attn = attn_weights.detach()
        tokens = tokens + attn_out
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, h, w)


# ---------------------------------------------------------------------------
# Novelty #3: Drop-at-Inference Auxiliary Contour Head
# ---------------------------------------------------------------------------

class AuxEdgeHead(nn.Module):
    """Lightweight auxiliary edge-prediction branch supervised by GT contours.

    Used ONLY during training to sharpen thin oil-slick boundaries; dropped completely
    at inference time (zero test-time latency or parameter overhead).
    """

    def __init__(self, c1: int, c2: int, mid: int = 32):
        super().__init__()
        self.p1 = ConvBNAct(c1, mid, kernel_size=1)
        self.p2 = ConvBNAct(c2, mid, kernel_size=1)
        self.head = nn.Sequential(
            DSConv(mid * 2, mid, kernel_size=3),
            nn.Conv2d(mid, 1, kernel_size=1),
        )

    def forward(self, e1: torch.Tensor, e2: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        f1 = self.p1(e1)
        f2 = F.interpolate(self.p2(e2), size=f1.shape[2:], mode="bilinear", align_corners=False)
        edge = self.head(torch.cat([f1, f2], dim=1))
        return F.interpolate(edge, size=out_size, mode="bilinear", align_corners=False)
