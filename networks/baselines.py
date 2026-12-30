"""
Standard comparison baselines (U-Net, D-LinkNet, DeepLabv3) for apples-to-apples
benchmarking alongside Table III of Zhu et al. (IEEE TGRS 2021).

All models output raw logits of shape (B, num_classes, H, W).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .CBDNet import DecoderBlock, _load_resnet34
from .modules import Dblock


# ---------------------------------------------------------------------------
# U-Net (standard 4-level U-Net, configurable base_channels)
# ---------------------------------------------------------------------------

class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, num_classes: int = 1, num_channels: int = 3, base_channels: int = 32):
        super().__init__()
        c = [base_channels * (2 ** i) for i in range(5)]  # e.g. [32, 64, 128, 256, 512]
        self.enc1 = _DoubleConv(num_channels, c[0])
        self.enc2 = _DoubleConv(c[0], c[1])
        self.enc3 = _DoubleConv(c[1], c[2])
        self.enc4 = _DoubleConv(c[2], c[3])
        self.bot = _DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec4 = _DoubleConv(c[4], c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = _DoubleConv(c[3], c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = _DoubleConv(c[2], c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = _DoubleConv(c[1], c[0])
        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bot(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------------------
# D-LinkNet34
# ---------------------------------------------------------------------------

class DLinkNet34(nn.Module):
    def __init__(self, num_classes: int = 1, num_channels: int = 3, pretrained: bool = False):
        super().__init__()
        filters = [64, 128, 256, 512]
        resnet = _load_resnet34(pretrained=pretrained)
        self.firstconv = (
            nn.Conv2d(num_channels, 64, 7, stride=2, padding=3, bias=False)
            if num_channels != 3
            else resnet.conv1
        )
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.dblock = Dblock(filters[3])
        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])
        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        out_size = x.shape[2:]
        x = self.firstmaxpool(self.firstrelu(self.firstbn(self.firstconv(x))))
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.dblock(self.encoder4(e3))
        d4 = self.decoder4(e4) + e3
        d3 = self.decoder3(d4) + e2
        d2 = self.decoder2(d3) + e1
        d1 = self.decoder1(d2)
        out = F.relu(self.finaldeconv1(d1), inplace=True)
        out = F.relu(self.finalconv2(out), inplace=True)
        logits = self.finalconv3(out)
        if logits.shape[2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits


# ---------------------------------------------------------------------------
# DeepLabv3-ResNet34 (lightweight ASPP head, torchvision-independent)
# ---------------------------------------------------------------------------

class _ASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 128, dilations=(1, 6, 12, 18)):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True))
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(True),
                )
                for d in dilations[1:]
            ]
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.ReLU(True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * (len(dilations) + 1), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        feats = [self.b0(x)] + [b(x) for b in self.branches]
        gp = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        feats.append(gp)
        return self.proj(torch.cat(feats, dim=1))


class DeepLabV3ResNet34(nn.Module):
    def __init__(self, num_classes: int = 1, num_channels: int = 3, pretrained: bool = False):
        super().__init__()
        resnet = _load_resnet34(pretrained=pretrained)
        self.conv1 = (
            nn.Conv2d(num_channels, 64, 7, stride=2, padding=3, bias=False)
            if num_channels != 3
            else resnet.conv1
        )
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.aspp = _ASPP(512, 128)
        self.head = nn.Conv2d(128, num_classes, 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        out_size = x.shape[2:]
        h = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        logits = self.head(self.aspp(h))
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
