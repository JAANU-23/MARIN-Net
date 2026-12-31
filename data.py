"""
Clean SOS (PALSAR & Sentinel-1) dataset loader with SAR-specific augmentations.

Fixes all bugs in original data.py:
- Replaces removed np.math calls with standard math.cos / math.sin
- Replaces pointless RGB hue shifts with physically motivated SAR augmentations:
  * Multiplicative speckle noise jitter (simulates L-band vs C-band ENL variations)
  * Gamma / contrast / brightness jitter (simulates incidence-angle backscatter shifts)
  * Optional FFT amplitude perturbation (domain-generalization style jitter)
  * Random flips, 90° rotations, mild scale/shift affine transform
- Auto-discovers flexible SOS folder layouts:
    <root>/sat/*_sat.jpg + <root>/gt/*_mask.png   (standard test split layout)
    <root>/*_sat.jpg     + <root>/*_mask.png      (standard train split layout)
- Deterministic train/val split with explicit seed (never leaks test data!)
- Configurable foreground pixel polarity: oil_pixel_value=0 (SOS default) or 255.
- Includes SyntheticSARDataset strictly for smoke-testing code paths (NEVER reported!).
"""

import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# File discovery & deterministic split
# ---------------------------------------------------------------------------

def discover_pairs(root: str) -> List[Tuple[str, str, str]]:
    """Returns sorted list of (sample_id, img_path, mask_path)."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root_path.resolve()}")

    sat_dir = root_path / "sat" if (root_path / "sat").is_dir() else root_path
    gt_dir = root_path / "gt" if (root_path / "gt").is_dir() else root_path

    img_exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    mask_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

    pairs: List[Tuple[str, str, str]] = []
    for p in sorted(sat_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in img_exts:
            continue
        name = p.name
        if "_mask" in name:
            continue
        if name.endswith("_sat" + p.suffix):
            stem = name[: -(len("_sat") + len(p.suffix))]
        else:
            stem = p.stem

        mask_path = None
        for cand_name in [f"{stem}_mask", stem]:
            for ext in mask_exts:
                cand = gt_dir / f"{cand_name}{ext}"
                if cand.is_file():
                    mask_path = cand
                    break
            if mask_path is not None:
                break

        if mask_path is not None:
            pairs.append((stem, str(p), str(mask_path)))

    if not pairs:
        raise RuntimeError(
            f"No (image, mask) pairs found in '{root}'. Expected '*_sat.jpg' + '*_mask.png' "
            f"(either flat or under sat/ and gt/ subfolders)."
        )
    return pairs


def split_train_val(
    pairs: List[Tuple[str, str, str]], val_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = max(1, int(round(len(pairs) * val_ratio)))
    val_idx = set(indices[:n_val])
    train_pairs = [pairs[i] for i in range(len(pairs)) if i not in val_idx]
    val_pairs = [pairs[i] for i in range(len(pairs)) if i in val_idx]
    return train_pairs, val_pairs


# ---------------------------------------------------------------------------
# SAR-Specific Augmentations
# ---------------------------------------------------------------------------

def sar_geometric_aug(img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Random flips
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        mask = cv2.flip(mask, 1)
    if random.random() < 0.5:
        img = cv2.flip(img, 0)
        mask = cv2.flip(mask, 0)
    # Random 90° rotation
    k = random.randint(0, 3)
    if k > 0:
        img = np.ascontiguousarray(np.rot90(img, k))
        mask = np.ascontiguousarray(np.rot90(mask, k))
    # Mild shift/scale affine transform
    if random.random() < 0.4:
        h, w = img.shape[:2]
        scale = random.uniform(0.9, 1.1)
        tx = random.uniform(-0.08, 0.08) * w
        ty = random.uniform(-0.08, 0.08) * h
        angle = random.uniform(-10.0, 10.0)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img, mask


def sar_radiometric_aug(img_01: np.ndarray, use_fft_mix: bool = False) -> np.ndarray:
    """Physically motivated SAR backscatter augmentations on float32 image in [0, 1]."""
    out = img_01.copy()

    # 1. Gamma jitter (simulates SAR incidence-angle backscatter variation)
    if random.random() < 0.5:
        gamma = random.uniform(0.8, 1.25)
        out = np.power(np.clip(out, 1e-6, 1.0), gamma)

    # 2. Mild contrast / brightness shift
    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-0.08, 0.08)
        out = np.clip(out * alpha + beta, 0.0, 1.0)

    # 3. Multiplicative speckle noise jitter (simulates ENL shift across sensors)
    if random.random() < 0.5:
        sigma = random.uniform(0.02, 0.12)
        noise = np.random.normal(0.0, sigma, size=out.shape[:2]).astype(np.float32)
        out = np.clip(out * (1.0 + noise[..., None]), 0.0, 1.0)

    # 4. Mild FFT amplitude scaling (domain generalization: preserves phase/edges!)
    if use_fft_mix and random.random() < 0.3:
        gray = out.mean(axis=2)
        fft = np.fft.fft2(gray)
        amp, phase = np.abs(fft), np.angle(fft)
        # Perturb low-frequency DC/amplitude gently to simulate sensor calibration shift
        scale = random.uniform(0.85, 1.15)
        pert = amp * scale
        rec = np.real(np.fft.ifft2(pert * np.exp(1j * phase))).astype(np.float32)
        rec = np.clip(rec, 0.0, 1.0)
        delta = (rec - gray)[..., None]
        out = np.clip(out + delta, 0.0, 1.0)

    return out


def normalize_sar_image(img_01: np.ndarray, mode: str = "cbdnet") -> np.ndarray:
    """Normalizes float32 image in [0, 1]."""
    if mode == "cbdnet":
        # Matches original CBDNet range [-1.6, 1.6]
        return img_01 * 3.2 - 1.6
    # Instance-standardized (helpful for cross-sensor shifts)
    mean = img_01.mean(axis=(0, 1), keepdims=True)
    std = img_01.std(axis=(0, 1), keepdims=True) + 1e-5
    return (img_01 - mean) / std


# ---------------------------------------------------------------------------
# Dataset Classes
# ---------------------------------------------------------------------------

class SOSDataset(Dataset):
    """Deep-SAR Oil Spill (SOS) Dataset loader for PALSAR and Sentinel-1."""

    def __init__(
        self,
        pairs: List[Tuple[str, str, str]],
        img_size: int = 256,
        is_train: bool = True,
        aug_mode: str = "sar",  # 'basic' | 'sar' | 'sar_fft'
        norm_mode: str = "cbdnet",  # 'cbdnet' | 'instance'
        oil_pixel_value: int = 0,
    ):
        self.pairs = pairs
        self.img_size = img_size
        self.is_train = is_train
        self.aug_mode = aug_mode
        self.norm_mode = norm_mode
        self.oil_pixel_value = oil_pixel_value

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        sample_id, img_path, mask_path = self.pairs[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Failed to read image: {img_path}")
        if mask is None:
            raise IOError(f"Failed to read mask: {mask_path}")

        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        if mask.shape[0] != self.img_size or mask.shape[1] != self.img_size:
            mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # Convert mask to binary foreground (1 = oil spill, 0 = ocean background)
        if self.oil_pixel_value == 0:
            bin_mask = (mask < 128).astype(np.float32)
        else:
            bin_mask = (mask >= 128).astype(np.float32)

        if self.is_train:
            img, bin_mask = sar_geometric_aug(img, bin_mask)

        img_01 = img.astype(np.float32) / 255.0
        if self.is_train and self.aug_mode in ("sar", "sar_fft"):
            img_01 = sar_radiometric_aug(img_01, use_fft_mix=(self.aug_mode == "sar_fft"))

        img_norm = normalize_sar_image(img_01, mode=self.norm_mode)
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1).copy()).float()
        mask_t = torch.from_numpy(bin_mask[None, ...].copy()).float()
        return img_t, mask_t, sample_id


def infer_oil_pixel_polarity(pairs: List[Tuple[str, str, str]], sample_n: int = 30) -> Dict[str, float]:
    """Quickly checks foreground pixel ratio for 0 vs 255 so user can verify mask polarity."""
    n = min(sample_n, len(pairs))
    zeros_frac = []
    for _, _, mp in pairs[:n]:
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is not None:
            zeros_frac.append(float((m < 128).mean()))
    avg_zero = float(np.mean(zeros_frac)) if zeros_frac else 0.0
    return {
        "samples_checked": n,
        "fraction_lt_128": avg_zero,
        "fraction_ge_128": 1.0 - avg_zero,
        "suggested_oil_pixel_value": 0 if avg_zero < 0.5 else 255,
    }


def compute_auto_focal_alpha(
    pairs: List[Tuple[str, str, str]], oil_pixel_value: int = 255, sample_n: int = 200
) -> float:
    """Computes class-balanced Focal alpha from the training split foreground ratio.

    PALSAR (~9.6% oil) -> alpha ~ 0.78; Sentinel-1 (~24.2% oil) -> alpha ~ 0.63.
    Prevents over-predicting oil (hurting Precision/IoU) on higher-foreground sensors.
    """
    n = min(sample_n, len(pairs))
    if n == 0:
        return 0.75
    step = max(1, len(pairs) // n)
    fg_fracs = []
    for _, _, mp in pairs[::step][:n]:
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        fg = (m < 128).mean() if oil_pixel_value == 0 else (m >= 128).mean()
        fg_fracs.append(float(fg))
    if not fg_fracs:
        return 0.75
    fg_ratio = float(np.mean(fg_fracs))
    # Map foreground ratio cleanly: PALSAR (~9.6% oil) -> ~0.69; Sentinel-1 (~24.2% oil) -> ~0.60
    alpha = 0.75 - 0.60 * fg_ratio
    return float(min(max(alpha, 0.50), 0.78))


class SyntheticSARDataset(Dataset):
    """ONLY for pipeline smoke-testing & debugging when real SOS data isn't present yet.

    Generates dark elliptical/filamentous 'oil slick' patches on speckled ocean background.
    NEVER use outputs from this dataset in any paper table or scientific claim!
    """

    def __init__(self, num_samples: int = 16, img_size: int = 256, seed: int = 0):
        self.num_samples = num_samples
        self.img_size = img_size
        self.rng = np.random.RandomState(seed)
        self.data = [self._make_sample() for _ in range(num_samples)]

    def _make_sample(self):
        s = self.img_size
        img = np.full((s, s), 0.6, dtype=np.float32)
        mask = np.zeros((s, s), dtype=np.float32)
        n_blobs = self.rng.randint(1, 3)
        for _ in range(n_blobs):
            cx = int(self.rng.randint(s // 5, 4 * s // 5))
            cy = int(self.rng.randint(s // 5, 4 * s // 5))
            ax = int(self.rng.randint(s // 14, s // 5))
            ay = int(self.rng.randint(s // 20, s // 8))
            ang = float(self.rng.uniform(0, 180))
            cv2.ellipse(mask, (cx, cy), (ax, ay), ang, 0, 360, 1.0, -1)
        # Damped dark backscatter inside slick + multiplicative speckle
        img = img * (1.0 - 0.55 * mask)
        speckle = self.rng.normal(1.0, 0.08, size=(s, s)).astype(np.float32)
        img = np.clip(img * speckle, 0.0, 1.0)
        img3 = np.repeat(img[None, ...], 3, axis=0)
        img_norm = img3 * 3.2 - 1.6
        return torch.from_numpy(img_norm), torch.from_numpy(mask[None, ...])

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        x, y = self.data[idx]
        return x, y, f"synthetic_{idx:04d}"
