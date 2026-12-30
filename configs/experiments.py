"""
Controlled progressive ablation & baseline experiment registry.

Track A (Legacy CBDNet recreation, bugs fixed to raw logits + val early stopping):
  A0  Original CBDNet (Dblock + scSE), Dice+BCE, Adam
  A1  Original CBDNet + Static HCB (V5), Focal+Dice, AdamW + Cosine
  A2  Original CBDNet + Static HCB + LTB + AttentionGate (V6), Enhanced Loss, AdamW + Cosine

Track B (Proposed Lightweight SpecWave-CBDNet — incremental ablation ladder!):
  B1  Lite-CBDNet baseline (DS-InvRes encoder + DblockLite + Add skips), Dice+BCE, Adam
  B2  + Hybrid Logits Loss (Focal + Dice + Lovasz + Boundary), AdamW + Cosine + Warmup
  B3  + SAR-Specific Augmentations (Speckle + Gamma/Contrast jitter)
  B4a + Static HCB-Lite (recreates learnable alpha in lightweight regime)
  B4b + Dynamic HCB-Lite (scene- & channel-adaptive alpha(x) — Novelty #2a)
  B5  + LTB-Lite (Lightweight Transformer Bridge at 8x8 — Novelty #2b)
  B6  + WDSG (Haar Wavelet-Decoupled Speckle-Resilient Skip Gate — Novelty #1)
  B7  + Drop-at-Inference Aux Edge Head + Early IBN (Cross-Sensor — Novelty #3)
  B8  Full SpecWave-CBDNet + FFT Amplitude Aug (optional cross-sensor generalization push)

Track C (Standard baselines for apples-to-apples Table III reproduction):
  C_UNet         Standard U-Net
  C_DLinkNet34   D-LinkNet34
  C_DeepLabV3    DeepLabv3-ResNet34
"""

from typing import Dict

EXPERIMENTS: Dict[str, dict] = {
    # ---------------- Track A: Original CBDNet Family ----------------
    "A0_Orig_CBDNet_DiceBCE_Adam": {
        "arch": "cbdnet",
        "model_kwargs": {"bottleneck": "dblock", "use_ltb": False, "skip_mode": "add", "pretrained": True},
        "loss": "dice_bce",
        "optimizer": "adam",
        "scheduler": "none",
        "aug_mode": "basic",
        "norm_mode": "cbdnet",
        "lr": 2e-4,
        "postproc": False,
        "tta": False,
    },
    "A1_Orig_CBDNet_V5_HCB": {
        "arch": "cbdnet",
        "model_kwargs": {"bottleneck": "hcb_static", "use_ltb": False, "skip_mode": "add", "pretrained": True},
        "loss": "focal_dice",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "basic",
        "norm_mode": "cbdnet",
        "lr": 2e-4,
        "postproc": True,
        "tta": False,
    },
    "A2_Orig_CBDNet_V6_HCB_LTB_AG": {
        "arch": "cbdnet",
        "model_kwargs": {"bottleneck": "hcb_static", "use_ltb": True, "skip_mode": "att_gate", "pretrained": True},
        "loss": "enhanced",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "basic",
        "norm_mode": "cbdnet",
        "lr": 2e-4,
        "postproc": True,
        "tta": False,
    },

    # ---------------- Track B: Lightweight SpecWave-CBDNet Ablation ----------------
    "B1_LiteCBD_DiceBCE_Adam": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "dblock_lite",
            "use_ltb": False,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "dice_bce",
        "optimizer": "adam",
        "scheduler": "none",
        "aug_mode": "basic",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B2_LiteCBD_HybridLoss_AdamW_Cosine": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "dblock_lite",
            "use_ltb": False,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "basic",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B3_LiteCBD_SARAug": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "dblock_lite",
            "use_ltb": False,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B4a_LiteCBD_HCB_Static": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "hcb_static",
            "use_ltb": False,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B4b_LiteCBD_HCB_Dynamic": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "hcb_dynamic",
            "use_ltb": False,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B5_LiteCBD_DynHCB_LTB": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": False,
            "bottleneck": "hcb_dynamic",
            "use_ltb": True,
            "skip_mode": "add",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B6_LiteCBD_DynHCB_LTB_WDSG": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": False,
            "use_ca": True,
            "bottleneck": "hcb_dynamic",
            "use_ltb": True,
            "skip_mode": "wdsg",
            "use_aux_edge": False,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": False,
        "tta": False,
    },
    "B7_SpecWave_CBDNet_Full": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": True,
            "use_ca": True,
            "bottleneck": "hcb_dynamic",
            "use_ltb": True,
            "skip_mode": "wdsg",
            "use_aux_edge": True,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 1e-3,
        "postproc": True,
        "tta": True,
    },
    "B8_SpecWave_CBDNet_CrossSensor": {
        "arch": "specwave_cbdnet",
        "model_kwargs": {
            "base_channels": 32,
            "use_ibn": True,
            "use_ca": True,
            "bottleneck": "hcb_dynamic",
            "use_ltb": True,
            "skip_mode": "wdsg",
            "use_aux_edge": True,
        },
        "loss": "hybrid",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar_fft",
        "norm_mode": "instance",
        "lr": 1e-3,
        "postproc": True,
        "tta": True,
    },

    # ---------------- Track C: External Baselines ----------------
    "C_UNet": {
        "arch": "unet",
        "model_kwargs": {"base_channels": 32},
        "loss": "dice_bce",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 5e-4,
        "postproc": False,
        "tta": False,
    },
    "C_DLinkNet34": {
        "arch": "dlinknet34",
        "model_kwargs": {"pretrained": True},
        "loss": "dice_bce",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 2e-4,
        "postproc": False,
        "tta": False,
    },
    "C_DeepLabV3_R34": {
        "arch": "deeplabv3_r34",
        "model_kwargs": {"pretrained": True},
        "loss": "dice_bce",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "aug_mode": "sar",
        "norm_mode": "cbdnet",
        "lr": 2e-4,
        "postproc": False,
        "tta": False,
    },
}

DEFAULT_ABLATION_ORDER = [
    "A0_Orig_CBDNet_DiceBCE_Adam",
    "B1_LiteCBD_DiceBCE_Adam",
    "B2_LiteCBD_HybridLoss_AdamW_Cosine",
    "B3_LiteCBD_SARAug",
    "B4a_LiteCBD_HCB_Static",
    "B4b_LiteCBD_HCB_Dynamic",
    "B5_LiteCBD_DynHCB_LTB",
    "B6_LiteCBD_DynHCB_LTB_WDSG",
    "B7_SpecWave_CBDNet_Full",
    "B8_SpecWave_CBDNet_CrossSensor",
]
