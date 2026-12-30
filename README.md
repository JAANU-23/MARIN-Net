# SpecWave-CBDNet — Lightweight Sensor-Invariant SAR Oil Spill Segmentation

A complete, clean, CPU-friendly rebuild and journal-grade extension of **CBDNet**
(*Zhu et al., IEEE Transactions on Geoscience and Remote Sensing, 2021*).

> **Scientific Integrity Notice:** All accuracy/IoU/F1 tables for our proposed models remain
> strictly empty (`TBD`) until executed on the real **Deep-SAR Oil Spill (SOS)** PALSAR and
> Sentinel-1 datasets. Only exact hardware complexity measurements (Params, MACs/GFLOPs,
> CPU latency) and pipeline smoke-test checks are run without the real dataset.

---

## 1. Key Fixes vs. Original CBDNet Repo

| Issue in Original Repo | Fix in This Rebuild |
|---|---|
| `F.sigmoid(out)` inside `CBDNet.forward()` (caused double-sigmoid bugs) | All models strictly output **raw logits**; losses use `BCEWithLogitsLoss` |
| `train.py` used `shuffle=False` and early-stopped on **train loss** | Proper shuffling, deterministic Train/Val split, early stopping on **Val mIoU** |
| Hardcoded `.cuda()` & `DataParallel` (`batchsize = 0` on CPU!) | Native CPU & CUDA support via `--device auto/cpu/cuda` |
| `np.math` removed in NumPy 2.x, `print(mylog, ...)` Py2 syntax bug | Clean Python 3.11+ & modern NumPy/PyTorch compatibility |
| `smooth=0.0` in Dice loss (NaN on empty ocean patches) | `smooth=1e-5` and empty-boundary masking in Boundary-F1 loss |
| `boundary_bce_loss2.py` multiplied `c * (a + b)` & typo `divce` | Fixed additive differentiable Boundary-F1 loss + Lovász-Hinge |
| Pointless RGB hue-shift aug on grayscale SAR images | Physically motivated SAR aug: multiplicative speckle, gamma/contrast, FFT amplitude jitter |
| Hardcoded threshold `>4/8` in `test.py` | Validation-set threshold tuning (`--tune_threshold`), 8-view D4 TTA & morphological post-processing |

---

## 2. Proposed Novelty: **SpecWave-CBDNet**

1. **Lite-CBDNet Backbone** — Depthwise-separable inverted-residual encoder (`[32, 64, 128, 256]`) + slim bilinear/DSConv decoder (**>10× fewer params** than original 31–34M CBDNet, built for smooth CPU training & onboard deployment).
2. **Haar Wavelet-Decoupled Speckle-Resilient Skip Gate (`WDSG`)** *(Novelty #1)* — Parameter-free orthonormal 2D Haar DWT splits encoder skips into `LL` (slick body), `LH/HL` (directional filaments/edges), and `HH` (multiplicative speckle). Learnable per-channel soft-shrinkage denoises `HH`, while decoder-guided gates filter `LL` and `LH/HL`, refined by Coordinate Attention and reconstructed via exact IDWT.
3. **Adaptive Spectral-Context Bottleneck (`DynamicHCB` + `LTB-Lite`)** *(Novelty #2)* — Upgrades the static-`α` Hybrid Context Bottleneck (`HCB`) into a **scene- & channel-adaptive fusion** `α(x)` between depthwise-separable dilated convs and ASPP-Lite, followed by a lightweight Pre-LN Transformer bridge over the `8×8` bottleneck with 2D learnable positional embeddings.
4. **Drop-at-Inference Auxiliary Contour Head + Early `IBN2d`** *(Novelty #3)* — Auxiliary edge supervision attached to Stage 1+2 features during training only (**0 test-time parameters/FLOPs**), paired with early **Instance-Batch Normalization (`IBN2d`)** to reduce L-band (PALSAR) ↔ C-band (Sentinel-1) cross-sensor backscatter shift.

---

## 3. Dataset Setup (Deep-SAR Oil Spill — SOS)

Place the extracted PALSAR (Gulf of Mexico) and Sentinel-1 (Persian Gulf) datasets as:

```text
datasets/
├── train/
│   ├── palsar/      # *_sat.jpg and *_mask.png (flat OR sat/ + gt/)
│   └── sentinel/    # *_sat.jpg and *_mask.png
└── test/
    ├── palsar/
    │   ├── sat/     # *_sat.jpg
    │   └── gt/      # *_mask.png
    └── sentinel/
        ├── sat/
        └── gt/
```

`train.py` and `run_ablation.py` auto-detect mask foreground polarity (`0` vs `255`), and you can explicitly override it via `--oil_pixel_value 0` or `--oil_pixel_value 255`.

---

## 4. Quick Commands

```powershell
# 1. Activate environment (short path avoids Windows 260-char path limit)
C:\Users\Ananya\.venvs\cbdnet\Scripts\Activate.ps1

# 2. Verify architectures, Haar DWT exactness, & REAL CPU params/FLOPs/latency
python smoke_test.py

# 3. Train proposed SpecWave-CBDNet on PALSAR
python train.py --exp B7_SpecWave_CBDNet_Full --data_dir datasets/train/palsar --tag palsar --epochs 60 --batch_size 8

# 4. Evaluate in-domain (PALSAR -> PALSAR)
python test.py --exp B7_SpecWave_CBDNet_Full `
  --ckpt outputs/B7_SpecWave_CBDNet_Full_palsar/best_model.pt `
  --test_dir datasets/test/palsar --val_dir datasets/train/palsar `
  --tta --postproc --tune_threshold --save_preds

# 5. Zero-shot cross-sensor evaluation (PALSAR -> Sentinel-1)
python test.py --exp B7_SpecWave_CBDNet_Full `
  --ckpt outputs/B7_SpecWave_CBDNet_Full_palsar/best_model.pt `
  --test_dir datasets/test/sentinel --val_dir datasets/train/palsar `
  --tta --postproc --tune_threshold

# 6. Full reproducible ablation study (exports CSV + Markdown + IEEE LaTeX!)
python run_ablation.py --train_dir datasets/train/palsar `
  --test_dir datasets/test/palsar --cross_test_dir datasets/test/sentinel `
  --tag palsar --epochs 60 --batch_size 8 --seed 42

# 7. Generate publication figures (curves, error maps, failure cases, WDSG heatmaps)
python visualize.py --history outputs/B7_SpecWave_CBDNet_Full_palsar/history.json `
  --out_png figures/palsar_curves.png `
  --exp B7_SpecWave_CBDNet_Full `
  --ckpt outputs/B7_SpecWave_CBDNet_Full_palsar/best_model.pt `
  --test_dir datasets/test/palsar --out_dir figures
```

---

## 5. Published Reference Baselines (Zhu et al., IEEE TGRS 2021 — Table III)

Reported in the original CBDNet paper (cited for context; re-run `C_UNet`, `C_DLinkNet34`, `C_DeepLabV3_R34`, and `A0_Orig_CBDNet_DiceBCE_Adam` on the exact same split for strict apples-to-apples comparison):

| Model | mIoU (PALSAR) | mIoU (Sentinel-1) | F1 (PALSAR) | F1 (Sentinel-1) | Recall (PALSAR) | Recall (Sentinel-1) | Precision (PALSAR) | Precision (Sentinel-1) |
|---|---|---|---|---|---|---|---|---|
| U-Net | 81.63 | 81.46 | 82.20 | 86.10 | 77.84 | 81.22 | 83.08 | 85.61 |
| D-LinkNet | 81.58 | 82.32 | 84.57 | 87.08 | 85.48 | 85.22 | 83.69 | 85.22 |
| DeepLabv3 | 81.79 | 82.94 | 84.26 | 87.70 | 84.31 | 84.76 | 83.02 | 88.08 |
| CBDNet (Zhu et al., 2021) | 83.31 | 83.42 | 84.84 | 87.87 | 86.75 | 87.32 | 84.20 | 91.20 |
| **SpecWave-CBDNet (Ours)** | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 6. Progressive Ablation Ladder (`configs/experiments.py`)

- `A0_Orig_CBDNet_DiceBCE_Adam` — Original CBDNet (bugs fixed to logits)
- `A1_Orig_CBDNet_V5_HCB` — Original CBDNet + static HCB (recreates prior V5)
- `A2_Orig_CBDNet_V6_HCB_LTB_AG` — Original CBDNet + static HCB + LTB + AttentionGate (recreates prior V6)
- `B1_LiteCBD_DiceBCE_Adam` — Lightweight DS-InvRes encoder + slim decoder
- `B2_LiteCBD_HybridLoss_AdamW_Cosine` — + Focal-BCE + Dice + Lovász-Hinge + Boundary-F1, AdamW, Cosine+Warmup
- `B3_LiteCBD_SARAug` — + SAR multiplicative speckle & gamma/contrast jitter
- `B4a_LiteCBD_HCB_Static` — + Static HCB-Lite (single scalar `α`)
- `B4b_LiteCBD_HCB_Dynamic` — + Dynamic HCB-Lite (per-channel adaptive `α(x)`)
- `B5_LiteCBD_DynHCB_LTB` — + Lightweight Pre-LN Transformer Bridge (`8×8`)
- `B6_LiteCBD_DynHCB_LTB_WDSG` — + Haar Wavelet-Decoupled Speckle-Resilient Skip Gate (`WDSG`) + CA
- `B7_SpecWave_CBDNet_Full` — + Drop-at-inference Aux Edge Head + Early `IBN2d` + TTA + Morph + Val Threshold Tuning
- `B8_SpecWave_CBDNet_CrossSensor` — + FFT Amplitude Jitter + Instance Norm (cross-sensor variant)
