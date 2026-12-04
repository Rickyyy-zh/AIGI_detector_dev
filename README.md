# AIGC Image Detection Framework (v2)

A modular, configuration-driven PyTorch framework for AIGC (AI-Generated Content) image detection, supporting both **standard single-image training** and **paired real/reconstructed-fake training**.

## Features
- **Configurable Backbones + LoRA**: Built-in support for `timm` models (CLIP ViT-Large, DINOv2 ViT-Large, etc.) and custom networks via Registry Pattern, with lightweight zero-dependency LoRA injection (`qkv`, `proj`, etc.) and **local pretrained weight loading** (`.safetensors`, `.pth`, `.pt`, `.bin`, `.ckpt`, or local model directories).
- **Paired Training Architecture (`PairedAIGCDetector` + `PairedAIGCDataset`)**:
  - Reads paired JSON annotations (`1 real -> N fakes` or `1 real -> 1 fake`).
  - Supports `pair_mode: "flatten"` (expand every `(real, fake)` pair so all generators are covered) or `"sample_one"` (sample 1 fake per real per epoch to balance scene exposure).
  - Applies **100% synchronized augmentations** to every `(real, fake)` pair via Albumentations `additional_targets`.
  - Combines **BCE Loss + Pairwise Margin Ranking Loss + Feature Cosine Repulsion Loss** to suppress semantic shortcuts and focus strictly on reconstruction/generation artifacts.
- **Fast In-Memory Albumentations Pipeline**:
  - Online JPEG/WebP compression via OpenCV (`albumentations.ImageCompression`, zero disk I/O).
  - Multi-round random resize (`MultiRoundResize`) with random scales and interpolation kernels.
  - Lossless geometric transforms (`HorizontalFlip`, `VerticalFlip`, `RandomRotate90`) and optional `Resize` / `RandomCrop` / `CenterCrop` / `None`.
- **Training & Evaluation**: Single-GPU & Multi-GPU DDP (`torchrun`), step-based iteration, AMP, reproducible seeding, optional **TensorBoard** logging (no wandb), Top-K checkpointing, CSV prediction export (`score,label,path`), and pre-classification feature `.npz` export.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Paired Training (Recommended for Reconstructed Data)
Single GPU:
```bash
python train.py --config configs/clip_vit_l_paired_lora.yaml
```
Multi-GPU (4 GPUs):
```bash
torchrun --nproc_per_node=4 train.py --config configs/clip_vit_l_paired_lora.yaml
```

### 3. Standard Single-Image Training
```bash
python train.py --config configs/clip_vit_l_lora.yaml
```

### 4. Test & Export Features
```bash
python test.py --config configs/clip_vit_l_paired_lora.yaml --export_features
```

### 5. Local Pretrained Weights & TensorBoard
- **Local Pretrained Weights**: Set `model.backbone.pretrained_path` in the YAML config to a local weight file (`.safetensors` / `.pth` / `.bin`) or model directory to load weights completely offline.
- **TensorBoard**: Controlled via `train.tensorboard.enable` (defaults to `<output_dir>/tensorboard`):
```bash
tensorboard --logdir ./work_dirs/clip_vit_l_paired_lora/tensorboard
```
