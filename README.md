# AIGC Image Detection Framework

A modular, configuration-driven PyTorch framework for AIGC (AI-Generated Content) image detection.

## Features
- **Configurable Backbones**: Built-in support for `timm` models (CLIP ViT-Large, DINOv2 ViT-Large, etc.) and custom networks via Registry Pattern.
- **LoRA Fine-Tuning**: Lightweight, dependency-free LoRA injection for linear/attention layers (`qkv`, `proj`, etc.) with configurable rank, alpha, and dropout.
- **Configurable Spatial Processing**: `Resize` is optional — supports `RandomCrop`, `CenterCrop` (with `pad_if_needed`), `RandomResizedCrop`, `Resize`, or `None` to avoid interpolation bias.
- **AIGC Adversarial Augmentations**: Independent, configurable perturbations including JPEG/WebP compression, Gaussian/Median/Motion blur, Gaussian/Salt-Pepper noise, sharpening, and down-up scaling.
- **Training & Evaluation**: Single-GPU & Multi-GPU DDP (`torchrun`), step-based iteration, AMP, reproducible seeding, Top-K checkpointing, CSV prediction export (`score,label,path`), and pre-classification feature `.npz` export.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset TXT
Each line in `train.txt` / `val.txt` / `test.txt`:
```text
real/0001.jpg 0
fake/0001.png 1
```
(`0` = real, `1` = fake. Supports both relative paths with `prefix` and absolute paths.)

### 3. Train
Single GPU:
```bash
python train.py --config configs/clip_vit_l_lora.yaml
```
Multi-GPU (e.g., 4 GPUs on a single node):
```bash
torchrun --nproc_per_node=4 train.py --config configs/clip_vit_l_lora.yaml
```

### 4. Test & Export Features
```bash
python test.py --config configs/clip_vit_l_lora.yaml --export_features
```
