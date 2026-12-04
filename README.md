# AIGC 图像检测框架 (v2)

基于 PyTorch 的模块化、配置驱动型 AIGC（AI 生成图像）检测框架，同时支持**标准单图训练**与**成对真假图（Real / Reconstructed-Fake）联合训练**。

---

## 核心特性

- **可配置主干网络 + LoRA + 本地权重加载**
  - 内置 `timm` 主干支持（CLIP ViT-Large、DINOv2 ViT-Large 等）及自定义 CNN 主干，通过 Registry 注册机制在 YAML 中自由切换。
  - 内置轻量级无额外依赖的 LoRA 注入（支持 `qkv`、`proj` 等模块）。
  - 支持从本地文件（`.safetensors` / `.pth` / `.pt` / `.bin` / `.ckpt`）或本地模型目录完全离线加载预训练权重。
- **成对训练架构（`PairedAIGCDetector` + `PairedAIGCDataset`）**
  - 兼容 `1 real -> N fakes` 与 `1 real -> 1 fake` 两种 JSON 标注格式，并支持**传入多个标注文件**。
  - 支持两种成对展开模式：
    - `pair_mode: "flatten"`：将 1 对 N 展开为 N 个 `(real, fake)` 样本对，每个 epoch 完整覆盖所有生成器。
    - `pair_mode: "sample_one"`：每张真实图每个 epoch 随机采样 1 张对应的假图，均衡不同真实场景的曝光。
  - 支持增强前成对尺寸对齐配置（`align_size_mode`）：
    - `"crop"`：对真假图同时中心裁剪至公共最小分辨率 `(min_H, min_W)`，无插值伪影。
    - `"resize"`：将假图缩放到与真图一致的 `(H, W)`。
    - `"random"`：训练时随机在 `crop` 与 `resize` 中二选一，验证/测试时固定采用 `crop` 保证可复现。
  - 通过 Albumentations `additional_targets` 保证成对图像共享**100% 一致的随机增强参数**。
  - 联合优化 **BCE 分类损失 + 成对排序间隔损失 (`rank_margin`) + 特征余弦排斥损失 (`feat_margin`)**，抑制语义捷径，聚焦生成/重建伪影。
- **纯内存 Albumentations 数据增强管线**
  - **在线内存压缩（`OnlineCompression`）**：基于 `albumentations.ImageCompression`（底层调用 OpenCV 内存编解码 JPEG/WebP），无磁盘写入开销。
  - **多轮随机缩放（`MultiRoundResize`）**：支持随机缩放轮数、缩放比例和插值核（`nearest`/`bilinear`/`bicubic`/`area`/`lanczos`）。
  - 支持无损几何增强（`HorizontalFlip`、`VerticalFlip`、`RandomRotate90`）、`Rotate`、`ColorJitter`、`RandomBlur`、`RandomNoise`、`RandomSharpen`，以及可配置的 `spatial_transform`（`RandomCrop` / `CenterCrop` / `Resize` / `RandomResizedCrop` / `None`）。
- **工程化训练与评估**
  - 支持单卡与多卡 DDP（`torchrun`）、按 Step 迭代并实时打印 **Epoch / Step 进度与 Epoch 总结日志**、学习率线性 **Warmup**（支持 `warmup_steps` 或 `warmup_ratio`）+ 余弦退火、混合精度（AMP）、随机种子复现、Top-K Checkpoint 管理。
  - 支持可选 **TensorBoard** 日志记录（不使用 wandb），以及测试阶段导出预测 CSV（`score,label,path`）与分类前特征 `.npz`。

---

## 目录结构

```text
AIGI_detector_dev/
├── configs/                        # YAML 训练/测试配置模板
│   ├── clip_vit_l_paired_lora.yaml # 成对训练（CLIP ViT-L + LoRA）
│   ├── clip_vit_l_lora.yaml        # 单图训练（CLIP ViT-L + LoRA）
│   └── dinov2_vit_l_crop.yaml      # 单图训练（DINOv2 ViT-L + RandomCrop）
├── data/                           # 数据集与增强代码
│   ├── augmentations.py
│   └── dataset.py
├── models/                         # 主干、分类头、LoRA、检测器
│   ├── backbones.py
│   ├── detector.py
│   ├── heads.py
│   └── lora.py
├── utils/                          # 注册表与通用工具
├── datasets/                       # [Git 忽略] 建议存放本地数据集与标注文件
├── pretrained_weights/             # [Git 忽略] 建议存放本地预训练权重
├── work_dirs/                      # [Git 忽略] 训练输出、权重与 TensorBoard 日志
├── train.py                        # 训练入口
├── test.py                         # 测试与特征导出入口
└── requirements.txt
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 数据准备与多标注文件配置

建议将数据集与标注文件存放在 `./datasets/` 目录下（已加入 `.gitignore`）。

#### 单图数据集（`TxtAIGCDataset`）
每行格式为 `图像路径 标签`（`0` 为真实图，`1` 为假图）：
```text
real_image_data/0001.png 0
result_flux/0001.png 1
```
YAML 支持单个标注文件或多个标注文件列表（`prefix` 可填统一字符串，或与标注文件列表等长的列表）：
```yaml
train_dataset:
  type: "TxtAIGCDataset"
  txt_path:
    - "./datasets/train_part1.txt"
    - "./datasets/train_part2.txt"
  prefix: "./datasets"
```

#### 成对数据集（`PairedAIGCDataset`）
支持 1-to-N 与 1-to-1 两种 JSON 格式，同样支持多个 JSON 文件列表：
```json
[
  {
    "real_path": "real_image_data/DF2K/DF2K_train_HR/0001.png",
    "fake_paths": [
      "result_flux/DF2K/DF2K_train_HR/0001.png",
      "result_sd21/DF2K/DF2K_train_HR/0001.png",
      "result_sdxl/DF2K/DF2K_train_HR/0001.png",
      "result_sd35/DF2K/DF2K_train_HR/0001.png"
    ]
  }
]
```
YAML 配置示例：
```yaml
train_dataset:
  type: "PairedAIGCDataset"
  json_path:
    - "./datasets/df2k_pairs.json"
    - "./datasets/coco_pairs.json"
  prefix: "./datasets"          # 也可分别设置 real_prefix / fake_prefix（支持字符串或列表）
  pair_mode: "flatten"          # "flatten" 或 "sample_one"
  align_size_before_aug: true
  align_size_mode: "random"     # 可选: "crop" | "resize" | "random"
```

### 3. 本地预训练权重加载

建议将本地预训练权重存放在 `./pretrained_weights/` 目录下（已加入 `.gitignore`），在 YAML 中配置 `model.backbone.pretrained_path` 即可完全离线加载（支持 `.safetensors` / `.pth` / `.bin` 文件或包含权重文件的模型目录）：

```yaml
model:
  backbone:
    type: "TimmBackbone"
    model_name: "vit_large_patch14_clip_224.openai"
    pretrained: true
    pretrained_path: "./pretrained_weights/vit_large_patch14_clip_224.openai/model.safetensors"
```

### 4. 开始训练

**成对训练（单卡）：**
```bash
python train.py --config configs/clip_vit_l_paired_lora.yaml
```

**成对训练（多卡 DDP，例如 4 卡）：**
```bash
torchrun --nproc_per_node=4 train.py --config configs/clip_vit_l_paired_lora.yaml
```

**标准单图训练：**
```bash
python train.py --config configs/clip_vit_l_lora.yaml
```

### 5. TensorBoard 监控

通过 YAML 中 `train.tensorboard.enable`（`true`/`false`）开关控制，默认日志保存在 `<output_dir>/tensorboard`：
```bash
tensorboard --logdir ./work_dirs/clip_vit_l_paired_lora/tensorboard
```

### 6. 测试与特征导出

```bash
python test.py --config configs/clip_vit_l_paired_lora.yaml --export_features
```
运行后会输出评估指标（ACC / Real ACC / Fake ACC / F1 / AUC / AP / EER），并导出预测结果 CSV 与预分类特征 `.npz`。
