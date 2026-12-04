import random
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from utils.registry import AUGMENTATIONS


CV2_INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "linear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}

BORDER_MAP = {
    "reflect": cv2.BORDER_REFLECT_101,
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
}


class MultiRoundResizeTransform(A.DualTransform):
    """
    Albumentations DualTransform for multi-round random resize.
    Applies the EXACT same sequence of scale factors & interpolation methods
    to both `image` and `additional_targets` (e.g., `image_fake`).
    """
    def __init__(
        self,
        rounds_range=(1, 3),
        scale_range=(0.4, 1.2),
        interpolations=("nearest", "bilinear", "bicubic", "area", "lanczos"),
        restore_size: bool = True,
        min_size: int = 32,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.rounds_range = tuple(rounds_range)
        self.scale_range = tuple(scale_range)
        self.interpolations = [CV2_INTERP_MAP[m] for m in interpolations]
        self.restore_size = restore_size
        self.min_size = min_size

    def get_params_dependent_on_data(self, params, data):
        img = data["image"]
        h, w = img.shape[:2]
        num_rounds = random.randint(self.rounds_range[0], self.rounds_range[1])
        ops = []
        for _ in range(num_rounds):
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            interp = random.choice(self.interpolations)
            ops.append((scale, interp))
        restore_interp = random.choice(self.interpolations)
        return {"ops": ops, "orig_hw": (h, w), "restore_interp": restore_interp}

    # Compatibility with older Albumentations (<1.4.15)
    @property
    def targets_as_params(self):
        return ["image"]

    def get_params_dependent_on_targets(self, params):
        return self.get_params_dependent_on_data(params, params)

    def apply(self, img, ops=None, orig_hw=None, restore_interp=cv2.INTER_LINEAR, **params):
        if not ops:
            return img
        out = img
        for scale, interp in ops:
            ch, cw = out.shape[:2]
            nh = max(self.min_size, int(round(ch * scale)))
            nw = max(self.min_size, int(round(cw * scale)))
            out = cv2.resize(out, (nw, nh), interpolation=interp)
        if self.restore_size and orig_hw is not None:
            oh, ow = orig_hw
            out = cv2.resize(out, (ow, oh), interpolation=restore_interp)
        return out

    def get_transform_init_args_names(self):
        return ("rounds_range", "scale_range", "restore_size", "min_size")


@AUGMENTATIONS.register("MultiRoundResize")
def build_multi_round_resize(
    p=0.5,
    rounds_range=(1, 3),
    scale_range=(0.4, 1.2),
    interpolations=("nearest", "bilinear", "bicubic", "area", "lanczos"),
    restore_size=True,
    min_size=32,
):
    return MultiRoundResizeTransform(
        rounds_range=rounds_range,
        scale_range=scale_range,
        interpolations=interpolations,
        restore_size=restore_size,
        min_size=min_size,
        p=p,
    )


@AUGMENTATIONS.register("OnlineCompression")
def build_online_compression(p=0.5, methods=("jpeg", "webp"), quality_range=(30, 95)):
    """In-memory JPEG/WebP compression using Albumentations (OpenCV imencode, zero disk I/O)."""
    q_low, q_high = int(quality_range[0]), int(quality_range[1])
    transforms_list = []
    for m in methods:
        m_lower = m.lower()
        try:
            # Albumentations >= 1.4.15 syntax
            transforms_list.append(
                A.ImageCompression(compression_type=m_lower, quality_range=(q_low, q_high), p=1.0)
            )
        except TypeError:
            # Fallback for Albumentations 1.3.x / early 1.4.x
            comp_type = (
                A.ImageCompression.ImageCompressionType.WEBP
                if m_lower == "webp"
                else A.ImageCompression.ImageCompressionType.JPEG
            )
            transforms_list.append(
                A.ImageCompression(
                    quality_lower=q_low, quality_upper=q_high, compression_type=comp_type, p=1.0
                )
            )
    if len(transforms_list) == 1:
        transforms_list[0].p = p
        return transforms_list[0]
    return A.OneOf(transforms_list, p=p)


@AUGMENTATIONS.register("RandomBlur")
def build_random_blur(p=0.3, methods=("gaussian", "median", "motion"), kernel_range=(3, 7)):
    k_min = int(kernel_range[0]) | 1
    k_max = int(kernel_range[1]) | 1
    blur_ops = []
    for m in methods:
        if m == "gaussian":
            blur_ops.append(A.GaussianBlur(blur_limit=(k_min, k_max), p=1.0))
        elif m == "median":
            blur_ops.append(A.MedianBlur(blur_limit=k_max, p=1.0))
        elif m == "motion":
            blur_ops.append(A.MotionBlur(blur_limit=(k_min, k_max), p=1.0))
    return A.OneOf(blur_ops, p=p)


@AUGMENTATIONS.register("RandomNoise")
def build_random_noise(p=0.3, var_limit=(10.0, 50.0)):
    try:
        return A.GaussNoise(std_range=(var_limit[0] / 255.0, var_limit[1] / 255.0), p=p)
    except TypeError:
        return A.GaussNoise(var_limit=tuple(var_limit), p=p)


@AUGMENTATIONS.register("RandomSharpen")
def build_random_sharpen(p=0.2, alpha=(0.2, 0.5), lightness=(0.5, 1.0)):
    return A.Sharpen(alpha=tuple(alpha), lightness=tuple(lightness), p=p)


@AUGMENTATIONS.register("HorizontalFlip")
def build_hflip(p=0.5):
    return A.HorizontalFlip(p=p)


@AUGMENTATIONS.register("VerticalFlip")
def build_vflip(p=0.5):
    return A.VerticalFlip(p=p)


@AUGMENTATIONS.register("RandomRotate90")
def build_rotate90(p=0.5):
    """Lossless 90/180/270 degree rotation (no interpolation artifacts)."""
    return A.RandomRotate90(p=p)


@AUGMENTATIONS.register("Rotate")
def build_rotate(p=0.3, limit=15, border_mode="reflect"):
    return A.Rotate(limit=limit, border_mode=BORDER_MAP.get(border_mode, cv2.BORDER_REFLECT_101), p=p)


@AUGMENTATIONS.register("ColorJitter")
def build_color_jitter(p=0.3, brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05):
    return A.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue, p=p)


def build_spatial_transform(spatial_cfg: dict):
    """
    Build configurable spatial transform (Resize is NOT mandatory).
    Supported types:
      - RandomCrop: avoids resize interpolation bias, pads if image < size
      - CenterCrop: deterministic crop for eval without resize
      - Resize: standard resize
      - RandomResizedCrop: scale-jittered crop + resize
      - None / null: keep original resolution
    """
    if not spatial_cfg or spatial_cfg.get("type") in (None, "None", "none"):
        return []

    st_type = spatial_cfg["type"]
    size = int(spatial_cfg.get("size", 224))
    pad_if_needed = spatial_cfg.get("pad_if_needed", True)
    border_mode = BORDER_MAP.get(spatial_cfg.get("padding_mode", "reflect"), cv2.BORDER_REFLECT_101)

    ops = []
    if st_type == "RandomCrop":
        if pad_if_needed:
            ops.append(A.PadIfNeeded(min_height=size, min_width=size, border_mode=border_mode, p=1.0))
        ops.append(A.RandomCrop(height=size, width=size, p=1.0))
    elif st_type == "CenterCrop":
        if pad_if_needed:
            ops.append(A.PadIfNeeded(min_height=size, min_width=size, border_mode=border_mode, p=1.0))
        ops.append(A.CenterCrop(height=size, width=size, p=1.0))
    elif st_type == "Resize":
        interp = CV2_INTERP_MAP.get(spatial_cfg.get("interpolation", "bicubic"), cv2.INTER_CUBIC)
        ops.append(A.Resize(height=size, width=size, interpolation=interp, p=1.0))
    elif st_type == "RandomResizedCrop":
        interp = CV2_INTERP_MAP.get(spatial_cfg.get("interpolation", "bicubic"), cv2.INTER_CUBIC)
        scale = tuple(spatial_cfg.get("scale", [0.8, 1.0]))
        ratio = tuple(spatial_cfg.get("ratio", [0.75, 1.3333]))
        try:
            ops.append(A.RandomResizedCrop(size=(size, size), scale=scale, ratio=ratio, interpolation=interp, p=1.0))
        except TypeError:
            ops.append(A.RandomResizedCrop(height=size, width=size, scale=scale, ratio=ratio, interpolation=interp, p=1.0))
    else:
        raise ValueError(f"Unsupported spatial_transform type: {st_type}")

    return ops


def build_transforms(cfg: dict, is_train: bool = True, paired: bool = False):
    """
    Build Albumentations pipeline.
    When `paired=True`, configures `additional_targets={'image_fake': 'image'}`
    so that EVERY geometric and degradation transform applies the EXACT same
    random parameters to both real and fake images in a pair.
    """
    ops = []

    # 1. Configurable adversarial / geometric augmentations (train only)
    if is_train and cfg.get("augmentations", {}).get("enable", False):
        for aug_cfg in cfg["augmentations"].get("pipeline", []):
            ops.append(AUGMENTATIONS.build(aug_cfg))

    # 2. Spatial transform (Crop / Resize / None)
    spatial_root = cfg["data"].get("spatial_transform", {})
    spatial_cfg = spatial_root.get("train" if is_train else "eval", {"type": "Resize", "size": 224})
    ops.extend(build_spatial_transform(spatial_cfg))

    # 3. Normalize & ToTensorV2
    norm_cfg = cfg["data"].get("normalize", {})
    mean = tuple(norm_cfg.get("mean", [0.48145466, 0.4578275, 0.40821073]))
    std = tuple(norm_cfg.get("std", [0.26862954, 0.26130258, 0.27577711]))
    ops.extend([
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])

    additional_targets = {"image_fake": "image"} if paired else None
    return A.Compose(ops, additional_targets=additional_targets)
