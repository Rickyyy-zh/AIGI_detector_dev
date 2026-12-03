import io
import random
import cv2
import numpy as np
from PIL import Image, ImageEnhance
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from utils.registry import AUGMENTATIONS


INTERP_MAP = {
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
    "nearest": InterpolationMode.NEAREST,
    "lanczos": InterpolationMode.LANCZOS,
}


@AUGMENTATIONS.register()
class RandomCompression:
    def __init__(self, p: float = 0.5, methods=("jpeg", "webp"), quality_range=(30, 95)):
        self.p = p
        self.methods = methods
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        method = random.choice(self.methods).upper()
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = io.BytesIO()
        img.save(buf, format=method, quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


@AUGMENTATIONS.register()
class RandomBlur:
    def __init__(self, p: float = 0.3, methods=("gaussian", "median", "motion"), kernel_range=(3, 7)):
        self.p = p
        self.methods = methods
        self.kernel_range = kernel_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img)
        k = random.randrange(self.kernel_range[0] | 1, self.kernel_range[1] + 1, 2)
        method = random.choice(self.methods)
        if method == "gaussian":
            arr = cv2.GaussianBlur(arr, (k, k), 0)
        elif method == "median":
            arr = cv2.medianBlur(arr, k)
        elif method == "motion":
            kernel = np.zeros((k, k))
            kernel[int((k - 1) / 2), :] = np.ones(k) / k
            arr = cv2.filter2D(arr, -1, kernel)
        return Image.fromarray(arr)


@AUGMENTATIONS.register()
class RandomNoise:
    def __init__(self, p: float = 0.3, methods=("gaussian", "salt_pepper"), sigma_range=(0.01, 0.05)):
        self.p = p
        self.methods = methods
        self.sigma_range = sigma_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        method = random.choice(self.methods)
        if method == "gaussian":
            sigma = random.uniform(*self.sigma_range)
            arr = np.clip(arr + np.random.normal(0, sigma, arr.shape), 0.0, 1.0)
        elif method == "salt_pepper":
            prob = random.uniform(0.005, 0.02)
            mask = np.random.rand(*arr.shape[:2])
            arr[mask < prob / 2] = 0.0
            arr[mask > 1 - prob / 2] = 1.0
        return Image.fromarray((arr * 255).astype(np.uint8))


@AUGMENTATIONS.register()
class RandomSharpen:
    def __init__(self, p: float = 0.2, alpha_range=(0.2, 0.8)):
        self.p = p
        self.alpha_range = alpha_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        factor = 1.0 + random.uniform(*self.alpha_range)
        return ImageEnhance.Sharpness(img).enhance(factor)


@AUGMENTATIONS.register()
class RandomDownUpscale:
    def __init__(self, p: float = 0.3, scale_range=(0.4, 0.9)):
        self.p = p
        self.scale_range = scale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        scale = random.uniform(*self.scale_range)
        interp = random.choice([Image.BILINEAR, Image.BICUBIC, Image.NEAREST])
        small = img.resize((max(16, int(w * scale)), max(16, int(h * scale))), interp)
        return small.resize((w, h), interp)


def _pad_if_smaller(img: Image.Image, target_size: int, padding_mode: str = "reflect") -> Image.Image:
    w, h = img.size
    pad_w = max(0, target_size - w)
    pad_h = max(0, target_size - h)
    if pad_w > 0 or pad_h > 0:
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        img = transforms.functional.pad(img, [pad_left, pad_top, pad_right, pad_bottom], padding_mode=padding_mode)
    return img


class SafeCenterCrop:
    """CenterCrop with optional padding when image is smaller than crop size."""
    def __init__(self, size: int, pad_if_needed: bool = True, padding_mode: str = "reflect"):
        self.size = size
        self.pad_if_needed = pad_if_needed
        self.padding_mode = padding_mode
        self.crop = transforms.CenterCrop(size)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.pad_if_needed:
            img = _pad_if_smaller(img, self.size, self.padding_mode)
        return self.crop(img)


def build_spatial_transform(spatial_cfg: dict):
    """
    Build configurable spatial transform (Resize is NOT mandatory).
    Supported types:
      - RandomCrop: avoids resize interpolation artifacts
      - CenterCrop: deterministic crop for val/test without resize
      - Resize: standard resize
      - RandomResizedCrop: scale-jittered crop + resize
      - None / null: keep original resolution
    """
    if not spatial_cfg or spatial_cfg.get("type") in (None, "None", "none"):
        return []

    st_type = spatial_cfg["type"]
    size = spatial_cfg.get("size", 224)

    if st_type == "RandomCrop":
        return [
            transforms.RandomCrop(
                size=size,
                pad_if_needed=spatial_cfg.get("pad_if_needed", True),
                padding_mode=spatial_cfg.get("padding_mode", "reflect"),
            )
        ]
    elif st_type == "CenterCrop":
        return [
            SafeCenterCrop(
                size=size,
                pad_if_needed=spatial_cfg.get("pad_if_needed", True),
                padding_mode=spatial_cfg.get("padding_mode", "reflect"),
            )
        ]
    elif st_type == "Resize":
        interp = INTERP_MAP.get(spatial_cfg.get("interpolation", "bicubic"), InterpolationMode.BICUBIC)
        return [transforms.Resize((size, size), interpolation=interp)]
    elif st_type == "RandomResizedCrop":
        interp = INTERP_MAP.get(spatial_cfg.get("interpolation", "bicubic"), InterpolationMode.BICUBIC)
        return [
            transforms.RandomResizedCrop(
                size=size,
                scale=tuple(spatial_cfg.get("scale", [0.8, 1.0])),
                ratio=tuple(spatial_cfg.get("ratio", [0.75, 1.3333])),
                interpolation=interp,
            )
        ]
    else:
        raise ValueError(f"Unsupported spatial_transform type: {st_type}")


def build_transforms(cfg: dict, is_train: bool = True):
    aug_list = []

    # 1. Adversarial / degradation augmentations (train only)
    if is_train and cfg.get("augmentations", {}).get("enable", False):
        for aug_cfg in cfg["augmentations"].get("pipeline", []):
            aug_list.append(AUGMENTATIONS.build(aug_cfg))

    # 2. Spatial transform (Crop / Resize / None)
    spatial_root = cfg["data"].get("spatial_transform", {})
    spatial_cfg = spatial_root.get("train" if is_train else "eval", {"type": "Resize", "size": 224})
    aug_list.extend(build_spatial_transform(spatial_cfg))

    # 3. Optional horizontal flip during training
    if is_train and cfg["data"].get("random_horizontal_flip", True):
        aug_list.append(transforms.RandomHorizontalFlip(p=0.5))

    # 4. ToTensor & Normalize
    norm_cfg = cfg["data"].get("normalize", {})
    mean = norm_cfg.get("mean", [0.48145466, 0.4578275, 0.40821073])
    std = norm_cfg.get("std", [0.26862954, 0.26130258, 0.27577711])

    aug_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transforms.Compose(aug_list)
