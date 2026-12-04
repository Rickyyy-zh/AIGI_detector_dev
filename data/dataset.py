import os
import json
import random
import cv2
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from utils.registry import DATASETS


def _load_rgb_numpy(path: str) -> np.ndarray:
    """Load image as RGB uint8 numpy array (fast OpenCV with PIL fallback)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.array(Image.open(path).convert("RGB"))


def _resolve_path(raw_path: str, prefix: str = "") -> str:
    return raw_path if os.path.isabs(raw_path) else os.path.join(prefix, raw_path)


def _to_path_list(paths) -> list:
    if isinstance(paths, (list, tuple)):
        return list(paths)
    return [paths]


def _resolve_prefixes(prefix, count: int) -> list:
    if isinstance(prefix, (list, tuple)):
        if len(prefix) != count:
            raise ValueError(
                f"Length of prefix list ({len(prefix)}) must match number of annotation files ({count})."
            )
        return list(prefix)
    return [prefix] * count


def _center_crop(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    top = max(0, (h - target_h) // 2)
    left = max(0, (w - target_w) // 2)
    return img[top : top + target_h, left : left + target_w]


def _align_pair_size(real_img: np.ndarray, fake_img: np.ndarray, mode: str):
    """
    Align (real_img, fake_img) to identical HxW before paired Albumentations:
      - "resize": resize fake_img to real_img's (H, W)
      - "crop": center-crop both to common minimum (min_H, min_W) to avoid interpolation artifacts
    """
    if real_img.shape[:2] == fake_img.shape[:2]:
        return real_img, fake_img

    rh, rw = real_img.shape[:2]
    fh, fw = fake_img.shape[:2]
    if mode == "resize":
        fake_img = cv2.resize(fake_img, (rw, rh), interpolation=cv2.INTER_CUBIC)
        return real_img, fake_img
    if mode == "crop":
        th, tw = min(rh, fh), min(rw, fw)
        return _center_crop(real_img, th, tw), _center_crop(fake_img, th, tw)
    raise ValueError(f"Unsupported align_size_mode: {mode}. Use 'crop', 'resize', or 'random'.")


@DATASETS.register()
class TxtAIGCDataset(Dataset):
    """
    Standard TXT dataset: each line is `path label` (0=real, 1=fake).
    Supports a single txt_path or a list of multiple txt_paths, and either a shared prefix
    or a per-file prefix list.
    """
    def __init__(self, txt_path, prefix="", transform=None):
        self.transform = transform
        self.samples = []
        txt_paths = _to_path_list(txt_path)
        prefixes = _resolve_prefixes(prefix, len(txt_paths))

        for path_file, pfx in zip(txt_paths, prefixes):
            with open(path_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    raw_path, label = line.rsplit(maxsplit=1)
                    self.samples.append((_resolve_path(raw_path, pfx), int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = _load_rgb_numpy(path)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, label, path


@DATASETS.register()
class PairedAIGCDataset(Dataset):
    """
    Paired Real/Fake JSON dataset where each fake image is reconstructed from its paired real image.
    Supports BOTH JSON schemas automatically and accepts a single json_path or a list of json_paths:
      1) 1-to-N: [{"real_path": "...", "fake_paths": ["...", "..."]}, ...]
      2) 1-to-1: [{"real_path": "...", "fake_path": "..."}, ...]

    Args:
      json_path: Path (str) or list of paths (list[str]) to JSON annotation files.
      prefix: Unified prefix (str or list[str]) for relative paths (used if real_prefix/fake_prefix not set).
      real_prefix: Optional separate prefix (str or list[str]) for real images.
      fake_prefix: Optional separate prefix (str or list[str]) for fake images.
      pair_mode:
        - "flatten": Expand 1-to-N into N independent (real, fake) pairs (covers all fakes every epoch).
        - "sample_one": Keep 1 item per real image and randomly sample 1 fake per access (balances real scene exposure).
      align_size_before_aug: Whether to align HxW before synced Albumentations when real/fake sizes differ.
      align_size_mode:
        - "crop": Center-crop both images to common (min_H, min_W).
        - "resize": Resize fake image to real image's (H, W).
        - "random": Randomly choose between "crop" and "resize" during training (falls back to "crop" during eval).
      is_train: Controls whether "random" align_size_mode samples randomly (True) or uses deterministic eval behavior (False).
    """
    is_paired = True

    def __init__(
        self,
        json_path,
        prefix="",
        real_prefix=None,
        fake_prefix=None,
        pair_mode: str = "flatten",
        align_size_before_aug: bool = True,
        align_size_mode: str = "resize",
        is_train: bool = True,
        transform=None,
    ):
        self.transform = transform
        self.pair_mode = pair_mode
        self.align_size_before_aug = align_size_before_aug
        self.align_size_mode = (align_size_mode or "none").lower()
        self.is_train = is_train

        if self.align_size_before_aug and self.align_size_mode not in ("crop", "resize", "random", "none"):
            raise ValueError(
                f"Unsupported align_size_mode: {align_size_mode}. Use 'crop', 'resize', 'random', or 'none'."
            )

        json_paths = _to_path_list(json_path)
        r_prefixes = _resolve_prefixes(real_prefix if real_prefix is not None else prefix, len(json_paths))
        f_prefixes = _resolve_prefixes(fake_prefix if fake_prefix is not None else prefix, len(json_paths))

        self.entries = []
        for jpath, r_pfx, f_pfx in zip(json_paths, r_prefixes, f_prefixes):
            with open(jpath, "r", encoding="utf-8") as f:
                raw_items = json.load(f)

            for item in raw_items:
                real_p = _resolve_path(item["real_path"], r_pfx)
                if "fake_paths" in item:
                    fake_list = [_resolve_path(fp, f_pfx) for fp in item["fake_paths"]]
                elif "fake_path" in item:
                    fake_list = [_resolve_path(item["fake_path"], f_pfx)]
                else:
                    raise KeyError("Each JSON entry must contain 'fake_paths' or 'fake_path'.")

                if not fake_list:
                    continue

                if self.pair_mode == "flatten":
                    for fp in fake_list:
                        self.entries.append((real_p, fp))
                elif self.pair_mode == "sample_one":
                    self.entries.append((real_p, fake_list))
                else:
                    raise ValueError(f"Unsupported pair_mode: {self.pair_mode}. Use 'flatten' or 'sample_one'.")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        if self.pair_mode == "flatten":
            real_path, fake_path = self.entries[idx]
        else:
            real_path, fake_list = self.entries[idx]
            fake_path = random.choice(fake_list)

        real_img = _load_rgb_numpy(real_path)
        fake_img = _load_rgb_numpy(fake_path)

        # Albumentations additional_targets requires identical HxW for paired inputs
        if self.align_size_before_aug and self.align_size_mode != "none" and real_img.shape[:2] != fake_img.shape[:2]:
            if self.align_size_mode == "random":
                mode = random.choice(("crop", "resize")) if self.is_train else "crop"
            else:
                mode = self.align_size_mode
            real_img, fake_img = _align_pair_size(real_img, fake_img, mode)

        if self.transform is not None:
            augmented = self.transform(image=real_img, image_fake=fake_img)
            real_img = augmented["image"]
            fake_img = augmented["image_fake"]

        return {
            "real_img": real_img,
            "fake_img": fake_img,
            "real_path": real_path,
            "fake_path": fake_path,
        }
