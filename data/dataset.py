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


@DATASETS.register()
class TxtAIGCDataset(Dataset):
    """
    Standard TXT dataset: each line is `path label` (0=real, 1=fake).
    Supports absolute paths, or relative paths joined with `prefix`.
    """
    def __init__(self, txt_path: str, prefix: str = "", transform=None):
        self.transform = transform
        self.samples = []
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_path, label = line.rsplit(maxsplit=1)
                self.samples.append((_resolve_path(raw_path, prefix), int(label)))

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
    Supports BOTH JSON schemas automatically:
      1) 1-to-N: [{"real_path": "...", "fake_paths": ["...", "..."]}, ...]
      2) 1-to-1: [{"real_path": "...", "fake_path": "..."}, ...]

    Args:
      json_path: Path to JSON annotation file.
      prefix: Unified prefix for relative paths (used if real_prefix/fake_prefix not set).
      real_prefix: Optional separate prefix for real images.
      fake_prefix: Optional separate prefix for fake images.
      pair_mode:
        - "flatten": Expand 1-to-N into N independent (real, fake) pairs (covers all fakes every epoch).
        - "sample_one": Keep 1 item per real image and randomly sample 1 fake per access (balances real scene exposure).
      align_size_before_aug: If fake and real have slight resolution mismatch, resize fake to real's HxW before synced aug.
    """
    is_paired = True

    def __init__(
        self,
        json_path: str,
        prefix: str = "",
        real_prefix: str = None,
        fake_prefix: str = None,
        pair_mode: str = "flatten",
        align_size_before_aug: bool = True,
        transform=None,
    ):
        self.transform = transform
        self.pair_mode = pair_mode
        self.align_size_before_aug = align_size_before_aug
        r_prefix = real_prefix if real_prefix is not None else prefix
        f_prefix = fake_prefix if fake_prefix is not None else prefix

        with open(json_path, "r", encoding="utf-8") as f:
            raw_items = json.load(f)

        self.entries = []
        for item in raw_items:
            real_p = _resolve_path(item["real_path"], r_prefix)
            if "fake_paths" in item:
                fake_list = [_resolve_path(fp, f_prefix) for fp in item["fake_paths"]]
            elif "fake_path" in item:
                fake_list = [_resolve_path(item["fake_path"], f_prefix)]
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
        if self.align_size_before_aug and real_img.shape[:2] != fake_img.shape[:2]:
            h, w = real_img.shape[:2]
            fake_img = cv2.resize(fake_img, (w, h), interpolation=cv2.INTER_CUBIC)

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
