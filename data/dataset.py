import os
from PIL import Image
from torch.utils.data import Dataset
from utils.registry import DATASETS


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
                full_path = raw_path if os.path.isabs(raw_path) else os.path.join(prefix, raw_path)
                self.samples.append((full_path, int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, path
