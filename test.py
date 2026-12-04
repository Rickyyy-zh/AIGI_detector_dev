import os
import csv
import argparse
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.misc import compute_metrics
from utils.registry import DATASETS
from data.augmentations import build_transforms
import data.dataset  # noqa: F401
from models.detector import build_detector


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--export_features", action="store_true", help="Force export pre-classification features")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint or cfg["test"]["checkpoint"]
    export_feats = args.export_features or cfg["test"].get("export_features", False)

    test_is_paired = cfg["data"]["test_dataset"]["type"] == "PairedAIGCDataset"
    test_tf = build_transforms(cfg, is_train=False, paired=test_is_paired)
    test_ds_kwargs = {"transform": test_tf, "is_train": False} if test_is_paired else {"transform": test_tf}
    test_ds = DATASETS.build(cfg["data"]["test_dataset"], **test_ds_kwargs)
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    model = build_detector(cfg["model"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    all_scores, all_labels, all_paths, all_feats = [], [], [], []

    for batch in tqdm(test_loader, desc="Testing"):
        if test_is_paired:
            imgs = torch.cat([batch["real_img"], batch["fake_img"]], dim=0).to(device, non_blocking=True)
            labels = [0] * len(batch["real_path"]) + [1] * len(batch["fake_path"])
            paths = list(batch["real_path"]) + list(batch["fake_path"])
        else:
            imgs, lbls, paths = batch
            imgs = imgs.to(device, non_blocking=True)
            labels = lbls.numpy().tolist()

        if export_feats:
            logits, feats = model(imgs, return_feat=True)
            all_feats.append(feats.cpu().numpy())
        else:
            logits = model(imgs, return_feat=False)

        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels)
        all_paths.extend(paths)

    metrics = compute_metrics(all_labels, all_scores)
    print("\n=== Test Metrics ===")
    for k, v in metrics.items():
        print(f"{k.upper():10s}: {v:.4f}")

    csv_path = cfg["test"]["output_csv"]
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["score", "label", "path"])
        for s, l, p in zip(all_scores, all_labels, all_paths):
            writer.writerow([f"{s:.6f}", l, p])
    print(f"Results saved to: {csv_path}")

    if export_feats:
        npz_path = cfg["test"]["feature_npz_path"]
        os.makedirs(os.path.dirname(npz_path) or ".", exist_ok=True)
        features_arr = np.concatenate(all_feats, axis=0)
        np.savez_compressed(
            npz_path,
            features=features_arr,
            labels=np.array(all_labels, dtype=np.int64),
            scores=np.array(all_scores, dtype=np.float32),
            paths=np.array(all_paths),
        )
        print(f"Features {features_arr.shape} saved to: {npz_path}")


if __name__ == "__main__":
    main()
