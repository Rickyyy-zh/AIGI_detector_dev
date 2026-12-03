import os
import random
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    roc_curve,
)


def set_seed(seed: int = 42):
    """Ensure reproducible results across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_metrics(y_true, y_scores, threshold: float = 0.5):
    """Compute standard binary classification metrics for AIGC detection."""
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    y_pred = (y_scores >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    real_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0]) if (y_true == 0).any() else 0.0
    fake_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1]) if (y_true == 1).any() else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        eer = fpr[np.nanargmin(np.absolute((1 - tpr) - fpr))]
    except ValueError:
        auc, ap, eer = 0.0, 0.0, 1.0

    return {
        "acc": float(acc),
        "real_acc": float(real_acc),
        "fake_acc": float(fake_acc),
        "f1": float(f1),
        "auc": float(auc),
        "ap": float(ap),
        "eer": float(eer),
    }


class TopKCheckpointManager:
    """Maintains Top-K checkpoints based on validation metric."""
    def __init__(self, save_dir: str, top_k: int = 3, metric_name: str = "auc"):
        self.save_dir = save_dir
        self.top_k = top_k
        self.metric_name = metric_name
        self.records = []
        os.makedirs(save_dir, exist_ok=True)

    def update(self, model_state: dict, step: int, score: float):
        filename = f"step_{step}_{self.metric_name}_{score:.4f}.pth"
        filepath = os.path.join(self.save_dir, filename)

        if len(self.records) < self.top_k or score > self.records[-1][0]:
            torch.save({"step": step, "score": score, "state_dict": model_state}, filepath)
            self.records.append((score, filepath))
            self.records.sort(key=lambda x: x[0], reverse=True)

            if self.records[0][1] == filepath:
                best_path = os.path.join(self.save_dir, "best_model.pth")
                torch.save({"step": step, "score": score, "state_dict": model_state}, best_path)

            while len(self.records) > self.top_k:
                _, old_path = self.records.pop()
                if os.path.exists(old_path):
                    os.remove(old_path)
