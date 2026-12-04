import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.registry import BACKBONES, HEADS, DETECTORS
import models.backbones  # noqa: F401
import models.heads      # noqa: F401


@DETECTORS.register()
class AIGCDetector(nn.Module):
    """Standard single-image AIGC detector."""
    def __init__(self, backbone: dict, head: dict):
        super().__init__()
        self.backbone = BACKBONES.build(backbone)
        self.head = HEADS.build(head, in_dim=self.backbone.out_dim)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, x, return_feat: bool = False):
        feat = self.backbone(x)
        logit = self.head(feat)
        if return_feat:
            return logit, feat
        return logit

    def compute_loss(self, imgs, labels):
        logits = self.forward(imgs)
        loss = self.bce(logits, labels.float())
        return loss, {"bce": loss.item()}


@DETECTORS.register()
class PairedAIGCDetector(nn.Module):
    """
    Paired AIGC detector designed for (real, reconstructed-fake) image pairs.
    Since paired images share identical semantics and identical augmentations:
      1) BCE loss supervises absolute real/fake classification.
      2) Pairwise margin ranking loss forces logit(fake) - logit(real) > margin.
      3) Feature cosine repulsion loss pushes paired real/fake representations apart,
         suppressing semantic shortcuts and isolating generation artifacts.
    During inference/validation, standard single-image `forward(x)` is used directly.
    """
    def __init__(
        self,
        backbone: dict,
        head: dict,
        bce_weight: float = 1.0,
        rank_weight: float = 0.5,
        rank_margin: float = 1.0,
        feat_weight: float = 0.2,
        feat_margin: float = 0.2,
    ):
        super().__init__()
        self.backbone = BACKBONES.build(backbone)
        self.head = HEADS.build(head, in_dim=self.backbone.out_dim)
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.rank_weight = rank_weight
        self.rank_margin = rank_margin
        self.feat_weight = feat_weight
        self.feat_margin = feat_margin

    def forward(self, x, return_feat: bool = False):
        feat = self.backbone(x)
        logit = self.head(feat)
        if return_feat:
            return logit, feat
        return logit

    def forward_pair(self, real_img, fake_img):
        # Concatenate along batch dim for a single efficient forward pass (critical for BN/GPU utilization)
        bsz = real_img.size(0)
        both = torch.cat([real_img, fake_img], dim=0)
        feats = self.backbone(both)
        logits = self.head(feats)
        feat_real, feat_fake = feats[:bsz], feats[bsz:]
        logit_real, logit_fake = logits[:bsz], logits[bsz:]
        return logit_real, logit_fake, feat_real, feat_fake

    def compute_pair_loss(self, real_img, fake_img):
        logit_real, logit_fake, feat_real, feat_fake = self.forward_pair(real_img, fake_img)

        # 1. Classification BCE loss
        zeros = torch.zeros_like(logit_real)
        ones = torch.ones_like(logit_fake)
        loss_bce = 0.5 * (self.bce(logit_real, zeros) + self.bce(logit_fake, ones))

        # 2. Pairwise ranking margin loss: enforce logit_fake > logit_real + margin
        loss_rank = F.relu(self.rank_margin - (logit_fake - logit_real)).mean()

        # 3. Paired feature cosine repulsion loss: push paired real/fake features apart
        cos_sim = F.cosine_similarity(feat_real, feat_fake, dim=-1)
        loss_feat = F.relu(cos_sim - self.feat_margin).mean()

        total_loss = (
            self.bce_weight * loss_bce
            + self.rank_weight * loss_rank
            + self.feat_weight * loss_feat
        )
        loss_dict = {
            "bce": loss_bce.item(),
            "rank": loss_rank.item(),
            "feat": loss_feat.item(),
        }
        return total_loss, loss_dict


def build_detector(model_cfg: dict) -> nn.Module:
    cfg = model_cfg.copy()
    if "type" not in cfg:
        cfg["type"] = "AIGCDetector"
    return DETECTORS.build(cfg)
