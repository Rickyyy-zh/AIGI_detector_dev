import torch.nn as nn
from utils.registry import BACKBONES, HEADS
import models.backbones  # noqa: F401
import models.heads      # noqa: F401


class AIGCDetector(nn.Module):
    def __init__(self, model_cfg: dict):
        super().__init__()
        self.backbone = BACKBONES.build(model_cfg["backbone"])
        self.head = HEADS.build(model_cfg["head"], in_dim=self.backbone.out_dim)

    def forward(self, x, return_feat: bool = False):
        feat = self.backbone(x)
        logit = self.head(feat)
        if return_feat:
            return logit, feat
        return logit
