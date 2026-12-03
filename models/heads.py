import torch.nn as nn
from utils.registry import HEADS


@HEADS.register()
class LinearHead(nn.Module):
    def __init__(self, in_dim: int, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def forward(self, feat):
        return self.head(feat).squeeze(-1)


@HEADS.register()
class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat):
        return self.head(feat).squeeze(-1)
