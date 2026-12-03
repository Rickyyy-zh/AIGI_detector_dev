import torch.nn as nn
import timm
from utils.registry import BACKBONES
from models.lora import inject_lora


@BACKBONES.register()
class TimmBackbone(nn.Module):
    """Supports CLIP ViT-Large, DINOv2 ViT-Large, and any timm vision backbone with optional LoRA."""
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        lora: dict = None,
    ):
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.out_dim = self.net.num_features

        if lora and lora.get("enable", False):
            replaced = inject_lora(
                self.net,
                target_modules=lora.get("target_modules", ["qkv", "proj"]),
                r=lora.get("r", 8),
                alpha=lora.get("alpha", 16.0),
                dropout=lora.get("dropout", 0.05),
                unfreeze_norm=lora.get("unfreeze_norm", False),
            )
            print(f"[LoRA] Injected into {replaced} Linear layers of {model_name} (r={lora.get('r', 8)})")
        elif freeze_backbone:
            for p in self.net.parameters():
                p.requires_grad = False

    def forward(self, x):
        return self.net(x)


@BACKBONES.register()
class CustomCNNBackbone(nn.Module):
    """Example custom backbone: expose `self.out_dim` and register to switch via YAML."""
    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.out_dim = out_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x):
        return self.encoder(x)
