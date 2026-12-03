import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper for nn.Linear layers."""
    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r if r > 0 else 1.0
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze base layer weights
        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * lora_out


def inject_lora(
    model: nn.Module,
    target_modules=("qkv", "proj"),
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    unfreeze_norm: bool = False,
) -> int:
    """
    Freeze all parameters in `model`, then replace matching nn.Linear modules with LoRALinear.
    Returns the number of injected LoRA layers.
    """
    for p in model.parameters():
        p.requires_grad = False

    if unfreeze_norm:
        for m in model.modules():
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                for p in m.parameters():
                    p.requires_grad = True

    replaced_count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf_name = name.split(".")[-1]
        if any(t == leaf_name or t in name for t in target_modules):
            parent_name = ".".join(name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf_name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
            replaced_count += 1

    return replaced_count
