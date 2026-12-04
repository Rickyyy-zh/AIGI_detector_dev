import os
import torch
import torch.nn as nn
import timm
from utils.registry import BACKBONES
from models.lora import inject_lora


_WEIGHT_CANDIDATES = (
    "model.safetensors",
    "open_clip_model.safetensors",
    "pytorch_model.bin",
    "open_clip_pytorch_model.bin",
)
_WEIGHT_EXTENSIONS = (".safetensors", ".pth", ".pt", ".bin", ".ckpt")


def _resolve_local_weight_file(path: str) -> str:
    """Resolve a local weight file path or directory containing a checkpoint."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Local pretrained weight path does not exist: {path}")

    if os.path.isfile(path):
        return path

    if os.path.isdir(path):
        for fname in _WEIGHT_CANDIDATES:
            candidate = os.path.join(path, fname)
            if os.path.isfile(candidate):
                return candidate
        matched = [
            os.path.join(path, f)
            for f in sorted(os.listdir(path))
            if f.endswith(_WEIGHT_EXTENSIONS) and os.path.isfile(os.path.join(path, f))
        ]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            raise ValueError(
                f"Multiple weight files found in directory '{path}': {matched}. "
                "Please specify the exact file path in `pretrained_path`."
            )
        raise FileNotFoundError(f"No weight file found in directory: {path}")

    raise FileNotFoundError(f"Invalid pretrained weight path: {path}")


def _load_state_dict_from_file(weight_file: str) -> dict:
    """Load state_dict from .safetensors or PyTorch checkpoint (.pth/.pt/.bin/.ckpt)."""
    if weight_file.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise ImportError(
                "Loading .safetensors weights requires `safetensors`. Install it via `pip install safetensors`."
            ) from e
        return load_file(weight_file, device="cpu")

    ckpt = torch.load(weight_file, map_location="cpu")
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict", "module", "backbone"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint format in {weight_file}: expected dict/state_dict.")
    return ckpt


def _load_local_weights(module: nn.Module, path: str, strict: bool = False):
    """Load local pretrained weights into a backbone module with automatic prefix stripping."""
    weight_file = _resolve_local_weight_file(path)
    state_dict = _load_state_dict_from_file(weight_file)
    model_keys = set(module.state_dict().keys())

    # Strip common wrapper prefixes if keys do not directly match
    if not (set(state_dict.keys()) & model_keys):
        for prefix in ("backbone.net.", "module.backbone.net.", "module.", "backbone.", "net.", "visual."):
            stripped = {
                (k[len(prefix):] if k.startswith(prefix) else k): v
                for k, v in state_dict.items()
            }
            if set(stripped.keys()) & model_keys:
                state_dict = stripped
                break

    # Drop keys whose shapes do not match (e.g., classification heads when num_classes=0)
    if not strict:
        model_state = module.state_dict()
        filtered_state = {}
        skipped_shape = []
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape != v.shape:
                skipped_shape.append(k)
                continue
            filtered_state[k] = v
        state_dict = filtered_state
    else:
        skipped_shape = []

    matched_keys = set(state_dict.keys()) & model_keys
    if not matched_keys:
        raise RuntimeError(
            f"No parameter keys matched when loading local weights from '{weight_file}'. "
            "Please verify that the checkpoint matches the configured `model_name`."
        )

    incompatible = module.load_state_dict(state_dict, strict=strict)
    print(
        f"[Backbone] Loaded local pretrained weights from '{weight_file}' "
        f"(matched={len(matched_keys)}/{len(model_keys)}, "
        f"missing={len(incompatible.missing_keys)}, "
        f"unexpected={len(incompatible.unexpected_keys)}, "
        f"skipped_shape={len(skipped_shape)})"
    )


@BACKBONES.register()
class TimmBackbone(nn.Module):
    """Supports CLIP ViT-Large, DINOv2 ViT-Large, and any timm vision backbone with optional LoRA."""
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        pretrained_path: str = None,
        freeze_backbone: bool = False,
        lora: dict = None,
    ):
        super().__init__()
        # Allow passing a local path either via `pretrained_path` or directly via `pretrained`
        if isinstance(pretrained, str):
            pretrained_path = pretrained_path or pretrained
            pretrained = False

        use_online_pretrained = bool(pretrained) and not pretrained_path
        self.net = timm.create_model(model_name, pretrained=use_online_pretrained, num_classes=0)
        self.out_dim = self.net.num_features

        if pretrained_path:
            _load_local_weights(self.net, pretrained_path, strict=False)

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
    def __init__(self, out_dim: int = 512, pretrained_path: str = None):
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
        if pretrained_path:
            _load_local_weights(self, pretrained_path, strict=False)

    def forward(self, x):
        return self.encoder(x)
