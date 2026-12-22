"""Model architecture factory for HistoVision AI.

Implements:
- BaselineCNN (4-block custom CNN trained from scratch)
- ResNet50 (transfer learning, ImageNet weights)
- EfficientNet-B0 / EfficientNet-B3 (compound scaling, ImageNet weights)
- DenseNet121 (dense connectivity, ImageNet weights)
- ConvNeXt-Tiny (modern ConvNet, ImageNet weights)
- Vision Transformer (ViT via timm: vit_tiny_patch16_224 default, configurable)

Each wrapped model exposes:
- `get_target_layer()` for Grad-CAM / Grad-CAM++
- `freeze_backbone()` / `unfreeze_top_layers()` for progressive unfreezing
- `get_param_groups(backbone_lr, head_lr, weight_decay)` for differential LR
- `is_transformer` flag for ViT token-grid CAM reshaping
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """Lightweight 4-block CNN baseline trained from scratch on 96x96 RGB patches."""

    def __init__(self, dropout: float = 0.35):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        return self.head(x).squeeze(-1)

    @property
    def target_layer(self) -> nn.Module:
        return self.block4[0]


class HistoModelWrapper(nn.Module):
    """Unified binary classification wrapper supporting progressive unfreezing & CAM."""

    def __init__(
        self,
        arch_id: str,
        backbone: nn.Module,
        head: nn.Module,
        target_layer: nn.Module,
        input_size: int = 96,
        is_transformer: bool = False,
        top_modules_fn=None,
    ):
        super().__init__()
        self.arch_id = arch_id
        self.backbone = backbone
        self.head = head
        self._target_layer = target_layer
        self.input_size = input_size
        self.is_transformer = is_transformer
        self._top_modules_fn = top_modules_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if feats.ndim == 4:
            feats = feats.mean(dim=(2, 3))
        elif feats.ndim == 3:
            feats = feats[:, 0]
        return self.head(feats).squeeze(-1)

    def get_target_layer(self) -> nn.Module:
        return self._target_layer

    def freeze_backbone(self) -> None:
        if self.arch_id == "baseline_cnn":
            return
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = True

    def unfreeze_top_layers(self) -> None:
        if self.arch_id == "baseline_cnn":
            for p in self.parameters():
                p.requires_grad = True
            return
        self.freeze_backbone()
        if self._top_modules_fn is not None:
            for mod in self._top_modules_fn(self.backbone):
                for p in mod.parameters():
                    p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def get_param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float = 1e-4) -> List[Dict]:
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}


def _make_head(in_features: int, hidden: int = 128, dropout: float = 0.35) -> nn.Module:
    return nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Dropout(dropout),
        nn.Linear(in_features, hidden),
        nn.GELU(),
        nn.Dropout(dropout * 0.7),
        nn.Linear(hidden, 1),
    )


def build_model(
    arch_id: str,
    pretrained: bool = True,
    dropout: float = 0.35,
    vit_backbone: str = "vit_tiny_patch16_224",
) -> HistoModelWrapper:
    """Construct a model wrapper by architecture identifier."""
    aid = arch_id.lower()

    if aid == "baseline_cnn":
        net = BaselineCNN(dropout=dropout)
        # Wrap seamlessly so forward uses backbone->head
        backbone = nn.Sequential(net.block1, net.block2, net.block3, net.block4)
        target = net.block4[0]
        head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(64, 1),
        )
        return HistoModelWrapper(
            arch_id="baseline_cnn",
            backbone=backbone,
            head=head,
            target_layer=target,
            input_size=96,
            is_transformer=False,
        )

    if aid == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=weights)
        in_f = m.fc.in_features
        m.fc = nn.Identity()
        m.avgpool = nn.Identity()
        # Keep spatial map output via conv trunk
        backbone = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4,
        )
        target = m.layer4[-1]
        return HistoModelWrapper(
            arch_id="resnet50",
            backbone=backbone,
            head=_make_head(in_f, 128, dropout),
            target_layer=target,
            input_size=96,
            top_modules_fn=lambda b: [b[-1][-1]],  # layer4 last bottleneck
        )

    if aid == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=weights)
        in_f = m.classifier[1].in_features
        backbone = m.features
        target = m.features[-1]
        return HistoModelWrapper(
            arch_id="efficientnet_b0",
            backbone=backbone,
            head=_make_head(in_f, 128, dropout),
            target_layer=target,
            input_size=96,
            top_modules_fn=lambda b: [b[-2], b[-1]],
        )

    if aid == "efficientnet_b3":
        weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b3(weights=weights)
        in_f = m.classifier[1].in_features
        backbone = m.features
        target = m.features[-1]
        return HistoModelWrapper(
            arch_id="efficientnet_b3",
            backbone=backbone,
            head=_make_head(in_f, 160, dropout),
            target_layer=target,
            input_size=96,
            top_modules_fn=lambda b: [b[-2], b[-1]],
        )

    if aid == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        m = models.densenet121(weights=weights)
        in_f = m.classifier.in_features
        backbone = m.features
        target = m.features.denseblock4
        return HistoModelWrapper(
            arch_id="densenet121",
            backbone=backbone,
            head=_make_head(in_f, 128, dropout),
            target_layer=target,
            input_size=96,
            top_modules_fn=lambda b: [b.denseblock4.denselayer16, b.norm5],
        )

    if aid == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = models.convnext_tiny(weights=weights)
        in_f = m.classifier[2].in_features
        backbone = m.features
        target = m.features[-1]
        return HistoModelWrapper(
            arch_id="convnext_tiny",
            backbone=backbone,
            head=_make_head(in_f, 128, dropout),
            target_layer=target,
            input_size=96,
            top_modules_fn=lambda b: [b[-1][-1]],
        )

    if aid in ("vit_tiny", "vit_small", "vit_base", "vit"):
        if aid == "vit_small":
            name = "vit_small_patch16_224"
        elif aid == "vit_base":
            name = "vit_base_patch16_224"
        else:
            name = vit_backbone
        m = timm.create_model(name, pretrained=pretrained, num_classes=0)
        in_f = m.num_features
        target = m.blocks[-1].norm1
        return HistoModelWrapper(
            arch_id="vit_tiny" if aid in ("vit_tiny", "vit") else aid,
            backbone=m,
            head=_make_head(in_f, 128, dropout),
            target_layer=target,
            input_size=224,
            is_transformer=True,
            top_modules_fn=lambda b: [b.blocks[-1], b.norm],
        )

    raise ValueError(f"Unsupported architecture id: {arch_id}")


def enable_mc_dropout(model: nn.Module) -> None:
    """Set model to eval mode while activating Dropout layers for MC Dropout sampling."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            mod.train()


def get_model_registry_meta() -> List[Dict]:
    return [
        {"id": "baseline_cnn", "name": "Baseline CNN", "family": "Custom CNN", "input_size": 96, "pretrained": False},
        {"id": "resnet50", "name": "ResNet50", "family": "Residual CNN", "input_size": 96, "pretrained": True},
        {"id": "efficientnet_b0", "name": "EfficientNet-B0", "family": "Compound CNN", "input_size": 96, "pretrained": True},
        {"id": "efficientnet_b3", "name": "EfficientNet-B3", "family": "Compound CNN", "input_size": 96, "pretrained": True},
        {"id": "densenet121", "name": "DenseNet121", "family": "Dense CNN", "input_size": 96, "pretrained": True},
        {"id": "convnext_tiny", "name": "ConvNeXt-Tiny", "family": "Modern ConvNet", "input_size": 96, "pretrained": True},
        {"id": "vit_tiny", "name": "Vision Transformer (ViT)", "family": "Transformer", "input_size": 224, "pretrained": True},
    ]
