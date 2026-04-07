"""ImageNet 預訓練 2D backbones，輸出 3 類嚴重度 logits。"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

# 所有名稱（給 CLI / 掃描用）
CLASSIC_2D_MODELS = (
    "resnet18",
    "resnet34",
    "resnet50",
    "densenet121",
    "efficientnet_b0",
    "mobilenet_v3_small",
    "efficientnet_v2_s",
    "convnext_tiny",
)

MRI_SERIES_ALL = ("Sagittal T1", "Axial T2", "Sagittal T2/STIR")


def _w(pretrained: bool, enum_cls):
    return enum_cls.DEFAULT if pretrained else None


def build_model(
    name: str = "resnet18",
    num_classes: int = 3,
    pretrained: bool = True,
) -> nn.Module:
    name = name.lower().strip()
    if name == "resnet18":
        m = models.resnet18(weights=_w(pretrained, models.ResNet18_Weights))
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "resnet34":
        m = models.resnet34(weights=_w(pretrained, models.ResNet34_Weights))
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "resnet50":
        m = models.resnet50(weights=_w(pretrained, models.ResNet50_Weights))
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "densenet121":
        m = models.densenet121(weights=_w(pretrained, models.DenseNet121_Weights))
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=_w(pretrained, models.EfficientNet_B0_Weights))
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=_w(pretrained, models.MobileNet_V3_Small_Weights))
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=_w(pretrained, models.EfficientNet_V2_S_Weights))
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=_w(pretrained, models.ConvNeXt_Tiny_Weights))
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown model: {name}. Choose from {CLASSIC_2D_MODELS}")


def freeze_backbone_train_head_only(model: nn.Module, name: str) -> None:
    """Freeze convolutional trunk; only train the replaced classifier head."""
    name = name.lower()
    if name.startswith("resnet"):
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        return
    if name == "densenet121":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return
    if name.startswith("efficientnet") or name.startswith("mobilenet"):
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return
    if name == "convnext_tiny":
        for p in model.features.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return
    raise ValueError(f"freeze_backbone_train_head_only not implemented for {name}")
