import math

import torch
from torch import nn
from torchvision import models

TEN_MODEL_ARCHITECTURES = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "efficientnet_b1",
    "resnet18",
    "resnet34",
    "shufflenet_v2_x1_0",
    "squeezenet1_1",
    "densenet121",
    "ghostnet_lite",
]


class GhostModule(nn.Module):
    """Lightweight Ghost convolution (Han et al., CVPR 2020) implemented in pure PyTorch."""

    def __init__(self, inp: int, oup: int, kernel_size: int = 1, ratio: int = 2, stride: int = 1):
        super().__init__()
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, 3, 1, 1, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True),
        )
        self.oup = oup

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, : self.oup, :, :]


class GhostNetLiteClassifier(nn.Module):
    """Compact GhostNet-inspired CNN with zero external package dependency."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            GhostModule(16, 32, kernel_size=3, stride=2),
            GhostModule(32, 64, kernel_size=3, stride=2),
            GhostModule(64, 128, kernel_size=3, stride=2),
            GhostModule(128, 160, kernel_size=3, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(160, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)

    @property
    def target_layer(self) -> nn.Module:
        return self.features[-1]


class TorchvisionSkinClassifier(nn.Module):
    """Unified wrapper for torchvision lightweight CNN backbones with Grad-CAM target_layer."""

    def __init__(self, architecture: str, num_classes: int = 3, pretrained: bool = False):
        super().__init__()
        self.architecture = architecture.lower()

        if self.architecture == "mobilenet_v3_small":
            w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_small(weights=w)
            self.backbone.classifier[3] = nn.Linear(self.backbone.classifier[3].in_features, num_classes)
        elif self.architecture == "mobilenet_v3_large":
            w = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_large(weights=w)
            self.backbone.classifier[3] = nn.Linear(self.backbone.classifier[3].in_features, num_classes)
        elif self.architecture == "efficientnet_b0":
            w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b0(weights=w)
            self.backbone.classifier[1] = nn.Linear(self.backbone.classifier[1].in_features, num_classes)
        elif self.architecture == "efficientnet_b1":
            w = models.EfficientNet_B1_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b1(weights=w)
            self.backbone.classifier[1] = nn.Linear(self.backbone.classifier[1].in_features, num_classes)
        elif self.architecture == "resnet18":
            w = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=w)
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        elif self.architecture == "resnet34":
            w = models.ResNet34_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet34(weights=w)
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        elif self.architecture == "shufflenet_v2_x1_0":
            w = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
            self.backbone = models.shufflenet_v2_x1_0(weights=w)
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        elif self.architecture == "squeezenet1_1":
            w = models.SqueezeNet1_1_Weights.DEFAULT if pretrained else None
            self.backbone = models.squeezenet1_1(weights=w)
            self.backbone.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
            self.backbone.num_classes = num_classes
        elif self.architecture == "densenet121":
            w = models.DenseNet121_Weights.DEFAULT if pretrained else None
            self.backbone = models.densenet121(weights=w)
            self.backbone.classifier = nn.Linear(self.backbone.classifier.in_features, num_classes)
        else:
            raise ValueError(f"Unsupported torchvision architecture: {architecture}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @property
    def target_layer(self) -> nn.Module:
        if self.architecture in {"mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "efficientnet_b1", "squeezenet1_1"}:
            return self.backbone.features[-1]
        if self.architecture in {"resnet18", "resnet34"}:
            return self.backbone.layer4[-1]
        if self.architecture == "shufflenet_v2_x1_0":
            return self.backbone.conv5
        return self.backbone.features.denseblock4


# Backward-compatible aliases
class MobileNetV3SkinClassifier(TorchvisionSkinClassifier):
    def __init__(self, num_classes: int = 3, pretrained: bool = False):
        super().__init__("mobilenet_v3_small", num_classes=num_classes, pretrained=pretrained)


class ResNet18SkinClassifier(TorchvisionSkinClassifier):
    def __init__(self, num_classes: int = 3, pretrained: bool = False):
        super().__init__("resnet18", num_classes=num_classes, pretrained=pretrained)


class MultimodalSkinClassifier(nn.Module):
    """Late/intermediate fusion of MobileNetV3-Small image features + tabular metadata."""

    def __init__(self, num_classes: int = 3, meta_dim: int = 5, pretrained: bool = False):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = models.mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        img_dim = 576

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(img_dim + 32, 128),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.avgpool(self.features(x)).flatten(1)
        if meta is None:
            meta = torch.zeros((x.size(0), 5), device=x.device, dtype=x.dtype)
        meta_feat = self.meta_mlp(meta)
        return self.classifier(torch.cat([feat, meta_feat], dim=1))

    @property
    def target_layer(self) -> nn.Module:
        return self.features[-1]


def build_model(architecture: str, num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    arch = architecture.lower()
    if arch == "ghostnet_lite":
        return GhostNetLiteClassifier(num_classes=num_classes)
    if arch == "multimodal_mobilenet":
        return MultimodalSkinClassifier(num_classes=num_classes, pretrained=pretrained)
    return TorchvisionSkinClassifier(arch, num_classes=num_classes, pretrained=pretrained)
