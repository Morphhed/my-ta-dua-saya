"""Shared feature interface for the three torchvision backbones."""
from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from backbone import ARCH

CHANNELS = {"resnet50": 2048, "densenet121": 1024, "efficientnet_b0": 1280}


class FeatureBackbone(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        if ARCH == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.net = models.resnet50(weights=weights)
            self.net.fc = nn.Identity()
        elif ARCH == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            self.net = models.densenet121(weights=weights)
            self.net.classifier = nn.Identity()
        elif ARCH == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.net = models.efficientnet_b0(weights=weights)
            self.net.classifier = nn.Identity()
        else:
            raise ValueError(f"Arsitektur tidak dikenal: {ARCH}")
        self.out_channels = CHANNELS[ARCH]

    def forward_features(self, x):
        if ARCH == "resnet50":
            n = self.net
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            x = n.layer1(x)
            x = n.layer2(x)
            x = n.layer3(x)
            return n.layer4(x)
        x = self.net.features(x)
        if ARCH == "densenet121":
            x = F.relu(x, inplace=False)
        return x

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.forward_features(x), 1).flatten(1)

    def stage_modules(self):
        """Disjoint stages used for learning rates and partial fine-tuning."""
        n = self.net
        if ARCH == "resnet50":
            return {
                "early": (n.conv1, n.bn1, n.relu, n.maxpool, n.layer1, n.layer2),
                "middle": (n.layer3,),
                "late": (n.layer4,),
            }
        if ARCH == "densenet121":
            f = n.features
            return {
                "early": (f.conv0, f.norm0, f.relu0, f.pool0, f.denseblock1,
                          f.transition1, f.denseblock2, f.transition2),
                "middle": (f.denseblock3, f.transition3),
                "late": (f.denseblock4, f.norm5),
            }
        blocks = tuple(n.features.children())
        if len(blocks) != 9:
            raise RuntimeError("Struktur EfficientNet-B0 torchvision tidak sesuai.")
        return {"early": blocks[:4], "middle": blocks[4:7], "late": blocks[7:]}

    def stage_parameters(self):
        return {
            name: tuple(chain.from_iterable(m.parameters() for m in modules))
            for name, modules in self.stage_modules().items()
        }

    @property
    def gradcam_target(self):
        if ARCH == "resnet50":
            return self.net.layer4[-1]
        if ARCH == "densenet121":
            return self.net.features.norm5
        return self.net.features[-1]

    def load_encoder_state(self, checkpoint):
        """Accept raw encoder weights and full SimCLR state dictionaries."""
        state = checkpoint.get("model_state_dict", checkpoint)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        if any(k.startswith("backbone.") for k in state):
            state = {k[len("backbone."):]: v for k, v in state.items()
                     if k.startswith("backbone.")}
        if any(k.startswith("net.") for k in state):
            state = {k[len("net."):]: v for k, v in state.items()
                     if k.startswith("net.")}
        self.net.load_state_dict(state, strict=True)
