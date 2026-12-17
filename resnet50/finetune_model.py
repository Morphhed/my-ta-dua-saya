import torch
from torch import nn
from backbone import ARCH
from backbone_common import FeatureBackbone
from finetune_CBAM import CBAM


class BackboneWithCBAM(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.backbone = FeatureBackbone(pretrained=pretrained)
        channels = self.backbone.out_channels
        self.cbam = CBAM(in_planes=channels)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        x = self.cbam(x)
        return self.fc(self.avgpool(x).flatten(1))


def get_simclr_model_cbam(checkpoint_path, num_classes=2):
    model = BackboneWithCBAM(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.backbone.load_encoder_state(checkpoint)
    return model


def get_baseline_model_cbam(num_classes=2):
    return BackboneWithCBAM(num_classes=num_classes, pretrained=True)


def load_finetuned_state(model, checkpoint):
    """Also accept the old ResNet50WithCBAM key layout for Grad-CAM."""
    state = checkpoint.get("model_state_dict", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    old_prefixes = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4.")
    if ARCH == "resnet50" and any(k.startswith(old_prefixes) for k in state):
        state = {("backbone.net." + k if k.startswith(old_prefixes) else k): v
                 for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model
