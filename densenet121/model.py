import torch
from torch import nn
from torch.nn import functional as F
from backbone_common import FeatureBackbone


class SimCLRModel(nn.Module):
    def __init__(self, projection_dim=128):
        super().__init__()
        self.backbone = FeatureBackbone(pretrained=False)
        self.projection_head = nn.Sequential(
            nn.Linear(self.backbone.out_channels, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, projection_dim),
        )

    def forward(self, x):
        return self.projection_head(self.backbone(x))


class NTXentLoss(nn.Module):
    def __init__(self, device=None, temperature=0.5):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature harus positif")
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, z_i, z_j):
        if z_i.shape != z_j.shape or z_i.size(0) < 2:
            raise ValueError("Dua view harus berukuran sama dan memiliki minimal dua sampel")
        batch_size = z_i.size(0)
        z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=1)
        similarity = z @ z.T
        indices = torch.arange(batch_size, device=z.device)
        labels = torch.cat([indices + batch_size - 1, indices])
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        logits = similarity[~mask].reshape(2 * batch_size, -1)
        return self.criterion(logits / self.temperature, labels)
