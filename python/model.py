"""Small time-conditioned U-Net with optional MNIST digit labels."""
import math

import torch
from torch import nn
from torch.nn import functional as F


NULL_DIGIT = 10


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(),
                                 nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(
            half, device=t.device, dtype=torch.float32) / (half - 1))
        angles = t.float()[:, None] * frequencies[None, :]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(4, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels else
                     nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, time):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(time))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (h + self.skip(x)) / math.sqrt(2)


class TinyUNet(nn.Module):
    """28 -> 14 -> 7 -> 14 -> 28, with skip connections and time input."""
    def __init__(self, base_channels=16, class_conditioned=False):
        super().__init__()
        c = base_channels
        if c < 4 or c % 4:
            raise ValueError('base_channels must be a positive multiple of 4 (>=4)')
        td = c * 4
        self.time = TimeEmbedding(c)
        self.input = nn.Conv2d(1, c, 3, padding=1)
        self.enc1 = ResidualBlock(c, c, td)
        self.down1 = nn.Conv2d(c, 2*c, 3, stride=2, padding=1)
        self.enc2 = ResidualBlock(2*c, 2*c, td)
        self.down2 = nn.Conv2d(2*c, 4*c, 3, stride=2, padding=1)
        self.mid1 = ResidualBlock(4*c, 4*c, td)
        self.mid2 = ResidualBlock(4*c, 4*c, td)
        self.up2 = nn.Conv2d(4*c, 2*c, 3, padding=1)
        self.dec2 = ResidualBlock(4*c, 2*c, td)
        self.up1 = nn.Conv2d(2*c, c, 3, padding=1)
        self.dec1 = ResidualBlock(2*c, c, td)
        self.output = nn.Sequential(nn.GroupNorm(4, c), nn.SiLU(),
                                    nn.Conv2d(c, 1, 3, padding=1))
        self.label_embedding = None
        if class_conditioned:
            self.label_embedding = nn.Embedding(NULL_DIGIT + 1, td, padding_idx=NULL_DIGIT)
            nn.init.zeros_(self.label_embedding.weight)

    def forward(self, x, t, labels=None):
        time = self.time(t)
        if labels is not None:
            if self.label_embedding is None:
                raise ValueError('Digit labels require a class-conditioned U-Net')
            time = time + self.label_embedding(labels)
        skip1 = self.enc1(self.input(x), time)
        skip2 = self.enc2(self.down1(skip1), time)
        h = self.mid2(self.mid1(self.down2(skip2), time), time)
        h = self.up2(F.interpolate(h, size=skip2.shape[-2:], mode='nearest'))
        h = self.dec2(torch.cat([h, skip2], dim=1), time)
        h = self.up1(F.interpolate(h, size=skip1.shape[-2:], mode='nearest'))
        return self.output(self.dec1(torch.cat([h, skip1], dim=1), time))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
