"""
classical_baseline.py
======================
The "fair fight" baseline: byte-for-byte identical encoder and decoder to
QFTVQCNet, with ONLY the spatial branch swapped from quantum to classical
(1x1 conv -> classical FFT magnitude -> 2 dense/tanh layers). Any accuracy
difference between this model and QFTVQCNet can therefore be attributed to
the quantum-vs-classical processing choice, not to some other architectural
advantage.
"""

import torch
import torch.nn as nn

from models.backbone import ResNet18Encoder2Channel, UNetDecoder
from models.classical_branch import ClassicalSpatialBranch


class ClassicalBaselineNet(nn.Module):
    def __init__(self, pretrained_encoder: bool = False):
        super().__init__()
        self.encoder = ResNet18Encoder2Channel(pretrained=pretrained_encoder)
        self.classical_branch = ClassicalSpatialBranch(in_channels=512, grid_size=4)
        self.decoder = UNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e4, skips = self.encoder(x)
        e4_classical = self.classical_branch(e4)
        out = self.decoder(e4_classical, skips)
        return out
