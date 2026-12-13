"""
qft_vqc_net.py
===============
This is the full quantum-enhanced model described in the paper:

    Input (2, 128, 128)
        |
        v
    ResNet18Encoder2Channel  ---->  e4: (512, 4, 4)  + skip connections
        |
        v
    SpatialQuantumBranch (QFT + VQC, run at each of the 16 grid cells)
        |
        v
    quantum-enhanced e4': (512, 4, 4)
        |
        v
    UNetDecoder (5 upsampling stages with skip connections)
        |
        v
    Output: (1, 128, 128) pixel-wise tampering probability map
"""

import torch
import torch.nn as nn

from models.backbone import ResNet18Encoder2Channel, UNetDecoder
from models.quantum_branch import SpatialQuantumBranch


class QFTVQCNet(nn.Module):
    def __init__(self, pretrained_encoder: bool = False):
        super().__init__()
        self.encoder = ResNet18Encoder2Channel(pretrained=pretrained_encoder)
        self.quantum_branch = SpatialQuantumBranch(in_channels=512, grid_size=4)
        self.decoder = UNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 2, 128, 128) -- [CT image, noise residual]
        returns : (B, 1, 128, 128) tampering probability map, values in [0,1]
        """
        e4, skips = self.encoder(x)
        e4_quantum = self.quantum_branch(e4)
        out = self.decoder(e4_quantum, skips)
        return out
