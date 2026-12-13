"""
type_classifier.py
===================
TUTOR NOTE:
-----------
This module is deliberately SEPARATE from the quantum detection model. Once
QFTVQCNet has produced a tampering mask, we:
    1. Find the mask's "center of mass" (the average x,y position of all
       pixels flagged as tampered) -- this tells us roughly WHERE the
       suspicious region is.
    2. Crop a 64x64 patch of the ORIGINAL CT image centered there.
    3. Feed that raw patch into this classifier, which decides whether the
       tampering looks like an injection, a removal, or a copy-move.

Why raw CT patches only (no noise residual, no quantum branch)? Because the
question here is different: detection/localization asks "does the noise
fingerprint break down here?" (which is what the residual+quantum pipeline
is great at). Type classification asks "what does the tampered *content*
look like structurally?" -- injected foreign tissue, a smoothed-over healed
region, or a duplicated patch each leave different VISUAL patterns in the
raw image, which a plain CNN can pick up without needing the noise/quantum
machinery.

Architecture: 4 convolutional blocks (Conv -> BatchNorm -> ReLU -> MaxPool),
each block doubling the channel count, followed by global average pooling
and a small fully-connected classifier head with dropout for regularization.
"""

import torch
import torch.nn as nn

CLASS_NAMES = ["injection", "removal", "copy_move"]
PATCH_SIZE = 64


def crop_patch_from_mask(image: torch.Tensor, mask: torch.Tensor, patch_size: int = PATCH_SIZE):
    """
    Given a full CT image (H, W) and a predicted/ground-truth mask (H, W),
    crop a `patch_size` x `patch_size` region centered on the mask's
    center of mass. Pads at the borders if the crop would go out of bounds.

    Parameters
    ----------
    image : torch.Tensor (H, W), single-channel CT image
    mask  : torch.Tensor (H, W), values in [0,1] (probabilities or binary)

    Returns
    -------
    patch : torch.Tensor (patch_size, patch_size)
    """
    H, W = image.shape
    ys, xs = torch.where(mask > 0.5)

    if len(ys) == 0:
        # No tampering detected -- fall back to the image center.
        cy, cx = H // 2, W // 2
    else:
        cy = int(ys.float().mean().item())
        cx = int(xs.float().mean().item())

    half = patch_size // 2
    top = max(0, min(H - patch_size, cy - half))
    left = max(0, min(W - patch_size, cx - half))

    # If the image is smaller than patch_size, pad it first (defensive, not
    # expected for our 128x128 pipeline where patch_size=64 always fits).
    if H < patch_size or W < patch_size:
        pad_h = max(0, patch_size - H)
        pad_w = max(0, patch_size - W)
        image = torch.nn.functional.pad(image, (0, pad_w, 0, pad_h))
        top, left = 0, 0

    patch = image[top:top + patch_size, left:left + patch_size]
    return patch


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class BetterTypeClassifier(nn.Module):
    """
    4-block CNN: 1 -> 16 -> 32 -> 64 -> 128 channels, each block halving
    spatial resolution (64 -> 32 -> 16 -> 8 -> 4), followed by global average
    pooling and a dropout-regularized dense head producing 3 class logits.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.block1 = ConvBlock(in_channels, 16)   # 64 -> 32
        self.block2 = ConvBlock(16, 32)             # 32 -> 16
        self.block3 = ConvBlock(32, 64)              # 16 -> 8
        self.block4 = ConvBlock(64, 128)             # 8 -> 4

        self.global_pool = nn.AdaptiveAvgPool2d(1)   # 4x4 -> 1x1, size-agnostic
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 64, 64) -> returns (B, 3) raw class logits (use CrossEntropyLoss)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x)
        return self.classifier(x)
