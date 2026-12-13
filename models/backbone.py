"""
backbone.py
===========
TUTOR NOTE:
-----------
This file holds the two parts of the network that are IDENTICAL between the
quantum model and the classical baseline: the ResNet18 encoder (which turns
a 128x128 image into a compact feature map) and the U-Net decoder (which
turns that feature map back into a 128x128 tampering probability map).

Only the middle "spatial branch" differs between the two models (quantum vs
classical) -- see quantum_branch.py / classical_branch.py. Keeping the
encoder and decoder byte-for-byte identical between both models is what
makes the eventual quantum-vs-classical comparison fair.

--- ResNet18 encoder, briefly ---
ResNet ("Residual Network") is a classic CNN architecture. Its key trick is
the "residual connection": instead of a layer learning a full transformation
y = f(x), it learns a small correction y = x + f(x). This makes very deep
networks much easier to train because gradients can flow through the "+x"
shortcut path even if f(x) is hard to learn early in training.

ResNet18 = 18 weight-layers, organized into an initial conv + 4 stages
("layer1..layer4"), each stage made of "BasicBlock"s (2 convs + a residual
shortcut). We use it here NOT pretrained (medical grayscale+noise-residual
input is very different from ImageNet RGB photos), and we swap the very
first conv layer to accept 2 input channels (CT image + noise residual)
instead of the usual 3 (RGB).

After all 4 stages, a 128x128 input has been downsampled by a factor of 32
(224->7 is standard ImageNet sizing; for our 128x128 input we get a 4x4
output), giving us the (batch, 512, 4, 4) feature map the paper describes.

--- U-Net decoder, briefly ---
U-Net is the standard architecture for turning a compressed feature map back
into a pixel-wise prediction (originally designed for biomedical image
segmentation, which is a nice fit here). It upsamples step by step
(transpose convolutions double the spatial size each time), and at each
resolution it concatenates ("skip connection") the matching-resolution
features saved from the encoder. This lets the decoder combine both:
  - high-level "what is this" semantic information (from deep layers)
  - low-level "exactly where are the edges" spatial detail (from the skip
    connections, taken straight from the encoder before it lost resolution)
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ResNet18Encoder2Channel(nn.Module):
    """
    ResNet18 encoder modified to accept a 2-channel input (CT + noise
    residual) instead of standard 3-channel RGB. Returns the final 4x4
    feature map PLUS the intermediate feature maps needed for U-Net skip
    connections.
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        resnet = tv_models.resnet18(weights=None if not pretrained else "IMAGENET1K_V1")

        # --- Swap the first conv layer: 3 input channels -> 2 ---
        old_conv = resnet.conv1
        new_conv = nn.Conv2d(
            in_channels=2,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        # If using pretrained weights, average the original 3-channel filters
        # down to 2 channels so early training isn't starting from scratch.
        if pretrained:
            with torch.no_grad():
                new_conv.weight[:, 0:1] = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 1:2] = old_conv.weight.mean(dim=1, keepdim=True)
        resnet.conv1 = new_conv

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # /2 resolution
        self.maxpool = resnet.maxpool                                     # /4 resolution
        self.layer1 = resnet.layer1  # /4,  64 channels
        self.layer2 = resnet.layer2  # /8,  128 channels
        self.layer3 = resnet.layer3  # /16, 256 channels
        self.layer4 = resnet.layer4  # /32, 512 channels  <-- this is "e4" (4x4 for 128 input)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : (B, 2, 128, 128)

        Returns
        -------
        e4 : (B, 512, 4, 4)   final feature map (what the spatial branch operates on)
        skips : dict of intermediate feature maps, used by the U-Net decoder:
            "s0": (B, 64,  64, 64)   after stem, before maxpool
            "s1": (B, 64,  32, 32)   after layer1
            "s2": (B, 128, 16, 16)   after layer2
            "s3": (B, 256, 8,  8)    after layer3
        """
        s0 = self.stem(x)          # (B, 64, 64, 64)
        x = self.maxpool(s0)       # (B, 64, 32, 32)
        s1 = self.layer1(x)        # (B, 64, 32, 32)
        s2 = self.layer2(s1)       # (B, 128, 16, 16)
        s3 = self.layer3(s2)       # (B, 256, 8, 8)
        e4 = self.layer4(s3)       # (B, 512, 4, 4)

        skips = {"s0": s0, "s1": s1, "s2": s2, "s3": s3}
        return e4, skips


class UpBlock(nn.Module):
    """One U-Net decoder stage: transpose-conv upsample -> concat skip -> conv -> BN -> ReLU."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class UNetDecoder(nn.Module):
    """
    Five upsampling blocks: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128,
    with skip connections at every matching resolution, ending in a 1x1 conv
    + sigmoid to produce the final pixel-wise tampering probability map.
    """

    def __init__(self):
        super().__init__()
        # Stage shapes (in_channels, skip_channels, out_channels):
        self.up1 = UpBlock(512, 256, 256)  # 4x4   -> 8x8,   skip = s3 (256ch, 8x8)
        self.up2 = UpBlock(256, 128, 128)  # 8x8   -> 16x16, skip = s2 (128ch, 16x16)
        self.up3 = UpBlock(128, 64, 64)    # 16x16 -> 32x32, skip = s1 (64ch, 32x32)
        self.up4 = UpBlock(64, 64, 32)     # 32x32 -> 64x64, skip = s0 (64ch, 64x64)
        self.up5 = UpBlock(32, 0, 16)      # 64x64 -> 128x128, no skip available (input res)

        self.final = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, e4: torch.Tensor, skips: dict) -> torch.Tensor:
        x = self.up1(e4, skips["s3"])   # -> (B,256,8,8)
        x = self.up2(x, skips["s2"])    # -> (B,128,16,16)
        x = self.up3(x, skips["s1"])    # -> (B,64,32,32)
        x = self.up4(x, skips["s0"])    # -> (B,32,64,64)
        x = self.up5(x, None)           # -> (B,16,128,128)
        out = self.final(x)             # -> (B,1,128,128), values in [0,1]
        return out
