"""
losses.py
=========
TUTOR NOTE (why we can't just use plain Binary Cross-Entropy):
------------------------------------------------------------------
Only ~14% of pixels in any tampered image are actually tampered (the rest is
authentic tissue/background). If we trained with plain BCE, the model could
get "86% pixel accuracy" by just predicting "authentic" for EVERY pixel and
never learning to detect anything -- a completely useless model that
happens to score well on a misleading metric. This is called "class
imbalance," and it's one of the most common beginner traps in segmentation
tasks. We fix it with three complementary loss terms:

1. FOCAL LOSS
   A modification of BCE that automatically down-weights "easy" pixels
   (ones the model already classifies confidently and correctly) and
   up-weights "hard" pixels (the rare, tricky tampered ones). It has two
   knobs:
     - gamma (focusing parameter): higher gamma = more aggressively ignore
       easy pixels. We use gamma=2.0, the standard value from the original
       Focal Loss paper (Lin et al., 2017, RetinaNet).
     - alpha (class balance parameter): a fixed weight boosting the rarer
       "tampered" class. We use alpha=0.8, per the paper.

2. WEIGHTED BINARY CROSS-ENTROPY
   Standard BCE, but the "tampered" pixel class is up-weighted per-batch
   based on how rare tampered pixels are in that specific batch (dynamic),
   capped at 20x so a batch with almost no tampered pixels doesn't create an
   exploding, unstable weight.

3. DICE LOSS
   Directly measures the *overlap* between predicted and true tampered
   regions:
        Dice = (2 * |prediction ∩ truth|) / (|prediction| + |truth|)
        Dice Loss = 1 - Dice
   This is exactly the same "overlap" concept as IoU (Intersection over
   Union), which is our headline segmentation metric -- so optimizing Dice
   directly pushes the model towards the metric we actually care about.

FINAL COMBINED LOSS (per the paper):
    L = L_focal + 0.5 * L_BCE_weighted + 2.0 * L_dice
The 2.0x weight on Dice reflects that overlap quality (IoU/F1) is the metric
we're ultimately judged on.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.8, eps: float = 1e-7):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target: (B, 1, H, W), pred already passed through sigmoid
        (values in (0,1)), target is binary {0,1}.
        """
        pred = pred.clamp(self.eps, 1 - self.eps)

        # Standard BCE per-pixel, computed manually so we can reweight it.
        bce = -(target * torch.log(pred) + (1 - target) * torch.log(1 - pred))

        # p_t = predicted probability of the TRUE class (high when confident+correct)
        p_t = target * pred + (1 - target) * (1 - pred)

        # alpha_t: give more weight to the tampered (positive) class.
        alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)

        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce
        return loss.mean()


class WeightedBCELoss(nn.Module):
    """
    BCE with a dynamic per-batch positive-class weight:
        pos_weight = (# authentic pixels) / (# tampered pixels), capped at 20.
    This directly compensates for however imbalanced THIS batch happens to be.
    """

    def __init__(self, max_weight: float = 20.0, eps: float = 1e-7):
        super().__init__()
        self.max_weight = max_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp(self.eps, 1 - self.eps)

        n_pos = target.sum()
        n_neg = target.numel() - n_pos
        pos_weight = torch.clamp(n_neg / (n_pos + self.eps), max=self.max_weight)

        loss = -(pos_weight * target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.reshape(pred.size(0), -1)
        target_flat = target.reshape(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice_coeff = (2 * intersection + self.eps) / (union + self.eps)
        return (1 - dice_coeff).mean()


class CombinedSegmentationLoss(nn.Module):
    """
    L = L_focal + 0.5 * L_BCE_weighted + 2.0 * L_dice
    Returns the combined scalar loss, plus a dict of the individual
    components (useful for logging/debugging during training).
    """

    def __init__(self, focal_gamma: float = 2.0, focal_alpha: float = 0.8,
                 bce_max_weight: float = 20.0,
                 bce_coef: float = 0.5, dice_coef: float = 2.0):
        super().__init__()
        self.focal = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.wbce = WeightedBCELoss(max_weight=bce_max_weight)
        self.dice = DiceLoss()
        self.bce_coef = bce_coef
        self.dice_coef = dice_coef

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        l_focal = self.focal(pred, target)
        l_bce = self.wbce(pred, target)
        l_dice = self.dice(pred, target)

        total = l_focal + self.bce_coef * l_bce + self.dice_coef * l_dice
        components = {
            "focal": l_focal.item(),
            "weighted_bce": l_bce.item(),
            "dice": l_dice.item(),
            "total": total.item(),
        }
        return total, components
