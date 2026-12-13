"""
dataset.py
==========
TUTOR NOTE:
-----------
This file defines a PyTorch `Dataset` -- the standard object PyTorch uses to
feed data into a model, one sample at a time (or in batches via a
DataLoader). If you're new to PyTorch: a Dataset needs two methods,
`__len__` (how many samples exist) and `__getitem__` (given an index, return
one sample). PyTorch's DataLoader wraps this to auto-batch, shuffle, and
parallelize loading.

HOW TO POINT THIS AT YOUR DATA
-------------------------------
Download the two public archives referenced in the paper:
  - "Chest CT-Scan images Dataset" (Kaggle) -- 4 classes (normal,
    adenocarcinoma, large cell carcinoma, squamous cell carcinoma)
  - "Brain CT-Scan images Dataset" (Kaggle) -- classes for aneurysm / tumor

Put them anywhere on disk, e.g.:
    /home/you/data/chest_ct/**/*.png
    /home/you/data/brain_ct/**/*.png

Then construct:
    dataset = CTForgeryDataset(root_dirs=["/home/you/data/chest_ct",
                                           "/home/you/data/brain_ct"])

This class recursively scans each root dir for image files, so it does not
care about the exact internal folder layout Kaggle ships.

WHAT EACH SAMPLE LOOKS LIKE
----------------------------
For every authentic image we ALSO generate 3 tampered siblings (injection,
removal, copy-move) -- exactly per the paper's "every authentic image had 3
tampered versions" design. So dataset length = 4 * (# authentic images
found), unless you set `include_authentic=False`.

Each returned sample is a dict:
    {
      "input":  FloatTensor (2, 128, 128)   -- [CT image, noise residual]
      "mask":   FloatTensor (1, 128, 128)   -- binary ground-truth mask
      "label":  int (0 = authentic, 1 = tampered)  -- image-level label
      "forgery_type": str  -- "authentic" / "injection" / "removal" / "copy_move"
    }
"""

import os
import random
import glob
from typing import List, Optional

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from data.forgery_simulation import (
    make_random_forgery, FORGERY_TYPES, IMG_SIZE,
)
from data.noise_residual import build_two_channel_input


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _scan_images(root_dirs: List[str]) -> List[str]:
    """Recursively find every image file under the given root directories."""
    paths = []
    for root in root_dirs:
        for ext in IMAGE_EXTENSIONS:
            paths.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    paths = sorted(set(paths))
    if len(paths) == 0:
        raise RuntimeError(
            f"No images found under {root_dirs}. Check your paths -- "
            f"see the docstring at the top of dataset.py for expected layout."
        )
    return paths


def _load_grayscale_resized(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Load an image as grayscale and resize to (size, size)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image at {path}")
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


class CTForgeryDataset(Dataset):
    """
    Builds authentic + synthetically-tampered CT samples on the fly.

    Parameters
    ----------
    root_dirs : list[str]
        Directories to recursively scan for CT images.
    include_authentic : bool
        If True (default), each authentic image also appears once as its
        own (untampered) sample with an all-zero mask and label=0.
    seed : int
        Random seed, for reproducible forgery generation.
    """

    def __init__(self, root_dirs: List[str], include_authentic: bool = True, seed: int = 42):
        self.image_paths = _scan_images(root_dirs)
        self.include_authentic = include_authentic
        self.rng = random.Random(seed)

        # Build a flat index: for each authentic image, we create 1 authentic
        # sample (optional) + 3 tampered samples (one per forgery type).
        self.samples = []  # list of (image_idx, "authentic"/"injection"/"removal"/"copy_move")
        for i in range(len(self.image_paths)):
            if self.include_authentic:
                self.samples.append((i, "authentic"))
            for ftype in FORGERY_TYPES:
                self.samples.append((i, ftype))

    def __len__(self):
        return len(self.samples)

    def _donor_index(self, exclude_idx: int) -> int:
        """Pick a random *different* image index, used as the donor for injection forgery."""
        idx = exclude_idx
        while idx == exclude_idx:
            idx = self.rng.randrange(len(self.image_paths))
        return idx

    def __getitem__(self, index):
        img_idx, ftype = self.samples[index]
        raw_img = _load_grayscale_resized(self.image_paths[img_idx])

        if ftype == "authentic":
            tampered_img = raw_img.astype(np.float32)
            if tampered_img.max() > 1.5:
                tampered_img /= 255.0
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            label = 0
        else:
            donor_idx = self._donor_index(img_idx) if ftype == "injection" else img_idx
            donor_img = _load_grayscale_resized(self.image_paths[donor_idx])
            tampered_img, mask = make_random_forgery(raw_img, donor_img, ftype, self.rng)
            label = 1

        two_channel = build_two_channel_input(tampered_img)  # (2, H, W)

        sample = {
            "input": torch.from_numpy(two_channel).float(),
            "mask": torch.from_numpy(mask[None, :, :]).float(),  # (1, H, W)
            "label": torch.tensor(label, dtype=torch.float32),
            "forgery_type": ftype,
        }
        return sample


def train_test_split_dataset(dataset: CTForgeryDataset, test_fraction: float = 0.2, seed: int = 42):
    """
    Simple 80/20 split at the *underlying image* level (not sample level!),
    so that tampered/authentic siblings from the same source image never leak
    across train and test -- this avoids an overly-optimistic test score.
    """
    n_images = len(dataset.image_paths)
    indices = list(range(n_images))
    rnd = random.Random(seed)
    rnd.shuffle(indices)
    n_test = int(round(n_images * test_fraction))
    test_image_idx = set(indices[:n_test])
    train_image_idx = set(indices[n_test:])

    train_positions = [pos for pos, s in enumerate(dataset.samples) if s[0] in train_image_idx]
    test_positions = [pos for pos, s in enumerate(dataset.samples) if s[0] in test_image_idx]

    train_ds = torch.utils.data.Subset(dataset, train_positions)
    test_ds = torch.utils.data.Subset(dataset, test_positions)
    return train_ds, test_ds
