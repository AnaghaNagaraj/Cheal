"""
train_type_classifier.py
==========================
Trains the forgery TYPE classifier (injection / removal / copy_move) on
64x64 patches cropped from the ground-truth tampered region of each
synthetically-tampered training image.

We train on GROUND-TRUTH mask locations (not model-predicted ones) --
this decouples the type classifier's training from the detection model's
accuracy, exactly as the paper describes ("operates independently").
At inference time (see evaluate.py) you'd crop using the DETECTION model's
predicted mask instead, since ground truth won't be available for new scans.

Settings (per the paper):
    epochs        : 30
    loss          : cross-entropy
    regularization: gradient clipping + early stopping (patience=5)
"""

import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.type_classifier import BetterTypeClassifier, crop_patch_from_mask, CLASS_NAMES


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_type_dataset_samples(subset):
    """
    Filter a CTForgeryDataset Subset down to only TAMPERED samples (skip
    authentic ones, which have no forgery type), and crop the 64x64 patch
    from each, centered on the ground-truth mask.
    """
    patches, labels = [], []
    for sample in subset:
        ftype = sample["forgery_type"]
        if ftype == "authentic":
            continue
        img = sample["input"][0]  # channel 0 = raw CT image (channel 1 = noise residual)
        mask = sample["mask"][0]
        patch = crop_patch_from_mask(img, mask)
        patches.append(patch.unsqueeze(0))  # add channel dim -> (1, 64, 64)
        labels.append(CLASS_NAMES.index(ftype.replace("copy_move", "copy_move")))
    return patches, labels


class TypePatchDataset(torch.utils.data.Dataset):
    def __init__(self, patches, labels):
        self.patches = patches
        self.labels = labels

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        return self.patches[idx], self.labels[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--checkpoint_path", type=str, default=None,
                         help="Defaults to checkpoints/type_classifier_seed<seed>_best.pt")
    parser.add_argument("--seed", type=int, default=0,
                         help="Training seed. Vary this across the 5 validation runs.")
    parser.add_argument("--split_seed", type=int, default=42,
                         help="Train/test SPLIT seed. Keep FIXED across all 5 seed runs.")
    args = parser.parse_args()
    if args.checkpoint_path is None:
        args.checkpoint_path = f"checkpoints/type_classifier_seed{args.seed}_best.pt"

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] using device: {device}")
    print(f"[info] training seed={args.seed}  split_seed={args.split_seed}")

    dataset = CTForgeryDataset(root_dirs=args.data, seed=args.seed)
    train_ds, test_ds = train_test_split_dataset(dataset, test_fraction=0.2, seed=args.split_seed)

    print("[info] cropping patches for type classifier (ground-truth mask centered)...")
    train_patches, train_labels = build_type_dataset_samples(train_ds)
    test_patches, test_labels = build_type_dataset_samples(test_ds)
    print(f"[info] train patches: {len(train_patches)} | test patches: {len(test_patches)}")

    train_loader = DataLoader(TypePatchDataset(train_patches, train_labels),
                               batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TypePatchDataset(test_patches, test_labels),
                              batch_size=args.batch_size, shuffle=False)

    model = BetterTypeClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        # --- train ---
        model.train()
        for patches, labels in train_loader:
            patches, labels = patches.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(patches)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        # --- validate ---
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for patches, labels in test_loader:
                patches, labels = patches.to(device), labels.to(device)
                logits = model(patches)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / max(total, 1)
        print(f"[epoch {epoch:02d}/{args.epochs}] val_accuracy={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"[info] early stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs)")
                break

    os.makedirs(os.path.dirname(args.checkpoint_path) or ".", exist_ok=True)
    torch.save({"model_state_dict": best_state, "val_accuracy": best_val_acc,
                "seed": args.seed, "split_seed": args.split_seed},
               args.checkpoint_path)
    print(f"[done] best val_accuracy={best_val_acc:.4f}, checkpoint at {args.checkpoint_path}")


if __name__ == "__main__":
    main()
