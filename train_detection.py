"""
train_detection.py
====================
TUTOR NOTE:
-----------
This is the main training script for the tampering DETECTION + LOCALIZATION
model. It trains whichever model you ask for ("quantum" or "classical")
using IDENTICAL hyperparameters, so the comparison at the end is fair:

    optimizer     : Adam, learning rate = 0.0005
    batch size    : 8
    LR scheduler  : StepLR, halves the LR every 8 epochs
    epochs        : 25
    loss          : CombinedSegmentationLoss (focal + 0.5*weighted_bce + 2*dice)

HOW TO RUN
----------
    python train_detection.py --model quantum   --data /path/to/chest_ct /path/to/brain_ct
    python train_detection.py --model classical --data /path/to/chest_ct /path/to/brain_ct

Run BOTH commands (quantum and classical) to get two checkpoints you can
then compare with evaluate.py.

NOTE ON RUNTIME: the quantum model calls a real quantum-circuit simulator
16 times per image per forward pass. On CPU this is slow -- the paper
reports ~12-15 minutes/epoch. Budget several hours for the full 25 epochs.
If you just want to sanity-check that the code runs end-to-end, pass
--quick_test to run 1 epoch on a tiny subset first.
"""

import argparse
import time
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet
from losses import CombinedSegmentationLoss


def set_global_seed(seed: int):
    """
    Seeds every source of randomness that affects a training run: model
    weight initialization, DataLoader batch shuffling, and (via the
    CTForgeryDataset's own seed, passed separately) which synthetic tampering
    gets drawn for each sample. This is what should change between the 5
    validation seeds -- NOT the train/test split (see --split_seed below).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(model_name: str):
    if model_name == "quantum":
        return QFTVQCNet()
    elif model_name == "classical":
        return ClassicalBaselineNet()
    else:
        raise ValueError("model_name must be 'quantum' or 'classical'")


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(mode=train)
    total_loss = 0.0
    n_batches = 0

    torch.set_grad_enabled(train)
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["mask"].to(device)

        if train:
            optimizer.zero_grad()

        pred = model(x)
        loss, components = criterion(pred, y)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += components["total"]
        n_batches += 1

    torch.set_grad_enabled(True)
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["quantum", "classical"], required=True)
    parser.add_argument("--data", nargs="+", required=True,
                         help="One or more root directories containing CT images")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--lr_step", type=int, default=8)
    parser.add_argument("--lr_gamma", type=float, default=0.5)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0,
                         help="Training seed: controls model init, batch shuffling, and "
                              "which random tampering is drawn. Vary this across the 5 "
                              "validation runs (e.g. 0,1,2,3,4).")
    parser.add_argument("--split_seed", type=int, default=42,
                         help="Train/test SPLIT seed. Keep this FIXED across all 5 seed runs "
                              "so every seed trains/tests on the exact same image partition -- "
                              "only training stochasticity should vary, not which images are "
                              "held out. Do not change this between seed runs.")
    parser.add_argument("--quick_test", action="store_true",
                         help="Run 1 epoch on a small subset, to sanity-check the pipeline.")
    args = parser.parse_args()

    set_global_seed(args.seed)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = get_device()
    print(f"[info] using device: {device}")
    print(f"[info] training seed={args.seed}  split_seed={args.split_seed}")

    print("[info] scanning dataset and building authentic + tampered samples...")
    dataset = CTForgeryDataset(root_dirs=args.data, seed=args.seed)
    train_ds, test_ds = train_test_split_dataset(dataset, test_fraction=0.2, seed=args.split_seed)
    print(f"[info] train samples: {len(train_ds)} | test samples: {len(test_ds)}")

    if args.quick_test:
        args.epochs = 1
        train_ds = torch.utils.data.Subset(train_ds, list(range(min(16, len(train_ds)))))
        test_ds = torch.utils.data.Subset(test_ds, list(range(min(8, len(test_ds)))))
        print("[info] --quick_test enabled: using a tiny subset for a fast sanity check")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)

    model = build_model(args.model).to(device)
    criterion = CombinedSegmentationLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)

    best_val_loss = float("inf")
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model}_detection_seed{args.seed}_best.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
        scheduler.step()
        dt = time.time() - t0

        print(f"[epoch {epoch:02d}/{args.epochs}] "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.6f}  time={dt/60:.1f} min")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "model_name": args.model,
                        "seed": args.seed,
                        "split_seed": args.split_seed}, ckpt_path)
            print(f"[info] new best checkpoint saved -> {ckpt_path}")

    print(f"[done] best val_loss={best_val_loss:.4f}, checkpoint at {ckpt_path}")


if __name__ == "__main__":
    main()
