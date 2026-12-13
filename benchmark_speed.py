"""
benchmark_speed.py -- finds out WHERE the training time is going.
Times (1) generating tampered samples, (2) one training step of each model.
Takes about 2-4 minutes. Run:  python -u benchmark_speed.py --data clean_data\\processed_dataset
"""
import argparse
import time

import torch

from data.dataset import CTForgeryDataset, train_test_split_dataset
from losses import CombinedSegmentationLoss
from train_detection import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--n_samples", type=int, default=16)
    args = parser.parse_args()

    print(f"torch threads: {torch.get_num_threads()}  |  cuda: {torch.cuda.is_available()}")

    ds = CTForgeryDataset(root_dirs=args.data, seed=0)
    train_ds, _ = train_test_split_dataset(ds, test_fraction=0.2, seed=42)
    n_train = len(train_ds)

    # (1) data generation speed
    t0 = time.time()
    samples = [train_ds[i] for i in range(args.n_samples)]
    per_sample = (time.time() - t0) / args.n_samples
    print(f"[data] {per_sample:.2f} s per sample  ->  one epoch of {n_train} samples "
          f"= {per_sample * n_train / 60:.1f} min of data generation (single process)")

    x = torch.stack([s["input"] for s in samples[:8]])
    y = torch.stack([s["mask"] for s in samples[:8]])
    criterion = CombinedSegmentationLoss()
    n_batches = n_train / 8

    # (2) model step speed
    for name in ["classical", "quantum"]:
        model = build_model(name)
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        model.train()
        times = []
        for i in range(3):  # first step is warm-up
            t0 = time.time()
            opt.zero_grad()
            loss, _ = criterion(model(x), y)
            loss.backward()
            opt.step()
            times.append(time.time() - t0)
        step = sum(times[1:]) / 2
        print(f"[model:{name}] {step:.2f} s per batch of 8  ->  one epoch of "
              f"{int(n_batches)} batches = {step * n_batches / 60:.1f} min of model compute")

    print("\nDone. Paste all of the above to Claude.")


if __name__ == "__main__":
    main()
