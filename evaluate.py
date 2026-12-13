"""
evaluate.py
============
TUTOR NOTE:
-----------
This script loads a trained checkpoint (quantum or classical), runs it over
the held-out test set, and reports the full metric suite from metrics.py --
plus, if you give it BOTH checkpoints, it prints a side-by-side comparison
table so you can see exactly where quantum helps (or doesn't).

HOW TO RUN
----------
    python evaluate.py --data /path/to/chest_ct /path/to/brain_ct \
        --quantum_checkpoint checkpoints/quantum_detection_best.pt \
        --classical_checkpoint checkpoints/classical_detection_best.pt

IMPORTANT HONESTY NOTE:
This script reports whatever your trained models actually achieve on your
data. It does NOT hard-code or fake the paper's numbers (95.11% accuracy,
0.9907 AUC-ROC, etc.). Those figures came from the original authors' own
training run on their specific dataset split and are not something this
code can promise to reproduce -- your results depend on your dataset, your
random seed, your hardware's floating point behavior, and how long you
train. Treat the paper's numbers as a target to aim for, not a guarantee.
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet
from metrics import evaluate_dataset


def load_model(model_name: str, checkpoint_path: str, device):
    model = QFTVQCNet() if model_name == "quantum" else ClassicalBaselineNet()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, loader, device):
    pred_masks, true_masks, true_labels = [], [], []
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["mask"].cpu().numpy()
        labels = batch["label"].cpu().numpy()

        pred = model(x).cpu().numpy()  # (B, 1, H, W)

        for i in range(pred.shape[0]):
            pred_masks.append(pred[i, 0])
            true_masks.append(y[i, 0])
            true_labels.append(int(labels[i]))

    return pred_masks, true_masks, true_labels


def print_metrics(name: str, m: dict):
    print(f"\n=== {name} ===")
    print(f"  Image-level accuracy : {m['image_accuracy']*100:.2f}%")
    print(f"  AUC-ROC              : {m['auc_roc']:.4f}")
    print(f"  Mean IoU             : {m['mean_iou']:.4f}")
    print(f"  Mean F1              : {m['mean_f1']:.4f}")
    print(f"  False positive rate  : {m['false_positive_rate']*100:.2f}%")
    print(f"  Test images          : {m['n_test_images']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--quantum_checkpoint", type=str, default=None)
    parser.add_argument("--classical_checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    if args.quantum_checkpoint is None and args.classical_checkpoint is None:
        raise ValueError("Provide at least one of --quantum_checkpoint / --classical_checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CTForgeryDataset(root_dirs=args.data)
    _, test_ds = train_test_split_dataset(dataset, test_fraction=0.2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    results = {}

    if args.quantum_checkpoint:
        print("[info] evaluating quantum model...")
        model = load_model("quantum", args.quantum_checkpoint, device)
        pred_masks, true_masks, true_labels = run_inference(model, test_loader, device)
        results["quantum"] = evaluate_dataset(pred_masks, true_masks, true_labels)
        print_metrics("QFT-VQC Net (quantum)", results["quantum"])

    if args.classical_checkpoint:
        print("[info] evaluating classical baseline...")
        model = load_model("classical", args.classical_checkpoint, device)
        pred_masks, true_masks, true_labels = run_inference(model, test_loader, device)
        results["classical"] = evaluate_dataset(pred_masks, true_masks, true_labels)
        print_metrics("Classical baseline", results["classical"])

    if "quantum" in results and "classical" in results:
        print("\n=== Quantum vs Classical: side-by-side ===")
        keys = ["image_accuracy", "auc_roc", "mean_iou", "mean_f1", "false_positive_rate"]
        header = f"{'metric':22s}{'quantum':>12s}{'classical':>12s}{'quantum wins?':>15s}"
        print(header)
        print("-" * len(header))
        for k in keys:
            q, c = results["quantum"][k], results["classical"][k]
            # For false_positive_rate, LOWER is better; for everything else, HIGHER is better.
            better = (q < c) if k == "false_positive_rate" else (q > c)
            print(f"{k:22s}{q:12.4f}{c:12.4f}{'YES' if better else 'no':>15s}")


if __name__ == "__main__":
    main()
