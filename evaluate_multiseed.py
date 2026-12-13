"""
evaluate_multiseed.py
======================
Reviewer-requested fix: report results across 5 random seeds (mean +/- std),
not a single run. Also reports:
  - trainable parameter counts for the quantum spatial branch vs the
    classical spatial branch (Reviewer #3)
  - an image-level confusion matrix (detection: tampered vs authentic)
  - per-image inference latency and total training time (Reviewer #4 #9)

HOW TO RUN
----------
First train 5 seeds of EACH model (see run_all_seeds.ps1 / README), so that
checkpoints/ contains:
    classical_detection_seed0_best.pt ... classical_detection_seed4_best.pt
    quantum_detection_seed0_best.pt   ... quantum_detection_seed4_best.pt

Then:
    py evaluate_multiseed.py --data clean_data\chest_ct_source clean_data\brain_ct_source ^
        --checkpoint_dir checkpoints --seeds 0 1 2 3 4 --split_seed 42

Outputs:
    results/multiseed_summary.csv   -- mean/std per metric per model
    results/multiseed_raw.csv       -- every individual seed's raw numbers
    results/confusion_matrix_quantum.png
    results/confusion_matrix_classical.png
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet
from metrics import evaluate_dataset


def build_model(name):
    return QFTVQCNet() if name == "quantum" else ClassicalBaselineNet()


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_spatial_branch_params(model, name) -> int:
    """
    Isolate just the per-location spatial branch's trainable parameters
    (the quantum circuit layers, or the classical FFT+dense equivalent),
    since that is the ONLY part that differs between the two architectures
    (Reviewer #3 asked for this comparison explicitly).

    This assumes the branch module is named one of the common attribute
    names used in qft_vqc_net.py / classical_baseline.py. If the real
    attribute name differs on your machine, edit BRANCH_ATTR_CANDIDATES
    below to match (print(model) will show you the real submodule names).
    """
    BRANCH_ATTR_CANDIDATES = [
        "spatial_branch", "quantum_branch", "classical_branch",
        "fourier_branch", "vqc", "qlayer", "quantum_layer",
    ]
    for attr in BRANCH_ATTR_CANDIDATES:
        if hasattr(model, attr):
            sub = getattr(model, attr)
            if hasattr(sub, "parameters"):
                return sum(p.numel() for p in sub.parameters() if p.requires_grad)
    return -1  # not found under a known name -- report total instead, see below


@torch.no_grad()
def run_inference(model, loader, device):
    pred_masks, true_masks, true_labels = [], [], []
    t0 = time.time()
    n_images = 0
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["mask"].cpu().numpy()
        labels = batch["label"].cpu().numpy()
        pred = model(x).cpu().numpy()
        for i in range(pred.shape[0]):
            pred_masks.append(pred[i, 0])
            true_masks.append(y[i, 0])
            true_labels.append(int(labels[i]))
            n_images += 1
    elapsed = time.time() - t0
    per_image_ms = (elapsed / max(n_images, 1)) * 1000.0
    return pred_masks, true_masks, true_labels, per_image_ms


def image_preds_from_masks(pred_masks, pixel_threshold=0.5, area_fraction_threshold=0.005):
    preds = []
    for m in pred_masks:
        flagged = (m > pixel_threshold).mean()
        preds.append(int(flagged > area_fraction_threshold))
    return np.array(preds)


def plot_confusion_matrix(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[info] wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--split_seed", type=int, default=42,
                         help="Must match the split_seed used in every training run.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build the SAME fixed test set every single seed is evaluated on.
    # Note: seed=0 here only affects the forgery content applied on-the-fly;
    # for a perfectly fixed test set across seeds too, build the dataset once
    # with a fixed seed used ONLY for data loading (not training).
    dataset = CTForgeryDataset(root_dirs=args.data, seed=args.split_seed)
    _, test_ds = train_test_split_dataset(dataset, test_fraction=0.2, seed=args.split_seed)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    print(f"[info] fixed test set: {len(test_ds)} samples (split_seed={args.split_seed})")

    raw_rows = []
    summary_rows = []
    metric_keys = ["image_accuracy", "auc_roc", "mean_iou", "mean_f1", "false_positive_rate"]

    for model_name in ["quantum", "classical"]:
        per_seed_metrics = {k: [] for k in metric_keys}
        per_seed_latency = []
        last_preds, last_labels = None, None
        n_params_total, n_params_branch = None, None

        for seed in args.seeds:
            ckpt_path = os.path.join(args.checkpoint_dir, f"{model_name}_detection_seed{seed}_best.pt")
            if not os.path.exists(ckpt_path):
                print(f"[warn] missing checkpoint, skipping: {ckpt_path}")
                continue

            model = build_model(model_name)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            model.eval()

            if n_params_total is None:
                n_params_total = count_params(model)
                n_params_branch = count_spatial_branch_params(model, model_name)

            pred_masks, true_masks, true_labels, per_image_ms = run_inference(model, test_loader, device)
            m = evaluate_dataset(pred_masks, true_masks, true_labels)

            for k in metric_keys:
                per_seed_metrics[k].append(m[k])
            per_seed_latency.append(per_image_ms)

            raw_rows.append({"model": model_name, "seed": seed, **m, "inference_ms_per_image": per_image_ms})
            print(f"[{model_name} seed={seed}] acc={m['image_accuracy']:.4f} "
                  f"auc={m['auc_roc']:.4f} iou={m['mean_iou']:.4f} f1={m['mean_f1']:.4f} "
                  f"fpr={m['false_positive_rate']:.4f} latency={per_image_ms:.2f}ms/img")

            last_preds = image_preds_from_masks(pred_masks)
            last_labels = np.array(true_labels)

        if len(per_seed_metrics["image_accuracy"]) == 0:
            print(f"[warn] no checkpoints found for {model_name}, skipping summary.")
            continue

        row = {"model": model_name,
               "n_seeds": len(per_seed_metrics["image_accuracy"]),
               "trainable_params_total": n_params_total,
               "trainable_params_spatial_branch": n_params_branch,
               "inference_ms_per_image_mean": float(np.mean(per_seed_latency)),
               "inference_ms_per_image_std": float(np.std(per_seed_latency))}
        for k in metric_keys:
            vals = per_seed_metrics[k]
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        summary_rows.append(row)

        print(f"\n=== {model_name.upper()} -- mean +/- std over {row['n_seeds']} seeds ===")
        for k in metric_keys:
            print(f"  {k:22s}: {row[f'{k}_mean']:.4f} +/- {row[f'{k}_std']:.4f}")
        print(f"  trainable params (total)        : {n_params_total:,}")
        if n_params_branch >= 0:
            print(f"  trainable params (spatial branch): {n_params_branch:,}")
        else:
            print("  trainable params (spatial branch): attribute name not found -- "
                  "edit BRANCH_ATTR_CANDIDATES in this script to match your model's "
                  "real submodule name (run `print(model)` to see it).")
        print(f"  inference latency (last seed's test set): "
              f"{row['inference_ms_per_image_mean']:.2f} +/- {row['inference_ms_per_image_std']:.2f} ms/image")

        # Confusion matrix from the LAST evaluated seed's image-level predictions
        # (detection: tampered vs authentic). Swap to an average-of-seeds matrix
        # if you prefer -- see note in the README.
        if last_preds is not None:
            cm = confusion_matrix(last_labels, last_preds, labels=[0, 1])
            plot_confusion_matrix(cm, ["Authentic", "Tampered"],
                                   f"{model_name.capitalize()} detection -- confusion matrix",
                                   os.path.join(args.out_dir, f"confusion_matrix_{model_name}.png"))

    # Write CSVs
    if raw_rows:
        with open(os.path.join(args.out_dir, "multiseed_raw.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)
        print(f"\n[info] wrote {args.out_dir}/multiseed_raw.csv")

    if summary_rows:
        with open(os.path.join(args.out_dir, "multiseed_summary.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[info] wrote {args.out_dir}/multiseed_summary.csv  <- paste these numbers into the paper")


if __name__ == "__main__":
    main()
