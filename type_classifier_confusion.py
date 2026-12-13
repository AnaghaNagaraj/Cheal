"""
type_classifier_confusion.py
=============================
Reviewer-requested fix (Reviewer #4, point 8): report confusion matrices for
the TYPE classifier, evaluated TWO ways:

  1. "Ground-truth patches"  -- the classifier is fed a 64x64 patch cropped
     from the KNOWN tampered region (this is how train_type_classifier.py
     already evaluates it -- it's the best case).
  2. "Auto-detected patches" (end-to-end) -- the classifier is fed a patch
     cropped from wherever the DETECTION model (quantum or classical) itself
     predicted the tampering to be. This is the realistic, end-to-end number:
     if the detector's localization is slightly off, the classifier gets a
     worse-centered patch and its accuracy should be expected to drop a bit.
     Reporting BOTH numbers, side by side, is exactly what the reviewer asked
     for -- it shows how much of the type-classifier's accuracy depends on
     having a perfect detector.

HOW TO RUN
----------
    py type_classifier_confusion.py --data clean_data\chest_ct_source clean_data\brain_ct_source ^
        --type_checkpoint checkpoints\type_classifier_seed0_best.pt ^
        --detection_checkpoint checkpoints\classical_detection_seed0_best.pt ^
        --detection_model classical --split_seed 42

Run it once per detection model (classical, then quantum) to get both
end-to-end confusion matrices. The ground-truth-patch confusion matrix is
the same regardless of which detection model you pass, so you only need to
look at that part of the output once.

Outputs (to --out_dir, default "results"):
    confusion_matrix_type_groundtruth.png
    confusion_matrix_type_e2e_<detection_model>.png
    type_classifier_report.csv   -- per-class precision/recall/F1 for both modes
"""

import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.type_classifier import BetterTypeClassifier, crop_patch_from_mask, CLASS_NAMES
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet


def plot_confusion_matrix(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20)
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


@torch.no_grad()
def evaluate_groundtruth(type_model, test_ds, device):
    """Crop patches from the known/true mask (best-case, decoupled from the detector)."""
    preds, labels = [], []
    for sample in test_ds:
        ftype = sample["forgery_type"]
        if ftype == "authentic":
            continue
        img = sample["input"][0]
        mask = sample["mask"][0]
        patch = crop_patch_from_mask(img, mask).unsqueeze(0).unsqueeze(0).to(device)
        logits = type_model(patch)
        preds.append(int(logits.argmax(dim=1).item()))
        labels.append(CLASS_NAMES.index(ftype))
    return np.array(preds), np.array(labels)


@torch.no_grad()
def evaluate_end_to_end(type_model, detection_model, test_ds, device):
    """
    Realistic pipeline: run the DETECTION model first, crop the patch from
    its PREDICTED mask (not the ground truth), then classify. This is what
    actually happens on a new, unlabeled scan.
    """
    preds, labels = [], []
    for sample in test_ds:
        ftype = sample["forgery_type"]
        if ftype == "authentic":
            continue
        x = sample["input"].unsqueeze(0).to(device)          # (1, 2, H, W)
        pred_mask = detection_model(x)[0, 0].cpu()            # (H, W) predicted probability map
        img = sample["input"][0]                              # raw CT channel
        patch = crop_patch_from_mask(img, pred_mask).unsqueeze(0).unsqueeze(0).to(device)
        logits = type_model(patch)
        preds.append(int(logits.argmax(dim=1).item()))
        labels.append(CLASS_NAMES.index(ftype))
    return np.array(preds), np.array(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--type_checkpoint", type=str, required=True)
    parser.add_argument("--detection_checkpoint", type=str, required=True)
    parser.add_argument("--detection_model", choices=["quantum", "classical"], required=True)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CTForgeryDataset(root_dirs=args.data, seed=args.split_seed)
    _, test_ds = train_test_split_dataset(dataset, test_fraction=0.2, seed=args.split_seed)

    type_model = BetterTypeClassifier().to(device)
    ckpt = torch.load(args.type_checkpoint, map_location=device, weights_only=False)
    type_model.load_state_dict(ckpt["model_state_dict"])
    type_model.eval()

    detection_model = QFTVQCNet() if args.detection_model == "quantum" else ClassicalBaselineNet()
    dckpt = torch.load(args.detection_checkpoint, map_location=device, weights_only=False)
    detection_model.load_state_dict(dckpt["model_state_dict"])
    detection_model.to(device)
    detection_model.eval()

    print("[info] evaluating on GROUND-TRUTH mask patches (best case)...")
    gt_preds, gt_labels = evaluate_groundtruth(type_model, test_ds, device)
    cm_gt = confusion_matrix(gt_labels, gt_preds, labels=list(range(len(CLASS_NAMES))))
    plot_confusion_matrix(cm_gt, CLASS_NAMES, "Type classifier -- ground-truth patches",
                           os.path.join(args.out_dir, "confusion_matrix_type_groundtruth.png"))
    gt_report = classification_report(gt_labels, gt_preds, target_names=CLASS_NAMES,
                                        output_dict=True, zero_division=0)
    gt_acc = float((gt_preds == gt_labels).mean())
    print(f"[info] ground-truth-patch accuracy: {gt_acc:.4f}")

    print(f"\n[info] evaluating END-TO-END using {args.detection_model}'s predicted mask...")
    e2e_preds, e2e_labels = evaluate_end_to_end(type_model, detection_model, test_ds, device)
    cm_e2e = confusion_matrix(e2e_labels, e2e_preds, labels=list(range(len(CLASS_NAMES))))
    plot_confusion_matrix(cm_e2e, CLASS_NAMES,
                           f"Type classifier -- end-to-end ({args.detection_model} detector)",
                           os.path.join(args.out_dir, f"confusion_matrix_type_e2e_{args.detection_model}.png"))
    e2e_report = classification_report(e2e_labels, e2e_preds, target_names=CLASS_NAMES,
                                         output_dict=True, zero_division=0)
    e2e_acc = float((e2e_preds == e2e_labels).mean())
    print(f"[info] end-to-end ({args.detection_model}) accuracy: {e2e_acc:.4f}")
    print(f"[info] accuracy DROP from using the real detector instead of ground truth: "
          f"{(gt_acc - e2e_acc) * 100:.2f} percentage points")

    # Write a flat CSV with per-class precision/recall/F1 for both modes.
    rows = []
    for mode, report, acc in [("ground_truth", gt_report, gt_acc),
                               (f"end_to_end_{args.detection_model}", e2e_report, e2e_acc)]:
        for cname in CLASS_NAMES:
            rows.append({"mode": mode, "class": cname,
                         "precision": report[cname]["precision"],
                         "recall": report[cname]["recall"],
                         "f1": report[cname]["f1-score"],
                         "support": report[cname]["support"],
                         "overall_accuracy": acc})
    out_csv = os.path.join(args.out_dir, "type_classifier_report.csv")
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"[info] appended per-class precision/recall/F1 -> {out_csv}")


if __name__ == "__main__":
    main()
