"""
demo.py -- full pipeline visualization
Shows: Original CT | Noise Residual | Ground Truth | Quantum Prediction | Classical Prediction
Plus: printed type classification.

Usage:
    python demo.py                          # random tampered image
    python demo.py --id 00042 --type injection
"""

import argparse
import os
import random
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from data.noise_residual import build_two_channel_input
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet
from models.type_classifier import BetterTypeClassifier, crop_patch_from_mask, CLASS_NAMES

DATA_DIR = "Synthetic_Tampered_Dataset"
FOLDER_MAP = {
    "injection": ("Injection", "_inj"),
    "removal": ("Removal", "_rem"),
    "copy_move": ("CopyMove", "_copy"),
}


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return img.astype(np.float32) / 255.0


def get_sample(image_id, forgery_type):
    if forgery_type == "original":
        img_path = os.path.join(DATA_DIR, "Original", f"{image_id}.png")
        image = load_image(img_path)
        mask = np.zeros_like(image)
        return image, mask
    folder, suffix = FOLDER_MAP[forgery_type]
    img_path = os.path.join(DATA_DIR, folder, f"{image_id}.png")
    mask_path = os.path.join(DATA_DIR, "Masks", f"{image_id}{suffix}.png")
    image = load_image(img_path)
    mask = load_image(mask_path)
    mask = (mask > 0.5).astype(np.float32)
    return image, mask


def load_model(model_class, checkpoint_path, device):
    model = model_class()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def iou(pred_mask, gt_mask, thresh=0.5):
    pred = (pred_mask > thresh).astype(np.float32)
    gt = (gt_mask > thresh).astype(np.float32)
    intersection = (pred * gt).sum()
    union = ((pred + gt) > 0).astype(np.float32).sum()
    return intersection / union if union > 0 else 1.0


def draw_outline(ax, image, pred_mask, color, title, iou_val):
    ax.imshow(image, cmap="gray")
    binary_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = np.zeros((*image.shape, 4))
    overlay[..., 0], overlay[..., 1], overlay[..., 2] = color
    overlay[..., 3] = (pred_mask > 0.5).astype(np.float32) * 0.35
    ax.imshow(overlay)
    for c in contours:
        c = c.reshape(-1, 2)
        ax.plot(np.append(c[:, 0], c[0, 0]), np.append(c[:, 1], c[0, 1]), color=color, linewidth=2.5)
    px = int((pred_mask > 0.5).sum())
    ax.set_title(f"{title}\nIoU={iou_val:.3f} | {px}px", fontsize=10)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, default=None)
    parser.add_argument("--type", type=str, default=None,
                         choices=["injection", "removal", "copy_move", "original"])
    args = parser.parse_args()

    if args.type is None or args.id is None:
        args.type = args.type or random.choice(["injection", "removal", "copy_move"])
        available = os.listdir(os.path.join(DATA_DIR, "Original"))
        args.id = os.path.splitext(random.choice(available))[0]

    print(f"Image {args.id} | true type: {args.type}")
    device = torch.device("cpu")

    quantum_model = load_model(QFTVQCNet, "Saved_Models/quantum_detection_best.pt", device)
    classical_model = load_model(ClassicalBaselineNet, "Saved_Models/classical_detection_best.pt", device)
    type_model = load_model(BetterTypeClassifier, "Saved_Models/type_classifier_best.pt", device)

    image, gt_mask = get_sample(args.id, args.type)
    two_channel = build_two_channel_input(image)
    residual = two_channel[1]  # the noise residual channel, same as what the model sees
    x = torch.from_numpy(two_channel).unsqueeze(0).to(device)

    with torch.no_grad():
        quantum_pred = quantum_model(x)[0, 0].cpu().numpy()
        classical_pred = classical_model(x)[0, 0].cpu().numpy()

    q_iou = iou(quantum_pred, gt_mask)
    c_iou = iou(classical_pred, gt_mask)
    q_detected = (quantum_pred > 0.5).sum() > 20

    predicted_type, confidence = "n/a", None
    if q_detected:
        image_t = torch.from_numpy(image)
        mask_t = torch.from_numpy((quantum_pred > 0.5).astype(np.float32))
        patch = crop_patch_from_mask(image_t, mask_t)
        patch_in = patch.unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(type_model(patch_in), dim=1)[0]
        idx = probs.argmax().item()
        predicted_type, confidence = CLASS_NAMES[idx], probs[idx].item()

    print(f"Predicted type: {predicted_type} ({confidence:.0%} conf)" if confidence else f"Predicted type: {predicted_type}")
    print(f"Quantum IoU={q_iou:.3f}  Classical IoU={c_iou:.3f}")

    # ---- 5-panel visualization ----
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    type_line = f"Predicted: {predicted_type}" + (f" ({confidence:.0%})" if confidence else "")
    fig.suptitle(f"Image {args.id}  |  Actual type: {args.type}  |  {type_line}", fontsize=15, fontweight="bold")

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("1. Original CT Scan", fontsize=11)
    axes[0].axis("off")

    axes[1].imshow(residual, cmap="seismic")
    axes[1].set_title("2. Noise Residual Map\n(scanner fingerprint)", fontsize=11)
    axes[1].axis("off")

    axes[2].imshow(gt_mask, cmap="gray")
    axes[2].set_title("3. Binary Ground Truth Mask\n(white = tampered)", fontsize=11)
    axes[2].axis("off")

    draw_outline(axes[3], image, quantum_pred, (1.0, 0.85, 0.0), "4. Quantum Prediction", q_iou)
    draw_outline(axes[4], image, classical_pred, (0.0, 0.85, 1.0), "5. Classical Prediction", c_iou)

    plt.tight_layout()
    out_path = f"demo_output_{args.id}_{args.type}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()