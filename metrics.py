"""
metrics.py
==========
TUTOR NOTE -- what each metric means and why we report it:
--------------------------------------------------------------
IMAGE-LEVEL ACCURACY
    "Out of all test images, what fraction did we correctly call tampered
    or authentic?" We derive an image-level prediction from the pixel mask
    by checking whether the predicted tampered-pixel fraction exceeds a
    small threshold (e.g., >0.5% of pixels flagged) -- effectively "did the
    model find ANY tampering."

AUC-ROC (Area Under the Receiver Operating Characteristic curve)
    Measures how well the model's raw probability scores separate tampered
    from authentic PIXELS across every possible decision threshold, not just
    one fixed cutoff. 1.0 = perfect separation, 0.5 = random guessing. This
    is threshold-independent, which makes it a robust summary of raw
    discriminative power.

IoU (Intersection over Union), a.k.a. the Jaccard index
    For the pixels the model predicts as tampered, how much do they overlap
    with the TRUE tampered pixels?
        IoU = |predicted ∩ true| / |predicted ∪ true|
    This is the standard metric for segmentation/localization quality --
    it directly answers "how good is the tampering LOCATION, not just the
    yes/no answer."

F1 SCORE
    Harmonic mean of precision (of predicted-tampered pixels, how many were
    really tampered) and recall (of truly tampered pixels, how many did we
    find). Useful alongside IoU since it's a common comparison point in
    forensics literature.

FALSE POSITIVE RATE (image level)
    Of all AUTHENTIC test images, what fraction did the model wrongly flag
    as tampered? In a real clinical/legal setting, this is arguably the most
    important number -- a system that falsely accuses genuine, untouched
    scans of being tampered is not trustworthy, no matter how good its other
    numbers look.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def pixel_iou(pred_mask: np.ndarray, true_mask: np.ndarray, threshold: float = 0.5) -> float:
    """IoU between a single predicted probability mask and the true binary mask."""
    pred_bin = (pred_mask > threshold).astype(np.uint8)
    true_bin = (true_mask > threshold).astype(np.uint8)

    intersection = np.logical_and(pred_bin, true_bin).sum()
    union = np.logical_or(pred_bin, true_bin).sum()

    if union == 0:
        # Both masks are empty (authentic image, nothing predicted) -> perfect match.
        return 1.0
    return float(intersection / union)


def pixel_f1(pred_mask: np.ndarray, true_mask: np.ndarray, threshold: float = 0.5) -> float:
    pred_bin = (pred_mask > threshold).astype(np.uint8)
    true_bin = (true_mask > threshold).astype(np.uint8)

    tp = np.logical_and(pred_bin == 1, true_bin == 1).sum()
    fp = np.logical_and(pred_bin == 1, true_bin == 0).sum()
    fn = np.logical_and(pred_bin == 0, true_bin == 1).sum()

    if tp == 0 and (fp == 0 and fn == 0):
        return 1.0
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def image_level_prediction(pred_mask: np.ndarray, pixel_threshold: float = 0.5,
                            area_fraction_threshold: float = 0.005) -> int:
    """
    Convert a pixel probability mask into a single image-level tampered/authentic
    decision: flag as tampered if more than `area_fraction_threshold` of pixels
    exceed `pixel_threshold`.
    """
    flagged_fraction = (pred_mask > pixel_threshold).mean()
    return int(flagged_fraction > area_fraction_threshold)


def evaluate_dataset(pred_masks: list, true_masks: list, true_labels: list):
    """
    Compute the full metric suite over a whole test set.

    Parameters
    ----------
    pred_masks  : list of np.ndarray (H, W), predicted probability maps in [0,1]
    true_masks  : list of np.ndarray (H, W), binary ground truth masks
    true_labels : list of int, 1 = tampered image, 0 = authentic image

    Returns
    -------
    dict of all metrics.
    """
    n = len(pred_masks)
    assert n == len(true_masks) == len(true_labels)

    ious, f1s = [], []
    image_preds = []
    all_pixel_probs, all_pixel_labels = [], []

    for pred, true, label in zip(pred_masks, true_masks, true_labels):
        ious.append(pixel_iou(pred, true))
        f1s.append(pixel_f1(pred, true))
        image_preds.append(image_level_prediction(pred))

        all_pixel_probs.append(pred.flatten())
        all_pixel_labels.append(true.flatten())

    image_preds = np.array(image_preds)
    true_labels = np.array(true_labels)

    accuracy = float((image_preds == true_labels).mean())

    # AUC-ROC over ALL pixels pooled across the whole test set.
    pooled_probs = np.concatenate(all_pixel_probs)
    pooled_labels = np.concatenate(all_pixel_labels)
    try:
        auc_roc = float(roc_auc_score(pooled_labels, pooled_probs))
    except ValueError:
        # Happens if a batch has only one class present; not expected on a full test set.
        auc_roc = float("nan")

    # False positive rate: among truly authentic images (label==0), fraction wrongly flagged.
    authentic_idx = np.where(true_labels == 0)[0]
    if len(authentic_idx) > 0:
        fpr = float((image_preds[authentic_idx] == 1).mean())
    else:
        fpr = float("nan")

    return {
        "image_accuracy": accuracy,
        "auc_roc": auc_roc,
        "mean_iou": float(np.mean(ious)),
        "mean_f1": float(np.mean(f1s)),
        "false_positive_rate": fpr,
        "n_test_images": n,
    }
