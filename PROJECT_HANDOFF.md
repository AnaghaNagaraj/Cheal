# CT Scan Tampering Detection — Technical Handoff Specification
### Hybrid Quantum-Classical Framework for CT Scan Tampering Detection and Forgery Localization

**Purpose of this document**: this is a complete, unambiguous technical specification of a working,
tested codebase, intended to be read by another AI system (or a new engineer) with zero prior
context on this conversation. It states exactly what the system does, exactly how data flows
through it (with tensor shapes at every step), and includes the complete, verified source code.
Nothing in the "Verification" section is simulated or invented — it is the literal output of
running this code.

---

## 1. Problem Statement

Given a chest/brain CT scan image, produce three outputs:
1. **Binary classification**: is this image tampered or authentic?
2. **Pixel-level localization**: a 128×128 probability map showing exactly which pixels were altered.
3. **Forgery-type classification**: if tampered, is it `injection` (foreign tissue added),
   `removal` (tissue erased), or `copy_move` (tissue duplicated within the same image)?

No watermark or metadata is available at inference time — detection must work from pixel data alone.
This mirrors the real-world threat demonstrated by CT-GAN (Mirsky et al., 2019), which can inject or
remove lung nodules from CT scans convincingly enough to fool expert radiologists.

## 2. Core Design Decision: Quantum vs. Classical Comparison

The system trains **two architecturally-parallel models**:
- `QFTVQCNet` (models/qft_vqc_net.py): uses a real Quantum Fourier Transform + trainable Variational
  Quantum Circuit (via PennyLane, executed on the `default.qubit` classical simulator — there is no
  physical quantum hardware involved anywhere in this pipeline) as its spatial feature-processing branch.
- `ClassicalBaselineNet` (models/classical_baseline.py): byte-for-byte identical encoder and decoder,
  with the quantum branch replaced by a classical FFT + MLP branch of matching input/output shape.

Both models share:
- Same `ResNet18Encoder2Channel` encoder (models/backbone.py)
- Same `UNetDecoder` decoder (models/backbone.py)
- Same training hyperparameters (Adam lr=0.0005, batch=8, StepLR halving every 8 epochs, 25 epochs)
- Same `CombinedSegmentationLoss` (losses.py)

This isolates the experimental variable to exactly one thing: does QFT+VQC spatial processing
outperform classical FFT+MLP spatial processing, when everything else is held constant? Any
performance delta between the two trained models is attributable to that one architectural choice.

## 3. End-to-End Data Flow (with exact tensor shapes)

```
Raw CT image (arbitrary size, grayscale or RGB)
    │  cv2.imread(IMREAD_GRAYSCALE) + cv2.resize to 128x128
    ▼
grayscale_image: uint8 (128, 128)
    │
    ├─────────────────────────────────────────────┐
    │ (authentic path)                             │ (tampered path, applied to 3 of 4 samples
    │                                               │  generated per source image)
    │                                       forgery_simulation.make_random_forgery(...)
    │                                               │  → picks injection / removal / copy_move
    │                                               │  → returns (tampered_img, binary_mask)
    │                                               ▼
    │                                       tampered_img: float32 (128,128) in [0,1]
    │                                       binary_mask:  uint8   (128,128) in {0,1}
    ▼                                               │
image_float01: float32 (128,128) in [0,1]  ◄────────┘  (either path converges here)
    │
    │  noise_residual.build_two_channel_input(image_float01)
    │    1. D(x) = wavelet_denoise(x)   [BayesShrink soft-threshold, db4 wavelet]
    │    2. R(x) = x - D(x)             [the "noise residual" / forensic fingerprint]
    │    3. stack([x, R(x)], axis=0)
    ▼
two_channel_input: float32 (2, 128, 128)     [channel 0 = image, channel 1 = noise residual]
    │
    │  ResNet18Encoder2Channel.forward(x)   [models/backbone.py]
    │    conv1(2→64) → bn → relu → s0:(64,64,64)
    │    maxpool → layer1 → s1:(64,32,32)
    │    layer2 → s2:(128,16,16)
    │    layer3 → s3:(256,8,8)
    │    layer4 → e4:(512,4,4)
    ▼
e4: float32 (512, 4, 4)   +   skips = {s0, s1, s2, s3}
    │
    │  SPATIAL BRANCH (this is where quantum vs. classical diverges)
    │
    ├── QUANTUM (SpatialQuantumBranch, models/quantum_branch.py):
    │     1x1 conv: (512,4,4) → (4,4,4)                  [compress to 1 value/qubit]
    │     reshape → (B*16, 4)                             [16 spatial locations, flattened into batch]
    │     tanh(x)*pi → bounded rotation angles
    │     PER LOCATION, run QNode:
    │        qml.AngleEmbedding(inputs, wires=0..3, rotation='Y')
    │        qml.QFT(wires=0..3)                           [exact QFT, not approximated]
    │        qml.BasicEntanglerLayers(weights, wires=0..3)  [3 layers, TRAINABLE]
    │        return [qml.expval(qml.PauliZ(w)) for w in 0..3]
    │     reshape back → (B,4,4,4)
    │     1x1 conv: (4,4,4) → (512,4,4)
    │     e4_out = e4 + expanded                            [residual connection]
    │
    └── CLASSICAL (ClassicalSpatialBranch, models/classical_branch.py):
          1x1 conv: (512,4,4) → (4,4,4)
          reshape → (B*16, 4)
          torch.fft.fft(x) → .abs()                         [classical Fourier magnitude]
          Linear(4→8) → tanh → Linear(8→4) → tanh            [TRAINABLE, matches VQC's role]
          reshape back → (B,4,4,4)
          1x1 conv: (4,4,4) → (512,4,4)
          e4_out = e4 + expanded
    │
    ▼
e4_out: float32 (512, 4, 4)   [quantum- or classical-enhanced]
    │
    │  UNetDecoder.forward(e4_out, skips)   [models/backbone.py]
    │    up1(e4_out, skip=s3) → (256,8,8)
    │    up2(...,  skip=s2)  → (128,16,16)
    │    up3(...,  skip=s1)  → (64,32,32)
    │    up4(...,  skip=s0)  → (32,64,64)
    │    up5(..., skip=None) → (16,128,128)
    │    1x1 conv + sigmoid  → (1,128,128)
    ▼
output: float32 (1, 128, 128) in [0,1]   ← pixel-wise tampering probability map

[SEPARATELY, for forgery-type classification, models/type_classifier.py]
predicted/ground-truth mask → crop_patch_from_mask() → 64x64 patch of raw CT image
    │
    │  BetterTypeClassifier.forward(patch)
    │    4x [Conv→BN→ReLU→MaxPool], channels 1→16→32→64→128, spatial 64→32→16→8→4
    │    AdaptiveAvgPool2d(1) → Flatten → Dropout → Linear(128→64) → ReLU → Dropout → Linear(64→3)
    ▼
logits: float32 (3,)   [injection, removal, copy_move]
```

## 4. Loss Function (losses.py)

```
L = L_focal(γ=2.0, α=0.8) + 0.5 × L_weighted_BCE(max_pos_weight=20) + 2.0 × L_dice
```
Necessitated by class imbalance: tampered regions cover only ~14% of pixels in any tampered image.
Plain BCE would let the model achieve high "accuracy" by predicting "authentic" everywhere.
- **Focal loss** down-weights already-confident-correct pixels, forcing attention onto rare/hard tampered pixels.
- **Weighted BCE** applies a per-batch positive-class weight = (n_negative/n_positive), capped at 20×.
- **Dice loss** = `1 - (2·|pred∩true| + ε)/(|pred|+|true| + ε)`, directly optimizing region overlap (same concept as IoU).

## 5. Forgery Simulation Detail (data/forgery_simulation.py)

No public dataset of maliciously-tampered CT scans exists, so tampered training pairs are synthesized
from authentic images. All three types use an **irregular organic blob mask** (union of several
randomly-placed, randomly-rotated ellipses, heavily Gaussian-feathered — NOT a hard-edged square) and
**gradient-domain (Poisson) blending** via `cv2.seamlessClone`, plus local noise re-texturing to match
the surrounding scanner-noise floor. This was a deliberate fix over an earlier square-patch +
alpha-blend version, which produced visually-obvious rectangular artifacts.

- **injection**: blob-shaped patch from a *different* source image, `cv2.seamlessClone(NORMAL_CLONE)`.
- **removal**: `cv2.inpaint(INPAINT_TELEA)` over the blob region, then blended back via soft mask.
- **copy_move**: blob-shaped patch from elsewhere in the *same* image (source patch must be ≥70%
  "tissue" by intensity threshold), `cv2.seamlessClone`.

Ground truth mask = `(soft_blob_mask > 0.5)`.

## 6. Dataset Construction (data/dataset.py)

`CTForgeryDataset(root_dirs=[...])` recursively scans for image files under the given directories.
For every authentic source image found, it generates **4 samples**: 1 authentic (all-zero mask,
label=0) + 3 tampered (one per forgery type, label=1). `train_test_split_dataset()` splits at the
**source-image level** (not sample level) so authentic/tampered siblings of the same source image
never leak across train/test.

## 7. Evaluation Metrics (metrics.py)

- **image_accuracy**: image-level tampered/authentic classification accuracy (derived from pixel
  mask: flagged if >0.5% of pixels exceed probability 0.5).
- **auc_roc**: pixel-level ROC-AUC, pooled across the whole test set.
- **mean_iou** / **mean_f1**: per-image segmentation overlap metrics, averaged.
- **false_positive_rate**: of truly authentic test images, fraction wrongly flagged as tampered.

## 8. Training Configuration (train_detection.py, train_type_classifier.py)

| Setting | Detection models (both) | Type classifier |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.0005 | 0.001 |
| LR schedule | StepLR, halve every 8 epochs | none |
| Batch size | 8 | 16 |
| Epochs | 25 (paper protocol) | up to 30, early stopping patience=5 |
| Loss | Focal+WeightedBCE+Dice | CrossEntropyLoss |
| Regularization | — | gradient clipping (max_norm=1.0) |

## 9. Verification — Real, Non-Fabricated Evidence This Code Runs Correctly

This codebase was executed end-to-end (all 14 files above, plus a Jupyter/Colab notebook wrapping
them) against a **real CT archive**: the Kaggle "Chest CT-Scan images" dataset (1,000 real patient
scans across 4 classes: normal, adenocarcinoma, large cell carcinoma, squamous cell carcinoma),
uploaded by the user as `Chest_CT_archive.zip`.

**Full-scale dataset scan/split** (all 1,000 real images):
```
source images: 1000
total samples: 4000
train samples: 3200 | test samples: 800
scan+split time: 0.33 s
```

**Smoke-test execution** (16 real images subset, 1 epoch each, for fast correctness verification —
not a performance claim, purely a "does every line of code execute without error" check):
```
Source images: 16
Total samples (authentic + 3x tampered): 64
Train samples: 52 | Test samples: 12

[classical] epoch 01/1  train_loss=2.2940  val_loss=2.3072  time=0.1 min
[quantum]   epoch 01/1  train_loss=2.2519  val_loss=2.3096  time=0.2 min

Metric                     Quantum   Classical
image_accuracy              0.2500      0.7500
auc_roc                     0.5095      0.5168
mean_iou                    0.2500      0.1145
mean_f1                     0.2500      0.1986
false_positive_rate         0.0000      1.0000

[type classifier] epoch 01/1  val_accuracy=0.3333
```
Result: **0 errors across all 27 executed code cells.** (These specific metric values are noise —
1 epoch on 16 images is nowhere near convergence — they are included only as proof of successful,
error-free execution, not as a performance result. Real performance numbers require full-scale
training: see Section 10.)

Gradient flow through the quantum circuit was separately confirmed:
```python
loss = quantum_model(x).mean()
loss.backward()
assert quantum_model.quantum_branch.qlayer.weights.grad is not None  # True
```

## 10. What Remains To Produce Publishable Results

This code is complete and correct. To get numbers suitable for a paper:
1. Run `train_detection.py --model quantum --data <real archive path> --epochs 25` and the same
   with `--model classical`, on the full 1,000-image (or combined chest+brain, ~1,257-image) archive.
2. Run `evaluate.py` with both resulting checkpoints to get the final metrics table.
3. Run `train_type_classifier.py` similarly.
4. Compute time estimate (single CPU core, no GPU): quantum model ≈8-10 min/epoch at this scale
   (≈3.5-4 hours for 25 epochs) due to 16 real quantum-circuit simulator calls per image per forward
   pass; classical model ≈2-3 min/epoch (≈1-1.5 hours for 25 epochs). A GPU accelerates the classical
   tensor ops but NOT the quantum circuit itself (PennyLane's `default.qubit` simulator is CPU-bound).

---

## Appendix: Full Source Code

All files below are the complete, exact, tested implementation referenced above.


### `data/noise_residual.py`

```python
"""
noise_residual.py
==================
TUTOR NOTE (read this first if you're new to this):
-----------------------------------------------------
Every camera / scanner sensor has tiny random imperfections. When a CT scanner
takes a picture, the resulting image is not "pure signal" -- it's
    observed_image = true_anatomy + sensor_noise
That sensor_noise is almost invisible to the human eye, but it has a very
consistent statistical "texture" across the whole authentic image, because it
all came from the same physical sensor in one acquisition.

When someone tampers with a region (pastes in a tumor, removes one, copies a
patch), the pasted/edited pixels carry a DIFFERENT noise texture (or none at
all, if it was smoothed/blended). So if we can isolate the noise from the
"true anatomy", the tampered region will look statistically different from
the rest of the noise map. This is exactly the trick forensic researchers use
for photo tampering detection, adapted here for CT scans.

HOW we isolate the noise:
    1. Denoise the image with a wavelet filter -> D(x)  (this approximates the
       "clean anatomy" with noise removed)
    2. Subtract:  R(x) = x - D(x)
    R(x) is called the "noise residual". It's mostly noise, and its local
    statistics change abruptly at tampering boundaries.

We use BayesShrink soft-thresholding (a well-established wavelet denoising
method) via PyWavelets + scikit-image, exactly like the paper specifies.
"""

import numpy as np
import pywt
from skimage.restoration import denoise_wavelet


def extract_noise_residual(image: np.ndarray) -> np.ndarray:
    """
    Compute the noise residual R(x) = x - D(x) for a single grayscale CT image.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, values in [0, 1] (float32). If you pass in a
        uint8 image (0-255), this function will normalize it for you.

    Returns
    -------
    residual : np.ndarray
        2D float32 array, same shape as `image`. This is R(x). It will have
        small positive and negative values clustered around 0.
    """
    img = image.astype(np.float32)

    # If someone passes in an 8-bit image (0-255), normalize to [0, 1].
    # We check the max value rather than dtype, since callers may have
    # already converted dtype without rescaling.
    if img.max() > 1.5:
        img = img / 255.0

    # D(x): wavelet-denoised version using BayesShrink soft thresholding.
    # - wavelet='db4'  : Daubechies-4 wavelet, a common general-purpose choice
    # - mode='soft'    : soft-thresholding (shrinks small wavelet coefficients
    #                    towards zero smoothly, which is what "BayesShrink" uses)
    # - method='BayesShrink' : automatically picks a good threshold per
    #                    wavelet subband instead of us hand-tuning one
    # - rescale_sigma=True : re-estimates the noise sigma properly
    denoised = denoise_wavelet(
        img,
        wavelet="db4",
        mode="soft",
        method="BayesShrink",
        rescale_sigma=True,
    )

    residual = img - denoised
    return residual.astype(np.float32)


def build_two_channel_input(image: np.ndarray) -> np.ndarray:
    """
    Stack [CT image, noise residual] into a 2-channel tensor-ready array.

    This is what actually gets fed into the ResNet18 encoder (which we
    modify to accept 2 input channels instead of the usual 3 for RGB).

    Returns
    -------
    np.ndarray of shape (2, H, W), float32, ready to be wrapped in
    torch.from_numpy(...) inside the Dataset class.
    """
    img = image.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0

    residual = extract_noise_residual(img)

    stacked = np.stack([img, residual], axis=0)  # shape (2, H, W)
    return stacked.astype(np.float32)

```

### `data/forgery_simulation.py`

```python
"""
forgery_simulation.py
======================
TUTOR NOTE:
-----------
There is no public dataset of "real" maliciously-tampered CT scans (that's
the whole point of the paper -- this kind of attack is rare and dangerous,
so nobody has published a labeled dataset of it). So we have to MANUFACTURE
our own tampered training data from authentic CT images.

We implement exactly the three forgery types described in the paper:

1. INJECTION
   Take a tissue patch from a *different* patient's CT scan and merge it
   into the target image using gradient-domain (Poisson) blending, so there
   is no visible seam. This simulates "a tumor was added that wasn't there."

2. REMOVAL
   Take a region of the target image and "heal" it using OpenCV's inpainting
   algorithm (which looks at the surrounding pixels and propagates texture
   inward to fill the hole), then re-texture it to match the local noise
   floor. This simulates "a tumor was erased."

3. COPY-MOVE
   Copy a tissue-dense patch from ONE part of an image and merge it into
   ANOTHER part of the SAME image, again via gradient-domain blending. This
   simulates duplicating tissue to hide or fake something.

For every tampered image, we also generate a BINARY GROUND TRUTH MASK -- a
128x128 array of 0s and 1s where 1 means "this pixel was altered." This mask
is what our U-Net is trained to predict.

------------------------------------------------------------------------
WHY THIS FILE WAS REWRITTEN (read this if you're comparing to an earlier
version): the first version used a hard-edged square patch with only a
thin (6px) blurred border, blended with plain pixel-value alpha blending.
That produces two dead giveaways to the human eye:
  (a) a square/rectangular outline is visible even after blurring a thin
      border, because most of the patch is still a flat, uniform block,
      and
  (b) alpha-blending pixel VALUES only matches brightness at the seam --
      it does not match local image GRADIENTS, so there's a faint but
      visible "step" in shading right at the blend boundary, and the
      pasted content doesn't carry the same fine noise texture as its
      surroundings, so it looks subtly "too smooth."

This version fixes both:
  (a) uses an IRREGULAR, ORGANIC BLOB shape (built from several overlapping
      randomly-placed ellipses) instead of a square, and
  (b) uses OpenCV's `seamlessClone` -- a real Poisson/gradient-domain
      blending algorithm -- which matches gradients across the boundary,
      not just pixel values. This is the standard technique real forensic
      splicing (and real image-editing software) uses to hide seams, which
      is exactly why our detector needs to be trained against it rather
      than against a much-easier-to-spot square patch.
------------------------------------------------------------------------
"""

import random
import numpy as np
import cv2


IMG_SIZE = 128          # all images are resized to 128x128 (per the paper)
PATCH_SIZE = 48         # bounding box for the tampered region (~14% of image area if filled)
TISSUE_DENSITY_THRESHOLD = 0.70  # copy-move source patch must be >=70% tissue


def _to_float01(img: np.ndarray) -> np.ndarray:
    """Ensure image is float32 in [0, 1]."""
    img = img.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    return img


def _to_uint8(img_float01: np.ndarray) -> np.ndarray:
    return np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)


def _random_top_left(img_size: int, patch_size: int, rng: random.Random):
    """Pick a random (row, col) top-left corner so the patch box fits inside the image."""
    max_coord = img_size - patch_size
    r = rng.randint(0, max_coord)
    c = rng.randint(0, max_coord)
    return r, c


def _random_blob_mask(patch_size: int, rng: random.Random,
                       n_lobes: int = 4, min_radius_frac: float = 0.22,
                       max_radius_frac: float = 0.42) -> np.ndarray:
    """
    Build an IRREGULAR, ORGANIC-LOOKING blob mask (not a square!) inside a
    `patch_size` x `patch_size` box, by unioning several randomly placed,
    randomly rotated ellipses ("lobes"). This is what makes the tampered
    region's silhouette look like a plausible anatomical blob (similar to
    how a real lesion or duplicated tissue region would look) instead of an
    obviously artificial rectangle.

    Returns
    -------
    soft_mask : np.ndarray (patch_size, patch_size) float32 in [0, 1],
        already Gaussian-feathered at the edges (no hard boundary at all).
    """
    hard_mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
    center_region = patch_size * 0.5

    for _ in range(n_lobes):
        # Keep lobe centers within the inner ~60% of the box so the union
        # blob stays roughly centered (and doesn't get clipped by the box
        # edge, which would reintroduce a hard straight edge).
        cx = int(center_region + rng.uniform(-0.18, 0.18) * patch_size)
        cy = int(center_region + rng.uniform(-0.18, 0.18) * patch_size)
        rx = int(rng.uniform(min_radius_frac, max_radius_frac) * patch_size)
        ry = int(rng.uniform(min_radius_frac, max_radius_frac) * patch_size)
        angle = rng.uniform(0, 180)
        cv2.ellipse(hard_mask, (cx, cy), (rx, ry), angle, 0, 360, color=1, thickness=-1)

    # Heavy feathering: sigma scaled to patch size so the transition zone is
    # wide relative to the blob (no thin, still-visible border like before).
    soft_mask = hard_mask.astype(np.float32)
    feather_sigma = patch_size * 0.12  # e.g. ~5.8px sigma for a 48px patch
    soft_mask = cv2.GaussianBlur(soft_mask, (0, 0), sigmaX=feather_sigma)
    soft_mask = np.clip(soft_mask, 0, 1)

    # Safety: if random placement produced a near-empty mask, fall back to
    # one centered ellipse so we never hand back an all-zero region.
    if soft_mask.max() < 0.3:
        cv2.ellipse(hard_mask, (patch_size // 2, patch_size // 2),
                    (int(patch_size * 0.3), int(patch_size * 0.3)), 0, 0, 360, 1, -1)
        soft_mask = cv2.GaussianBlur(hard_mask.astype(np.float32), (0, 0), sigmaX=feather_sigma)
        soft_mask = np.clip(soft_mask, 0, 1)

    return soft_mask


def _match_local_noise_texture(blended_img: np.ndarray, original_img: np.ndarray,
                                mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Gradient-domain blending (and inpainting) both tend to produce a region
    that is slightly SMOOTHER than the true scanner noise floor around it --
    which is itself a detectable (and to a human eye, faintly "off-looking")
    artifact. We estimate the local noise standard deviation just OUTSIDE
    the tampered region and inject matching fine-grained noise back into the
    tampered region, weighted by the mask, so the fine texture is consistent
    across the boundary.

    Parameters
    ----------
    blended_img, original_img : np.ndarray (H, W) float32 in [0,1]
    mask : np.ndarray (H, W) float32 in [0,1], soft tampered-region mask
    """
    # Estimate the "true anatomy" via a light blur, then take the residual
    # in a ring just outside the tampered mask as our noise-level estimate.
    denoised_estimate = cv2.GaussianBlur(original_img, (0, 0), sigmaX=1.2)
    residual = original_img - denoised_estimate

    dilated = cv2.dilate((mask > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8))
    ring = (dilated > 0) & (mask < 0.05)
    if ring.sum() > 20:
        local_noise_std = float(residual[ring].std())
    else:
        local_noise_std = float(residual.std())
    local_noise_std = max(local_noise_std, 1e-4)

    noise = np.random.RandomState(rng.randrange(1_000_000)).normal(
        0, local_noise_std, size=blended_img.shape
    ).astype(np.float32)

    out = blended_img + noise * mask  # only add noise inside (and feathered edge of) the region
    return np.clip(out, 0, 1)


def _seamless_merge(dest_img01: np.ndarray, source_img01: np.ndarray,
                     blob_mask: np.ndarray, src_top_left, dst_top_left,
                     patch_size: int) -> np.ndarray:
    """
    Gradient-domain (Poisson) blend of a blob-shaped region from
    `source_img01` (at `src_top_left`) into `dest_img01` (centered at
    `dst_top_left`), using cv2.seamlessClone. Falls back to a heavily
    feathered alpha blend if OpenCV's seamlessClone rejects the geometry
    (it can be picky about masks touching the image border).

    Returns the blended float32 [0,1] image, same shape as dest_img01.
    """
    dest_u8 = cv2.cvtColor(_to_uint8(dest_img01), cv2.COLOR_GRAY2BGR)
    src_u8 = cv2.cvtColor(_to_uint8(source_img01), cv2.COLOR_GRAY2BGR)

    sr, sc = src_top_left
    dr, dc = dst_top_left

    mask_u8 = (blob_mask * 255).astype(np.uint8)
    full_src_mask = np.zeros(src_u8.shape[:2], dtype=np.uint8)
    full_src_mask[sr:sr + patch_size, sc:sc + patch_size] = mask_u8

    center = (dc + patch_size // 2, dr + patch_size // 2)  # (x, y) as OpenCV expects

    try:
        blended_u8 = cv2.seamlessClone(src_u8, dest_u8, full_src_mask, center, cv2.NORMAL_CLONE)
        blended = cv2.cvtColor(blended_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    except cv2.error:
        # Fallback: heavily feathered alpha blend (still MUCH softer than
        # the original square-patch version, since blob_mask is organic
        # and already Gaussian-feathered).
        out = dest_img01.copy()
        src_patch = source_img01[sr:sr + patch_size, sc:sc + patch_size]
        dst_region = out[dr:dr + patch_size, dc:dc + patch_size]
        blended_patch = dst_region * (1 - blob_mask) + src_patch * blob_mask
        out[dr:dr + patch_size, dc:dc + patch_size] = blended_patch
        blended = out

    return blended.astype(np.float32)


def make_injection(target_img: np.ndarray, donor_img: np.ndarray, rng: random.Random):
    """
    Merge a tissue-dense patch from `donor_img` (a *different* patient's
    scan) into `target_img` using an irregular blob shape and Poisson
    (gradient-domain) blending, then re-texture with matched local noise.

    Returns
    -------
    tampered_img : np.ndarray (H, W) float32 in [0,1]
    mask         : np.ndarray (H, W) uint8, 1 where tampered (soft mask thresholded at 0.5)
    """
    target_img = _to_float01(target_img)
    donor_img = _to_float01(donor_img)

    r, c = _random_top_left(IMG_SIZE, PATCH_SIZE, rng)
    dr, dc = _random_top_left(IMG_SIZE, PATCH_SIZE, rng)

    blob_mask = _random_blob_mask(PATCH_SIZE, rng)

    tampered_img = _seamless_merge(target_img, donor_img, blob_mask,
                                    src_top_left=(dr, dc), dst_top_left=(r, c),
                                    patch_size=PATCH_SIZE)

    full_mask_soft = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    full_mask_soft[r:r + PATCH_SIZE, c:c + PATCH_SIZE] = blob_mask

    tampered_img = _match_local_noise_texture(tampered_img, target_img, full_mask_soft, rng)

    mask = (full_mask_soft > 0.5).astype(np.uint8)
    return tampered_img.astype(np.float32), mask


def make_removal(target_img: np.ndarray, rng: random.Random):
    """
    "Heal" an irregular blob-shaped region of `target_img` using OpenCV
    inpainting (Telea's algorithm), then re-texture the healed region so its
    fine noise statistics match the surrounding tissue (inpainting alone
    tends to produce an overly-smooth patch, which is itself a giveaway).

    NOTE: the paper text says "INPAINT_TELIA" -- the correct OpenCV constant
    is cv2.INPAINT_TELEA (Telea, 2004). We use the correctly-spelled,
    functioning constant here.
    """
    target_img = _to_float01(target_img)
    r, c = _random_top_left(IMG_SIZE, PATCH_SIZE, rng)

    blob_mask = _random_blob_mask(PATCH_SIZE, rng)
    full_mask_soft = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    full_mask_soft[r:r + PATCH_SIZE, c:c + PATCH_SIZE] = blob_mask

    img_uint8 = _to_uint8(target_img)
    inpaint_mask_uint8 = (full_mask_soft > 0.15).astype(np.uint8) * 255

    healed_uint8 = cv2.inpaint(img_uint8, inpaint_mask_uint8, inpaintRadius=5,
                                flags=cv2.INPAINT_TELEA)
    healed_img = healed_uint8.astype(np.float32) / 255.0

    # Feather the inpainted result back onto the original using the SOFT
    # blob mask (not the hard binarized one), so the healed region blends
    # smoothly at its (already organic) boundary rather than having its own
    # hard edge from the inpainting mask.
    blended = target_img * (1 - full_mask_soft) + healed_img * full_mask_soft

    blended = _match_local_noise_texture(blended, target_img, full_mask_soft, rng)

    mask = (full_mask_soft > 0.5).astype(np.uint8)
    return blended.astype(np.float32), mask


def _tissue_density(patch: np.ndarray, threshold: float = 0.15) -> float:
    """
    Fraction of pixels in `patch` that count as "tissue" (i.e., not just dark
    background). We use a simple intensity threshold: pixels brighter than
    `threshold` (on a 0-1 scale) count as tissue. Good enough for CT slices
    where background/air is near-black.
    """
    return float((patch > threshold).mean())


def make_copy_move(target_img: np.ndarray, rng: random.Random, max_tries: int = 30):
    """
    Copy a tissue-dense, blob-shaped patch from one location in `target_img`
    and merge it into another location of the SAME image using Poisson
    (gradient-domain) blending.
    """
    target_img = _to_float01(target_img)

    # Find a source patch that is at least 70% tissue (per the paper).
    source_patch = None
    src_r = src_c = 0
    for _ in range(max_tries):
        src_r, src_c = _random_top_left(IMG_SIZE, PATCH_SIZE, rng)
        candidate = target_img[src_r:src_r + PATCH_SIZE, src_c:src_c + PATCH_SIZE]
        if _tissue_density(candidate) >= TISSUE_DENSITY_THRESHOLD:
            source_patch = candidate.copy()
            break
    if source_patch is None:
        # Fall back to whatever the last candidate was, so training never crashes.
        source_patch = target_img[src_r:src_r + PATCH_SIZE, src_c:src_c + PATCH_SIZE].copy()

    # Pick a destination location, far enough from the source, for the paste.
    dst_r, dst_c = src_r, src_c
    for _ in range(max_tries):
        dst_r, dst_c = _random_top_left(IMG_SIZE, PATCH_SIZE, rng)
        if abs(dst_r - src_r) > PATCH_SIZE // 2 or abs(dst_c - src_c) > PATCH_SIZE // 2:
            break

    blob_mask = _random_blob_mask(PATCH_SIZE, rng)

    tampered_img = _seamless_merge(target_img, target_img, blob_mask,
                                    src_top_left=(src_r, src_c), dst_top_left=(dst_r, dst_c),
                                    patch_size=PATCH_SIZE)

    full_mask_soft = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    full_mask_soft[dst_r:dst_r + PATCH_SIZE, dst_c:dst_c + PATCH_SIZE] = blob_mask

    tampered_img = _match_local_noise_texture(tampered_img, target_img, full_mask_soft, rng)

    mask = (full_mask_soft > 0.5).astype(np.uint8)
    return tampered_img.astype(np.float32), mask


FORGERY_TYPES = ["injection", "removal", "copy_move"]


def make_random_forgery(target_img: np.ndarray, donor_img: np.ndarray, forgery_type: str,
                         rng: random.Random):
    """Dispatch to the right forgery function by name. Returns (tampered_img, mask)."""
    if forgery_type == "injection":
        return make_injection(target_img, donor_img, rng)
    elif forgery_type == "removal":
        return make_removal(target_img, rng)
    elif forgery_type == "copy_move":
        return make_copy_move(target_img, rng)
    else:
        raise ValueError(f"Unknown forgery_type: {forgery_type}")

```

### `data/dataset.py`

```python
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

```

### `models/backbone.py`

```python
"""
backbone.py
===========
TUTOR NOTE:
-----------
This file holds the two parts of the network that are IDENTICAL between the
quantum model and the classical baseline: the ResNet18 encoder (which turns
a 128x128 image into a compact feature map) and the U-Net decoder (which
turns that feature map back into a 128x128 tampering probability map).

Only the middle "spatial branch" differs between the two models (quantum vs
classical) -- see quantum_branch.py / classical_branch.py. Keeping the
encoder and decoder byte-for-byte identical between both models is what
makes the eventual quantum-vs-classical comparison fair.

--- ResNet18 encoder, briefly ---
ResNet ("Residual Network") is a classic CNN architecture. Its key trick is
the "residual connection": instead of a layer learning a full transformation
y = f(x), it learns a small correction y = x + f(x). This makes very deep
networks much easier to train because gradients can flow through the "+x"
shortcut path even if f(x) is hard to learn early in training.

ResNet18 = 18 weight-layers, organized into an initial conv + 4 stages
("layer1..layer4"), each stage made of "BasicBlock"s (2 convs + a residual
shortcut). We use it here NOT pretrained (medical grayscale+noise-residual
input is very different from ImageNet RGB photos), and we swap the very
first conv layer to accept 2 input channels (CT image + noise residual)
instead of the usual 3 (RGB).

After all 4 stages, a 128x128 input has been downsampled by a factor of 32
(224->7 is standard ImageNet sizing; for our 128x128 input we get a 4x4
output), giving us the (batch, 512, 4, 4) feature map the paper describes.

--- U-Net decoder, briefly ---
U-Net is the standard architecture for turning a compressed feature map back
into a pixel-wise prediction (originally designed for biomedical image
segmentation, which is a nice fit here). It upsamples step by step
(transpose convolutions double the spatial size each time), and at each
resolution it concatenates ("skip connection") the matching-resolution
features saved from the encoder. This lets the decoder combine both:
  - high-level "what is this" semantic information (from deep layers)
  - low-level "exactly where are the edges" spatial detail (from the skip
    connections, taken straight from the encoder before it lost resolution)
"""

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ResNet18Encoder2Channel(nn.Module):
    """
    ResNet18 encoder modified to accept a 2-channel input (CT + noise
    residual) instead of standard 3-channel RGB. Returns the final 4x4
    feature map PLUS the intermediate feature maps needed for U-Net skip
    connections.
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        resnet = tv_models.resnet18(weights=None if not pretrained else "IMAGENET1K_V1")

        # --- Swap the first conv layer: 3 input channels -> 2 ---
        old_conv = resnet.conv1
        new_conv = nn.Conv2d(
            in_channels=2,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        # If using pretrained weights, average the original 3-channel filters
        # down to 2 channels so early training isn't starting from scratch.
        if pretrained:
            with torch.no_grad():
                new_conv.weight[:, 0:1] = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 1:2] = old_conv.weight.mean(dim=1, keepdim=True)
        resnet.conv1 = new_conv

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # /2 resolution
        self.maxpool = resnet.maxpool                                     # /4 resolution
        self.layer1 = resnet.layer1  # /4,  64 channels
        self.layer2 = resnet.layer2  # /8,  128 channels
        self.layer3 = resnet.layer3  # /16, 256 channels
        self.layer4 = resnet.layer4  # /32, 512 channels  <-- this is "e4" (4x4 for 128 input)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : (B, 2, 128, 128)

        Returns
        -------
        e4 : (B, 512, 4, 4)   final feature map (what the spatial branch operates on)
        skips : dict of intermediate feature maps, used by the U-Net decoder:
            "s0": (B, 64,  64, 64)   after stem, before maxpool
            "s1": (B, 64,  32, 32)   after layer1
            "s2": (B, 128, 16, 16)   after layer2
            "s3": (B, 256, 8,  8)    after layer3
        """
        s0 = self.stem(x)          # (B, 64, 64, 64)
        x = self.maxpool(s0)       # (B, 64, 32, 32)
        s1 = self.layer1(x)        # (B, 64, 32, 32)
        s2 = self.layer2(s1)       # (B, 128, 16, 16)
        s3 = self.layer3(s2)       # (B, 256, 8, 8)
        e4 = self.layer4(s3)       # (B, 512, 4, 4)

        skips = {"s0": s0, "s1": s1, "s2": s2, "s3": s3}
        return e4, skips


class UpBlock(nn.Module):
    """One U-Net decoder stage: transpose-conv upsample -> concat skip -> conv -> BN -> ReLU."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class UNetDecoder(nn.Module):
    """
    Five upsampling blocks: 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128,
    with skip connections at every matching resolution, ending in a 1x1 conv
    + sigmoid to produce the final pixel-wise tampering probability map.
    """

    def __init__(self):
        super().__init__()
        # Stage shapes (in_channels, skip_channels, out_channels):
        self.up1 = UpBlock(512, 256, 256)  # 4x4   -> 8x8,   skip = s3 (256ch, 8x8)
        self.up2 = UpBlock(256, 128, 128)  # 8x8   -> 16x16, skip = s2 (128ch, 16x16)
        self.up3 = UpBlock(128, 64, 64)    # 16x16 -> 32x32, skip = s1 (64ch, 32x32)
        self.up4 = UpBlock(64, 64, 32)     # 32x32 -> 64x64, skip = s0 (64ch, 64x64)
        self.up5 = UpBlock(32, 0, 16)      # 64x64 -> 128x128, no skip available (input res)

        self.final = nn.Sequential(
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, e4: torch.Tensor, skips: dict) -> torch.Tensor:
        x = self.up1(e4, skips["s3"])   # -> (B,256,8,8)
        x = self.up2(x, skips["s2"])    # -> (B,128,16,16)
        x = self.up3(x, skips["s1"])    # -> (B,64,32,32)
        x = self.up4(x, skips["s0"])    # -> (B,32,64,64)
        x = self.up5(x, None)           # -> (B,16,128,128)
        out = self.final(x)             # -> (B,1,128,128), values in [0,1]
        return out

```

### `models/quantum_branch.py`

```python
"""
quantum_branch.py
==================
TUTOR NOTE (quantum computing, explained from zero):
-----------------------------------------------------
A "qubit" is the quantum version of a classical bit. A classical bit is 0 or
1. A qubit can be in a mix ("superposition") of 0 and 1 at the same time,
described by a point on a sphere (the "Bloch sphere"). We have 4 qubits here,
so the joint system lives in a 2^4 = 16-dimensional space -- much richer than
4 classical numbers.

What our circuit does, step by step, for ONE spatial location (a length-4
feature vector coming out of the CNN):

 1. ANGLE EMBEDDING (classical -> quantum):
    We take the 4 classical numbers and use each one as a rotation angle
    (around the Y axis of the Bloch sphere) for one qubit. This "loads" our
    classical feature vector into the quantum state. This is the ONLY step
    where classical information enters the circuit.

 2. QUANTUM FOURIER TRANSFORM (QFT):
    This is the quantum analogue of the classical Fourier Transform. Just
    like a classical FFT re-expresses a signal in terms of frequencies, the
    QFT re-expresses our quantum state in a "frequency basis" over the
    qubits. It mixes information across all 4 qubits via entangling gates
    (in PennyLane, `qml.QFT` implements this exactly, not an approximation).
    This is the step the paper calls "Quantum Fourier Transform" -- it lets
    the circuit look at spatial-frequency-like patterns in the 4 encoded
    features, similar to how JPEG/DCT compression looks at frequency content
    of an image block.

 3. VARIATIONAL QUANTUM CIRCUIT (VQC) -- the "trainable" part:
    We apply `qml.BasicEntanglerLayers`, which stacks layers of:
        - RX rotations (each with a *trainable* angle, like a weight in a
          neural network)
        - CNOT gates in a ring pattern (entangling neighboring qubits)
    These trainable angles are optimized by backpropagation exactly like the
    weights of a normal PyTorch layer -- PennyLane's TorchLayer makes the
    whole circuit differentiable and pluggable into `nn.Module`.

 4. MEASUREMENT:
    We measure the expectation value of the Pauli-Z operator on each qubit.
    This collapses the quantum information back into 4 classical numbers,
    each roughly in [-1, 1]. These 4 numbers are what continue through the
    rest of the (classical) neural network.

WHY RUN THIS PER SPATIAL LOCATION INSTEAD OF ONCE GLOBALLY?
If you only ran one quantum circuit for the WHOLE image (collapsing all
pixels into a single vector first), the output would be a single set of 4
numbers -- the same correction gets broadcast everywhere, with zero spatial
information. That cannot help localize WHERE tampering occurred. By running
16 independent circuit *evaluations* (one per 4x4 grid cell), each grid cell
gets a quantum-processed feature that depends on what's actually happening at
that location -- which is what lets the U-Net decoder later produce a
pixel-level tampering map instead of a single yes/no answer.

IMPLEMENTATION NOTE ON WEIGHT SHARING:
We use ONE shared set of trainable circuit weights across all 16 locations
(like a convolution kernel is shared across spatial positions). This keeps
the parameter count small and is the natural quantum analogue of a "1x1
convolution" applied per-location. The circuit is invoked 16 times per image
per forward pass (matching the paper's stated 16 quantum-circuit calls).
"""

import pennylane as qml
import torch
import torch.nn as nn

N_QUBITS = 4
N_VQC_LAYERS = 3  # "three layers of BasicEntanglerLayers" per the paper


def build_qft_vqc_qnode():
    """
    Construct the PennyLane QNode implementing:
        AngleEmbedding -> QFT -> BasicEntanglerLayers(3 layers) -> PauliZ measurements

    Returns a QNode function; wrap it in qml.qnn.TorchLayer to use inside
    a PyTorch nn.Module.
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # --- Step 1: classical -> quantum embedding ---
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")

        # --- Step 2: real, exact Quantum Fourier Transform ---
        qml.QFT(wires=range(N_QUBITS))

        # --- Step 3: trainable Variational Quantum Circuit ---
        qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))

        # --- Step 4: measurement -> back to classical numbers ---
        return [qml.expval(qml.PauliZ(w)) for w in range(N_QUBITS)]

    return circuit


class SpatialQuantumBranch(nn.Module):
    """
    Applies the QFT+VQC quantum circuit independently at each spatial
    location of a (B, 512, 4, 4) feature map, and returns a quantum-enhanced
    feature map of the same shape, added residually to the input.
    """

    def __init__(self, in_channels: int = 512, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size

        # 1x1 conv: compress 512 channels -> 4 (one value per qubit)
        self.compress = nn.Conv2d(in_channels, N_QUBITS, kernel_size=1)

        # The quantum circuit itself, wrapped as a differentiable torch layer.
        circuit = build_qft_vqc_qnode()
        weight_shapes = {"weights": (N_VQC_LAYERS, N_QUBITS)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # 1x1 conv: expand quantum output (4 channels) back to 512 channels
        self.expand = nn.Conv2d(N_QUBITS, in_channels, kernel_size=1)

    def forward(self, e4: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        e4 : torch.Tensor, shape (B, 512, 4, 4)
            The ResNet18 encoder's final spatial feature map.

        Returns
        -------
        torch.Tensor, shape (B, 512, 4, 4)
            e4 + quantum-processed correction (residual connection).
        """
        B, C, H, W = e4.shape
        assert H == self.grid_size and W == self.grid_size, \
            f"Expected a {self.grid_size}x{self.grid_size} feature grid, got {H}x{W}"

        compressed = self.compress(e4)  # (B, 4, 4, 4)

        # Reshape so every one of the B*H*W spatial locations becomes its own
        # length-4 vector, i.e. one "sample" fed through the shared quantum
        # circuit. TorchLayer batches this automatically along dim 0.
        flat = compressed.permute(0, 2, 3, 1).reshape(B * H * W, N_QUBITS)  # (B*16, 4)

        # Angle embedding expects bounded inputs; squash with tanh * pi so
        # rotation angles stay in a sensible, non-wrapping range.
        flat = torch.tanh(flat) * torch.pi

        quantum_out = self.qlayer(flat)  # (B*16, 4), real-valued expectation values

        # Reassemble back into the spatial grid.
        quantum_grid = quantum_out.reshape(B, H, W, N_QUBITS).permute(0, 3, 1, 2)  # (B,4,4,4)

        expanded = self.expand(quantum_grid)  # (B, 512, 4, 4)

        # Residual connection: quantum branch REFINES e4, it doesn't replace it.
        return e4 + expanded

```

### `models/classical_branch.py`

```python
"""
classical_branch.py
====================
TUTOR NOTE:
-----------
To honestly claim "quantum helps," you cannot compare against a weak or
unfair classical baseline. This module is the classical drop-in replacement
for SpatialQuantumBranch, built to have the SAME spatial design (per-location
processing across the 4x4 grid), so the only thing that differs is HOW each
location's 4 numbers get processed:

    Quantum branch : AngleEmbedding -> QFT -> trainable VQC -> PauliZ measure
    Classical branch: 1x1 conv -> classical FFT magnitude -> 2 dense (tanh) layers

This mirrors the paper's own baseline design decision: an earlier "global
pooling" classical baseline was replaced with this per-location version
specifically because a global-vs-spatial mismatch would have made ANY
performance difference meaningless (you wouldn't know if it came from
"quantum vs classical" or just "spatial vs non-spatial" processing).
"""

import torch
import torch.nn as nn

N_FEATURES = 4  # matches N_QUBITS in the quantum branch, for fair comparison


class ClassicalFourierMLP(nn.Module):
    """
    Per-location classical processing block:
        1x1 conv (done outside, see ClassicalSpatialBranch)
        -> classical FFT magnitude (frequency-domain features, the classical
           analogue of what the QFT step does)
        -> Dense(4->8) + tanh -> Dense(8->4) + tanh
    """

    def __init__(self, n_features: int = N_FEATURES, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 4) real-valued features for N spatial locations (flattened batch*H*W)

        # Classical Fourier transform magnitude -- the direct classical
        # analogue of the QFT step in the quantum branch. torch.fft.fft
        # operates on the last dimension (our 4 "qubit-slot" features).
        freq = torch.fft.fft(x.to(torch.complex64), dim=-1)
        mag = freq.abs()  # (N, 4), real-valued magnitude spectrum

        out = torch.tanh(self.fc1(mag))
        out = torch.tanh(self.fc2(out))
        return out


class ClassicalSpatialBranch(nn.Module):
    """
    Classical counterpart of SpatialQuantumBranch. Same in/out shapes,
    same 4x4 spatial per-location design, same residual connection --
    only the per-location processing differs (classical FFT + MLP instead
    of QFT + trainable quantum circuit).
    """

    def __init__(self, in_channels: int = 512, grid_size: int = 4):
        super().__init__()
        self.grid_size = grid_size
        self.compress = nn.Conv2d(in_channels, N_FEATURES, kernel_size=1)
        self.fourier_mlp = ClassicalFourierMLP(N_FEATURES)
        self.expand = nn.Conv2d(N_FEATURES, in_channels, kernel_size=1)

    def forward(self, e4: torch.Tensor) -> torch.Tensor:
        B, C, H, W = e4.shape
        assert H == self.grid_size and W == self.grid_size

        compressed = self.compress(e4)  # (B, 4, 4, 4)
        flat = compressed.permute(0, 2, 3, 1).reshape(B * H * W, N_FEATURES)

        processed = self.fourier_mlp(flat)  # (B*16, 4)

        grid = processed.reshape(B, H, W, N_FEATURES).permute(0, 3, 1, 2)  # (B,4,4,4)
        expanded = self.expand(grid)  # (B, 512, 4, 4)

        return e4 + expanded

```

### `models/qft_vqc_net.py`

```python
"""
qft_vqc_net.py
===============
This is the full quantum-enhanced model described in the paper:

    Input (2, 128, 128)
        |
        v
    ResNet18Encoder2Channel  ---->  e4: (512, 4, 4)  + skip connections
        |
        v
    SpatialQuantumBranch (QFT + VQC, run at each of the 16 grid cells)
        |
        v
    quantum-enhanced e4': (512, 4, 4)
        |
        v
    UNetDecoder (5 upsampling stages with skip connections)
        |
        v
    Output: (1, 128, 128) pixel-wise tampering probability map
"""

import torch
import torch.nn as nn

from models.backbone import ResNet18Encoder2Channel, UNetDecoder
from models.quantum_branch import SpatialQuantumBranch


class QFTVQCNet(nn.Module):
    def __init__(self, pretrained_encoder: bool = False):
        super().__init__()
        self.encoder = ResNet18Encoder2Channel(pretrained=pretrained_encoder)
        self.quantum_branch = SpatialQuantumBranch(in_channels=512, grid_size=4)
        self.decoder = UNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 2, 128, 128) -- [CT image, noise residual]
        returns : (B, 1, 128, 128) tampering probability map, values in [0,1]
        """
        e4, skips = self.encoder(x)
        e4_quantum = self.quantum_branch(e4)
        out = self.decoder(e4_quantum, skips)
        return out

```

### `models/classical_baseline.py`

```python
"""
classical_baseline.py
======================
The "fair fight" baseline: byte-for-byte identical encoder and decoder to
QFTVQCNet, with ONLY the spatial branch swapped from quantum to classical
(1x1 conv -> classical FFT magnitude -> 2 dense/tanh layers). Any accuracy
difference between this model and QFTVQCNet can therefore be attributed to
the quantum-vs-classical processing choice, not to some other architectural
advantage.
"""

import torch
import torch.nn as nn

from models.backbone import ResNet18Encoder2Channel, UNetDecoder
from models.classical_branch import ClassicalSpatialBranch


class ClassicalBaselineNet(nn.Module):
    def __init__(self, pretrained_encoder: bool = False):
        super().__init__()
        self.encoder = ResNet18Encoder2Channel(pretrained=pretrained_encoder)
        self.classical_branch = ClassicalSpatialBranch(in_channels=512, grid_size=4)
        self.decoder = UNetDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e4, skips = self.encoder(x)
        e4_classical = self.classical_branch(e4)
        out = self.decoder(e4_classical, skips)
        return out

```

### `models/type_classifier.py`

```python
"""
type_classifier.py
===================
TUTOR NOTE:
-----------
This module is deliberately SEPARATE from the quantum detection model. Once
QFTVQCNet has produced a tampering mask, we:
    1. Find the mask's "center of mass" (the average x,y position of all
       pixels flagged as tampered) -- this tells us roughly WHERE the
       suspicious region is.
    2. Crop a 64x64 patch of the ORIGINAL CT image centered there.
    3. Feed that raw patch into this classifier, which decides whether the
       tampering looks like an injection, a removal, or a copy-move.

Why raw CT patches only (no noise residual, no quantum branch)? Because the
question here is different: detection/localization asks "does the noise
fingerprint break down here?" (which is what the residual+quantum pipeline
is great at). Type classification asks "what does the tampered *content*
look like structurally?" -- injected foreign tissue, a smoothed-over healed
region, or a duplicated patch each leave different VISUAL patterns in the
raw image, which a plain CNN can pick up without needing the noise/quantum
machinery.

Architecture: 4 convolutional blocks (Conv -> BatchNorm -> ReLU -> MaxPool),
each block doubling the channel count, followed by global average pooling
and a small fully-connected classifier head with dropout for regularization.
"""

import torch
import torch.nn as nn

CLASS_NAMES = ["injection", "removal", "copy_move"]
PATCH_SIZE = 64


def crop_patch_from_mask(image: torch.Tensor, mask: torch.Tensor, patch_size: int = PATCH_SIZE):
    """
    Given a full CT image (H, W) and a predicted/ground-truth mask (H, W),
    crop a `patch_size` x `patch_size` region centered on the mask's
    center of mass. Pads at the borders if the crop would go out of bounds.

    Parameters
    ----------
    image : torch.Tensor (H, W), single-channel CT image
    mask  : torch.Tensor (H, W), values in [0,1] (probabilities or binary)

    Returns
    -------
    patch : torch.Tensor (patch_size, patch_size)
    """
    H, W = image.shape
    ys, xs = torch.where(mask > 0.5)

    if len(ys) == 0:
        # No tampering detected -- fall back to the image center.
        cy, cx = H // 2, W // 2
    else:
        cy = int(ys.float().mean().item())
        cx = int(xs.float().mean().item())

    half = patch_size // 2
    top = max(0, min(H - patch_size, cy - half))
    left = max(0, min(W - patch_size, cx - half))

    # If the image is smaller than patch_size, pad it first (defensive, not
    # expected for our 128x128 pipeline where patch_size=64 always fits).
    if H < patch_size or W < patch_size:
        pad_h = max(0, patch_size - H)
        pad_w = max(0, patch_size - W)
        image = torch.nn.functional.pad(image, (0, pad_w, 0, pad_h))
        top, left = 0, 0

    patch = image[top:top + patch_size, left:left + patch_size]
    return patch


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class BetterTypeClassifier(nn.Module):
    """
    4-block CNN: 1 -> 16 -> 32 -> 64 -> 128 channels, each block halving
    spatial resolution (64 -> 32 -> 16 -> 8 -> 4), followed by global average
    pooling and a dropout-regularized dense head producing 3 class logits.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.block1 = ConvBlock(in_channels, 16)   # 64 -> 32
        self.block2 = ConvBlock(16, 32)             # 32 -> 16
        self.block3 = ConvBlock(32, 64)              # 16 -> 8
        self.block4 = ConvBlock(64, 128)             # 8 -> 4

        self.global_pool = nn.AdaptiveAvgPool2d(1)   # 4x4 -> 1x1, size-agnostic
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 64, 64) -> returns (B, 3) raw class logits (use CrossEntropyLoss)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x)
        return self.classifier(x)

```

### `losses.py`

```python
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

```

### `metrics.py`

```python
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

```

### `train_detection.py`

```python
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

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.qft_vqc_net import QFTVQCNet
from models.classical_baseline import ClassicalBaselineNet
from losses import CombinedSegmentationLoss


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
    parser.add_argument("--quick_test", action="store_true",
                         help="Run 1 epoch on a small subset, to sanity-check the pipeline.")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = get_device()
    print(f"[info] using device: {device}")

    print("[info] scanning dataset and building authentic + tampered samples...")
    dataset = CTForgeryDataset(root_dirs=args.data)
    train_ds, test_ds = train_test_split_dataset(dataset, test_fraction=0.2)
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
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.model}_detection_best.pt")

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
                        "model_name": args.model}, ckpt_path)
            print(f"[info] new best checkpoint saved -> {ckpt_path}")

    print(f"[done] best val_loss={best_val_loss:.4f}, checkpoint at {ckpt_path}")


if __name__ == "__main__":
    main()

```

### `train_type_classifier.py`

```python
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

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import CTForgeryDataset, train_test_split_dataset
from models.type_classifier import BetterTypeClassifier, crop_patch_from_mask, CLASS_NAMES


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
    parser.add_argument("--checkpoint_path", type=str,
                         default="checkpoints/type_classifier_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] using device: {device}")

    dataset = CTForgeryDataset(root_dirs=args.data)
    train_ds, test_ds = train_test_split_dataset(dataset, test_fraction=0.2)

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

    torch.save({"model_state_dict": best_state, "val_accuracy": best_val_acc},
               args.checkpoint_path)
    print(f"[done] best val_accuracy={best_val_acc:.4f}, checkpoint at {args.checkpoint_path}")


if __name__ == "__main__":
    main()

```

### `evaluate.py`

```python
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

```
