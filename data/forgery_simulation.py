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
