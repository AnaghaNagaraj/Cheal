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
