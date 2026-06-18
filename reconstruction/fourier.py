import numpy as np
from scipy.ndimage import gaussian_filter


def reconstruct_fourier(noisy_fft):
    """
    Baseline inverse Fourier reconstruction.
    """
    return np.abs(np.fft.ifft2(noisy_fft))


def reconstruct_filtered(noisy_fft, smoothness):
    """
    Filtered reconstruction using smoothing and sharpening.
    """
    base = np.abs(np.fft.ifft2(noisy_fft))
    smoothed = gaussian_filter(base, sigma=smoothness)

    # Sharpen by adding high-frequency detail back
    sharpened = base + (base - smoothed)

    return np.clip(sharpened, 0, None)


def reconstruct_iterative(noisy_fft, mask, iterations):
    """
    Simple data-consistency iterative reconstruction.

    Instead of cheating with the ground truth, it repeatedly:
    guesses an image and transforms it into Fourier spaceand replaces measured Fourier points with real sampled data and 
    transforms back into image space
    """
    estimate = np.zeros_like(np.abs(np.fft.ifft2(noisy_fft)))

    for _ in range(iterations):
        estimate_fft = np.fft.fft2(estimate)

        # Force known measured data to remain consistent
        estimate_fft[mask == 1] = noisy_fft[mask == 1]

        estimate = np.abs(np.fft.ifft2(estimate_fft))

    return estimate