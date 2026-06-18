import numpy as np


def radial_mask(shape, num_lines, rotation=0.0):
    """
    simukates sparse u-v coverage from telescope baselines.
    white points/lines represent measured Fourier components.
    """
    mask = np.zeros(shape)
    center = shape[0] // 2
    angles = np.linspace(0, np.pi, num_lines) + rotation

    for angle in angles:
        for radius in range(shape[0]):
            x = int(center + radius * np.cos(angle))
            y = int(center + radius * np.sin(angle))

            if 0 <= x < shape[0] and 0 <= y < shape[1]:
                mask[y, x] = 1

                # Conjugate symmetry for real image Fourier transforms
                mirror_x = shape[1] - x - 1
                mirror_y = shape[0] - y - 1
                mask[mirror_y, mirror_x] = 1

    return mask


def apply_sampling(image, mask):
    """
    Converts the image into Fourier space and keeps only measured u-v samples.
    """
    fft = np.fft.fft2(image)
    sampled_fft = fft * mask
    return sampled_fft


def uv_correlation_overlay(mask, correlation_radius=4, stride=6):
    """
    PRIMO-inspired visualisation:
    sampled Fourier points constrain nearby regions because compact images
    create correlated Fourier components.

    stride prevents the overlay from becoming completely filled when the
    sampling mask contains continuous lines.
    """
    overlay = np.zeros_like(mask)

    measured_points = np.argwhere(mask > 0)

    # Use only every Nth measured point so circles do not cover everything
    measured_points = measured_points[::stride]

    height, width = mask.shape

    for y, x in measured_points:
        y_min = max(0, y - correlation_radius)
        y_max = min(height, y + correlation_radius + 1)
        x_min = max(0, x - correlation_radius)
        x_max = min(width, x + correlation_radius + 1)

        yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
        circle = (yy - y) ** 2 + (xx - x) ** 2 <= correlation_radius ** 2
        overlay[y_min:y_max, x_min:x_max][circle] = 1

    return overlay


def classify_uv_regions(mask, correlation_overlay):
    """
    Classifies Fourier space into:
    2 = directly measured
    1 = inferred / correlated region
    0 = weakly constrained gap
    """
    regions = np.zeros_like(mask)
    regions[correlation_overlay > 0] = 1
    regions[mask > 0] = 2
    return regions


def uv_constraint_score(mask, correlation_overlay):
    """
    Percentage of Fourier space that is either directly measured or
    nearby enough to measured points to be partially constrained.
    """
    constrained_pixels = np.sum(correlation_overlay > 0)
    total_pixels = correlation_overlay.size
    return constrained_pixels / total_pixels
