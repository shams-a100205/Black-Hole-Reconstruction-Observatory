import numpy as np


def compute_error(reconstructed, ground_truth):

    raw_error = np.abs(reconstructed - ground_truth)

    scale = np.max(ground_truth)
    normalised_error = raw_error / (scale + 1e-6)

    return normalised_error


def mse(reconstructed, ground_truth):
    """
    Mean Squared Error.
    Lower = closer to ground truth.
    """
    return np.mean((reconstructed - ground_truth) ** 2)


def misleading_regions(reconstructed, error_map):
    """
    Finds regions that appear visually strong/detail-heavy but are also wrong.
    """
    high_detail = reconstructed > np.percentile(reconstructed, 90)
    high_error = error_map > np.percentile(error_map, 90)
    return high_detail & high_error


def reliability_score(mean_error, uncertainty, uv_score):
    """
    Combines:
    - image error
    - ensemble uncertainty
    - u-v constraint coverage

    Higher = more reliablee
    """
    error_component = np.exp(-mean_error * 5)
    uncertainty_component = np.exp(-uncertainty * 5)

    score = error_component * uncertainty_component * uv_score

    return float(np.clip(score, 0, 1))