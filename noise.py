import numpy as np

def add_noise(sampled_fft, noise_level):
    noise = (
        np.random.randn(*sampled_fft.shape)
        + 1j * np.random.randn(*sampled_fft.shape)
    ) * noise_level

    return sampled_fft + noise