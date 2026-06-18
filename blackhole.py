import numpy as np

def generate_black_hole(size=128, asymmetry=0.6):
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(x, y)

    r = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)

    ring = np.exp(-((r - 0.52) ** 2) * 35)

    beaming = 1 + asymmetry * np.cos(theta - 0.4)

    shadow = 1 - np.exp(-(r**2) * 18)

    image = ring * beaming * shadow

    image = np.clip(image, 0, None)
    return image / image.max()


   
    ###Generates a simplified black-hole-like image

    ##this helps keeps my original ring structure but adds optional brightness asymmetry
    ###inspired by relativistic beaming from the EHT M87 image!!!