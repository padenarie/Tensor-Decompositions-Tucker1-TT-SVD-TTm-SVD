import numpy as np

def rgb2gray(img_rgb: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to grayscale by averaging the RGB channels.
    Args:
        img_rgb (np.ndarray): Input RGB image array.
    Returns:
        np.ndarray: Grayscale image array.
    """
    return np.dot(img_rgb[...,:3], [1/3, 1/3, 1/3])