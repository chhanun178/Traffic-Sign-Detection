import cv2
import numpy as np


def apply_gamma_correction(image_bgr: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Brighten low-light nighttime images using a gamma lookup table."""
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image_bgr, table)


def apply_clahe_lab(
    image_bgr: np.ndarray, clip_limit: float = 2.5, tile_grid_size: tuple = (8, 8)
) -> np.ndarray:
    """Enhance local contrast on the L-channel in LAB space to preserve sign colors."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_night_image(
    image_bgr: np.ndarray, gamma: float = 1.4, clip_limit: float = 2.5
) -> np.ndarray:
    """Full nighttime enhancement pipeline: denoise -> gamma -> CLAHE."""
    denoised = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=50, sigmaSpace=50)
    brightened = apply_gamma_correction(denoised, gamma=gamma)
    enhanced = apply_clahe_lab(brightened, clip_limit=clip_limit)
    return enhanced