from __future__ import annotations

import cv2
import numpy as np

ROI_MARGIN = 16


def find_fabric_x0(gray: np.ndarray, margin: int = ROI_MARGIN, min_contrast: float = 40.0,
                   search_frac: float = 0.4) -> int:
    col = gray.astype(np.float32).mean(axis=0)
    w = gray.shape[1]
    # Fabric starts after the last bright background column; the threshold is relative so dark or uneven lighting still works
    fabric_level = float(np.median(col[w // 2:]))
    left = col[:int(w * search_frac)]
    peak = float(left.max())
    if peak - fabric_level < min_contrast:
        return 0
    bright = np.where(left > fabric_level + 0.5 * (peak - fabric_level))[0]
    return min(int(bright.max()) + 1 + margin, w - 64)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def normalize(gray: np.ndarray, smooth_sigma: float = 1.0, flat_sigma: float = 32.0) -> np.ndarray:
    f = gray.astype(np.float32)
    if smooth_sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), smooth_sigma, borderType=cv2.BORDER_REFLECT)
    # Flat-field correction: dividing by a heavily blurred copy cancels slow illumination changes
    background = cv2.GaussianBlur(f, (0, 0), flat_sigma, borderType=cv2.BORDER_REFLECT)
    f = f / (background + 1.0)
    f -= f.mean()
    f /= f.std() + 1e-6
    return f


def to_uint8(z: np.ndarray, scale: float = 40.0) -> np.ndarray:
    return np.clip(z * scale + 128, 0, 255).astype(np.uint8)
