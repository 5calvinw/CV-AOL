from __future__ import annotations

import cv2
import numpy as np


def darken(img, factor: float = 0.5):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def uneven_light(img, lo: float = 0.4):
    ramp = np.linspace(1.0, lo, img.shape[1], dtype=np.float32)[None, :]
    return np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def add_noise(img, sigma: float = 10.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def rotate(img, mask, deg: float = 1.0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    r_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_mask = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) > 0
    dy = int(np.ceil(w / 2 * np.sin(np.radians(abs(deg))))) + 2
    return r_img[dy:h - dy], r_mask[dy:h - dy]


CONDITIONS = {
    "original": lambda img, m: (img, m),
    "dark_x0.5": lambda img, m: (darken(img), m),
    "uneven_light": lambda img, m: (uneven_light(img), m),
    "noise_s10": lambda img, m: (add_noise(img), m),
    "rotate_1deg": rotate,
}
