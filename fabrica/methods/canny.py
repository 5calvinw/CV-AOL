from __future__ import annotations

import cv2
import numpy as np

from ..preprocess import to_uint8


class CannyMethod:
    name = "canny"

    def __init__(self, blur_sigma: float = 2.0, low: int = 40, high: int = 100, window: int = 15):
        self.blur_sigma = blur_sigma
        self.low, self.high = low, high
        self.window = window
        self.scale = 1.0

    def edges(self, z: np.ndarray) -> np.ndarray:
        u = to_uint8(z)
        # Blur hides the regular weave, so the edges that remain are likely defects
        if self.blur_sigma > 0:
            u = cv2.GaussianBlur(u, (0, 0), self.blur_sigma)
        return cv2.Canny(u, self.low, self.high)

    def _density_dev(self, z: np.ndarray) -> np.ndarray:
        e = (self.edges(z) > 0).astype(np.float32)
        d = cv2.boxFilter(e, -1, (self.window, self.window), borderType=cv2.BORDER_REFLECT)
        return d - np.median(d)

    def fit(self, normals: list[np.ndarray]) -> None:
        devs = np.concatenate([self._density_dev(z).ravel()[::7] for z in normals])
        self.scale = float(devs.std() + 1e-6)

    def score(self, z: np.ndarray) -> np.ndarray:
        return np.abs(self._density_dev(z)) / self.scale

    def state(self) -> dict:
        return dict(blur_sigma=self.blur_sigma, low=self.low, high=self.high,
                    window=self.window, scale=self.scale)

    @classmethod
    def from_state(cls, st: dict) -> "CannyMethod":
        m = cls(float(st["blur_sigma"]), int(st["low"]), int(st["high"]), int(st["window"]))
        m.scale = float(st["scale"])
        return m
