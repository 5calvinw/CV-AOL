from __future__ import annotations

import cv2
import numpy as np


def heatmap(score: np.ndarray, vmax: float | None = None) -> np.ndarray:
    vmax = vmax or float(np.percentile(score, 99.9)) or 1.0
    u = np.clip(score / vmax * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)


def overlay(gray: np.ndarray, result, gt: np.ndarray | None = None, x0_line: bool = True,
            *, color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    if result.mask.any():
        tint = img.copy()
        tint[result.mask] = color
        img = cv2.addWeighted(img, 0.6, tint, 0.4, 0)
    if gt is not None and gt.any():
        cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
    pad = 6
    for i, r in enumerate(result.regions):
        cv2.rectangle(img, (r.x - pad, r.y - pad), (r.x + r.w + pad, r.y + r.h + pad), color, 2)
        cv2.putText(img, str(i + 1), (r.x, max(14, r.y - pad - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if x0_line and result.x0 > 0:
        cv2.line(img, (result.x0, 0), (result.x0, img.shape[0]), (255, 200, 0), 1)
    return img
