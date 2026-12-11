from __future__ import annotations

import cv2
import numpy as np

from .detector import Detector
from .methods import METHODS

WORK_WIDTH = 800


def resize_for_work(img: np.ndarray, width: int = WORK_WIDTH) -> np.ndarray:
    if img.shape[1] <= width:
        return img
    h = int(round(img.shape[0] * width / img.shape[1]))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


def calibrate_from_clean(images: list[np.ndarray], method: str = "gabor", margin: float = 1.05,
                         min_area: int = 20) -> Detector:
    imgs = [resize_for_work(im) for im in images]
    kwargs = {"energy_sigma": 3.0} if method == "gabor" else {"blur_sigma": 2.0, "window": 15}
    det = Detector(METHODS[method](**kwargs), min_area=min_area, use_roi=False, border=16)
    det.fit(imgs)
    worst = max(float(det.score(im)[0].max()) for im in imgs)
    det.threshold = worst * margin if worst > 0 else 1.0
    det.meta = dict(fabric="custom", calibration_max=worst, margin=margin)
    return det
