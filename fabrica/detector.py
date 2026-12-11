from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .methods import METHODS
from .preprocess import find_fabric_x0, normalize, to_gray


@dataclass
class Region:
    x: int
    y: int
    w: int
    h: int
    area: int
    peak_score: float


@dataclass
class Result:
    score_map: np.ndarray
    mask: np.ndarray
    regions: list[Region] = field(default_factory=list)
    x0: int = 0
    time_ms: float = 0.0

    @property
    def is_defect(self) -> bool:
        return len(self.regions) > 0


def components(score: np.ndarray, threshold: float, morph: int = 3):
    binary = (score > threshold).astype(np.uint8)
    if morph > 1:
        # Opening removes isolated noise pixels; closing joins fragments of the same defect
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return n, labels, stats


def postprocess(score: np.ndarray, threshold: float, min_area: int, morph: int = 3):
    n, labels, stats = components(score, threshold, morph)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    mask = np.isin(labels, keep) if keep else np.zeros(score.shape, bool)
    regions = []
    for i in keep:
        x, y, w, h, area = (int(v) for v in stats[i])
        regions.append(Region(x, y, w, h, area, float(score[labels == i].max())))
    regions.sort(key=lambda r: -r.peak_score)
    return mask, regions


class Detector:
    def __init__(self, method, threshold: float = 5.0, min_area: int = 30, morph: int = 3,
                 use_roi: bool = True, border: int = 24, edge_skip: int = 0, meta: dict | None = None):
        self.method = method
        self.edge_skip = edge_skip
        self.border = border
        self.threshold = threshold
        self.min_area = min_area
        self.morph = morph
        self.use_roi = use_roi
        self.meta = meta or {}

    def prepare(self, img: np.ndarray):
        gray = to_gray(img)
        x0 = find_fabric_x0(gray) if self.use_roi else 0
        return gray, x0, normalize(gray[:, x0:])

    def score(self, img: np.ndarray):
        gray, x0, z = self.prepare(img)
        full = np.zeros(gray.shape, np.float32)
        sc = self.method.score(z)
        b = self.border
        # Ignore image borders and the selvedge band: filters see padding there and the fabric edge always looks abnormal
        if b > 0:
            sc[:, :max(b, self.edge_skip if self.use_roi else 0)] = 0
            sc[:, -b:] = 0
            sc[:b // 3, :] = 0
            sc[-(b // 3):, :] = 0
        full[:, x0:] = sc
        return full, x0

    def decide(self, score_map: np.ndarray, x0: int = 0) -> Result:
        mask, regions = postprocess(score_map, self.threshold, self.min_area, self.morph)
        return Result(score_map, mask, regions, x0)

    def detect(self, img: np.ndarray) -> Result:
        t = time.perf_counter()
        s, x0 = self.score(img)
        res = self.decide(s, x0)
        res.time_ms = (time.perf_counter() - t) * 1000
        return res

    def fit(self, normal_images: list[np.ndarray]) -> None:
        self.method.fit([self.prepare(im)[2] for im in normal_images])

    def save(self, path: str) -> None:
        st = {f"m_{k}": np.asarray(v) for k, v in self.method.state().items()}
        cfg = dict(method=self.method.name, threshold=self.threshold, min_area=self.min_area,
                   morph=self.morph, use_roi=self.use_roi, border=self.border,
                   edge_skip=self.edge_skip, meta=self.meta)
        np.savez(path, config=np.array(json.dumps(cfg)), **st)

    @classmethod
    def load(cls, path: str) -> "Detector":
        z = np.load(path, allow_pickle=False)
        cfg = json.loads(str(z["config"]))
        st = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
        method = METHODS[cfg["method"]].from_state(st)
        return cls(method, cfg["threshold"], cfg["min_area"], cfg["morph"], cfg["use_roi"], cfg.get("border", 24),
                   cfg.get("edge_skip", 0), cfg.get("meta"))
