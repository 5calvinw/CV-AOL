from __future__ import annotations

import csv
import glob
import os
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
DEFAULT_SPLIT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "splits", "split.csv")
FABRICS = ("02", "03")


@dataclass
class Sample:
    name: str
    path: str
    fabric: str
    defect_code: str
    mask_paths: list[str] = field(default_factory=list)
    split: str = ""

    @property
    def is_defect(self) -> bool:
        return self.defect_code != "000"


def _parse(path: str) -> tuple[str, str, str]:
    name = os.path.splitext(os.path.basename(path))[0]
    _, code, fabric = name.split("_")
    return name, code, fabric


def list_samples(root: str = DEFAULT_ROOT, fabrics=FABRICS) -> list[Sample]:
    samples = []
    paths = glob.glob(os.path.join(root, "Defect_images", "*.png")) + \
        glob.glob(os.path.join(root, "NODefect_images", "*", "*.png"))
    for p in sorted(paths):
        name, code, fabric = _parse(p)
        if fabric not in fabrics:
            continue
        masks = sorted(glob.glob(os.path.join(root, "Mask_images", f"{name}_mask*.png"))) if code != "000" else []
        samples.append(Sample(name, p, fabric, code, masks))
    if not samples:
        raise FileNotFoundError(f"No AITEX images found under {root}. Run scripts/download_data.py first.")
    return samples


def load_image(sample: Sample) -> np.ndarray:
    img = cv2.imread(sample.path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(sample.path)
    return img


def load_mask(sample: Sample, shape) -> np.ndarray:
    mask = np.zeros(shape, bool)
    for mp in sample.mask_paths:
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        mask |= m > 0
    return mask


def make_split(samples: list[Sample], test_frac: float = 0.5, seed: int = 42) -> list[Sample]:
    rng = random.Random(seed)
    groups: dict[tuple, list[Sample]] = {}
    for s in samples:
        groups.setdefault((s.fabric, s.defect_code), []).append(s)
    for key in sorted(groups):
        g = groups[key]
        # Split whole original images (not patches) so no image is in both dev and test
        rng.shuffle(g)
        n_test = int(round(len(g) * test_frac))
        if len(g) == 1:
            n_test = rng.randint(0, 1)
        for i, s in enumerate(g):
            s.split = "test" if i < n_test else "dev"
    return samples


def save_split(samples: list[Sample], path: str = DEFAULT_SPLIT) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "fabric", "defect_code", "split"])
        for s in sorted(samples, key=lambda s: s.name + s.fabric):
            w.writerow([s.name, s.fabric, s.defect_code, s.split])


def load_split(root: str = DEFAULT_ROOT, path: str = DEFAULT_SPLIT, fabrics=FABRICS) -> list[Sample]:
    with open(path) as f:
        assignment = {r["name"]: r["split"] for r in csv.DictReader(f)}
    samples = [s for s in list_samples(root, fabrics) if s.name in assignment]
    for s in samples:
        s.split = assignment[s.name]
    return samples
