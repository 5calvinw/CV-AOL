from __future__ import annotations

import cv2
import numpy as np


class GaborMethod:
    name = "gabor"

    def __init__(self, wavelengths=(4.0, 6.0, 9.0, 13.0), n_orient: int = 4,
                 gamma: float = 0.5, energy_sigma: float = 4.0, intensity: bool = False,
                 score_sigma: float = 0.0):
        self.wavelengths = tuple(float(w) for w in wavelengths)
        self.n_orient = n_orient
        self.gamma = gamma
        self.energy_sigma = energy_sigma
        self.intensity = intensity
        self.score_sigma = score_sigma
        self.mean = None
        self.inv_cov = None
        self._kernels = None

    def kernels(self):
        if self._kernels is None:
            ks = []
            for lam in self.wavelengths:
                sigma = 0.56 * lam
                size = int(2 * np.ceil(3 * sigma) + 1)
                for i in range(self.n_orient):
                    theta = np.pi * i / self.n_orient
                    # Even + odd Gabor pair: their combined energy measures how strongly the weave repeats at this angle and scale
                    even = cv2.getGaborKernel((size, size), sigma, theta, lam, self.gamma, 0, cv2.CV_32F)
                    odd = cv2.getGaborKernel((size, size), sigma, theta, lam, self.gamma, np.pi / 2, cv2.CV_32F)
                    even -= even.mean()
                    ks.append((even, odd))
            self._kernels = ks
        return self._kernels

    def features(self, z: np.ndarray) -> np.ndarray:
        feats = []
        for even, odd in self.kernels():
            re = cv2.filter2D(z, cv2.CV_32F, even, borderType=cv2.BORDER_REFLECT)
            im = cv2.filter2D(z, cv2.CV_32F, odd, borderType=cv2.BORDER_REFLECT)
            energy = cv2.GaussianBlur(re * re + im * im, (0, 0), self.energy_sigma)
            feats.append(np.log(energy + 1e-3))
        # Local brightness feature: many AITEX defects are light/dark bands rather than texture changes
        if self.intensity:
            feats.append(cv2.GaussianBlur(z, (0, 0), self.energy_sigma))
        f = np.stack(feats, axis=-1)
        return f - np.median(f.reshape(-1, f.shape[-1])[::13], axis=0)

    def fit(self, normals: list[np.ndarray], per_image: int = 30000, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        rows = []
        for z in normals:
            f = self.features(z).reshape(-1, self.dim)
            rows.append(f[rng.choice(len(f), min(per_image, len(f)), replace=False)])
        x = np.concatenate(rows)
        self.mean = x.mean(0)
        cov = np.cov(x, rowvar=False)
        cov += np.eye(self.dim) * 1e-3 * np.trace(cov) / self.dim
        self.inv_cov = np.linalg.inv(cov)

    @property
    def dim(self) -> int:
        return len(self.wavelengths) * self.n_orient + int(self.intensity)

    def score(self, z: np.ndarray) -> np.ndarray:
        f = self.features(z)
        d = f.reshape(-1, self.dim) - self.mean
        # Anomaly score = Mahalanobis distance of each pixel's texture from the normal-fabric reference
        m2 = np.einsum("ij,jk,ik->i", d, self.inv_cov, d)
        sc = np.sqrt(np.maximum(m2, 0)).reshape(z.shape).astype(np.float32)
        if self.score_sigma > 0:
            sc = cv2.GaussianBlur(sc, (0, 0), self.score_sigma)
        return sc

    def state(self) -> dict:
        return dict(wavelengths=np.array(self.wavelengths), n_orient=self.n_orient, gamma=self.gamma,
                    energy_sigma=self.energy_sigma, intensity=self.intensity, score_sigma=self.score_sigma,
                    mean=self.mean, inv_cov=self.inv_cov)

    @classmethod
    def from_state(cls, st: dict) -> "GaborMethod":
        m = cls(tuple(np.asarray(st["wavelengths"]).tolist()), int(st["n_orient"]),
                float(st["gamma"]), float(st["energy_sigma"]), bool(st.get("intensity", False)),
                float(st.get("score_sigma", 0.0)))
        m.mean = np.asarray(st["mean"], np.float64)
        m.inv_cov = np.asarray(st["inv_cov"], np.float64)
        return m
