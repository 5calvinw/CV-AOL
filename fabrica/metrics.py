from __future__ import annotations

import cv2
import numpy as np


def region_hits(gt: np.ndarray, pred: np.ndarray, tol: int = 5) -> tuple[int, int]:
    n, labels = cv2.connectedComponents(gt.astype(np.uint8))
    if n <= 1:
        return 0, 0
    pred_d = cv2.dilate(pred.astype(np.uint8), np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)) > 0
    hit_labels = np.unique(labels[pred_d & (labels > 0)])
    return len(hit_labels), n - 1


class Evaluator:
    def __init__(self):
        self.rows = []

    def add(self, name: str, is_defect: bool, gt: np.ndarray, result, x0: int = 0):
        pred = result.mask.copy()
        gt = gt.copy()
        gt[:, :x0] = False
        inter = int((pred & gt).sum())
        hits, n_gt = region_hits(gt, pred)
        self.rows.append(dict(
            name=name, is_defect=is_defect, pred_defect=result.is_defect,
            n_regions=len(result.regions), inter=inter, pred_px=int(pred.sum()), gt_px=int(gt.sum()),
            hits=hits, n_gt=n_gt, time_ms=result.time_ms))

    def summary(self) -> dict:
        r = self.rows
        tp = sum(x["is_defect"] and x["pred_defect"] for x in r)
        fp = sum((not x["is_defect"]) and x["pred_defect"] for x in r)
        fn = sum(x["is_defect"] and not x["pred_defect"] for x in r)
        tn = sum((not x["is_defect"]) and not x["pred_defect"] for x in r)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        d = [x for x in r if x["is_defect"] and x["gt_px"] > 0]
        I = sum(x["inter"] for x in d)
        P = sum(x["pred_px"] for x in d)
        G = sum(x["gt_px"] for x in d)
        per_iou = [x["inter"] / (x["pred_px"] + x["gt_px"] - x["inter"]) for x in d]
        per_dice = [2 * x["inter"] / (x["pred_px"] + x["gt_px"]) for x in d]
        normals = [x for x in r if not x["is_defect"]]
        return dict(
            n_images=len(r), tp=tp, fp=fp, fn=fn, tn=tn,
            precision=p, recall=rc, f1=f1,
            false_alarm_rate=fp / (fp + tn) if fp + tn else 0.0,
            false_regions_per_normal=float(np.mean([x["n_regions"] for x in normals])) if normals else 0.0,
            pixel_iou=I / (P + G - I) if P + G - I else 0.0,
            pixel_dice=2 * I / (P + G) if P + G else 0.0,
            mean_image_iou=float(np.mean(per_iou)) if per_iou else 0.0,
            mean_image_dice=float(np.mean(per_dice)) if per_dice else 0.0,
            localized_recall=sum(x["hits"] > 0 for x in d) / max(1, len(d)),
            region_hit_rate=sum(x["hits"] for x in d) / max(1, sum(x["n_gt"] for x in d)),
            median_time_ms=float(np.median([x["time_ms"] for x in r])) if r else 0.0,
        )
