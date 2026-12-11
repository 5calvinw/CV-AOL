import argparse
import itertools
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fabrica.data import FABRICS, load_image, load_mask, load_split
from fabrica.detector import Detector, components
from fabrica.methods import CannyMethod, GaborMethod

GRIDS = {
    "canny": [dict(blur_sigma=b, window=w, low=lo, high=hi)
              for b, w, (lo, hi) in itertools.product([1.0, 2.0, 3.0], [9, 15, 25], [(30, 90), (50, 150)])],
    "gabor": [dict(energy_sigma=e, wavelengths=wl, intensity=it, score_sigma=ss)
              for e, wl, it, ss in [
                  (2.0, (4.0, 6.0, 9.0, 13.0), False, 0.0),
                  (3.0, (4.0, 6.0, 9.0, 13.0), False, 0.0),
                  (3.0, (4.0, 6.0, 9.0, 13.0, 20.0, 30.0), False, 0.0),
                  (3.0, (4.0, 6.0, 9.0, 13.0, 20.0, 30.0), True, 0.0),
                  (3.0, (4.0, 6.0, 9.0, 13.0, 20.0, 30.0), True, 3.0),
                  (5.0, (4.0, 6.0, 9.0, 13.0, 20.0, 30.0), True, 3.0),
              ]],
}
METHOD_CLS = {"canny": CannyMethod, "gabor": GaborMethod}
MIN_AREAS = [5, 10, 20, 40, 80, 160, 320]
N_THRESH = 30


def estimate_edge_band(normals, max_width=400, tol=1.3, run=30, safety=8):
    det = Detector(GaborMethod(), border=0)
    det.fit(normals)
    profiles = []
    for im in normals:
        sc, x0 = det.score(im)
        profiles.append(sc[:, x0:x0 + max_width + 200].mean(0))
    width = min(len(p) for p in profiles)
    p = np.median([q[:width] for q in profiles], 0)
    base = np.median(p[max_width:])
    for c in range(max_width):
        if (p[c:c + run] < tol * base).all():
            return c + safety
    return max_width


def image_stats(score, x0, gt, thresholds, morph, tol=5):
    gt_d = cv2.dilate(gt.astype(np.uint8), np.ones((2 * tol + 1,) * 2, np.uint8)) > 0
    out = []
    for t in thresholds:
        n, labels, stats = components(score, t, morph)
        if n <= 1:
            out.append(np.zeros((0, 2)))
            continue
        hit_ids = np.unique(labels[gt_d & (labels > 0)]) if gt_d.any() else []
        hit = np.zeros(n, bool)
        hit[hit_ids] = True
        out.append(np.stack([stats[1:, cv2.CC_STAT_AREA], hit[1:]], 1))
    return out


def evaluate_grid(per_image, is_defect, thresholds):
    n_normal = sum(not d for d in is_defect)
    rows = []
    for ti, t in enumerate(thresholds):
        for m in MIN_AREAS:
            tp = fp = fn = tp_img = 0
            for comps, d in zip(per_image, is_defect):
                c = comps[ti]
                big = c[c[:, 0] >= m] if len(c) else c
                flagged = len(big) > 0
                if d:
                    found = flagged and big[:, 1].any()
                    tp += found
                    tp_img += flagged
                    fn += not found
                else:
                    fp += flagged
            p = tp / (tp + fp) if tp + fp else 0
            r = tp / (tp + fn) if tp + fn else 0
            rows.append(dict(threshold=float(t), min_area=m, loc_precision=p, loc_recall=r,
                             loc_f1=2 * p * r / (p + r) if p + r else 0, image_recall=tp_img / max(1, sum(is_defect)),
                             fp_normals=fp, far=fp / max(1, n_normal)))
    return rows


def select(rows, max_far):
    # Find the most defects while flagging at most max_far of normal dev images; plain F1 would reward flagging everything
    feasible = [r for r in rows if r["far"] <= max_far + 1e-9]
    if feasible:
        return max(feasible, key=lambda r: (r["loc_recall"], -r["far"], r["threshold"]))
    return max(rows, key=lambda r: (r["loc_recall"] - r["far"], r["threshold"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fabrics", nargs="+", default=list(FABRICS))
    ap.add_argument("--methods", nargs="+", default=["canny", "gabor"])
    ap.add_argument("--morph", type=int, default=3)
    ap.add_argument("--max-far", type=float, default=0.2, help="max false-alarm rate on dev normals")
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    samples = load_split()

    for fab in args.fabrics:
        dev = [s for s in samples if s.fabric == fab and s.split == "dev"]
        imgs = [load_image(s) for s in dev]
        gts = [load_mask(s, im.shape) for s, im in zip(dev, imgs)]
        is_defect = [s.is_defect for s in dev]
        normals = [im for im, d in zip(imgs, is_defect) if not d]
        print(f"\n== fabric {fab}: {len(dev)} dev images ({sum(is_defect)} defect, {len(normals)} normal)")
        edge_skip = estimate_edge_band(normals)
        print(f"  estimated selvedge band: {edge_skip} px after the fabric boundary")

        for mname in args.methods:
            all_rows, best = [], None
            for hp in GRIDS[mname]:
                t0 = time.time()
                det = Detector(METHOD_CLS[mname](**hp), morph=args.morph, edge_skip=edge_skip)
                det.fit(normals)
                scored = [det.score(im) for im in imgs]
                pooled = np.concatenate([s[:, x0:].ravel()[::17] for (s, x0), d in zip(scored, is_defect) if not d])
                normal_max = max(s.max() for (s, _), d in zip(scored, is_defect) if not d)
                thresholds = np.unique(np.linspace(np.quantile(pooled, 0.99), normal_max * 1.05, N_THRESH))
                per_image = [image_stats(s, x0, g, thresholds, args.morph) for (s, x0), g in zip(scored, gts)]
                rows = evaluate_grid(per_image, is_defect, thresholds)
                for r in rows:
                    r.update({k: str(v) for k, v in hp.items()})
                all_rows += rows
                top = select(rows, args.max_far)
                print(f"  {mname} {hp}: dev loc-recall={top['loc_recall']:.2f} FAR={top['far']:.2f} "
                      f"(loc-P={top['loc_precision']:.2f} loc-F1={top['loc_f1']:.2f}, t={top['threshold']:.2f}, "
                      f"min_area={top['min_area']})  [{time.time() - t0:.0f}s]")
                key = lambda r: (r["far"] <= args.max_far + 1e-9, r["loc_recall"], -r["far"])
                if best is None or key(top) > key(best[0]):
                    best = (top, det)
            top, det = best
            det.threshold, det.min_area = top["threshold"], top["min_area"]
            det.meta = dict(fabric=fab, edge_skip=edge_skip, dev_loc_f1=top["loc_f1"], dev_loc_precision=top["loc_precision"],
                            dev_loc_recall=top["loc_recall"], dev_far=top["far"], max_far=args.max_far)
            path = os.path.join(ROOT, "models", f"{fab}_{mname}.npz")
            det.save(path)
            pd.DataFrame(all_rows).to_csv(os.path.join(ROOT, "outputs", f"calibration_{fab}_{mname}.csv"), index=False)
            print(f"  -> saved {os.path.relpath(path, ROOT)}  {det.method.state() if mname == 'canny' else ''}")


if __name__ == "__main__":
    main()
