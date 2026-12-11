import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fabrica.data import FABRICS, load_image, load_mask, load_split
from fabrica.detector import Detector
from fabrica.metrics import Evaluator
from fabrica.perturb import CONDITIONS
from fabrica.viz import heatmap, overlay

SHOW = ["precision", "recall", "f1", "false_alarm_rate", "localized_recall", "region_hit_rate",
        "pixel_iou", "pixel_dice", "median_time_ms"]


def save_examples(fab, mname, records, outdir):
    picks = {}
    for kind in ("TP", "FP", "FN", "TN"):
        cands = [r for r in records if r[0] == kind]
        if cands:
            picks[kind] = cands[0]
    for kind, (_, s, img, gt, res) in picks.items():
        if res.regions and kind in ("TP", "FP"):
            cx = res.regions[0].x + res.regions[0].w // 2
        elif gt.any():
            cx = int(np.where(gt.any(0))[0].mean())
        else:
            cx = img.shape[1] // 2
        a = int(np.clip(cx - 512, res.x0, max(res.x0, img.shape[1] - 1024)))
        sl = slice(a, a + 1024)
        rows = [cv2.cvtColor(img[:, sl], cv2.COLOR_GRAY2BGR), heatmap(res.score_map)[:, sl],
                overlay(img, res, gt)[:, sl]]
        fig = np.vstack([np.pad(r, ((4, 4), (0, 0), (0, 0)), constant_values=255) for r in rows])
        cv2.putText(fig, f"{kind}  {s.name}  fabric {fab}  {mname}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(outdir, f"{fab}_{mname}_{kind}.png"), fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fabrics", nargs="+", default=list(FABRICS))
    ap.add_argument("--methods", nargs="+", default=["canny", "gabor"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    args = ap.parse_args()
    out = os.path.join(ROOT, "outputs")
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)

    samples = load_split()
    results, per_image = [], []
    for fab in args.fabrics:
        test = [s for s in samples if s.fabric == fab and s.split == "test"]
        data = [(s, load_image(s)) for s in test]
        data = [(s, im, load_mask(s, im.shape)) for s, im in data]
        for mname in args.methods:
            det = Detector.load(os.path.join(ROOT, "models", f"{fab}_{mname}.npz"))
            for cond in args.conditions:
                ev, records = Evaluator(), []
                for s, img, gt in data:
                    im2, gt2 = CONDITIONS[cond](img, gt)
                    res = det.detect(im2)
                    ev.add(s.name, s.is_defect, gt2, res, res.x0)
                    row = ev.rows[-1]
                    per_image.append(dict(fabric=fab, method=mname, condition=cond, **row))
                    if cond == "original":
                        kind = ("TP" if row["hits"] else "FP") if res.is_defect else "FN"
                        if not s.is_defect:
                            kind = "FP" if res.is_defect else "TN"
                        records.append((kind, s, im2, gt2, res))
                summ = ev.summary()
                results.append(dict(fabric=fab, method=mname, condition=cond, **summ))
                print(f"fabric {fab} {mname:5s} {cond:13s} " +
                      " ".join(f"{k}={summ[k]:.2f}" for k in SHOW[:-1]) + f" time={summ['median_time_ms']:.0f}ms")
                if cond == "original":
                    save_examples(fab, mname, records, figdir)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out, "results.csv"), index=False)
    pd.DataFrame(per_image).to_csv(os.path.join(out, "per_image.csv"), index=False)
    with open(os.path.join(out, "results.md"), "w") as f:
        for fab in args.fabrics:
            f.write(f"\n### Fabric {fab} (held-out test split)\n\n")
            sub = df[df.fabric == fab][["method", "condition"] + SHOW].copy()
            f.write(sub.to_markdown(index=False, floatfmt=".3f") + "\n")
    print("\nwrote outputs/results.csv, outputs/results.md, outputs/per_image.csv, outputs/figures/")


if __name__ == "__main__":
    main()
