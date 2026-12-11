import argparse
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fabrica.custom import calibrate_from_clean, resize_for_work
from fabrica.viz import overlay


def put(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--width", type=int, default=640, help="processing width (smaller = faster)")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open video source {args.source}")

    method, sens, det = "gabor", 1.0, None
    snapdir = os.path.join(ROOT, "outputs", "snapshots")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(resize_for_work(frame, args.width), cv2.COLOR_BGR2GRAY)
        if det is None:
            view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            put(view, "Point at CLEAN fabric and press 'c' to calibrate", 25, (0, 255, 255))
        else:
            base = det.threshold
            det.threshold = base / sens
            res = det.detect(gray)
            det.threshold = base
            view = overlay(gray, res, x0_line=False)
            status = f"DEFECT SUSPECTED ({len(res.regions)})" if res.is_defect else "OK - no defect found"
            put(view, status, 25, (0, 0, 255) if res.is_defect else (0, 255, 0))
            put(view, f"{method}  sens x{sens:.2f}  {res.time_ms:.0f} ms/frame", 50)
        cv2.imshow("Fabrica live", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            t = time.time()
            det = calibrate_from_clean([gray], method)
            print(f"calibrated {method} in {time.time() - t:.1f}s, threshold={det.threshold:.2f}")
        elif key in (ord("+"), ord("=")):
            sens = min(2.0, sens + 0.05)
        elif key == ord("-"):
            sens = max(0.5, sens - 0.05)
        elif key == ord("m"):
            method, det = ("canny" if method == "gabor" else "gabor"), None
        elif key == ord("s"):
            os.makedirs(snapdir, exist_ok=True)
            p = os.path.join(snapdir, f"snap_{int(time.time())}.png")
            cv2.imwrite(p, view)
            print("saved", p)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
