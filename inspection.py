from __future__ import annotations

from copy import copy
import hashlib
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fabrica.custom import calibrate_from_clean, resize_for_work
from fabrica.data import FABRICS, load_image, load_mask, load_split
from fabrica.detector import Detector
from fabrica.viz import heatmap, overlay

ROOT = os.path.dirname(os.path.abspath(__file__))
METHOD_LABELS = {"gabor": "Gabor texture", "canny": "Canny edges"}


@st.cache_resource
def load_detector(fabric: str, method: str) -> Detector | None:
    path = os.path.join(ROOT, "models", f"{fabric}_{method}.npz")
    return Detector.load(path) if os.path.exists(path) else None


@st.cache_data
def test_samples():
    try:
        return [s for s in load_split() if s.split == "test"]
    except (FileNotFoundError, OSError):
        return []


def decode(uploaded) -> np.ndarray:
    buf = np.frombuffer(uploaded.getvalue(), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def crop_around(img: np.ndarray, r, pad: int = 40) -> np.ndarray:
    y0, y1 = max(0, r.y - pad), min(img.shape[0], r.y + r.h + pad)
    x0, x1 = max(0, r.x - pad), min(img.shape[1], r.x + r.w + pad)
    return img[y0:y1, x0:x1]


with st.container(key="workbench"):
    left, right = st.columns([1.6, 1], gap="medium")
    with right.container(key="settings"):
        st.header("Detection settings", anchor=False)
        mode = st.radio("Reference", ["AITEX fabric", "My fabric"], horizontal=True)
        fabric = None
        if mode == "AITEX fabric":
            fabric = st.selectbox("Fabric type", FABRICS, format_func=lambda f: f"Fabric {f}")
        method = st.selectbox("Method", list(METHOD_LABELS), format_func=METHOD_LABELS.get,
                              help="Gabor compares texture patterns. Canny checks how densely edges appear.")
        sensitivity = st.slider("Sensitivity", 0.5, 1.5, 1.0, 0.05,
                                help="Higher sensitivity marks smaller differences in the weave.")
        detector = None
        if fabric:
            detector = load_detector(fabric, method)
            if detector is None:
                st.error("Missing calibration. Run `uv run python scripts/calibrate.py`.")
        else:
            st.subheader("Clean reference", anchor=False)
            st.caption("Use a defect-free piece of the same fabric in similar lighting.")
            clean_files = st.file_uploader("Upload reference photos", type=["png", "jpg", "jpeg", "bmp"],
                                           accept_multiple_files=True)
            clean_cam = st.camera_input("Or take a reference photo", key="clean_cam")
            margin = st.slider("Safety margin", 0.9, 1.6, 1.05, 0.05,
                               help="A larger margin allows more variation in clean fabric.")
            if st.button("Calibrate", type="primary"):
                imgs = [decode(f) for f in clean_files] + ([decode(clean_cam)] if clean_cam else [])
                if not imgs or any(img is None for img in imgs):
                    st.warning("Add at least one readable reference photo.")
                else:
                    with st.spinner("Checking the reference weave…"):
                        st.session_state["custom"] = (method, calibrate_from_clean(imgs, method, margin))
            custom = st.session_state.get("custom")
            if custom and custom[0] == method and custom[1].meta["margin"] == margin:
                detector = custom[1]
                st.success("Reference ready.")
            elif custom:
                st.info("Calibrate again to use the new settings.")

    with left.container(key="source"):
        st.header("Fabric photo", anchor=False)
        upload, camera, sample = st.tabs(["Upload", "Camera", "AITEX samples"], on_change="rerun", key="source_tabs")
        image, gt, name = None, None, None
        with upload:
            up = st.file_uploader("Fabric image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                                  label_visibility="collapsed")
            if upload.open and up:
                image, name = decode(up), up.name
        with camera:
            if camera.open:
                cam = st.camera_input("Keep the fabric flat and fill the frame.", key="inspect_cam")
                if cam:
                    image, name = decode(cam), "camera.jpg"
        with sample:
            if sample.open:
                samples = [s for s in test_samples() if not fabric or s.fabric == fabric]
                if not samples:
                    st.info("To add AITEX samples, run `uv run python scripts/download_data.py`.")
                else:
                    pick = st.selectbox("Test image", samples, index=None, placeholder="Choose a sample",
                                        format_func=lambda s: f"{s.name} ({'defect' if s.is_defect else 'normal'})")
                    show_gt = st.checkbox("Show known defects in green", value=True)
                    if pick:
                        image, name = load_image(pick), pick.name
                        gt = load_mask(pick, image.shape) if show_gt else None
        if name and image is None:
            st.error("Unable to read this photo. Try another image.")
        elif image is None and upload.open:
            st.caption("For your own fabric, choose My fabric and calibrate with a clean photo.")
        elif image is not None and detector is None:
            st.info("Finish setting up your reference in Detection settings to inspect this photo.")

if image is None or detector is None:
    st.stop()

if not detector.use_roi:
    image = resize_for_work(image)
    gt = None

# Keep sensitivity local to this inspection. Presets are shared across sessions.
detector = copy(detector)
detector.threshold /= sensitivity
result = detector.detect(image)
count = len(result.regions)
with st.container(key="results"):
    headline = f"<mark>{count}</mark> {'area' if count == 1 else 'areas'} to review" if count else "No defects detected"
    st.html(f'<div class="summary"><strong>{headline}</strong>'
            f'<span>{METHOD_LABELS[method]} · {result.time_ms:.0f} ms</span></div>')
    annotated = overlay(image, result, gt, color=(117, 223, 255), x0_line=False)
    legend = ["Yellow marks possible defects."] if count else []
    if gt is not None and gt.any():
        legend.append("Green outlines known defects.")
    st.image(annotated, channels="BGR", width="stretch", caption=" ".join(legend) or None)
    if count and annotated.shape[1] > 4 * annotated.shape[0]:
        r = result.regions[0]
        span = 4 * annotated.shape[0]
        a = int(np.clip(r.x + r.w // 2 - span // 2, 0, annotated.shape[1] - span))
        st.image(annotated[:, a:a + span], channels="BGR", width="stretch", caption="Close-up of area 1")
    with st.expander("Anomaly score map"):
        st.image(heatmap(result.score_map), channels="BGR", width="stretch",
                 caption="Brighter areas differ more from the reference weave.")

if count:
    with st.container(key="review"):
        st.header("Review the marks", anchor=False)
        key = hashlib.sha256(image.tobytes()).hexdigest()[:16]
        decisions = []
        if count > 24:
            st.caption(f"Showing the 24 strongest marks out of {count}.")
        for i, r in enumerate(result.regions[:24]):
            if i % 3 == 0:
                cols = st.columns(min(count, 3))
            with cols[i % 3].container(border=True):
                st.markdown(f"**Area {i + 1}**")
                st.image(crop_around(image, r), width="stretch", clamp=True)
                st.caption(f"Position ({r.x}, {r.y}) · {r.area} px · Score {r.peak_score:.1f}")
                d = st.radio(f"Area {i + 1}", ["Unreviewed", "Confirm defect", "Dismiss"],
                             key=f"{key}_{method}_{i}_{r.x}_{r.y}_{r.w}_{r.h}", label_visibility="collapsed")
                decisions.append(dict(image=name, region=i + 1, x=r.x, y=r.y, w=r.w, h=r.h, area=r.area,
                                      score=round(r.peak_score, 2), decision=d))
        df = pd.DataFrame(decisions)
        confirmed = (df.decision == "Confirm defect").sum()
        dismissed = (df.decision == "Dismiss").sum()
        pending = count - confirmed - dismissed
        verdict = "Mark before cutting" if confirmed else ("Review pending" if pending else "All marks dismissed")
        st.subheader(verdict, anchor=False)
        st.write(f"{confirmed} confirmed · {dismissed} dismissed · {pending} unreviewed")
        st.download_button("Download review (CSV)", df.to_csv(index=False), file_name=f"review_{name}.csv")
